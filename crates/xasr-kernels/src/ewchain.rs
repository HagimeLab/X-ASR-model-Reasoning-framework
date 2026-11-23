//! ElementwiseChain：把连续的 Mul/Add/Sub 逐元素链融合成单 kernel，
//! 中间结果留在寄存器，省掉每条边一次 f32 中间张量的写+读。
//!
//! 精度红线（逐位一致）：
//! - 每个 op 仍是独立 fp32 加/减/乘（vaddq/vsubq/vmulq），与 ORT 原 kernel
//!   每节点一次舍入完全同序；LLVM 不跨 intrinsics 语句收缩 FMA。
//! - 广播语义与 numpy/ORT 相同（逐元素取同一 operand 值），不改运算次序。
//!
//! 程序编码（属性）：
//!   prog: [op0, src0, op1, src1, ...]（ints）
//!     op: 0=Mul 1=Add 2=Sub（acc = acc OP operand）
//!     src: >=0 → 输入张量下标；<0 → consts[-src-1] 标量常量
//!   consts: floats
//! 输入 0 必须是全形张量（acc 初值，输出同形）；其余输入可为
//! 同形 / 标量 / 后缀广播（至多一个非 1 维，如 bias[C] 或 [1,T,1]）。
//! 广播模式在 compute 时按实际形状判定：
//!   Contig（同形）/ Scalar / PeriodContig（idx=gi%C，C%4==0 时向量安全）
//!   / PeriodScalar（idx=(gi/div)%period，块内常量）。

use ort::operator::{
    BoxedKernel, ComputeContext, KernelContext, Operator, OperatorInput, OperatorOutput,
    ShapeInferenceContext,
};
use ort::value::TensorElementType;

#[derive(Clone, Copy)]
pub struct Operand {
    pub ptr: *const f32,
    pub mode: u8, // 0=contig 1=scalar 2=period-contig 3=period-scalar
    pub div: usize,
    pub period: usize,
}

impl Operand {
    #[inline(always)]
    fn idx(&self, gi: usize) -> usize {
        match self.mode {
            0 => gi,
            1 => 0,
            2 => gi % self.period,
            _ => (gi / self.div) % self.period,
        }
    }
}

/// 由输出形状与 operand 形状推广播模式；不支持则 None。
fn analyze(out: &[i64], s: &[i64], ptr: *const f32) -> Option<Operand> {
    let r = out.len();
    let k = s.len();
    if k > r {
        return None;
    }
    if s.iter().product::<i64>() == 1 {
        return Some(Operand {
            ptr,
            mode: 1,
            div: 1,
            period: 1,
        });
    }
    if s == out {
        return Some(Operand {
            ptr,
            mode: 0,
            div: 1,
            period: 1,
        });
    }
    let off = r - k;
    // 后缀同布局：operand 形状 == out 的尾部 k 维，且前缀全 1 → flat 布局完全一致，contig。
    if s == &out[off..] && out[..off].iter().product::<i64>() == 1 {
        return Some(Operand {
            ptr,
            mode: 0,
            div: 1,
            period: 1,
        });
    }
    let mut nonone = None;
    for j in 0..k {
        let (sd, od) = (s[j], out[off + j]);
        if sd == 1 {
            continue;
        }
        if sd != od {
            return None;
        }
        if nonone.is_some() {
            return None; // 多个非 1 维的广播不支持
        }
        nonone = Some(off + j);
    }
    match nonone {
        None => Some(Operand {
            ptr,
            mode: 1,
            div: 1,
            period: 1,
        }),
        Some(j) => {
            let period = out[j] as usize;
            let div: usize = out[j + 1..].iter().map(|&d| d as usize).product();
            if div == 1 {
                // 前缀全 1（上面已保证）→ flat 长度 == period，idx = gi % period。
                Some(Operand {
                    ptr,
                    mode: 2,
                    div: 1,
                    period,
                })
            } else {
                Some(Operand {
                    ptr,
                    mode: 3,
                    div,
                    period,
                })
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load4(o: &Operand, gi: usize) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    match o.mode {
        0 => vld1q_f32(o.ptr.add(gi)),
        1 => vdupq_n_f32(*o.ptr),
        2 => vld1q_f32(o.ptr.add(gi % o.period)),
        _ => vdupq_n_f32(*o.ptr.add((gi / o.div) % o.period)),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn step4(
    acc: std::arch::aarch64::float32x4_t,
    b: std::arch::aarch64::float32x4_t,
    op: i64,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    match op {
        0 => vmulq_f32(acc, b),
        1 => vaddq_f32(acc, b),
        _ => vsubq_f32(acc, b),
    }
}

#[inline(always)]
fn step1(acc: f32, b: f32, op: i64) -> f32 {
    match op {
        0 => acc * b,
        1 => acc + b,
        _ => acc - b,
    }
}

/// 链执行核心。prog 已归一化（src 全为 ops 下标）。base 为块全局偏移。
pub fn ewchain_run(prog: &[i64], ops: &[Operand], out: &mut [f32], base: usize) {
    let n = out.len();
    // 向量路径安全条件：period-contig 的 period%4==0；period-scalar 的 div%4==0。
    let vec_safe = ops.iter().all(|o| match o.mode {
        2 => o.period % 4 == 0,
        3 => o.div % 4 == 0,
        _ => true,
    });
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let o0 = &ops[0];
            let mut i = 0;
            if vec_safe {
                while i + 4 <= n {
                    let gi = base + i;
                    let mut acc = load4(o0, gi);
                    let mut s = 0;
                    while s < prog.len() {
                        let op = prog[s];
                        let o = &ops[prog[s + 1] as usize];
                        acc = step4(acc, load4(o, gi), op);
                        s += 2;
                    }
                    vst1q_f32(out.as_mut_ptr().add(i), acc);
                    i += 4;
                }
            }
            while i < n {
                let gi = base + i;
                let mut acc = *o0.ptr.add(o0.idx(gi));
                let mut s = 0;
                while s < prog.len() {
                    let op = prog[s];
                    let o = &ops[prog[s + 1] as usize];
                    acc = step1(acc, *o.ptr.add(o.idx(gi)), op);
                    s += 2;
                }
                out[i] = acc;
                i += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = vec_safe;
        let o0 = &ops[0];
        for i in 0..n {
            let gi = base + i;
            let mut acc = unsafe { *o0.ptr.add(o0.idx(gi)) };
            let mut s = 0;
            while s < prog.len() {
                let op = prog[s];
                let o = &ops[prog[s + 1] as usize];
                let b = unsafe { *o.ptr.add(o.idx(gi)) };
                acc = step1(acc, b, op);
                s += 2;
            }
            out[i] = acc;
        }
    }
}

pub struct EwChainOp;

impl Operator for EwChainOp {
    type Kernel<'attr> = BoxedKernel<'attr>;

    fn name(&self) -> &str {
        "ElementwiseChain"
    }

    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [OperatorInput::variadic(1).homogenous(TensorElementType::Float32)]
    }

    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }

    fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> ort::error::Result<()> {
        ctx.set_output(0, &ctx.inputs()[0])?;
        Ok(())
    }

    fn create_kernel<'attr>(
        &self,
        kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        let prog_raw: Vec<i64> = kctx
            .get::<Vec<i64>>("prog")
            .ok_or_else(|| ort::Error::new("ElementwiseChain: missing prog"))?;
        let consts: Vec<f32> = kctx.get::<Vec<f32>>("consts").unwrap_or_default();
        let nsteps = prog_raw.len() / 2;
        Ok(Box::new(move |ctx: &ComputeContext| {
            let mut nin = 0usize;
            loop {
                match ctx.input(nin) {
                    Ok(Some(_)) => nin += 1,
                    _ => break,
                }
            }
            if nin == 0 {
                return Err(ort::Error::new("ElementwiseChain: no inputs"));
            }
            let mut shape0: Vec<i64> = Vec::new();
            let mut nout = 0usize;
            let mut operands: Vec<Operand> = Vec::with_capacity(nin + consts.len());
            for i in 0..nin {
                let v = ctx
                    .input(i)?
                    .ok_or_else(|| ort::Error::new("ElementwiseChain: input"))?;
                let (sh, d) = v.try_extract_tensor::<f32>()?;
                if i == 0 {
                    shape0 = sh.to_vec();
                    nout = d.len();
                    operands.push(Operand {
                        ptr: d.as_ptr(),
                        mode: 0,
                        div: 1,
                        period: 1,
                    });
                } else {
                    let op = analyze(&shape0, sh, d.as_ptr()).ok_or_else(|| {
                        ort::Error::new(format!("ElementwiseChain: input {i} shape {sh:?} not broadcastable to {shape0:?}"))
                    })?;
                    operands.push(op);
                }
            }
            for c in &consts {
                operands.push(Operand {
                    ptr: c as *const f32,
                    mode: 1,
                    div: 1,
                    period: 1,
                });
            }
            let mut prog = Vec::with_capacity(prog_raw.len());
            for s in 0..nsteps {
                let op = prog_raw[2 * s];
                let src = prog_raw[2 * s + 1];
                let mapped = if src < 0 {
                    (nin as i64) + (-src - 1)
                } else {
                    src
                };
                prog.push(op);
                prog.push(mapped);
            }
            let mut out = ctx
                .output(0, shape0)?
                .ok_or_else(|| ort::Error::new("ElementwiseChain: out"))?;
            let (_, od) = out.try_extract_tensor_mut::<f32>()?;
            const BLOCK: usize = 8192;
            let nblk = (nout + BLOCK - 1) / BLOCK;
            if nblk <= 1 {
                ewchain_run(&prog, &operands, od, 0);
            } else {
                let job = EwJob {
                    prog: prog.as_ptr(),
                    plen: prog.len(),
                    ops: operands.as_ptr(),
                    olen: operands.len(),
                    out: od.as_mut_ptr(),
                    n: nout,
                };
                let j = &job;
                ctx.par_for(nblk, nblk, move |i| {
                    let s = i * BLOCK;
                    let e = (s + BLOCK).min(j.n);
                    unsafe {
                        let prog = std::slice::from_raw_parts(j.prog, j.plen);
                        let ops = std::slice::from_raw_parts(j.ops, j.olen);
                        let os = std::slice::from_raw_parts_mut(j.out.add(s), e - s);
                        ewchain_run(prog, ops, os, s);
                    }
                })?;
            }
            Ok(())
        }))
    }
}

struct EwJob {
    prog: *const i64,
    plen: usize,
    ops: *const Operand,
    olen: usize,
    out: *mut f32,
    n: usize,
}
unsafe impl Send for EwJob {}
unsafe impl Sync for EwJob {}
