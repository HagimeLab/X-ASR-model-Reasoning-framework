//! LayoutChain：把相邻的 Reshape>Transpose / Transpose>Reshape（长度 2）压成单趟
//! strided gather-copy。纯数据搬运、无算术 → 天然逐位一致。
//!
//! 收益：ORT 里 Reshape 与 Transpose 各是一次实拷贝（读+写）；融合后只读源一次、
//! 写目标一次，省掉中间张量的一趟 materialize。
//!
//! 属性：
//!   mode: 0 = Reshape>Transpose，1 = Transpose>Reshape
//!   perm: Transpose 的 perm（ints）
//!   reshape_shape: Reshape 目标形状（ints，含一个 -1 由 numel 推断）
//!
//! 运行时由输入形状 A 推出：
//!   mode0: M = reshape(A, reshape_shape); O = permute(M, perm); drive=O, src=M
//!   mode1: M = permute(A, perm); O = reshape(M, reshape_shape); drive=M, src=A
//! 统一映射：src_idx[j] = drive_idx[inv_perm[j]]，src_flat = dot(src_idx, strides(src))。
//! 以 drive 形状做里程计（odometer）顺序遍历输出 flat，避免逐元素除法。

use ort::operator::{
    BoxedKernel, ComputeContext, KernelContext, Operator, OperatorInput, OperatorOutput,
};
use ort::value::TensorElementType;

fn strides_of(shape: &[i64]) -> Vec<usize> {
    let r = shape.len();
    let mut s = vec![1usize; r];
    for i in (0..r.saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1] as usize;
    }
    s
}

fn permute(shape: &[i64], perm: &[i64]) -> Vec<i64> {
    perm.iter().map(|&p| shape[p as usize]).collect()
}

/// ONNX Reshape：至多一个 -1（或 0 表示沿用输入该维），其余正整数；numel 守恒。
fn resolve_reshape(src: &[i64], target: &[i64], numel: usize) -> Option<Vec<i64>> {
    let mut out = target.to_vec();
    let mut neg = None;
    let mut prod = 1usize;
    for (i, &d) in target.iter().enumerate() {
        if d == -1 {
            if neg.is_some() {
                return None;
            }
            neg = Some(i);
        } else if d == 0 {
            // 0 = 沿用 src 对应维（要求秩相同）
            if i >= src.len() {
                return None;
            }
            out[i] = src[i];
            prod *= src[i] as usize;
        } else {
            prod *= d as usize;
        }
    }
    if let Some(i) = neg {
        if prod == 0 || numel % prod != 0 {
            return None;
        }
        out[i] = (numel / prod) as i64;
    }
    if out.iter().product::<i64>() as usize != numel {
        return None;
    }
    Some(out)
}

fn inverse_perm(perm: &[i64]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (j, &p) in perm.iter().enumerate() {
        inv[p as usize] = j;
    }
    inv
}

/// 单趟 gather。base..base+n 为输出 flat 区间。
/// 快路径：若输出最内维映射到源 stride 1（连续），按外层里程计 + 内层批量 copy，
/// 内层读写均连续 → memcpy（NEON）速度，胜过 ORT 两趟。否则逐元素 odometer。
pub fn layout_run(
    input: &[f32],
    out: &mut [f32],
    drive_shape: &[i64],
    src_strides: &[usize],
    inv_perm: &[usize],
    base: usize,
) {
    let r = drive_shape.len();
    if r == 0 {
        return;
    }
    let ds = strides_of(drive_shape);
    // 输出最内维 drive_idx[r-1] 在 src_flat 中的系数 = src_strides[perm[r-1]]，
    // 其中 perm[r-1] = inv_perm 中值为 r-1 的下标。
    let inner_src_dim = inv_perm.iter().position(|&v| v == r - 1).unwrap_or(r - 1);
    let inner_contig = inner_src_dim == r - 1 && src_strides[r - 1] == 1;
    let inner = drive_shape[r - 1] as usize;
    let n = out.len();

    // 由 base 分解起始 drive 下标
    let mut idx = vec![0i64; r];
    let mut rem = base;
    for j in 0..r {
        idx[j] = (rem / ds[j]) as i64;
        rem %= ds[j];
    }

    if inner_contig && inner >= 4 {
        // 外层 = 前 r-1 维。outer 总数 = n / inner。
        let outer_shape = &drive_shape[..r - 1];
        let outer_strides = strides_of(outer_shape);
        let mut oflat = base / inner;
        let nouter = n / inner;
        let mut oidx = vec![0i64; r - 1];
        let mut rr = oflat;
        for j in 0..r - 1 {
            oidx[j] = (rr / outer_strides[j]) as i64;
            rr %= outer_strides[j];
        }
        let ip = &inv_perm[..r - 1];
        let ss = &src_strides[..r - 1];
        for _ in 0..nouter {
            let mut sf = 0usize;
            for j in 0..r - 1 {
                sf += oidx[ip[j]] as usize * ss[j];
            }
            let op = oflat * inner - base;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    input.as_ptr().add(sf),
                    out.as_mut_ptr().add(op),
                    inner,
                );
            }
            oflat += 1;
            // 外层里程计 +1
            let mut d = r - 1;
            while d > 0 {
                d -= 1;
                oidx[d] += 1;
                if (oidx[d] as usize) < outer_shape[d] as usize {
                    break;
                }
                oidx[d] = 0;
            }
        }
        // 块按 inner 对齐 ⇒ n 必为 inner 整数倍，无残余。
        return;
    }

    // 慢路径：逐元素 odometer
    for k in 0..n {
        let mut sf = 0usize;
        for j in 0..r {
            sf += idx[inv_perm[j]] as usize * src_strides[j];
        }
        out[k] = unsafe { *input.get_unchecked(sf) };
        let mut d = r;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            if (idx[d] as usize) < drive_shape[d] as usize {
                break;
            }
            idx[d] = 0;
        }
    }
}

pub struct LayoutChainOp;

impl Operator for LayoutChainOp {
    type Kernel<'attr> = BoxedKernel<'attr>;

    fn name(&self) -> &str {
        "LayoutChain"
    }

    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [OperatorInput::required(TensorElementType::Float32)]
    }

    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }

    fn create_kernel<'attr>(
        &self,
        kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        let mode: i64 = kctx
            .get::<i64>("mode")
            .ok_or_else(|| ort::Error::new("LayoutChain: mode"))?;
        let perm: Vec<i64> = kctx
            .get::<Vec<i64>>("perm")
            .ok_or_else(|| ort::Error::new("LayoutChain: perm"))?;
        let reshape_shape: Vec<i64> = kctx
            .get::<Vec<i64>>("reshape_shape")
            .ok_or_else(|| ort::Error::new("LayoutChain: reshape_shape"))?;
        Ok(Box::new(move |ctx: &ComputeContext| {
            let v = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("LayoutChain: input"))?;
            let (a, data) = v.try_extract_tensor::<f32>()?;
            let numel = data.len();
            let (drive, src, o) = if mode == 0 {
                let m = resolve_reshape(a, &reshape_shape, numel)
                    .ok_or_else(|| ort::Error::new("LayoutChain: reshape0"))?;
                let o = permute(&m, &perm);
                (o.clone(), m, o)
            } else {
                let m = permute(a, &perm);
                let o = resolve_reshape(&m, &reshape_shape, numel)
                    .ok_or_else(|| ort::Error::new("LayoutChain: reshape1"))?;
                (m, a.to_vec(), o)
            };
            let src_strides = strides_of(&src);
            let inv_perm = inverse_perm(&perm);
            let mut out = ctx
                .output(0, o)?
                .ok_or_else(|| ort::Error::new("LayoutChain: out"))?;
            let (_, od) = out.try_extract_tensor_mut::<f32>()?;
            // 块大小取最内维的整数倍 → 每块起点 inner 对齐，快路径批量 copy 正确。
            let inner = (*drive.last().unwrap_or(&1)).max(1) as usize;
            let blk = ((8192 + inner - 1) / inner) * inner;
            let nblk = (numel + blk - 1) / blk;
            if nblk <= 1 {
                layout_run(data, od, &drive, &src_strides, &inv_perm, 0);
            } else {
                let job = LJob {
                    input: data.as_ptr(),
                    out: od.as_mut_ptr(),
                    drive: drive.as_ptr(),
                    rank: drive.len(),
                    ss: src_strides.as_ptr(),
                    ip: inv_perm.as_ptr(),
                    n: numel,
                    blk,
                };
                let j = &job;
                ctx.par_for(nblk, nblk, move |i| {
                    let s = i * j.blk;
                    let e = (s + j.blk).min(j.n);
                    unsafe {
                        let drive = std::slice::from_raw_parts(j.drive, j.rank);
                        let ss = std::slice::from_raw_parts(j.ss, j.rank);
                        let ip = std::slice::from_raw_parts(j.ip, j.rank);
                        let inp = std::slice::from_raw_parts(j.input, j.n);
                        let os = std::slice::from_raw_parts_mut(j.out.add(s), e - s);
                        layout_run(inp, os, drive, ss, ip, s);
                    }
                })?;
            }
            Ok(())
        }))
    }
}

struct LJob {
    input: *const f32,
    out: *mut f32,
    drive: *const i64,
    rank: usize,
    ss: *const usize,
    ip: *const usize,
    n: usize,
    blk: usize,
}
unsafe impl Send for LJob {}
unsafe impl Sync for LJob {}
