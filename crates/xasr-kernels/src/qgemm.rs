//! QGemm：替换 ORT 已融合的 DynamicQuantizeMatMul（DQL+MatMulInteger+Cast+Mul+Add）。
//! 输入 [A_f32(...,M,K), B_i8(K,N), b_scale(f32), b_zp(i8=0), bias(f32,N 可选)] → Y_f32(...,M,N)。
//!
//! 逐位契约（qgemm_align 真机 12/12 ulp0 验证；⚠ 11-25 qg_bench 补测：该声明是
//! 形状限定的——in_proj 级形状（如 96,768,2560）对 MLAS 有 0.003~0.005% ULP 差异，
//! 采用前必须在目标形状+真实数据上重验逐位）：
//!   量化复刻 ORT DQL：min/max 含 0；scale=(max-min)/255 fp32 除法；
//!     zp=round_ties_even(-min/scale) clamp；q=clamp(round_ties_even(a/scale)+zp)（用除法）。
//!   整数累加：sdot 按有符号解释字节 → aqc=aq-128；acc=sdot(aqc,B)+(128-azp)*colsum_B[n]。
//!     colsum_B 打包期预算；整数累加与 i64 精确值 0 差。
//!   requant 唯一逐位次序 order0：y=(acc as f32)*(ascale*bscale)+bias（先合 scale，独立 mul+add 无 FMA）。
//! 并行：A 量化一次（全局 per-tensor），N 向分块 par_for；M 尾块 1x16 sdot；K%4/N%16 不满足走标量。

use ort::operator::{
    BoxedKernel, ComputeContext, KernelContext, Operator, OperatorInput, OperatorOutput,
};
use ort::value::{Shape, SymbolicDimensions, TensorElementType, ValueType};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

#[inline]
fn round_ties_even(x: f32) -> f32 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// 复刻 ORT DynamicQuantizeLinear（per-tensor u8）。返回 (aq, scale, zp)。
pub fn quant_dql(a: &[f32]) -> (Vec<u8>, f32, u8) {
    let mut mn = 0.0f32;
    let mut mx = 0.0f32;
    for &v in a {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    let scale = (mx - mn) / 255.0;
    let zp = if scale == 0.0 {
        0i64
    } else {
        let z = round_ties_even(-mn / scale) as i64;
        z.clamp(0, 255)
    };
    let mut q = vec![0u8; a.len()];
    if scale == 0.0 {
        for (o, _) in q.iter_mut().zip(a) {
            *o = zp as u8;
        }
    } else {
        for (o, &v) in q.iter_mut().zip(a) {
            let t = round_ties_even(v / scale) as i64 + zp;
            *o = t.clamp(0, 255) as u8;
        }
    }
    (q, scale, zp as u8)
}

pub struct PackedB {
    pub bp: Vec<i8>,
    pub colsum: Vec<i32>,
    pub k: usize,
    pub n: usize,
}

fn pack_cache() -> &'static Mutex<HashMap<usize, Arc<PackedB>>> {
    static C: OnceLock<Mutex<HashMap<usize, Arc<PackedB>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// B[K,N] i8 → bp[K/4][N/4][16]（K-major：同 k 块的 4 个 N 组连续，b0..b3 同 cache line）+ colsum[N]。
/// 要求 K%4==0,N%16==0。
pub fn pack_b(b: &[i8], k: usize, n: usize) -> PackedB {
    let nb = n / 4;
    let mut bp = vec![0i8; n * k];
    for kt in 0..k / 4 {
        for nt in 0..nb {
            let base = (kt * nb + nt) * 16;
            for c in 0..4 {
                for kk in 0..4 {
                    bp[base + c * 4 + kk] = b[(kt * 4 + kk) * n + nt * 4 + c];
                }
            }
        }
    }
    let mut colsum = vec![0i32; n];
    for kk in 0..k {
        for nn in 0..n {
            colsum[nn] += b[kk * n + nn] as i32;
        }
    }
    PackedB { bp, colsum, k, n }
}

fn get_packed(b: &[i8], k: usize, n: usize) -> Arc<PackedB> {
    let key = b.as_ptr() as usize;
    let mut cache = pack_cache().lock().unwrap();
    if let Some(p) = cache.get(&key) {
        if p.k == k && p.n == n {
            return p.clone();
        }
    }
    let miss = MISS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if miss < 12 || miss % 2000 == 0 {
        eprintln!(
            "[QGemm] pack miss #{miss} ptr={key:x} k={k} n={n} cachesize={}",
            cache.len()
        );
    }
    let p = Arc::new(pack_b(b, k, n));
    cache.insert(key, p.clone());
    p
}
static MISS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static QG_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static QG_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn record(t0: std::time::Instant) {
    let ns = t0.elapsed().as_nanos() as u64;
    QG_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    let c = QG_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if c % 4000 == 0 {
        let tot = QG_NS.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "[QGemm] calls={c} cum_ms={} avg_us={}",
            tot / 1_000_000,
            tot / c / 1000
        );
    }
}

/// 标量参考 GEMM+requant（K/N 不整除时的安全回退），i64 精确累加。
fn gemm_scalar(
    aq: &[u8],
    azp: u8,
    b: &[i8],
    k: usize,
    n: usize,
    bzp: i8,
    s: f32,
    bias: Option<&[f32]>,
    m: usize,
    y: &mut [f32],
) {
    for mm in 0..m {
        for nn in 0..n {
            let mut acc = 0i64;
            for kk in 0..k {
                acc += (aq[mm * k + kk] as i32 - azp as i32) as i64
                    * (b[kk * n + nn] as i32 - bzp as i32) as i64;
            }
            let mut v = (acc as f32) * s;
            if let Some(bb) = bias {
                v += bb[nn];
            }
            y[mm * n + nn] = v;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_tile(
    aqc: &[i8],
    azp: u8,
    pb: &PackedB,
    s: f32,
    bias: Option<&[f32]>,
    m: usize,
    n0: usize,
    n1: usize,
    y: &mut [f32],
) {
    use std::arch::aarch64::*;
    let k = pb.k;
    let n = pb.n;
    let azp_c = 128i32 - azp as i32;
    let vscale = vdupq_n_f32(s);
    let kt = k / 4;
    let mut nn = n0;
    while nn < n1 {
        let nt = nn / 4;
        // 本 16 列的校正向量与 bias 向量
        let mut corr = [vdupq_n_s32(0); 4];
        let mut vb = [vdupq_n_f32(0.0); 4];
        for j in 0..4 {
            let cs = vld1q_s32(pb.colsum.as_ptr().add(nn + j * 4));
            corr[j] = vmulq_n_s32(cs, azp_c);
            if let Some(bb) = bias {
                vb[j] = vld1q_f32(bb.as_ptr().add(nn + j * 4));
            }
        }
        let bp = pb.bp.as_ptr().add(nt * 16);
        let kstride = (n / 4) * 16; // K-major：相邻 k 块步长（同 k 块 4 个 N 组连续）
        let mut m0 = 0;
        while m0 + 4 <= m {
            let mut c = [[vdupq_n_s32(0); 4]; 4];
            let a0 = aqc.as_ptr().add(m0 * k);
            let a1 = aqc.as_ptr().add((m0 + 1) * k);
            let a2 = aqc.as_ptr().add((m0 + 2) * k);
            let a3 = aqc.as_ptr().add((m0 + 3) * k);
            for t in 0..kt {
                let off = t * kstride;
                let b0 = vld1q_s8(bp.add(off));
                let b1 = vld1q_s8(bp.add(off + 16));
                let b2 = vld1q_s8(bp.add(off + 32));
                let b3 = vld1q_s8(bp.add(off + 48));
                let ko = t * 4;
                let av0 = vreinterpretq_s8_s32(vdupq_n_s32(*(a0.add(ko) as *const i32)));
                let av1 = vreinterpretq_s8_s32(vdupq_n_s32(*(a1.add(ko) as *const i32)));
                let av2 = vreinterpretq_s8_s32(vdupq_n_s32(*(a2.add(ko) as *const i32)));
                let av3 = vreinterpretq_s8_s32(vdupq_n_s32(*(a3.add(ko) as *const i32)));
                c[0][0] = vdotq_s32(c[0][0], av0, b0);
                c[0][1] = vdotq_s32(c[0][1], av0, b1);
                c[0][2] = vdotq_s32(c[0][2], av0, b2);
                c[0][3] = vdotq_s32(c[0][3], av0, b3);
                c[1][0] = vdotq_s32(c[1][0], av1, b0);
                c[1][1] = vdotq_s32(c[1][1], av1, b1);
                c[1][2] = vdotq_s32(c[1][2], av1, b2);
                c[1][3] = vdotq_s32(c[1][3], av1, b3);
                c[2][0] = vdotq_s32(c[2][0], av2, b0);
                c[2][1] = vdotq_s32(c[2][1], av2, b1);
                c[2][2] = vdotq_s32(c[2][2], av2, b2);
                c[2][3] = vdotq_s32(c[2][3], av2, b3);
                c[3][0] = vdotq_s32(c[3][0], av3, b0);
                c[3][1] = vdotq_s32(c[3][1], av3, b1);
                c[3][2] = vdotq_s32(c[3][2], av3, b2);
                c[3][3] = vdotq_s32(c[3][3], av3, b3);
            }
            for r in 0..4 {
                let row = (m0 + r) * n + nn;
                for j in 0..4 {
                    let acc = vaddq_s32(c[r][j], corr[j]);
                    let af = vcvtq_f32_s32(acc);
                    let yv = vaddq_f32(vmulq_f32(af, vscale), vb[j]);
                    vst1q_f32(y.as_mut_ptr().add(row + j * 4), yv);
                }
            }
            m0 += 4;
        }
        // M 尾块：1x16 sdot
        while m0 < m {
            let mut c = [vdupq_n_s32(0); 4];
            let a0 = aqc.as_ptr().add(m0 * k);
            for t in 0..kt {
                let off = t * kstride;
                let av = vreinterpretq_s8_s32(vdupq_n_s32(*(a0.add(t * 4) as *const i32)));
                c[0] = vdotq_s32(c[0], av, vld1q_s8(bp.add(off)));
                c[1] = vdotq_s32(c[1], av, vld1q_s8(bp.add(off + 16)));
                c[2] = vdotq_s32(c[2], av, vld1q_s8(bp.add(off + 32)));
                c[3] = vdotq_s32(c[3], av, vld1q_s8(bp.add(off + 48)));
            }
            let row = m0 * n + nn;
            for j in 0..4 {
                let acc = vaddq_s32(c[j], corr[j]);
                let af = vcvtq_f32_s32(acc);
                let yv = vaddq_f32(vmulq_f32(af, vscale), vb[j]);
                vst1q_f32(y.as_mut_ptr().add(row + j * 4), yv);
            }
            m0 += 1;
        }
        nn += 16;
    }
}

pub struct QGemmOp;

/// 单线程基准入口：量化 A + 预打包 B 的 sdot GEMM + requant order0（pack 在外部一次完成）。
/// 用于 qg_bench 隔离内核效率，排除 par_for/图调度干扰。
pub fn gemm_with_packed(a: &[f32], pb: &PackedB, bscale: f32, bias: Option<&[f32]>, y: &mut [f32]) {
    let k = pb.k;
    // x86 标量回退用 n；aarch64 分支由 PackedB 内部读取。
    #[allow(unused_variables)]
    let n = pb.n;
    let m = a.len() / k;
    let (aq, ascale, azp) = quant_dql(a);
    let scale = ascale * bscale;
    #[cfg(target_arch = "aarch64")]
    {
        let aqc: Vec<i8> = aq.iter().map(|&v| (v as i32 - 128) as i8).collect();
        unsafe {
            gemm_opt(&aqc, azp, pb, scale, bias, m, y);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (aq, ascale, azp, scale, y, m, k, n, bias);
        unimplemented!("bench requires aarch64");
    }
}

/// 优化单线程微内核：A 预复制（去 vdup 延迟）+ 4×16 命名累加器（强制寄存器）+ k 内层。
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_opt(
    aqc: &[i8],
    azp: u8,
    pb: &PackedB,
    s: f32,
    bias: Option<&[f32]>,
    m: usize,
    y: &mut [f32],
) {
    use std::arch::aarch64::*;
    let k = pb.k;
    let n = pb.n;
    let kt = k / 4;
    let nb = n / 4;
    let azp_c = 128i32 - azp as i32;
    let vscale = vdupq_n_f32(s);
    // A 预复制：每行每 4-k 组重复 4 份 → aqcr[m][k*4]，av 直接 vld1q
    let mut aqcr = vec![0i8; m * k * 4];
    for mi in 0..m {
        for t in 0..kt {
            let w = *(aqc.as_ptr().add(mi * k + t * 4) as *const i32);
            let v = vreinterpretq_s8_s32(vdupq_n_s32(w));
            vst1q_s8(aqcr.as_mut_ptr().add((mi * k + t * 4) * 4), v);
        }
    }
    let mut n0 = 0;
    while n0 < n {
        let nt = n0 / 4;
        let mut corr = [vdupq_n_s32(0); 4];
        let mut vb = [vdupq_n_f32(0.0); 4];
        for j in 0..4 {
            corr[j] = vmulq_n_s32(vld1q_s32(pb.colsum.as_ptr().add(n0 + j * 4)), azp_c);
            if let Some(bb) = bias {
                vb[j] = vld1q_f32(bb.as_ptr().add(n0 + j * 4));
            }
        }
        let bp = pb.bp.as_ptr().add(nt * 16);
        let kstride = nb * 16;
        let mut m0 = 0;
        while m0 + 4 <= m {
            let ar0 = aqcr.as_ptr().add(m0 * k * 4);
            let ar1 = aqcr.as_ptr().add((m0 + 1) * k * 4);
            let ar2 = aqcr.as_ptr().add((m0 + 2) * k * 4);
            let ar3 = aqcr.as_ptr().add((m0 + 3) * k * 4);
            let (mut c00, mut c01, mut c02, mut c03) = (
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            );
            let (mut c10, mut c11, mut c12, mut c13) = (
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            );
            let (mut c20, mut c21, mut c22, mut c23) = (
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            );
            let (mut c30, mut c31, mut c32, mut c33) = (
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            );
            for t in 0..kt {
                let off = t * kstride;
                let b0 = vld1q_s8(bp.add(off));
                let b1 = vld1q_s8(bp.add(off + 16));
                let b2 = vld1q_s8(bp.add(off + 32));
                let b3 = vld1q_s8(bp.add(off + 48));
                let ao = t * 16;
                let a0 = vld1q_s8(ar0.add(ao));
                let a1 = vld1q_s8(ar1.add(ao));
                let a2 = vld1q_s8(ar2.add(ao));
                let a3 = vld1q_s8(ar3.add(ao));
                c00 = vdotq_s32(c00, a0, b0);
                c01 = vdotq_s32(c01, a0, b1);
                c02 = vdotq_s32(c02, a0, b2);
                c03 = vdotq_s32(c03, a0, b3);
                c10 = vdotq_s32(c10, a1, b0);
                c11 = vdotq_s32(c11, a1, b1);
                c12 = vdotq_s32(c12, a1, b2);
                c13 = vdotq_s32(c13, a1, b3);
                c20 = vdotq_s32(c20, a2, b0);
                c21 = vdotq_s32(c21, a2, b1);
                c22 = vdotq_s32(c22, a2, b2);
                c23 = vdotq_s32(c23, a2, b3);
                c30 = vdotq_s32(c30, a3, b0);
                c31 = vdotq_s32(c31, a3, b1);
                c32 = vdotq_s32(c32, a3, b2);
                c33 = vdotq_s32(c33, a3, b3);
            }
            let cs = [
                [c00, c01, c02, c03],
                [c10, c11, c12, c13],
                [c20, c21, c22, c23],
                [c30, c31, c32, c33],
            ];
            for r in 0..4 {
                let row = (m0 + r) * n + n0;
                for j in 0..4 {
                    let acc = vaddq_s32(cs[r][j], corr[j]);
                    let yv = vaddq_f32(vmulq_f32(vcvtq_f32_s32(acc), vscale), vb[j]);
                    vst1q_f32(y.as_mut_ptr().add(row + j * 4), yv);
                }
            }
            m0 += 4;
        }
        while m0 < m {
            let ar0 = aqcr.as_ptr().add(m0 * k * 4);
            let (mut c0, mut c1, mut c2, mut c3) = (
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            );
            for t in 0..kt {
                let off = t * kstride;
                let av = vld1q_s8(ar0.add(t * 16));
                c0 = vdotq_s32(c0, av, vld1q_s8(bp.add(off)));
                c1 = vdotq_s32(c1, av, vld1q_s8(bp.add(off + 16)));
                c2 = vdotq_s32(c2, av, vld1q_s8(bp.add(off + 32)));
                c3 = vdotq_s32(c3, av, vld1q_s8(bp.add(off + 48)));
            }
            let row = m0 * n + n0;
            let cs = [c0, c1, c2, c3];
            for j in 0..4 {
                let acc = vaddq_s32(cs[j], corr[j]);
                let yv = vaddq_f32(vmulq_f32(vcvtq_f32_s32(acc), vscale), vb[j]);
                vst1q_f32(y.as_mut_ptr().add(row + j * 4), yv);
            }
            m0 += 1;
        }
        n0 += 16;
    }
}

impl Operator for QGemmOp {
    type Kernel<'attr> = BoxedKernel<'attr>;
    fn name(&self) -> &str {
        "QGemm"
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Int8),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Int8),
            OperatorInput::optional(TensorElementType::Float32),
        ]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    fn infer_shape(
        &self,
        ctx: &mut ort::operator::ShapeInferenceContext,
    ) -> ort::error::Result<()> {
        let ins = ctx.inputs();
        // 输出秩：优先 A 的已知秩，否则用手术写入的 rank 属性（load 期 A 秩可能未知→避免 rank-0）
        let attr_rank = ctx.attr::<i64>("rank").unwrap_or(0) as usize;
        let (ash, asym) = match &ins[0] {
            ValueType::Tensor {
                shape,
                dimension_symbols,
                ..
            } => (shape.to_vec(), dimension_symbols.to_vec()),
            _ => (Vec::new(), Vec::new()),
        };
        let n = match &ins[1] {
            ValueType::Tensor { shape, .. } => *shape.last().unwrap_or(&-1),
            _ => -1,
        };
        let r = if !ash.is_empty() {
            ash.len()
        } else {
            attr_rank
        };
        if r == 0 {
            ctx.set_output(0, &ins[0])?;
            return Ok(());
        }
        let mut dims = vec![-1i64; r];
        let mut syms = vec![String::new(); r];
        for i in 0..r - 1 {
            if i < ash.len() {
                dims[i] = ash[i];
                if i < asym.len() {
                    syms[i] = asym[i].clone();
                }
            }
        }
        dims[r - 1] = n;
        syms[r - 1] = String::new();
        let out = ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape: Shape::new(dims),
            dimension_symbols: SymbolicDimensions::new(syms),
        };
        ctx.set_output(0, &out)?;
        Ok(())
    }
    fn create_kernel<'attr>(
        &self,
        _kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        Ok(Box::new(move |ctx: &ComputeContext| {
            let t0 = std::time::Instant::now();
            let av = ctx.input(0)?.ok_or_else(|| ort::Error::new("QGemm: A"))?;
            let bv = ctx.input(1)?.ok_or_else(|| ort::Error::new("QGemm: B"))?;
            let sv = ctx
                .input(2)?
                .ok_or_else(|| ort::Error::new("QGemm: bscale"))?;
            let zv = ctx.input(3)?.ok_or_else(|| ort::Error::new("QGemm: bzp"))?;
            let (ashape, ad) = av.try_extract_tensor::<f32>()?;
            let (bshape, bd) = bv.try_extract_tensor::<i8>()?;
            let (_, sd) = sv.try_extract_tensor::<f32>()?;
            let (_, zd) = zv.try_extract_tensor::<i8>()?;
            let bias: Option<Vec<f32>> = match ctx.input(4)? {
                Some(bi) => {
                    let (_, d) = bi.try_extract_tensor::<f32>()?;
                    Some(d.to_vec())
                }
                None => None,
            };
            let k = *bshape.first().ok_or_else(|| ort::Error::new("QGemm: K"))? as usize;
            let n = *bshape.get(1).ok_or_else(|| ort::Error::new("QGemm: N"))? as usize;
            let bscale = sd[0];
            let bzp = zd[0];
            let m = ad.len() / k;
            // 输出形状 = A 前导维 + N
            let mut oshape: Vec<i64> = ashape.to_vec();
            if let Some(l) = oshape.last_mut() {
                *l = n as i64;
            } else {
                oshape.push(n as i64);
            }
            let mut ov = ctx
                .output(0, oshape)?
                .ok_or_else(|| ort::Error::new("QGemm: out"))?;
            let (_, yd) = ov.try_extract_tensor_mut::<f32>()?;
            // 量化 A（全局 per-tensor）
            let (aq, ascale, azp) = quant_dql(ad);
            let scale = ascale * bscale;
            let bias_ref = bias.as_deref();
            // NEON 校正公式假定 bzp=0（普查确认恒 0）；非 0 或 K/N 不整除走标量
            if k % 4 != 0 || n % 16 != 0 || m == 0 || bzp != 0 {
                gemm_scalar(&aq, azp, bd, k, n, bzp, scale, bias_ref, m, yd);
                record(t0);
                return Ok(());
            }
            // x86 不走 NEON 路径，`pb` 只被 aarch64 分支使用。
            #[allow(unused_variables)]
            let pb = get_packed(bd, k, n);
            #[cfg(target_arch = "aarch64")]
            {
                // aq → i8（aq-128）只转一次，各 N-tile 共享
                let aqc: Vec<i8> = aq.iter().map(|&v| (v as i32 - 128) as i8).collect();
                const TILE: usize = 128; // 每任务 128 列，减少微批调度开销
                let ntasks = (n + TILE - 1) / TILE;
                if ntasks <= 1 {
                    unsafe {
                        gemm_tile(&aqc, azp, &pb, scale, bias_ref, m, 0, n, yd);
                    }
                } else {
                    struct Job {
                        aqc: *const i8,
                        azp: u8,
                        pb: *const PackedB,
                        s: f32,
                        bias: *const f32,
                        has_bias: bool,
                        m: usize,
                        n: usize,
                        y: *mut f32,
                    }
                    unsafe impl Send for Job {}
                    unsafe impl Sync for Job {}
                    let job = Job {
                        aqc: aqc.as_ptr(),
                        azp,
                        pb: &*pb,
                        s: scale,
                        bias: bias_ref.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                        has_bias: bias_ref.is_some(),
                        m,
                        n,
                        y: yd.as_mut_ptr(),
                    };
                    let j = &job;
                    let nb = ntasks.min(6); // 批次数封顶线程数，每线程跑连续大段
                    ctx.par_for(ntasks, nb, move |t| {
                        let n0 = t * TILE;
                        let n1 = (n0 + TILE).min(j.n);
                        unsafe {
                            let aqc = std::slice::from_raw_parts(j.aqc, j.m * (*j.pb).k);
                            let bias = if j.has_bias {
                                Some(std::slice::from_raw_parts(j.bias, j.n))
                            } else {
                                None
                            };
                            let y = std::slice::from_raw_parts_mut(j.y, j.m * j.n);
                            gemm_tile(aqc, j.azp, &*j.pb, j.s, bias, j.m, n0, n1, y);
                        }
                    })?;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                gemm_scalar(&aq, azp, bd, k, n, bzp, scale, bias_ref, m, yd);
            }
            record(t0);
            Ok(())
        }))
    }
}
