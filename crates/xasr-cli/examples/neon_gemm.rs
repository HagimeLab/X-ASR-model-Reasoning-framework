//! 预打包 sdot QGEMM 微内核吞吐探针（自定义内核路线的天花板测量）。
//!
//! C[m,n] = scale * sum_k A_u8[m,k] * B_i8[k,n]（u8s8，per-tensor scale）
//! 内核：4 行 × 16 列 tile；B 在计时外打包成 [N/4][K/4][16]（4n×4k 交织，
//! 对应生产内核加载期一次性预打包），每个 SDOT 的 b 向量是连续 16 字节 load。
//! A 的 4 字节 k-group 广播到 4 lane，vdotq_s32 每条 16 MAC。
//!
//! 用法：neon_gemm [M K N iters]（默认 48 512 1536 2000）
//! 绑核：taskset 01 ./neon_gemm（sdot 快核）/ taskset 80（慢核）
//!
//! 对照：ORT profile 里同形状 MatMulInteger 节点 dur → GMAC/s。
//! A 量化与 B 打包都在计时外（融合内核把量化并入 packing 的吞吐上界）。

use std::time::Instant;

/// B[N,K] → packed[N/4][K/4][16]：packed[(ng*kblocks+kb)*16 + i*4 + j] = B[(ng*4+i)*K + kb*4+j]
fn pack_b(bt: &[i8], n: usize, k: usize) -> Vec<i8> {
    let kb = k / 4;
    let mut p = vec![0i8; n * k];
    for ng in 0..n / 4 {
        for kbi in 0..kb {
            for i in 0..4 {
                for j in 0..4 {
                    p[(ng * kb + kbi) * 16 + i * 4 + j] = bt[(ng * 4 + i) * k + kbi * 4 + j];
                }
            }
        }
    }
    p
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn gemm_4x16(
    a: &[u8],
    bp: &[i8],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scale: f32,
    nblk: usize,
) {
    use std::arch::aarch64::*;
    let vscale = vdupq_n_f32(scale);
    let kblocks = k / 4;
    let mb = m / 4 * 4;
    let nb = n / 16 * 16;
    // N 向缓存分块：B panel（k×nblk 字节）驻留 L2，块内遍历全部 M tile 复用，
    // 小 M（FFN 的 M=1/12 批处理）时 B 只从 DRAM 流一遍——这是 ORT 每 call 重 pack 做不到的。
    let mut nb0 = 0;
    while nb0 < nb {
        let nend = (nb0 + nblk).min(nb);
        let mut m0 = 0;
        while m0 < mb {
            let mut n0 = nb0;
            while n0 < nend {
                let ng = n0 / 4;
                let mut acc = [vdupq_n_s32(0); 16];
                let mut kb = 0;
                while kb < kblocks {
                    let p = bp.as_ptr().add((ng * kblocks + kb) * 16);
                    let b0 = vld1q_s8(p);
                    let b1 = vld1q_s8(p.add(kblocks * 16));
                    let b2 = vld1q_s8(p.add(2 * kblocks * 16));
                    let b3 = vld1q_s8(p.add(3 * kblocks * 16));
                    for mi in 0..4 {
                        let ap = a.as_ptr().add((m0 + mi) * k + kb * 4);
                        let av = vreinterpretq_s8_s32(vdupq_n_s32(*(ap as *const i32)));
                        let o = mi * 4;
                        acc[o] = vdotq_s32(acc[o], av, b0);
                        acc[o + 1] = vdotq_s32(acc[o + 1], av, b1);
                        acc[o + 2] = vdotq_s32(acc[o + 2], av, b2);
                        acc[o + 3] = vdotq_s32(acc[o + 3], av, b3);
                    }
                    kb += 1;
                }
                for mi in 0..4 {
                    let cp = c.as_mut_ptr().add((m0 + mi) * n + n0);
                    for j in 0..4 {
                        let f = vmulq_f32(vcvtq_f32_s32(acc[mi * 4 + j]), vscale);
                        vst1q_f32(cp.add(j * 4), f);
                    }
                }
                n0 += 16;
            }
            m0 += 4;
        }
        nb0 += nblk;
    }
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap_or(0))
        .collect();
    let m = args.first().copied().filter(|&v| v > 0).unwrap_or(48);
    let k = args.get(1).copied().filter(|&v| v > 0).unwrap_or(512);
    let n = args.get(2).copied().filter(|&v| v > 0).unwrap_or(1536);
    let iters = args.get(3).copied().filter(|&v| v > 0).unwrap_or(2000);
    let nblk = args.get(4).copied().filter(|&v| v > 0).unwrap_or(256);
    assert!(
        k % 4 == 0 && n % 16 == 0 && m % 4 == 0,
        "M%4==0 K%4==0 N%16==0"
    );
    // 探针 A 取值 0..127：SDOT 按有符号解释字节，真实 u8s8 内核需 +128 零点校正
    // （pack 期预计算 B 列和，每 tile 一次向量加），此处限幅避开校正、不影响吞吐测量。
    let a: Vec<u8> = (0..m * k).map(|i| ((i * 37) % 128) as u8).collect();
    let bt: Vec<i8> = (0..n * k)
        .map(|i| (((i * 53) % 251) as i32 - 125) as i8)
        .collect();
    let bp = pack_b(&bt, n, k); // 打包在计时外
    let mut c = vec![0.0f32; m * n];
    let scale = 0.001f32;
    unsafe { gemm_4x16(&a, &bp, &mut c, m, k, n, scale, nblk) };
    // 朴素参考抽查：首块左上角 + 末块右上角（验证 N 分块边界）
    for (mi, ni) in [(0, 0), (0, n - 1), (m - 1, 0)] {
        let mut s = 0i64;
        for kk in 0..k {
            s += a[mi * k + kk] as i64 * bt[ni * k + kk] as i64;
        }
        let want = s as f32 * scale;
        let got = c[mi * n + ni];
        assert!(
            (want - got).abs() < 1e-3 * want.abs().max(1.0),
            "mismatch {want} {got}"
        );
    }
    let t = Instant::now();
    for _ in 0..iters {
        unsafe { gemm_4x16(&a, &bp, &mut c, m, k, n, scale, nblk) };
    }
    let dt = t.elapsed().as_secs_f64();
    let macs = (m * k * n) as f64 * iters as f64;
    println!("shape {m}x{k}x{n} nblk={nblk} iters={iters}");
    println!(
        "sdot-gemm  {:.2} GMAC/s  ({:.3}s, {:.3} ms/call)",
        macs / dt / 1e9,
        dt,
        dt / iters as f64 * 1000.0
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("neon_gemm 只能在 aarch64 上跑");
}
