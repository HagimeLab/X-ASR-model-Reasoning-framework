//! NEON 微基准：实测本机 A75/A55 的 sdot(int8) 与 FMLA(fp32) 可持续吞吐。
//! 用途：给自定义内核路线提供真实 roofline（ORT QGEMM 达成率 = ORT GMAC/s ÷ 本值）。
//!
//! 交叉编译：cargo build --release --target aarch64-linux-android --example neon_bench -p xasr-cli
//! 真机跑分（taskset 绑核）：
//!   taskset 80 ./neon_bench   # cpu7 (A75)
//!   taskset 01 ./neon_bench   # cpu0 (A55)
//!
//! 方法：16 个独立累加器寄存器驻留 L1，循环发射 vdotq_s32 / vfmaq_f32，
//! 无内存访问瓶颈，测的是纯发射吞吐。每条 vdotq_s32 = 16 int8 MAC，
//! 每条 vfmaq_f32(4S) = 4 fp32 MAC。

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn sdot_loop(iters: u64) -> u64 {
    use std::arch::aarch64::*;
    let a = vdupq_n_s8(3);
    let b = vdupq_n_s8(5);
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut acc2 = vdupq_n_s32(0);
    let mut acc3 = vdupq_n_s32(0);
    let mut acc4 = vdupq_n_s32(0);
    let mut acc5 = vdupq_n_s32(0);
    let mut acc6 = vdupq_n_s32(0);
    let mut acc7 = vdupq_n_s32(0);
    let mut acc8 = vdupq_n_s32(0);
    let mut acc9 = vdupq_n_s32(0);
    let mut acc10 = vdupq_n_s32(0);
    let mut acc11 = vdupq_n_s32(0);
    let mut acc12 = vdupq_n_s32(0);
    let mut acc13 = vdupq_n_s32(0);
    let mut acc14 = vdupq_n_s32(0);
    let mut acc15 = vdupq_n_s32(0);
    for _ in 0..iters {
        acc0 = vdotq_s32(acc0, a, b);
        acc1 = vdotq_s32(acc1, a, b);
        acc2 = vdotq_s32(acc2, a, b);
        acc3 = vdotq_s32(acc3, a, b);
        acc4 = vdotq_s32(acc4, a, b);
        acc5 = vdotq_s32(acc5, a, b);
        acc6 = vdotq_s32(acc6, a, b);
        acc7 = vdotq_s32(acc7, a, b);
        acc8 = vdotq_s32(acc8, a, b);
        acc9 = vdotq_s32(acc9, a, b);
        acc10 = vdotq_s32(acc10, a, b);
        acc11 = vdotq_s32(acc11, a, b);
        acc12 = vdotq_s32(acc12, a, b);
        acc13 = vdotq_s32(acc13, a, b);
        acc14 = vdotq_s32(acc14, a, b);
        acc15 = vdotq_s32(acc15, a, b);
    }
    // 防止优化掉：归约所有累加器
    let s = vaddvq_s32(vaddq_s32(
        vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)),
        vaddq_s32(vaddq_s32(acc4, acc5), vaddq_s32(acc6, acc7)),
    )) + vaddvq_s32(vaddq_s32(
        vaddq_s32(vaddq_s32(acc8, acc9), vaddq_s32(acc10, acc11)),
        vaddq_s32(vaddq_s32(acc12, acc13), vaddq_s32(acc14, acc15)),
    ));
    s as u64
}

#[cfg(target_arch = "aarch64")]
unsafe fn fmla_loop(iters: u64) -> u64 {
    use std::arch::aarch64::*;
    let a = vdupq_n_f32(1.0001);
    let b = vdupq_n_f32(0.9999);
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut acc4 = vdupq_n_f32(0.0);
    let mut acc5 = vdupq_n_f32(0.0);
    let mut acc6 = vdupq_n_f32(0.0);
    let mut acc7 = vdupq_n_f32(0.0);
    let mut acc8 = vdupq_n_f32(0.0);
    let mut acc9 = vdupq_n_f32(0.0);
    let mut acc10 = vdupq_n_f32(0.0);
    let mut acc11 = vdupq_n_f32(0.0);
    let mut acc12 = vdupq_n_f32(0.0);
    let mut acc13 = vdupq_n_f32(0.0);
    let mut acc14 = vdupq_n_f32(0.0);
    let mut acc15 = vdupq_n_f32(0.0);
    for _ in 0..iters {
        acc0 = vfmaq_f32(acc0, a, b);
        acc1 = vfmaq_f32(acc1, a, b);
        acc2 = vfmaq_f32(acc2, a, b);
        acc3 = vfmaq_f32(acc3, a, b);
        acc4 = vfmaq_f32(acc4, a, b);
        acc5 = vfmaq_f32(acc5, a, b);
        acc6 = vfmaq_f32(acc6, a, b);
        acc7 = vfmaq_f32(acc7, a, b);
        acc8 = vfmaq_f32(acc8, a, b);
        acc9 = vfmaq_f32(acc9, a, b);
        acc10 = vfmaq_f32(acc10, a, b);
        acc11 = vfmaq_f32(acc11, a, b);
        acc12 = vfmaq_f32(acc12, a, b);
        acc13 = vfmaq_f32(acc13, a, b);
        acc14 = vfmaq_f32(acc14, a, b);
        acc15 = vfmaq_f32(acc15, a, b);
    }
    let s = vaddvq_f32(vaddq_f32(
        vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)),
        vaddq_f32(vaddq_f32(acc4, acc5), vaddq_f32(acc6, acc7)),
    )) + vaddvq_f32(vaddq_f32(
        vaddq_f32(vaddq_f32(acc8, acc9), vaddq_f32(acc10, acc11)),
        vaddq_f32(vaddq_f32(acc12, acc13), vaddq_f32(acc14, acc15)),
    ));
    s as u64
}

fn main() {
    #[cfg(target_arch = "aarch64")]
    {
        let iters: u64 = std::env::args()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(20_000_000);
        let has_dot = std::arch::is_aarch64_feature_detected!("dotprod");
        println!("dotprod={has_dot} iters={iters}");
        if has_dot {
            // 预热
            unsafe { sdot_loop(1_000_000) };
            let t = Instant::now();
            let sink = unsafe { sdot_loop(iters) };
            let dt = t.elapsed().as_secs_f64();
            let macs = iters as f64 * 16.0 * 16.0; // 16 累加器 × 16 MAC/条
            println!(
                "sdot   {:.2} GMAC/s  ({:.3}s, sink={})",
                macs / dt / 1e9,
                dt,
                sink
            );
        }
        unsafe { fmla_loop(1_000_000) };
        let t = Instant::now();
        let sink = unsafe { fmla_loop(iters) };
        let dt = t.elapsed().as_secs_f64();
        let macs = iters as f64 * 16.0 * 4.0; // 16 累加器 × 4 MAC/条
        println!(
            "fmla   {:.2} GMAC/s  ({:.3}s, sink={})",
            macs / dt / 1e9,
            dt,
            sink
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    println!("neon_bench 只能在 aarch64 上跑");
}
