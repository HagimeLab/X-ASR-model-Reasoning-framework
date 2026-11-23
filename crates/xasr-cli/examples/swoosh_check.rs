//! 设备端 SwooshR 融合核精度自检：NEON 融合核 vs 标量参考（libm exp/ln）。
//! 用法：swoosh_check [N]（默认 700416，对应 /activation/ 张量）
//! 打印最大绝对/相对误差与吞吐。验证 exp/log Taylor 多项式精度。

use xasr_core::swoosh::{swoosh_r, SwooshParams};

fn scalar_ref(x: f32, p: &SwooshParams) -> f32 {
    let z = x - p.c0;
    let mul = x * p.k4;
    let max = p.k1.max(z);
    let sub1 = p.k1 - z;
    let e = (-sub1.abs()).exp();
    let l = (p.k0 + e).ln();
    (max + l) - mul - p.c5
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(700416);
    let p = SwooshParams::default();
    // 覆盖激活典型范围 + 边界
    let xs: Vec<f32> = (0..n)
        .map(|i| ((i % 4001) as f32 - 2000.0) * 0.01)
        .collect();
    let mut got = vec![0f32; n];
    swoosh_r(&xs, &mut got, &p);
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut worst = 0f32;
    for i in 0..n {
        let want = scalar_ref(xs[i], &p);
        let a = (got[i] - want).abs();
        let r = a / want.abs().max(1e-6);
        if a > max_abs {
            max_abs = a;
            worst = xs[i];
        }
        max_rel = max_rel.max(r);
    }
    println!("N={n} max_abs={max_abs:.3e} (at x={worst}) max_rel={max_rel:.3e}");
    // 吞吐：单线程
    let iters = 200;
    let t = std::time::Instant::now();
    for _ in 0..iters {
        swoosh_r(&xs, &mut got, &p);
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "fused 1T {:.3} ms/call  {:.2} Gelem/s",
        dt / iters as f64 * 1000.0,
        n as f64 * iters as f64 / dt / 1e9
    );
    // 吞吐：4 线程（std::thread::scope 切 4 块，近似 ORT par_for）
    let nt = 4;
    let t = std::time::Instant::now();
    for _ in 0..iters {
        std::thread::scope(|s| {
            let xb: Vec<&[f32]> = xs.chunks(n / nt + 1).collect();
            let gb: Vec<&mut [f32]> = got.chunks_mut(n / nt + 1).collect();
            for (xc, gc) in xb.into_iter().zip(gb) {
                s.spawn(move || swoosh_r(xc, gc, &p));
            }
        });
    }
    let dt4 = t.elapsed().as_secs_f64();
    println!(
        "fused 4T {:.3} ms/call  {:.2} Gelem/s",
        dt4 / iters as f64 * 1000.0,
        n as f64 * iters as f64 / dt4 / 1e9
    );
    println!("对照 ORT /activation/ 4T real ≈ 13.55 ms/chunk");
    if max_rel < 1e-5 {
        println!("PASS: exp/log poly 精度 <1e-5 相对");
    } else {
        println!("FAIL: 误差过大");
        std::process::exit(1);
    }
}
