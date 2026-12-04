//! ORT 默认后端的同形状参考：`MatMulInteger` int8×int8→int32 的 GMAC/s。
//!
//! 用途：与 `experiments/microkernel` 的 `xkernel` 在同一台设备、同一组形状上
//! 对齐曲线，判断手写 `dotprod` 内核相对 ORT（MLAS）还有多少空间，
//! 以及大 N / 小 M 场景分别落在 roofline 的哪一侧。
//!
//! 用法：
//!   mlas_bench --model <mmi.onnx> [--threads 4]
//!
//! `mmi.onnx` 由 `experiments/microkernel/data/gen_mmi.py` 生成，110 字节，
//! 单个 MatMulInteger 节点，M/K/N 全动态。

use ort::{session::Session, value::TensorRef};
use std::time::Instant;

/// 与 xkernel 的 `SHAPES_BIG_N` + `SHAPES_M` 完全一致，便于逐行对照。
const SHAPES: [(usize, usize, usize); 9] = [
    (48, 512, 512),
    (48, 512, 2048),
    (48, 512, 8192),
    (48, 512, 16384),
    (1, 512, 8192),
    (2, 512, 8192),
    (4, 512, 8192),
    (8, 512, 8192),
    (24, 512, 8192),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut model = String::new();
    let mut threads = 4usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next().unwrap_or_default(),
            "--threads" => threads = args.next().unwrap_or_default().parse()?,
            _ => {}
        }
    }
    if model.is_empty() {
        eprintln!("用法: mlas_bench --model <mmi.onnx> [--threads N]");
        std::process::exit(2);
    }

    let env = ort::init().build()?;
    let mut session = Session::builder(&env)?
        .with_intra_threads(threads)?
        .with_inter_threads(1)?
        .commit_from_file(&model)?;

    println!("MatMulInteger (ORT 默认后端)  threads={threads}");
    println!("shape                     iters  best_ms   GMAC   GMAC/s");

    for (m, k, n) in SHAPES {
        let a = vec![1i8; m * k];
        let b = vec![1i8; k * n];
        let iters = if n >= 8192 { 5 } else { 10 };

        // 预热：让 ORT 完成形状推导与 B 侧打包。
        for _ in 0..2 {
            let at = TensorRef::from_array_view(([m as i64, k as i64], a.as_slice()))?;
            let bt = TensorRef::from_array_view(([k as i64, n as i64], b.as_slice()))?;
            let _ = session.run(ort::inputs!["A" => at, "B" => bt])?;
        }

        let mut best = u128::MAX;
        let mut ck = 0i64;
        for _ in 0..iters {
            let at = TensorRef::from_array_view(([m as i64, k as i64], a.as_slice()))?;
            let bt = TensorRef::from_array_view(([k as i64, n as i64], b.as_slice()))?;
            let t0 = Instant::now();
            let out = session.run(ort::inputs!["A" => at, "B" => bt])?;
            let dt = t0.elapsed().as_nanos();
            let (_, data) = out[0].try_extract_tensor::<i32>()?;
            ck = ck.wrapping_add(data[0] as i64);
            if dt < best {
                best = dt;
            }
        }

        let gmac = (m * k * n) as f64 / 1e9;
        let ms = best as f64 / 1e6;
        println!(
            "m{m} k{k} n{n}   {iters}   {ms:8.3}   {gmac:6.3}   {:6.1}   ck={ck}",
            gmac / (ms / 1000.0)
        );
    }
    Ok(())
}
