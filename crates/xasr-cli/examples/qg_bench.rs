//! QGemm 单线程微内核判活：我的 K-major sdot 内核 vs ORT MLAS DynamicQuantizeMatMul。
//! 隔离内核效率（无 par_for/图调度）。用法：qg_bench <parent_dir> <ort.so> [iters] [ref]
//!   ref=dq  （默认）对手是 DQMatMul（int8 对 int8，看逐位）
//!   ref=f32          对手是纯 fp32 MatMul（量 "int8 内核 / fp32 内核" 的比值，看 3× 盈亏线）
//! parent_dir 下 s00.. 子目录各含 meta.txt/A.bin/B.bin/bias.bin/ref.onnx（qg_bench_gen.py 生成，
//! ref_f32.onnx 需 --fp32）。

use std::borrow::Cow;
use std::fs;
use std::path::Path;
use std::time::Instant;
use xasr_core::qgemm::{gemm_with_packed, pack_b};

fn rd_f32(p: &Path) -> Vec<f32> {
    fs::read(p)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn rd_i8(p: &Path) -> Vec<i8> {
    fs::read(p).unwrap().into_iter().map(|b| b as i8).collect()
}
fn bits(x: f32) -> u32 {
    x.to_bits()
}

fn main() {
    let mut a = std::env::args().skip(1);
    let parent = a.next().unwrap();
    let so = a.next().unwrap();
    let iters: usize = a.next().and_then(|s| s.parse().ok()).unwrap_or(40);
    let ref_mode = a.next().unwrap_or_else(|| "dq".to_string());
    let is_f32 = ref_mode == "f32";
    let ref_file = if is_f32 { "ref_f32.onnx" } else { "ref.onnx" };
    let env = ort::init_from(&so).unwrap().build().unwrap();
    let mut dirs: Vec<_> = fs::read_dir(&parent)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    println!(
        "iters={iters} ref={ref_mode}  (单线程, K-major sdot vs {})",
        if is_f32 {
            "ORT MLAS fp32 MatMul"
        } else {
            "ORT MLAS DQMatMul"
        }
    );
    println!(
        "{:>16} {:>10} {:>10} {:>8} {:>14}",
        "shape(M,K,N)",
        if is_f32 { "f32_us" } else { "ort_us" },
        "my_us",
        "ratio",
        if is_f32 { "relerr" } else { "bit_exact" }
    );
    let mut tot_ort = 0f64;
    let mut tot_my = 0f64;
    for d in dirs {
        let meta = fs::read_to_string(d.join("meta.txt")).unwrap();
        let mut ln = meta.lines();
        let dims: Vec<usize> = ln
            .next()
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let (m, k, n) = (dims[0], dims[1], dims[2]);
        let bs: f32 = ln.next().unwrap().trim().parse().unwrap();
        let av = rd_f32(&d.join("A.bin"));
        let bv = rd_i8(&d.join("B.bin"));
        let bias = rd_f32(&d.join("bias.bin"));
        // ORT MLAS 参考（1 线程）
        let mut sess = ort::session::Session::builder(&env)
            .unwrap()
            .with_intra_threads(1)
            .unwrap()
            .commit_from_file(d.join(ref_file).to_str().unwrap())
            .unwrap();
        // av 泄漏为静态切片，覆盖 sess.run 借用
        let av_static: &'static [f32] = Box::leak(av.clone().into_boxed_slice());
        let feed2 = || -> Vec<(Cow<'static, str>, ort::session::SessionInputValue<'static>)> {
            vec![(
                Cow::Borrowed("A"),
                ort::value::TensorRef::from_array_view(([m as i64, k as i64], av_static))
                    .unwrap()
                    .into(),
            )]
        };
        let mut ort_out = vec![0f32; m * n];
        for _ in 0..3 {
            let o = sess.run(feed2()).unwrap();
            let (_, dd) = o[0].try_extract_tensor::<f32>().unwrap();
            ort_out.copy_from_slice(dd);
        }
        let t = Instant::now();
        for _ in 0..iters {
            let o = sess.run(feed2()).unwrap();
            let (_, dd) = o[0].try_extract_tensor::<f32>().unwrap();
            std::hint::black_box(dd);
        }
        let ort_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        // 我的内核（1 线程，pack 一次）
        let pb = pack_b(&bv, k, n);
        let mut y = vec![0f32; m * n];
        for _ in 0..3 {
            gemm_with_packed(&av, &pb, bs, Some(&bias), &mut y);
        }
        let t = Instant::now();
        for _ in 0..iters {
            gemm_with_packed(&av, &pb, bs, Some(&bias), &mut y);
            std::hint::black_box(&y);
        }
        let my_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let sp = ort_us / my_us;
        tot_ort += ort_us;
        tot_my += my_us;
        if is_f32 {
            // 相对误差（对 fp32 参照），用输出绝对值最大值归一
            let mut num = 0f32;
            let mut den = 0f32;
            for (a, b) in y.iter().zip(&ort_out) {
                num = num.max((a - b).abs());
                den = den.max(b.abs());
            }
            let rel = if den > 0.0 { num / den } else { 0.0 };
            println!(
                "{:>16} {:>10.1} {:>10.1} {:>7.2}x {:>14.3e} {}",
                format!("{m},{k},{n}"),
                ort_us,
                my_us,
                sp,
                rel,
                if sp >= 3.0 { "PASS(>=3x)" } else { "" }
            );
        } else {
            let exact = y
                .iter()
                .zip(&ort_out)
                .filter(|(a, b)| bits(**a) == bits(**b))
                .count();
            println!(
                "{:>16} {:>10.1} {:>10.1} {:>7.2}x {:>7}/{}",
                format!("{m},{k},{n}"),
                ort_us,
                my_us,
                sp,
                exact,
                m * n
            );
        }
    }
    let tot_sp = tot_ort / tot_my;
    println!(
        "{:>16} {:>10.1} {:>10.1} {:>7.2}x  {}",
        "TOTAL",
        tot_ort,
        tot_my,
        tot_sp,
        if is_f32 {
            if tot_sp >= 3.0 {
                "PASS：整体 >=3x，2-slice(3 GEMM) 的盈亏线成立"
            } else {
                "FAIL：整体 <3x，2-slice 必亏，按 kill criteria 判死"
            }
        } else {
            ""
        }
    );
}
