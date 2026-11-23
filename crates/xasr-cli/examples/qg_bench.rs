//! QGemm 单线程微内核判活：我的 K-major sdot 内核 vs ORT MLAS DynamicQuantizeMatMul。
//! 隔离内核效率（无 par_for/图调度）。用法：qg_bench <parent_dir> <ort.so> [iters]
//! parent_dir 下 s00.. 子目录各含 meta.txt/A.bin/B.bin/bias.bin/ref.onnx（qg_bench_gen.py 生成）。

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
    let env = ort::init_from(&so).unwrap().build().unwrap();
    let mut dirs: Vec<_> = fs::read_dir(&parent)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    println!("iters={iters}  (单线程, K-major sdot vs ORT MLAS DQMatMul)");
    println!(
        "{:>16} {:>10} {:>10} {:>8} {:>12}",
        "shape(M,K,N)", "ort_us", "my_us", "speedup", "bit_exact"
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
            .commit_from_file(d.join("ref.onnx").to_str().unwrap())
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
        let exact = y
            .iter()
            .zip(&ort_out)
            .filter(|(a, b)| bits(**a) == bits(**b))
            .count();
        let sp = ort_us / my_us;
        tot_ort += ort_us;
        tot_my += my_us;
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
    println!(
        "{:>16} {:>10.1} {:>10.1} {:>7.2}x",
        "TOTAL",
        tot_ort,
        tot_my,
        tot_ort / tot_my
    );
}
