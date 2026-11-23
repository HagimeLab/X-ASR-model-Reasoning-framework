//! 设备端逐位比对：我的 NEON exp/log vs ORT 真值（ort_yexp.bin/ort_ylog.bin）。
//! 用法：probe_compare <probe_xs.bin> <ort_yexp.bin> <ort_ylog.bin>
//! 报告 bit-exact 率、max ULP，并打印前若干失配点以诊断结构差异。

use xasr_core::swoosh::{neon_exp, neon_log};

fn read_f32(p: &str) -> Vec<f32> {
    let raw = std::fs::read(p).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn obits(x: f32) -> i32 {
    let b = x.to_bits() as i32;
    if b < 0 {
        0x7fff_ffff - b
    } else {
        b
    }
}
fn ulp(a: f32, b: f32) -> i64 {
    (obits(a) as i64 - obits(b) as i64).abs()
}

fn cmp(name: &str, input: &[f32], ort: &[f32], mine: &[f32]) {
    let n = ort.len();
    let mut exact = 0;
    let mut maxu = 0i64;
    let mut sumu = 0i64;
    let mut shown = 0;
    for i in 0..n {
        if ort[i].to_bits() == mine[i].to_bits() {
            exact += 1;
        } else {
            let u = ulp(ort[i], mine[i]);
            sumu += u;
            if u > maxu {
                maxu = u;
            }
            if shown < 8 {
                println!(
                    "  miss[{i}] x={:.9e} ort={:.9e}({:08x}) mine={:.9e}({:08x}) ulp={u}",
                    input[i],
                    ort[i],
                    ort[i].to_bits(),
                    mine[i],
                    mine[i].to_bits()
                );
                shown += 1;
            }
        }
    }
    println!(
        "{name}: bit_exact={exact}/{n} ({:.4}%) max_ulp={maxu} mean_ulp(miss)={:.3}",
        exact as f64 / n as f64 * 100.0,
        if n - exact > 0 {
            sumu as f64 / (n - exact) as f64
        } else {
            0.0
        }
    );
}

fn main() {
    let xs = read_f32(&std::env::args().nth(1).unwrap_or("probe_xs.bin".into()));
    let oe = read_f32(&std::env::args().nth(2).unwrap_or("ort_yexp.bin".into()));
    let ol = read_f32(&std::env::args().nth(3).unwrap_or("ort_ylog.bin".into()));
    let n = xs.len();
    let mut me = vec![0f32; n];
    neon_exp(&xs, &mut me);
    cmp("Exp", &xs, &oe, &me);
    // log 输入 = abs(x)+1e-4（与探针图一致）
    let lx: Vec<f32> = xs.iter().map(|&x| x.abs() + 1e-4).collect();
    let mut ml = vec![0f32; n];
    neon_log(&lx, &mut ml);
    cmp("Log", &lx, &ol, &ml);
}
