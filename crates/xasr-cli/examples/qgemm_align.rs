//! QGEMM 逐位对齐验证（判死/判活）。
//! 复刻生产子图 DQL->MatMulInteger->Cast->Mul(ascale*bs)->Add(bias)，
//! ORT 融成 DynamicQuantizeMatMul。本例用标量 i64 精确累加 + NEON sdot 两路，
//! 配 +128 零点校正，测多种 requant 次序，与 ORT 真值逐位比对。
//!
//! 用法：qgemm_align <dir>   （dir 内含 qg_meta.txt / qg_*.bin，由 qg_ref.py 生成）
//! 整数累加与 requant 次序是架构无关的数学；NEON 仅加速 sdot 部分。

use std::fs;
use std::path::Path;

fn rd_f32(p: &Path) -> Vec<f32> {
    let b = fs::read(p).unwrap();
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn rd_u8(p: &Path) -> Vec<u8> {
    fs::read(p).unwrap()
}
fn rd_i8(p: &Path) -> Vec<i8> {
    fs::read(p).unwrap().into_iter().map(|b| b as i8).collect()
}

/// 复刻 ORT DynamicQuantizeLinear：min/max 含 0，scale=(max-min)/255，
/// zp=round_ties_even(-min/scale)，q=clamp(round_ties_even(a/scale)+zp)。
fn quantize(a: &[f32]) -> (Vec<u8>, f32, u8) {
    let mut mn = 0f32;
    let mut mx = 0f32;
    for &v in a {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    let scale = (mx - mn) / 255.0f32;
    let zp_f = (-mn / scale).round_ties_even();
    let zp = zp_f.clamp(0.0, 255.0) as u8;
    let inv = 1.0f32 / scale;
    let q: Vec<u8> = a
        .iter()
        .map(|&v| {
            // ORT 用 a/scale（除法），不是 a*inv；逐位要求必须用除法
            let t = (v / scale).round_ties_even() + zp as f32;
            t.clamp(0.0, 255.0) as u8
        })
        .collect();
    (q, scale, zp)
}

/// 标量精确整数 GEMM：acc[m,n] = sum_k (aq[m,k]-azp)*B[k,n]，i64 防溢出。
fn gemm_scalar(aq: &[u8], azp: u8, b: &[i8], m: usize, k: usize, n: usize) -> Vec<i32> {
    let mut acc = vec![0i32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut s = 0i64;
            for ki in 0..k {
                s += (aq[mi * k + ki] as i64 - azp as i64) * b[ni * k + ki] as i64;
            }
            acc[mi * n + ni] = s as i32;
        }
    }
    acc
}

/// requant 候选次序。comb = ascale*bs（标量 fp32 乘）。
fn requant(acc: &[i32], ascale: f32, bs: f32, bias: &[f32], n: usize, order: u8) -> Vec<f32> {
    let comb = ascale * bs;
    acc.iter()
        .enumerate()
        .map(|(i, &a)| {
            let af = a as f32;
            let y = match order {
                0 => af * comb,          // float(acc)*(ascale*bs)
                1 => (af * ascale) * bs, // (float(acc)*ascale)*bs
                2 => af * ascale * bs,   // 左结合，同 1
                _ => af * comb,
            };
            y + bias[i % n]
        })
        .collect()
}

fn bitcmp(got: &[f32], want: &[f32]) -> (usize, u32) {
    let mut mism = 0usize;
    let mut maxulp = 0u32;
    for (g, w) in got.iter().zip(want) {
        let gb = g.to_bits();
        let wb = w.to_bits();
        if gb != wb {
            mism += 1;
            let ulp = (gb as i64 - wb as i64).unsigned_abs() as u32;
            if ulp > maxulp {
                maxulp = ulp;
            }
        }
    }
    (mism, maxulp)
}

#[cfg(target_arch = "aarch64")]
mod neon {
    /// B[N,K] -> packed[N/4][K/4][16]，并预算 colsum[n]=sum_k B[k,n]。
    pub fn pack_b(bt: &[i8], n: usize, k: usize) -> (Vec<i8>, Vec<i32>) {
        let kb = k / 4;
        let mut p = vec![0i8; n * k];
        let mut colsum = vec![0i32; n];
        for ng in 0..n / 4 {
            for kbi in 0..kb {
                for i in 0..4 {
                    for j in 0..4 {
                        let v = bt[(ng * 4 + i) * k + kbi * 4 + j];
                        p[(ng * kb + kbi) * 16 + i * 4 + j] = v;
                    }
                }
            }
        }
        for ni in 0..n {
            let mut s = 0i32;
            for ki in 0..k {
                s += bt[ni * k + ki] as i32;
            }
            colsum[ni] = s;
        }
        (p, colsum)
    }

    /// sdot GEMM：s[m,n]=sum_k (aq[m,k]-128)*B[k,n]；acc=s+(128-azp)*colsum[n]。
    /// aq_centered = aq-128 (i8)。返回 i32 acc（与标量 gemm_scalar 同值）。
    #[target_feature(enable = "dotprod")]
    pub unsafe fn gemm(
        aqc: &[i8],
        bp: &[i8],
        colsum: &[i32],
        azp: u8,
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<i32> {
        use std::arch::aarch64::*;
        let kblocks = k / 4;
        let corr = 128i32 - azp as i32;
        let mut acc = vec![0i32; m * n];
        let mb = m / 4 * 4;
        let nb = n / 16 * 16;
        let mut m0 = 0;
        while m0 < mb {
            let mut n0 = 0;
            while n0 < nb {
                let ng = n0 / 4;
                let mut a = [vdupq_n_s32(0); 16];
                let mut kb = 0;
                while kb < kblocks {
                    let p = bp.as_ptr().add((ng * kblocks + kb) * 16);
                    let b0 = vld1q_s8(p);
                    let b1 = vld1q_s8(p.add(kblocks * 16));
                    let b2 = vld1q_s8(p.add(2 * kblocks * 16));
                    let b3 = vld1q_s8(p.add(3 * kblocks * 16));
                    for mi in 0..4 {
                        let ap = aqc.as_ptr().add((m0 + mi) * k + kb * 4);
                        let av = vreinterpretq_s8_s32(vdupq_n_s32(*(ap as *const i32)));
                        let o = mi * 4;
                        a[o] = vdotq_s32(a[o], av, b0);
                        a[o + 1] = vdotq_s32(a[o + 1], av, b1);
                        a[o + 2] = vdotq_s32(a[o + 2], av, b2);
                        a[o + 3] = vdotq_s32(a[o + 3], av, b3);
                    }
                    kb += 1;
                }
                for mi in 0..4 {
                    for j in 0..4 {
                        let sv = a[mi * 4 + j];
                        let cs = vld1q_s32(colsum.as_ptr().add(n0 + j * 4));
                        let cv = vaddq_s32(sv, vmulq_n_s32(cs, corr));
                        vst1q_s32(acc.as_mut_ptr().add((m0 + mi) * n + n0 + j * 4), cv);
                    }
                }
                n0 += 16;
            }
            m0 += 4;
        }
        acc
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().unwrap_or_else(|| ".".into());
    let ort_so = args.next().unwrap_or_else(|| "libonnxruntime.so".into());
    let d = Path::new(&dir);
    let meta = fs::read_to_string(d.join("qg_meta.txt")).unwrap();
    let mut ln = meta.lines();
    let dims: Vec<usize> = ln
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let (m, k, n) = (dims[0], dims[1], dims[2]);
    let bs: f32 = ln.next().unwrap().trim().parse().unwrap();
    let a = rd_f32(&d.join("qg_A.bin"));
    let b = rd_i8(&d.join("qg_B.bin")); // [N,K]
    let bias = rd_f32(&d.join("qg_bias.bin"));
    println!("shape M={m} K={k} N={n} bs={bs}");

    // 设备 ARM 真值：用生产 .so 跑复刻子图（ORT 融成 DynamicQuantizeMatMul）
    let env = ort::init_from(&ort_so).unwrap().build().unwrap();
    let run_ref = |model: &str| -> Vec<(String, Vec<u8>, Vec<f32>, Vec<u8>)> {
        let mut sess = ort::session::Session::builder(&env)
            .unwrap()
            .with_intra_threads(1)
            .unwrap()
            .commit_from_file(d.join(model).to_str().unwrap())
            .unwrap();
        let feed: Vec<(
            std::borrow::Cow<'_, str>,
            ort::session::SessionInputValue<'_>,
        )> = vec![(
            std::borrow::Cow::Borrowed("A"),
            ort::value::TensorRef::from_array_view(([m as i64, k as i64], a.as_slice()))
                .unwrap()
                .into(),
        )];
        let outs = sess.run(feed).unwrap();
        let mut res = Vec::new();
        for (name, val) in outs.iter() {
            // 按 dtype 试探提取
            if let Ok((_, dd)) = val.try_extract_tensor::<f32>() {
                res.push((name.to_string(), vec![], dd.to_vec(), vec![]));
            } else if let Ok((_, dd)) = val.try_extract_tensor::<u8>() {
                res.push((name.to_string(), dd.to_vec(), vec![], vec![]));
            }
        }
        res
    };
    let fused = run_ref("qg_ref_fused.onnx");
    let want = fused.iter().find(|x| x.0 == "out").unwrap().2.clone();
    let quant = run_ref("qg_ref_quant.onnx");
    let aq_ref = quant.iter().find(|x| x.0 == "aq").unwrap().1.clone();
    let ascale_ref = quant.iter().find(|x| x.0 == "ascale").unwrap().2[0];
    let azp_ref = quant.iter().find(|x| x.0 == "azp").unwrap().1[0];
    println!(
        "[ARM ref] out[0..4]={:?} ascale={ascale_ref} azp={azp_ref}",
        &want[..4]
    );

    // 1) 量化复刻
    let (aq, ascale, azp) = quantize(&a);
    let aq_mism = aq.iter().zip(&aq_ref).filter(|(x, y)| x != y).count();
    let scale_ok = ascale.to_bits() == ascale_ref.to_bits();
    let zp_ok = azp == azp_ref;
    println!("[quant] aq_mismatch={aq_mism}/{} ascale_bit={scale_ok} (ours={ascale} ref={ascale_ref}) azp={azp}/{azp_ref} ok={zp_ok}", a.len());

    // 2) 标量精确整数 + requant 次序
    let acc_s = gemm_scalar(&aq, azp, &b, m, k, n);
    for order in 0..3u8 {
        let got = requant(&acc_s, ascale, bs, &bias, n, order);
        let (mism, ulp) = bitcmp(&got, &want);
        println!(
            "[scalar order{order}] mismatch={mism}/{} max_ulp={ulp}",
            got.len()
        );
    }

    // 3) NEON sdot + 零点校正（仅 aarch64）
    #[cfg(target_arch = "aarch64")]
    {
        let aqc: Vec<i8> = aq.iter().map(|&v| (v as i16 - 128) as i8).collect();
        let (bp, colsum) = neon::pack_b(&b, n, k);
        let acc_n = unsafe { neon::gemm(&aqc, &bp, &colsum, azp, m, k, n) };
        let acc_mism = acc_n.iter().zip(&acc_s).filter(|(x, y)| x != y).count();
        println!("[neon] acc_vs_scalar mismatch={acc_mism}/{}", acc_n.len());
        for order in 0..3u8 {
            let got = requant(&acc_n, ascale, bs, &bias, n, order);
            let (mism, ulp) = bitcmp(&got, &want);
            println!(
                "[neon order{order}] mismatch={mism}/{} max_ulp={ulp}",
                got.len()
            );
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    println!("[neon] skipped (非 aarch64)");
}
