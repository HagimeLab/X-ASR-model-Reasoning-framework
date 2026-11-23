//! 设备端 log 系数 ULP 精修：固定结构（m 提取 + 倒数 + Horner-FMA + 组装），
//! 对 ORT 真值贪心搜索 6 个 minimax 系数的 ±ULP，逼近 bit-exact。
//! 用法：probe_logscan <probe_xs.bin> <ort_ylog.bin> [recip]  recip:0=Newton2,1=vdivq,2=Newton3

use std::arch::aarch64::*;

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
fn ulp_add(a: f32, d: i32) -> f32 {
    f32::from_bits((a.to_bits() as i32 + d) as u32)
}

#[inline(always)]
unsafe fn log_v(x: float32x4_t, recip: i32, c: &[f32; 6]) -> float32x4_t {
    let xi = vreinterpretq_s32_f32(x);
    let e = vcvtq_f32_s32(vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(127)));
    let mi = vorrq_s32(
        vandq_s32(xi, vdupq_n_s32(0x007FFFFF)),
        vdupq_n_s32(127 << 23),
    );
    let m = vreinterpretq_f32_s32(mi);
    let gt = vcgtq_f32(m, vdupq_n_f32(1.4142135623730951));
    let m = vbslq_f32(gt, vmulq_f32(m, vdupq_n_f32(0.5)), m);
    let e = vbslq_f32(gt, vaddq_f32(e, vdupq_n_f32(1.0)), e);
    let one = vdupq_n_f32(1.0);
    let denom = vaddq_f32(m, one);
    let inv = match recip {
        1 => vdivq_f32(one, denom),
        2 => {
            let r0 = vrecpeq_f32(denom);
            let r1 = vmulq_f32(r0, vrecpsq_f32(denom, r0));
            let r2 = vmulq_f32(r1, vrecpsq_f32(denom, r1));
            vmulq_f32(r2, vrecpsq_f32(denom, r2))
        }
        _ => {
            let r0 = vrecpeq_f32(denom);
            let r1 = vmulq_f32(r0, vrecpsq_f32(denom, r0));
            vmulq_f32(r1, vrecpsq_f32(denom, r1))
        }
    };
    let s = vmulq_f32(vsubq_f32(m, one), inv);
    let s2 = vmulq_f32(s, s);
    let p = vdupq_n_f32(c[5]);
    let p = vfmaq_f32(vdupq_n_f32(c[4]), p, s2);
    let p = vfmaq_f32(vdupq_n_f32(c[3]), p, s2);
    let p = vfmaq_f32(vdupq_n_f32(c[2]), p, s2);
    let p = vfmaq_f32(vdupq_n_f32(c[1]), p, s2);
    let p = vfmaq_f32(one, p, s2);
    let log_m = vmulq_f32(vmulq_f32(vdupq_n_f32(2.0), s), p);
    vfmaq_f32(log_m, e, vdupq_n_f32(0.6931471805599453))
}

fn score(lx: &[f32], ort: &[f32], recip: i32, c: &[f32; 6]) -> (usize, i64) {
    let n = lx.len();
    let mut exact = 0;
    let mut maxu = 0i64;
    let mut i = 0;
    unsafe {
        while i + 4 <= n {
            let v = log_v(vld1q_f32(lx.as_ptr().add(i)), recip, c);
            let mut tmp = [0f32; 4];
            vst1q_f32(tmp.as_mut_ptr(), v);
            for k in 0..4 {
                if tmp[k].to_bits() == ort[i + k].to_bits() {
                    exact += 1;
                } else {
                    maxu = maxu.max(ulp(tmp[k], ort[i + k]));
                }
            }
            i += 4;
        }
    }
    (exact, maxu)
}

fn main() {
    let xs = read_f32(&std::env::args().nth(1).unwrap_or("probe_xs.bin".into()));
    let ol = read_f32(&std::env::args().nth(2).unwrap_or("ort_ylog.bin".into()));
    let recip: i32 = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let lx: Vec<f32> = xs.iter().map(|&x| x.abs() + 1e-4).collect();
    let n = lx.len();
    let mut c: [f32; 6] = [
        1.0,
        0.3333333432674408,
        0.19999997317790985,
        0.14286035299301147,
        0.11089152842760086,
        0.09773929417133331,
    ];
    let (mut cur, mut maxu) = score(&lx, &ol, recip, &c);
    println!(
        "recip={recip} start exact={cur}/{n} ({:.3}%) max_ulp={maxu}",
        cur as f64 / n as f64 * 100.0
    );
    for round in 0..12 {
        let mut improved = false;
        for i in 1..6 {
            let mut bd = 0;
            let mut bm = cur;
            for d in -8..=8 {
                if d == 0 {
                    continue;
                }
                let mut t = c;
                t[i] = ulp_add(t[i], d);
                let (m, _) = score(&lx, &ol, recip, &t);
                if m > bm {
                    bm = m;
                    bd = d;
                }
            }
            if bd != 0 {
                c[i] = ulp_add(c[i], bd);
                cur = bm;
                improved = true;
            }
        }
        let (_, mu) = score(&lx, &ol, recip, &c);
        maxu = mu;
        println!(
            "round{round}: exact={cur}/{n} ({:.4}%) max_ulp={maxu}",
            cur as f64 / n as f64 * 100.0
        );
        if !improved {
            break;
        }
    }
    println!(
        "FINAL recip={recip} exact={cur}/{n} ({:.4}%) max_ulp={maxu}",
        cur as f64 / n as f64 * 100.0
    );
    println!(
        "coeffs bits: {:?}",
        c.map(|v| format!("{:08x}", v.to_bits()))
    );
    println!("coeffs dec: {:?}", c);
}
