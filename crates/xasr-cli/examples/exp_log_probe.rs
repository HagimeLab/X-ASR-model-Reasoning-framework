//! 设备端探针：比对 ORT 实际 Exp/Log 输出 vs bionic libm expf/logf 是否逐位一致。
//! 用法：exp_log_probe <ort.so> <exp_log_probe.onnx> <probe_xs.bin>
//! 若 libm 与 ORT 逐位一致 → 融合核改用 libm expf/logf 即可保证整图逐位一致。

use ort::session::Session;
use ort::value::TensorRef;

extern "C" {
    fn expf(x: f32) -> f32;
    fn logf(x: f32) -> f32;
}

fn ordered_bits(x: f32) -> i32 {
    let b = x.to_bits() as i32;
    if b < 0 {
        0x7fff_ffff - b
    } else {
        b
    }
}
fn ulp(a: f32, b: f32) -> i64 {
    (ordered_bits(a) as i64 - ordered_bits(b) as i64).abs()
}

fn report(name: &str, ort_out: &[f32], libm_out: &[f32]) {
    let n = ort_out.len();
    let mut exact = 0usize;
    let mut max_ulp = 0i64;
    let mut worst = (0f32, 0f32, 0f32);
    let mut sum_ulp = 0i64;
    for i in 0..n {
        let a = ort_out[i];
        let b = libm_out[i];
        if a.to_bits() == b.to_bits() {
            exact += 1;
        }
        let u = ulp(a, b);
        sum_ulp += u;
        if u > max_ulp {
            max_ulp = u;
            worst = (a, b, 0.0);
        }
    }
    println!(
        "{name}: N={n} bit_exact={exact} ({:.3}%) max_ulp={max_ulp} mean_ulp={:.4} worst(ort={:.9e} libm={:.9e})",
        exact as f64 / n as f64 * 100.0,
        sum_ulp as f64 / n as f64,
        worst.0, worst.1
    );
}

fn main() -> anyhow::Result<()> {
    let ort_so = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "libonnxruntime.so".into());
    let model = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "exp_log_probe.onnx".into());
    let xs_bin = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "probe_xs.bin".into());

    let raw = std::fs::read(&xs_bin)?;
    let xs: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let n = xs.len();
    println!("loaded N={n} from {xs_bin}");

    let env = ort::init_from(&ort_so)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .build()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut session = Session::builder(&env)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(1)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(&model)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let feeds: Vec<(
        std::borrow::Cow<'_, str>,
        ort::session::SessionInputValue<'_>,
    )> = vec![(
        "X".into(),
        TensorRef::from_array_view(([1i64, n as i64], xs.as_slice()))
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .into(),
    )];
    let outputs = session.run(feeds).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (_, yexp) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let (_, ylog) = outputs[1]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let yexp = yexp.to_vec();
    let ylog = ylog.to_vec();

    // libm 对照（与探针图同样的 Abs+eps 精确 fp32 预处理）
    let libm_exp: Vec<f32> = xs.iter().map(|&x| unsafe { expf(x) }).collect();
    let libm_log: Vec<f32> = xs
        .iter()
        .map(|&x| unsafe { logf(x.abs() + 1e-4) })
        .collect();

    report("Exp", &yexp, &libm_exp);
    report("Log", &ylog, &libm_log);

    // dump ORT 真值供 PC 端 numpy 逐位拟合算法
    let dump = |path: &str, v: &[f32]| {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(path, b).ok();
    };
    dump("ort_yexp.bin", &yexp);
    dump("ort_ylog.bin", &ylog);
    println!("dumped ort_yexp.bin ort_ylog.bin");
    Ok(())
}
