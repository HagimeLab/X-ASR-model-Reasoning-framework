//! SwooshR 探针：同一批 x 上，比较 ORT 12 节点序列输出 vs 我们的 swoosh_r 融合核。
//! 用法：probe_swoosh <ort.so> <swoosh_probe.onnx> <swoosh_xs.bin>
use ort::session::Session;
use ort::value::TensorRef;
use xasr_core::swoosh::{swoosh_r, SwooshParams};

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

fn main() -> anyhow::Result<()> {
    let ort_so = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "libonnxruntime.so".into());
    let model = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "swoosh_probe.onnx".into());
    let xs_bin = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "swoosh_xs.bin".into());

    let raw = std::fs::read(&xs_bin)?;
    let xs: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let n = xs.len();
    let p = SwooshParams {
        c0: 1.0,
        k1: 0.0,
        k0: 1.0,
        k4: 0.08,
        c5: 0.3132616877555847,
    };
    let mut mine = vec![0f32; n];
    swoosh_r(&xs, &mut mine, &p);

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
    let out = session.run(feeds).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (_, y) = out[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let y = y.to_vec();

    let mut exact = 0usize;
    let mut max_ulp = 0i64;
    let mut shown = 0;
    let mut sum = 0i64;
    let mut worst: Option<(usize, f32, f32, f32)> = None;
    for i in 0..n {
        let u = ulp(y[i], mine[i]);
        if y[i].to_bits() == mine[i].to_bits() {
            exact += 1;
        } else if shown < 8 {
            println!(
                "miss[{i}] x={:.9e} ort={:.9e}({:08x}) mine={:.9e}({:08x}) ulp={}",
                xs[i],
                y[i],
                y[i].to_bits(),
                mine[i],
                mine[i].to_bits(),
                u
            );
            shown += 1;
        }
        sum += u;
        if u > max_ulp {
            max_ulp = u;
            worst = Some((i, xs[i], y[i], mine[i]));
        }
    }
    println!(
        "SwooshR: N={n} bit_exact={exact} ({:.4}%) max_ulp={max_ulp} mean_ulp={:.4}",
        exact as f64 / n as f64 * 100.0,
        sum as f64 / n as f64
    );
    if let Some((i, x, a, b)) = worst {
        println!("worst[{i}] x={x:.9e} ort={a:.9e} mine={b:.9e}");
    }
    Ok(())
}
