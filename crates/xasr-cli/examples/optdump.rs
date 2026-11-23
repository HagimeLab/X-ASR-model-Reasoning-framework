//! 导出 ORT 优化后的图（注册 com.xasr 域），用于看清 DQ 簇融合形态。
//! 用法：optdump <model.onnx> <ort.so> <out_opt.onnx> [threads]
fn main() {
    let mut a = std::env::args().skip(1);
    let model = a.next().unwrap();
    let so = a.next().unwrap();
    let out = a.next().unwrap();
    let th: usize = a.next().and_then(|s| s.parse().ok()).unwrap_or(6);
    let env = ort::init_from(&so).unwrap().build().unwrap();
    let _sess = ort::session::Session::builder(&env)
        .unwrap()
        .with_intra_threads(th)
        .unwrap()
        .with_optimized_model_path(&out)
        .unwrap()
        .with_operators(xasr_core::xasr_op_domain().unwrap())
        .unwrap()
        .commit_from_file(&model)
        .unwrap();
    println!("optimized model saved: {out}");
}
