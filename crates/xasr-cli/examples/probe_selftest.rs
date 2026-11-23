//! 设备自检：对同一批输入打印 NEON 融合核（lane0）与标量逐位复刻结果，定位向量 bug。
use xasr_core::swoosh::{exp_scalar_pub, exp_vec_lane0, log_scalar_pub, log_vec_lane0};

fn main() {
    let xs = [
        -30.0f32, -10.0, -1.0, 0.0, 1.0, 2.3, 5.0, 10.0, 30.0, -0.5, 0.1,
    ];
    println!("== exp ==");
    for &x in xs.iter() {
        let v = exp_vec_lane0(x);
        let s = exp_scalar_pub(x);
        println!(
            "x={x:>8}  vec={v:.9e}({:08x})  sca={s:.9e}({:08x})  eq={}",
            v.to_bits(),
            s.to_bits(),
            v.to_bits() == s.to_bits()
        );
    }
    println!("== log ==");
    let ls = [0.0625f32, 0.5, 0.7, 1.0, 1.5, 2.0, 3.4, 10.0, 30.0];
    for &x in ls.iter() {
        let v = log_vec_lane0(x);
        let s = log_scalar_pub(x);
        println!(
            "x={x:>8}  vec={v:.9e}({:08x})  sca={s:.9e}({:08x})  eq={}",
            v.to_bits(),
            s.to_bits(),
            v.to_bits() == s.to_bits()
        );
    }
}
