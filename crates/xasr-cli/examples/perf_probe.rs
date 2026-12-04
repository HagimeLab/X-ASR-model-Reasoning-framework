//! 量化两个「优化建议」的实际收益，避免凭直觉改代码。
//!
//! cargo run --release -p xasr-cli --example perf_probe
//!
//! 测三件事：
//! 1. StateSlot 回填（115 段 / 合计 3.96 MB）每次 chunk 的拷贝耗时
//! 2. dec_cache 满 4096 条后 clear() 的耗时与频率
//! 3. dec_cache 命中时 value.clone() 的持续开销

use std::collections::HashMap;
use std::time::Instant;

/// 真模型的 115 个状态槽，合计 3.96 MB（见 encoder.onnx 输入 shape 统计）。
/// 这里按等分近似——memcpy 的总代价只跟总字节数和分段数有关。
const STATE_BYTES: usize = 3_960_000;
const STATE_SLOTS: usize = 115;

fn bench_slot_copy(rounds: usize) {
    let per = STATE_BYTES / 4 / STATE_SLOTS;
    let mut slots: Vec<Vec<f32>> = (0..STATE_SLOTS).map(|_| vec![0.0; per]).collect();
    let src: Vec<f32> = vec![1.0; STATE_BYTES / 4];

    // 预热，排除首次缺页
    for s in &mut slots {
        s.fill(1.0);
    }

    let t = Instant::now();
    for _ in 0..rounds {
        let mut off = 0;
        for s in &mut slots {
            let n = s.len();
            s.copy_from_slice(&src[off..off + n]);
            off += n;
        }
    }
    let per_call = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
    println!(
        "StateSlot 回填     {:.3} ms / chunk  ({} 段 / {:.2} MB)",
        per_call,
        STATE_SLOTS,
        STATE_BYTES as f64 / 1048576.0
    );
}

fn bench_cache_clear(rounds: usize) {
    let mut c: HashMap<Vec<i64>, Vec<f32>> = HashMap::new();
    let mut clear_ms = Vec::with_capacity(rounds);
    let mut fill_ms = Vec::with_capacity(rounds);

    for _ in 0..rounds {
        let t = Instant::now();
        for i in 0..4096i64 {
            // key = 历史 token（32 个），value = decoder 输出（512 维）
            c.insert(vec![i; 32], vec![0.5f32; 512]);
        }
        fill_ms.push(t.elapsed().as_secs_f64() * 1e3);

        let t = Instant::now();
        c.clear();
        clear_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    clear_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    fill_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "dec_cache clear    {:.3} ms  (4096 条，中位数；填充一轮 {:.1} ms)",
        clear_ms[rounds / 2],
        fill_ms[rounds / 2]
    );
}

fn bench_hit_clone(rounds: usize) {
    let v = vec![0.5f32; 512];
    let t = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..rounds {
        let c = v.clone();
        sink += c[0];
    }
    let per = t.elapsed().as_secs_f64() * 1e9 / rounds as f64;
    println!(
        "缓存命中的 clone    {:.0} ns / 次 (512 f32)  [sink={sink}]",
        per
    );
}

fn main() {
    println!("—— StateSlot 拷贝 ——");
    bench_slot_copy(2000);
    println!("\n—— dec_cache ——");
    bench_cache_clear(50);
    bench_hit_clone(200_000);

    println!(
        "\n参考：真机 640 ms chunk 处理约 29 ms（RTF 0.046），台机约 7.7 ms。\n\
         回填占比 = 回填耗时 / chunk 处理耗时。"
    );
}
