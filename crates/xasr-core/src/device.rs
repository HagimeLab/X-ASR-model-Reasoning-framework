//! 设备档位（线程自适应）。
//!
//! 规则：**工作线程 = 在线逻辑核数 / 2**，上限 6、下限 3。
//!
//! 依据（真机实测，2026-11-22）：
//! - M600 Pro：12 个在线逻辑核（6×A55 cap=544 + 6×A75 cap=1024），`/proc/stat`
//!   实测 4T→40.96 CPU-秒、6T→49.29 CPU-秒（+20%），但 6T 墙钟更快；6 线程为最优档。
//! - 低端 8 核机（4×A78 + 4×A55）：按本规则落 4，只吃大核，避免把 GEMM 喂给弱 A55。
//! - 4 核机落 3（下限），6 核落 3，8 核落 4，10 核落 5，12+ 核落 6。
//!
//! 温度降档：电池温度 ≥38℃ 压到 4 线程，≥42℃ 压到 3（由调用方把温度传进
//! `apply_temp`；Rust 侧读不到电池温度，Java 侧用 BatteryManager 取）。

/// 解析 `/sys/devices/system/cpu/online`，如 `0-11`、`0-3,5-7`。
fn parse_cpu_list(s: &str) -> Option<usize> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let mut n = 0usize;
    for part in t.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        match p.split_once('-') {
            Some((a, b)) => {
                let a: usize = a.trim().parse().ok()?;
                let b: usize = b.trim().parse().ok()?;
                if b >= a {
                    n += b - a + 1;
                }
            }
            None => {
                p.parse::<usize>().ok()?;
                n += 1;
            }
        }
    }
    Some(n)
}

/// 在线逻辑核数；读不到时按 8 核保守处理。
pub fn online_cores() -> usize {
    std::fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .and_then(|s| parse_cpu_list(&s))
        .filter(|n| *n >= 1)
        .unwrap_or(8)
}

/// 本机建议的 encoder 工作线程（3..=6）。
pub fn auto_threads() -> usize {
    (online_cores() / 2).clamp(3, 6)
}

/// 温度降档：热了就把线程压下来，避免继续加热。
pub fn apply_temp(threads: usize, temp_c: f32) -> usize {
    if temp_c >= 42.0 {
        threads.min(3)
    } else if temp_c >= 38.0 {
        threads.min(4)
    } else {
        threads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ranges() {
        assert_eq!(parse_cpu_list("0-11"), Some(12));
        assert_eq!(parse_cpu_list("0-3,5-7"), Some(7));
        assert_eq!(parse_cpu_list("0"), Some(1));
        assert_eq!(parse_cpu_list(""), None);
        assert_eq!(parse_cpu_list("0-3,4"), Some(5));
    }

    #[test]
    fn temp_steps_down() {
        assert_eq!(apply_temp(6, 30.0), 6);
        assert_eq!(apply_temp(6, 38.5), 4);
        assert_eq!(apply_temp(6, 42.5), 3);
    }
}
