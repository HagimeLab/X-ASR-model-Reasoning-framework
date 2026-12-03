//! Kaldi 风格 80 维 log-mel，逐位对齐 `xasr_joint_decode.py::KaldiFbank`。
// 本模块的循环下标刻意与 kaldi 参考实现同构（逐位对齐优先于写法）：改成迭代器会改变
// 浮点累加顺序，因此只在 fbank 模块范围内豁免 `needless_range_loop`，不影响其它模块。
#![allow(clippy::needless_range_loop)]
//! 参数：16k / 25ms 窗 / 10ms 移 / povey 窗 ^0.85 / 帧内预加重 0.97 / 去直流 /
//! high_freq=-400 / snip_edges=false / 边界 reflect 填充。

use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct FbankConfig {
    pub sample_rate: usize,
    pub num_bins: usize,
    pub frame_length_ms: f64,
    pub frame_shift_ms: f64,
    pub low_freq: f64,
    pub high_freq: f64,
    pub preemph: f64,
    pub snip_edges: bool,
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            num_bins: 80,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            low_freq: 20.0,
            high_freq: -400.0,
            preemph: 0.97,
            snip_edges: false,
        }
    }
}

pub struct KaldiFbank {
    pub config: FbankConfig,
    frame_length: usize,
    frame_shift: usize,
    padded: usize,
    window: Vec<f64>,
    mel: Vec<f64>,
    /// 每个 mel bin 的非零权重区间 [start, end)。三角滤波器在 FFT bin 轴上
    /// 是连续支撑，区间外权重恒为 0 —— 跳过这些项不改变 f64 累加结果（逐位一致），
    /// 但把每帧 80×257 的稠密乘加降到实际非零项数。
    mel_ranges: Vec<(usize, usize)>,
    r2c: Arc<dyn RealToComplex<f64>>,
}

fn hz2mel(f: f64) -> f64 {
    1127.0 * (f.max(1e-6) / 700.0 + 1.0).ln()
}

/// numpy `mode="reflect"` 语义：两侧都不重复边缘样本。
fn reflect_index(i: isize, len: usize) -> usize {
    if i < 0 {
        (-i) as usize
    } else if i as usize >= len {
        2 * len - 2 - i as usize
    } else {
        i as usize
    }
}

impl KaldiFbank {
    pub fn new(config: FbankConfig) -> Self {
        let frame_length =
            (config.sample_rate as f64 * config.frame_length_ms / 1000.0).round() as usize;
        let frame_shift =
            (config.sample_rate as f64 * config.frame_shift_ms / 1000.0).round() as usize;
        let padded = (frame_length - 1).next_power_of_two();
        let n = frame_length as f64;
        let window: Vec<f64> = (0..frame_length)
            .map(|i| {
                let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1.0)).cos();
                w.powf(0.85)
            })
            .collect();
        let mel = Self::mel_matrix(&config, padded);
        let num_fft_bins = padded / 2 + 1;
        let mel_ranges: Vec<(usize, usize)> = (0..config.num_bins)
            .map(|m| {
                let row = &mel[m * num_fft_bins..(m + 1) * num_fft_bins];
                let start = row.iter().position(|&v| v != 0.0).unwrap_or(num_fft_bins);
                let end = row
                    .iter()
                    .rposition(|&v| v != 0.0)
                    .map(|i| i + 1)
                    .unwrap_or(start);
                (start, end)
            })
            .collect();
        let r2c = RealFftPlanner::<f64>::new().plan_fft_forward(padded);
        Self {
            config,
            frame_length,
            frame_shift,
            padded,
            window,
            mel,
            mel_ranges,
            r2c,
        }
    }

    fn mel_matrix(config: &FbankConfig, padded: usize) -> Vec<f64> {
        let nyquist = 0.5 * config.sample_rate as f64;
        let high = if config.high_freq < 0.0 {
            nyquist + config.high_freq
        } else {
            config.high_freq
        };
        let num_fft_bins = padded / 2 + 1;
        let lo = hz2mel(config.low_freq);
        let hi = hz2mel(high);
        let step = (hi - lo) / (config.num_bins as f64 + 1.0);
        let centers: Vec<f64> = (0..config.num_bins + 2)
            .map(|i| lo + i as f64 * step)
            .collect();
        let mut mat = vec![0.0f64; config.num_bins * num_fft_bins];
        for m in 0..config.num_bins {
            let (left, center, right) = (centers[m], centers[m + 1], centers[m + 2]);
            for b in 0..num_fft_bins {
                let freq = b as f64 * config.sample_rate as f64 / padded as f64;
                let mel = hz2mel(freq);
                let v = if left < mel && mel <= center {
                    (mel - left) / (center - left)
                } else if center < mel && mel < right {
                    (right - mel) / (right - center)
                } else {
                    0.0
                };
                mat[m * num_fft_bins + b] = v;
            }
        }
        mat
    }

    pub fn num_frames(&self, n_samples: usize) -> usize {
        if self.config.snip_edges {
            if n_samples < self.frame_length {
                0
            } else {
                (n_samples - self.frame_length) / self.frame_shift + 1
            }
        } else {
            (n_samples + self.frame_shift / 2) / self.frame_shift
        }
    }

    /// 流式用：在 `samples`（对应绝对样本起点 `base`）上计算绝对帧号
    /// `[from_frame, to_frame)` 的特征，返回 (帧数, 特征)。
    ///
    /// 只有当某帧的整个窗口 `[i*160-120, i*160+80)` 都落在 `samples` 内时才计算，
    /// 否则跳过（返回的帧从第一个完整窗口开始）。这样**内部帧与整段 `compute()`
    /// 逐位一致**——reflect 只影响整段音频的真正首尾，流式时首尾用调用方补的静音兜住。
    pub fn compute_range(
        &self,
        samples: &[f32],
        base: isize,
        from_frame: usize,
        to_frame: usize,
    ) -> (usize, usize, Vec<f32>) {
        let num_bins = self.config.num_bins;
        let num_fft_bins = self.padded / 2 + 1;
        let half = (self.frame_length / 2) as isize;
        let mut out = Vec::new();
        let mut first_done = from_frame;
        let mut count = 0usize;
        let mut time = vec![0.0f64; self.frame_length];
        let mut spec_in = self.r2c.make_input_vec();
        let mut spec_out = self.r2c.make_output_vec();
        let mut power = vec![0.0f64; num_fft_bins];
        let eps = f32::EPSILON as f64;

        for frame in from_frame..to_frame {
            let w0 = frame as isize * self.frame_shift as isize - half;
            let w1 = w0 + self.frame_length as isize;
            if w0 < base || w1 > base + samples.len() as isize {
                if count == 0 {
                    first_done = frame + 1;
                }
                continue;
            }
            let s0 = (w0 - base) as usize;
            for k in 0..self.frame_length {
                time[k] = samples[s0 + k] as f64;
            }
            let mean = time.iter().sum::<f64>() / self.frame_length as f64;
            for v in time.iter_mut() {
                *v -= mean;
            }
            if self.config.preemph != 0.0 {
                let mut prev = time[0];
                time[0] -= self.config.preemph * time[0];
                for k in 1..self.frame_length {
                    let cur = time[k];
                    time[k] = cur - self.config.preemph * prev;
                    prev = cur;
                }
            }
            for k in 0..self.frame_length {
                time[k] *= self.window[k];
            }
            spec_in.iter_mut().for_each(|v| *v = 0.0);
            spec_in[..self.frame_length].copy_from_slice(&time);
            self.r2c.process(&mut spec_in, &mut spec_out).expect("rfft");
            for (b, c) in spec_out.iter().enumerate() {
                power[b] = c.re * c.re + c.im * c.im;
            }
            for m in 0..num_bins {
                let (b0, b1) = self.mel_ranges[m];
                let row = &self.mel[m * num_fft_bins..(m + 1) * num_fft_bins];
                let mut acc = 0.0f64;
                for b in b0..b1 {
                    acc += row[b] * power[b];
                }
                out.push(acc.max(eps).ln() as f32);
            }
            count += 1;
        }
        (first_done, count, out)
    }

    /// 返回 (帧数, 帧数 × num_bins 的 f32 特征)。
    pub fn compute(&self, wave: &[f32]) -> (usize, Vec<f32>) {
        let n = self.num_frames(wave.len());
        let num_bins = self.config.num_bins;
        let num_fft_bins = self.padded / 2 + 1;
        let first = self.frame_shift as isize / 2 - self.frame_length as isize / 2;
        let need_left = (-first).max(0) as usize;
        let last_end = if n == 0 {
            0
        } else {
            (n - 1) as isize * self.frame_shift as isize + first + self.frame_length as isize
        };
        let need_right = (last_end - wave.len() as isize).max(0) as usize;

        let src_len = wave.len();
        let get = |idx: usize| -> f64 {
            // idx 是 padded 缓冲的下标
            let i = idx as isize - need_left as isize;
            let s = if i < 0 || i as usize >= src_len {
                reflect_index(i, src_len)
            } else {
                i as usize
            };
            wave[s] as f64
        };
        let _ = need_right;

        let eps = f32::EPSILON as f64;
        let mut out = vec![0.0f32; n * num_bins];
        let mut time = vec![0.0f64; self.frame_length];
        let mut spec_in = self.r2c.make_input_vec();
        let mut spec_out = self.r2c.make_output_vec();
        let mut power = vec![0.0f64; num_fft_bins];

        for frame in 0..n {
            let start = frame * self.frame_shift;
            for k in 0..self.frame_length {
                time[k] = get(start + k);
            }
            let mean = time.iter().sum::<f64>() / self.frame_length as f64;
            for v in time.iter_mut() {
                *v -= mean;
            }
            if self.config.preemph != 0.0 {
                let mut prev = time[0];
                time[0] = time[0] - self.config.preemph * time[0];
                for k in 1..self.frame_length {
                    let cur = time[k];
                    time[k] = cur - self.config.preemph * prev;
                    prev = cur;
                }
            }
            for k in 0..self.frame_length {
                time[k] *= self.window[k];
            }
            spec_in.iter_mut().for_each(|v| *v = 0.0);
            spec_in[..self.frame_length].copy_from_slice(&time);
            self.r2c.process(&mut spec_in, &mut spec_out).expect("rfft");
            for (b, c) in spec_out.iter().enumerate() {
                power[b] = c.re * c.re + c.im * c.im;
            }
            let bias = frame * num_bins;
            for m in 0..num_bins {
                let (b0, b1) = self.mel_ranges[m];
                let row = &self.mel[m * num_fft_bins..(m + 1) * num_fft_bins];
                let mut acc = 0.0f64;
                for b in b0..b1 {
                    acc += row[b] * power[b];
                }
                out[bias + m] = acc.max(eps).ln() as f32;
            }
        }
        (n, out)
    }
}
