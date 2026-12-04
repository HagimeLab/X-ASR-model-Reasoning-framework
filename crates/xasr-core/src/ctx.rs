//! token 级 n-gram 上下文分（stupid backoff 3-gram），对齐 `xasr_joint_decode.py::ContextScorer`。
//!
//! 联合打分在 softmax 之前并入：score(k) = log P_am(k|enc,hist) + lam * (log P_ctx(k|hist) - base)
//! 这不是首遍识别后的文本重写，而是逐帧改变 argmax。

use crate::error;
use anyhow::Result;
use std::path::Path;

const MAGIC: &[u8; 4] = b"XNG1";
const L04: f32 = -0.916_290_7; // ln(0.4)
const L016: f32 = -1.832_581_5; // ln(0.16)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Branch {
    Tri,
    Bi,
    Uni,
    En,
    Unk,
}

pub struct CtxNgram {
    vocab_size: i32,
    uni_total: f32,
    uni_keys: Vec<u32>,
    uni_vals: Vec<f32>,
    bi_keys: Vec<u64>,
    bi_vals: Vec<f32>,
    tri_keys: Vec<u64>,
    tri_vals: Vec<f32>,
    latin_ids: Vec<i32>,
    unk: f32,
    en_prior: f32,
}

fn read_u32(buf: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}

fn read_f32(buf: &[u8], off: &mut usize) -> f32 {
    let v = f32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}

fn read_u64(buf: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}

fn lookup_u32(keys: &[u32], vals: &[f32], k: u32) -> Option<f32> {
    keys.binary_search(&k).ok().map(|i| vals[i])
}

fn lookup_u64(keys: &[u64], vals: &[f32], k: u64) -> Option<f32> {
    keys.binary_search(&k).ok().map(|i| vals[i])
}

impl CtxNgram {
    pub fn load(path: &Path, latin_ids: &[i32], en_lift: f32) -> Result<Self> {
        let buf =
            std::fs::read(path).map_err(|e| error::io(format!("read {}: {e}", path.display())))?;
        if buf.len() < 16 || &buf[0..4] != MAGIC {
            return Err(error::model(format!(
                "{}: 不是 XNG1 格式（先跑 tools/export_ctx_ngram.py）",
                path.display()
            )));
        }
        let mut off = 4usize;
        let vocab_size = read_u32(&buf, &mut off) as i32;
        let uni_total = read_f32(&buf, &mut off);

        let n_uni = read_u32(&buf, &mut off) as usize;
        let mut uni_keys = Vec::with_capacity(n_uni);
        let mut uni_vals = Vec::with_capacity(n_uni);
        for _ in 0..n_uni {
            uni_keys.push(read_u32(&buf, &mut off));
            uni_vals.push(read_f32(&buf, &mut off));
        }
        let n_bi = read_u32(&buf, &mut off) as usize;
        let mut bi_keys = Vec::with_capacity(n_bi);
        let mut bi_vals = Vec::with_capacity(n_bi);
        for _ in 0..n_bi {
            bi_keys.push(read_u64(&buf, &mut off));
            bi_vals.push(read_f32(&buf, &mut off));
        }
        let n_tri = read_u32(&buf, &mut off) as usize;
        let mut tri_keys = Vec::with_capacity(n_tri);
        let mut tri_vals = Vec::with_capacity(n_tri);
        for _ in 0..n_tri {
            tri_keys.push(read_u64(&buf, &mut off));
            tri_vals.push(read_f32(&buf, &mut off));
        }
        if bi_keys.is_empty() {
            return Err(error::model("ctx ngram 的 bigram 表为空，需要重训"));
        }
        let unk = L016 + (1.0 / uni_total.max(1.0)).ln();
        Ok(Self {
            vocab_size,
            uni_total,
            uni_keys,
            uni_vals,
            bi_keys,
            bi_vals,
            tri_keys,
            tri_vals,
            latin_ids: latin_ids.to_vec(),
            unk,
            en_prior: unk + en_lift,
        })
    }

    pub fn vocab_size(&self) -> i32 {
        self.vocab_size
    }

    pub fn uni_total(&self) -> f32 {
        self.uni_total
    }

    /// 返回 (上下文分, 命中分支)。
    pub fn score(&self, hist: &[i32], k: i32) -> (f32, Branch) {
        if k >= self.vocab_size || k < 0 {
            return (self.unk, Branch::Unk);
        }
        let n = hist.len();
        let a = if n >= 2 { hist[n - 2] } else { 0 };
        let b = if n >= 1 { hist[n - 1] } else { 0 };
        let tri_key = ((a as u64) << 42) | ((b as u64) << 21) | (k as u64);
        if let Some(v) = lookup_u64(&self.tri_keys, &self.tri_vals, tri_key) {
            return (v, Branch::Tri);
        }
        let bi_key = ((b as u64) << 32) | (k as u64);
        if let Some(v) = lookup_u64(&self.bi_keys, &self.bi_vals, bi_key) {
            return (v + L04, Branch::Bi);
        }
        if let Some(v) = lookup_u32(&self.uni_keys, &self.uni_vals, k as u32) {
            return (v + L016, Branch::Uni);
        }
        if self.latin_ids.binary_search(&k).is_ok() {
            return (self.en_prior, Branch::En);
        }
        (self.unk, Branch::Unk)
    }
}
