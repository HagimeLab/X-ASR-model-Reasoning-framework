use anyhow::{bail, Result};

#[derive(Debug, Clone)]
pub struct Token {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone)]
pub struct Cue {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

fn is_cjk(c: char) -> bool {
    let o = c as u32;
    (0x4E00..=0x9FFF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
        || (0x3040..=0x30FF).contains(&o)
        || (0xFF01..=0xFF60).contains(&o)
}

fn is_break_punct(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '!' | '?' | '；' | ';' | '…')
}

fn is_soft_punct(c: char) -> bool {
    matches!(c, '，' | ',' | '、' | '：' | ':')
}

/// 把逐 token 结果切成字幕行：标点优先断句，兜底按 6s / 22 字上限硬切。
pub fn tokens_to_cues(tokens: &[Token]) -> Vec<Cue> {
    const MAX_SEC: f64 = 6.0;
    const MAX_CHARS: usize = 22;
    let mut cues = Vec::new();
    let mut current: Vec<&Token> = Vec::new();
    let mut chars = 0usize;

    let flush = |current: &mut Vec<&Token>, chars: &mut usize, cues: &mut Vec<Cue>| {
        if current.is_empty() {
            return;
        }
        let start = current[0].start;
        let end = current.last().map(|t| t.end).unwrap_or(start);
        let text: String = current.iter().map(|t| t.text.as_str()).collect();
        let text = normalize_text(&text);
        if !text.is_empty() {
            cues.push(Cue { start, end, text });
        }
        current.clear();
        *chars = 0;
    };

    for tok in tokens {
        if current.is_empty() && tok.text.trim().is_empty() {
            continue;
        }
        current.push(tok);
        chars += tok.text.chars().filter(|c| !c.is_whitespace()).count();
        let last = tok.text.chars().last().unwrap_or(' ');
        let span = tok.end - current[0].start;
        if is_break_punct(last)
            || (is_soft_punct(last) && chars >= 12)
            || span >= MAX_SEC
            || chars >= MAX_CHARS
        {
            flush(&mut current, &mut chars, &mut cues);
        }
    }
    flush(&mut current, &mut chars, &mut cues);

    // 去掉首尾标点、合并空行；连续两条之间不留重叠
    let mut out: Vec<Cue> = cues
        .into_iter()
        .map(|mut c| {
            c.text = c
                .text
                .trim_matches(|ch: char| is_break_punct(ch) || is_soft_punct(ch))
                .trim()
                .to_string();
            c
        })
        .filter(|c| !c.text.is_empty())
        .collect();
    for i in 0..out.len().saturating_sub(1) {
        if out[i].end > out[i + 1].start {
            let mid = (out[i].end + out[i + 1].start) / 2.0;
            out[i].end = mid;
            out[i + 1].start = mid;
        }
    }
    out
}

fn normalize_text(s: &str) -> String {
    let mut out = s.replace('\u{2581}', " ");
    for _ in 0..3 {
        out = strip_cjk_spaces(&out);
    }
    out.trim().to_string()
}

fn strip_cjk_spaces(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in chars.iter().enumerate() {
        out.push(c);
        if c == ' ' {
            let prev = i.checked_sub(1).and_then(|j| chars.get(j)).copied();
            let next = chars.get(i + 1).copied();
            if let (Some(p), Some(n)) = (prev, next) {
                if is_cjk(p) && is_cjk(n) {
                    out.pop();
                }
            }
        }
    }
    out
}

fn fmt_time(t: f64) -> String {
    let total_ms = (t.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let m = (total_s / 60) % 60;
    let h = total_s / 3600;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

pub fn to_srt(cues: &[Cue]) -> String {
    let mut out = String::new();
    for (i, c) in cues.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            fmt_time(c.start),
            fmt_time(c.end),
            c.text
        ));
    }
    out
}

pub fn validate(cues: &[Cue]) -> Result<()> {
    for c in cues {
        if c.end <= c.start {
            bail!("SRT 时间非法: {c:?}");
        }
    }
    Ok(())
}
