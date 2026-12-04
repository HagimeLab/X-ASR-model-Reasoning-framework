//! 错误分类回归：每个码至少一条真实路径打穿。
//!
//! cargo run -p xasr-cli --example err_codes -- \
//!   --ort <onnxruntime.dll> --models <模型目录> --wav60 <60s wav> --work <素材目录>
//!
//! 退出码 0 = 全部符合预期，1 = 有偏差（打印明细）。

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::Duration;

use xasr_core::encoder::{open_session_ep, EpKind, StreamingEncoder};
use xasr_core::error::XasrError;
use xasr_core::stream::StreamSession;
use xasr_core::transducer::{model_file, Transducer};
use xasr_core::wav::read_wav_16k_mono;

struct Case {
    name: &'static str,
    want: i32,
    got: i32,
    detail: String,
}

fn run(name: &'static str, want: i32, r: anyhow::Result<()>) -> Case {
    match r {
        Ok(_) => Case {
            name,
            want,
            got: -1,
            detail: "意外成功".into(),
        },
        Err(e) => Case {
            name,
            want,
            got: XasrError::code_of(&e),
            detail: format!("{e}"),
        },
    }
}

fn main() -> Result<()> {
    let mut it = std::env::args().skip(1);
    let mut ort = None;
    let mut models = None;
    let mut wav60 = None;
    let mut work = None;
    while let Some(a) = it.next() {
        let mut v = || it.next().unwrap_or_default();
        match a.as_str() {
            "--ort" => ort = Some(v()),
            "--models" => models = Some(v()),
            "--wav60" => wav60 = Some(v()),
            "--work" => work = Some(v()),
            other => anyhow::bail!("unknown arg {other}"),
        }
    }
    let ort = ort.context("--ort")?;
    let models = PathBuf::from(models.context("--models")?);
    let wav60 = wav60.context("--wav60")?;
    let work = PathBuf::from(work.context("--work")?);

    let env = ort::init_from(&ort)
        .map_err(|e| anyhow::anyhow!("load ORT: {e}"))?
        .build()
        .map_err(|e| anyhow::anyhow!("init ORT: {e}"))?;

    let enc = model_file(&models, "encoder", &["int8"])?;
    let dec = model_file(&models, "decoder", &[])?;
    let join = model_file(&models, "joiner", &["int8"])?;
    let tokens = models.join("tokens.txt");

    let mut cases = Vec::new();

    // ── 音频 ──────────────────────────────────────────────
    cases.push(run(
        "wav 不存在",
        5,
        read_wav_16k_mono(work.join("nope.wav").to_str().unwrap()).map(|_| ()),
    ));
    cases.push(run(
        "wav 48kHz",
        2,
        read_wav_16k_mono(work.join("_48k.wav").to_str().unwrap()).map(|_| ()),
    ));
    cases.push(run(
        "wav 立体声",
        2,
        read_wav_16k_mono(work.join("_stereo.wav").to_str().unwrap()).map(|_| ()),
    ));
    cases.push(run(
        "wav 8bit",
        2,
        read_wav_16k_mono(work.join("_8bit.wav").to_str().unwrap()).map(|_| ()),
    ));

    // ── 模型 ──────────────────────────────────────────────
    cases.push(run(
        "模型目录不存在",
        1,
        model_file(Path::new("/no/such/dir"), "encoder", &["int8"]).map(|_| ()),
    ));
    cases.push(run(
        "encoder.onnx 缺失",
        1,
        open_session_ep(&env, "/no/such/encoder.onnx", 1, EpKind::Cpu).map(|_| ()),
    ));
    cases.push(run(
        "onnx 损坏",
        1,
        open_session_ep(
            &env,
            work.join("corrupt.onnx").to_str().unwrap(),
            1,
            EpKind::Cpu,
        )
        .map(|_| ()),
    ));
    cases.push(run(
        "tokens 缺失",
        1,
        Transducer::new(
            open_session_ep(&env, dec.to_str().unwrap(), 1, EpKind::Cpu)?,
            open_session_ep(&env, join.to_str().unwrap(), 1, EpKind::Cpu)?,
            "/no/such/tokens.txt",
        )
        .map(|_| ()),
    ));
    cases.push(run(
        "词表不匹配",
        1,
        Transducer::new(
            open_session_ep(&env, dec.to_str().unwrap(), 1, EpKind::Cpu)?,
            open_session_ep(&env, join.to_str().unwrap(), 1, EpKind::Cpu)?,
            work.join("tokens_short.txt").to_str().unwrap(),
        )
        .map(|_| ()),
    ));

    // ── 取消（真实跑一次 track，回调立刻返回 false）────────
    let mut stream = StreamSession::new(
        StreamingEncoder::new(open_session_ep(
            &env,
            enc.to_str().unwrap(),
            2,
            EpKind::Cpu,
        )?)?,
        Transducer::new(
            open_session_ep(&env, dec.to_str().unwrap(), 1, EpKind::Cpu)?,
            open_session_ep(&env, join.to_str().unwrap(), 1, EpKind::Cpu)?,
            tokens.to_str().unwrap(),
        )?,
    )?;
    let audio = read_wav_16k_mono(&wav60)?;
    let t0 = std::time::Instant::now();
    let r = stream.build_track_cb(&audio.samples, 18, |_, _| {
        // 给第一段一点时间再撤，避免在零进度就取消
        t0.elapsed() > Duration::from_millis(200)
    });
    let canceled = r
        .as_ref()
        .err()
        .map(|e| {
            e.downcast_ref::<xasr_core::stream::TrackCanceled>()
                .is_some()
        })
        .unwrap_or(false);
    cases.push(Case {
        name: "用户取消",
        want: 4,
        got: if canceled {
            4
        } else {
            match &r {
                Err(e) => XasrError::code_of(e),
                Ok(_) => -1,
            }
        },
        detail: if canceled {
            "TrackCanceled".into()
        } else {
            "未触发取消".into()
        },
    });

    // ── 报告 ──────────────────────────────────────────────
    println!();
    println!("{:<18} {:>5} {:>5}  {}", "场景", "期望", "实际", "详情");
    println!("{}", "-".repeat(78));
    let mut bad = 0;
    for c in &cases {
        let ok = c.want == c.got;
        if !ok {
            bad += 1;
        }
        let mut detail = c.detail.replace('\n', " ");
        if detail.chars().count() > 44 {
            detail = detail.chars().take(44).collect::<String>() + "…";
        }
        println!(
            "{:<18} {:>5} {:>5}  {} {}",
            c.name,
            c.want,
            c.got,
            if ok { "✅" } else { "❌" },
            detail
        );
    }
    println!("{}", "-".repeat(78));
    println!("{}/{} 通过", cases.len() - bad, cases.len());
    if bad > 0 {
        std::process::exit(1);
    }
    Ok(())
}
