use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use xasr_core::encoder::{open_session_ep, EpKind, StreamingEncoder};
use xasr_core::stream::{StreamSession, TrackCanceled};
use xasr_core::transducer::{model_file, Transducer};
use xasr_core::wav::read_wav_16k_mono;

/// 临时验证：build_track_cb 的取消回调能否在截止时间后立刻停下。
fn main() -> Result<()> {
    let mut it = std::env::args().skip(1);
    let mut models = None;
    let mut wav = None;
    let mut ort = None;
    let mut threads = 4usize;
    let mut cancel_ms = 3000u64;
    while let Some(a) = it.next() {
        let mut v = || it.next().unwrap_or_default();
        match a.as_str() {
            "--models" => models = Some(v()),
            "--wav" => wav = Some(v()),
            "--ort" => ort = Some(v()),
            "--threads" => threads = v().parse().unwrap_or(4),
            "--cancel-ms" => cancel_ms = v().parse().unwrap_or(3000),
            other => bail!("unknown arg {other}"),
        }
    }
    let models = models.context("--models")?;
    let wav = wav.context("--wav")?;
    let ort = ort.context("--ort")?;

    let env = ort::init_from(&ort)
        .map_err(|e| anyhow::anyhow!("load ORT: {e}"))?
        .build()
        .map_err(|e| anyhow::anyhow!("init ORT: {e}"))?;
    let enc = model_file(std::path::Path::new(&models), "encoder", &["int8"])?;
    let dec = model_file(std::path::Path::new(&models), "decoder", &[])?;
    let join = model_file(std::path::Path::new(&models), "joiner", &["int8"])?;
    let tokens = std::path::Path::new(&models).join("tokens.txt");

    let enc_session = open_session_ep(&env, enc.to_str().unwrap(), threads, EpKind::Cpu)?;
    let dec_session = open_session_ep(&env, dec.to_str().unwrap(), 1, EpKind::Cpu)?;
    let join_session = open_session_ep(&env, join.to_str().unwrap(), 1, EpKind::Cpu)?;
    let encoder = StreamingEncoder::new(enc_session)?;
    let transducer = Transducer::new(dec_session, join_session, tokens.to_str().unwrap())?;
    let mut sess = StreamSession::new(encoder, transducer)?;

    let audio = read_wav_16k_mono(&wav)?;
    let t = Instant::now();
    let deadline = Duration::from_millis(cancel_ms);
    let res = sess.build_track_cb(&audio.samples, 18, |done, total| {
        if t.elapsed() >= deadline {
            println!(
                "callback cancel at done={done}/{total} elapsed={}ms",
                t.elapsed().as_millis()
            );
            false
        } else {
            true
        }
    });
    match res {
        Ok(v) => println!(
            "NOT-CANCELED segs={} elapsed={}ms",
            v.len(),
            t.elapsed().as_millis()
        ),
        Err(e) if e.downcast_ref::<TrackCanceled>().is_some() => {
            println!(
                "CANCELED elapsed={}ms limit={}ms",
                t.elapsed().as_millis(),
                cancel_ms
            )
        }
        Err(e) => return Err(e),
    }
    Ok(())
}
