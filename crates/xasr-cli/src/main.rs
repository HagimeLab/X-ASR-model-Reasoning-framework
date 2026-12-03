use anyhow::{bail, Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use xasr_core::encoder::StreamingEncoder;
use xasr_core::fbank::{FbankConfig, KaldiFbank};
use xasr_core::srt::{to_srt, tokens_to_cues, Token};
use xasr_core::transducer::{model_file, Transducer};
use xasr_core::wav::read_wav_16k_mono;

const FRAME_SEC: f64 = 0.04;

struct Args {
    cmd: String,
    models: PathBuf,
    wav: PathBuf,
    ort: String,
    threads: usize,
    txt: Option<PathBuf>,
    srt: Option<PathBuf>,
    dump_fbank: Option<PathBuf>,
    dump_enc: Option<PathBuf>,
    dump_tokens: Option<PathBuf>,
    limit_seconds: Option<f64>,
    tail_pad: f64,
    ep: String,
    ctx: Option<PathBuf>,
    lam: f32,
    topk: usize,
    blank_bonus: f32,
    chunk_ms: u32,
    quiet: bool,
    profile: Option<String>,
    /// None = 未传（等同 off，且不打印拓扑）；Some("auto"|"off"|"6-11")
    pin: Option<xasr_core::device::PinSpec>,
    /// joiner 会话线程数（默认 1；MLAS 的 B 打包串行、只有计算并行，收益需实测）
    join_threads: usize,
    /// 自适应 joiner 批：发射后下一批 n = clamp(2*(j+1), 1, cap)，全 blank 则翻倍到 cap。
    /// DQL per-tensor scale 会随批内容微变，非严格逐位，采纳前过 L1。
    abatch: bool,
    /// encoder/joiner/decoder 共用环境全局线程池（池大小 = 线程数）。
    /// 避免 track 交错管线里多池交替旋转争核（joiner jt4 在 track 上反而慢的根因假设）。
    env_pool: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: xasr-cli decode --models <dir> --wav <16k mono wav> --ort <onnxruntime.dll> \
[--threads 4] [--txt out.txt] [--srt out.srt] [--dump-fbank f.bin] [--dump-enc f.bin] \
[--dump-tokens f.json] [--limit-seconds 60] [--tail-pad 2.1] [--ep cpu|xnnpack|nnapi|nnapi-nocpu] [--ctx ctx.xng] [--lam 0.05] [--topk 3] [--blank-bonus 0] [--chunk-ms 130] [--quiet] \
[--pin auto|off|<cpus>] [--join-threads 4] [--abatch] [--env-pool]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let cmd = match it.next().as_deref() {
        Some(c @ ("decode" | "stream" | "track")) => c.to_string(),
        _ => usage(),
    };
    let mut models = None;
    let mut wav = None;
    let mut ort = None;
    let mut threads = 4usize;
    let mut txt = None;
    let mut srt = None;
    let mut dump_fbank = None;
    let mut dump_enc = None;
    let mut dump_tokens = None;
    let mut limit_seconds = None;
    let mut tail_pad = 0.0f64;
    let mut ep = String::from("cpu");
    let mut ctx = None;
    let mut lam = 0.0f32;
    let mut topk = 3usize;
    let mut blank_bonus = 0.0f32;
    let mut chunk_ms = 130u32;
    let mut quiet = false;
    let mut profile = None;
    let mut pin = None;
    let mut join_threads = 1usize;
    let mut abatch = false;
    let mut env_pool = false;
    while let Some(a) = it.next() {
        let val = |it: &mut std::iter::Skip<std::env::Args>| it.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--models" => models = Some(PathBuf::from(val(&mut it))),
            "--wav" => wav = Some(PathBuf::from(val(&mut it))),
            "--ort" => ort = Some(val(&mut it)),
            "--threads" => {
                let s = val(&mut it);
                threads = if s.eq_ignore_ascii_case("auto") {
                    0
                } else {
                    s.parse().unwrap_or(4)
                };
            }
            "--txt" => txt = Some(PathBuf::from(val(&mut it))),
            "--srt" => srt = Some(PathBuf::from(val(&mut it))),
            "--dump-fbank" => dump_fbank = Some(PathBuf::from(val(&mut it))),
            "--dump-enc" => dump_enc = Some(PathBuf::from(val(&mut it))),
            "--dump-tokens" => dump_tokens = Some(PathBuf::from(val(&mut it))),
            "--limit-seconds" => limit_seconds = val(&mut it).parse().ok(),
            "--tail-pad" => tail_pad = val(&mut it).parse().unwrap_or(0.0),
            "--ep" => ep = val(&mut it),
            "--ctx" => ctx = Some(PathBuf::from(val(&mut it))),
            "--lam" => lam = val(&mut it).parse().unwrap_or(0.0),
            "--topk" => topk = val(&mut it).parse().unwrap_or(3),
            "--blank-bonus" => blank_bonus = val(&mut it).parse().unwrap_or(0.0),
            "--chunk-ms" => chunk_ms = val(&mut it).parse().unwrap_or(130),
            "--quiet" => quiet = true,
            "--profile" => profile = Some(val(&mut it)),
            "--pin" => {
                let s = val(&mut it);
                match xasr_core::device::PinSpec::parse(&s) {
                    Ok(p) => pin = Some(p),
                    Err(e) => {
                        eprintln!("{e}");
                        usage();
                    }
                }
            }
            "--join-threads" => join_threads = val(&mut it).parse().unwrap_or(1).max(1),
            "--abatch" => abatch = true,
            "--env-pool" => env_pool = true,
            other => {
                eprintln!("未知参数: {other}");
                usage()
            }
        }
    }
    Args {
        cmd,
        models: models.unwrap_or_else(|| usage()),
        wav: wav.unwrap_or_else(|| usage()),
        ort: ort.unwrap_or_else(|| usage()),
        threads,
        txt,
        srt,
        dump_fbank,
        dump_enc,
        dump_tokens,
        limit_seconds,
        tail_pad,
        ep,
        ctx,
        lam,
        topk,
        blank_bonus,
        chunk_ms,
        quiet,
        profile,
        pin,
        join_threads,
        abatch,
        env_pool,
    }
}

fn write_bin(path: &Path, magic: &[u8; 4], frames: usize, dim: usize, data: &[f32]) -> Result<()> {
    let mut f =
        std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    f.write_all(magic)?;
    f.write_all(&(frames as u32).to_le_bytes())?;
    f.write_all(&(dim as u32).to_le_bytes())?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)?;
    Ok(())
}

fn peak_rss_mb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(v) = line.strip_prefix("VmHWM:") {
            let kb: u64 = v.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

fn main() -> Result<()> {
    let args = parse_args();
    if args.threads == 0 {
        eprintln!(
            "threads: auto -> {} (online cores = {})",
            xasr_core::device::auto_threads(),
            xasr_core::device::online_cores()
        );
    }
    let t0 = Instant::now();

    let env = {
        let eb = ort::init_from(&args.ort)
            .map_err(|e| anyhow::anyhow!("加载 ORT 失败 {}: {e}", args.ort))?;
        let eb = if args.env_pool {
            let threads_eff = if args.threads == 0 {
                xasr_core::device::auto_threads()
            } else {
                args.threads
            };
            let gtp = ort::environment::GlobalThreadPoolOptions::default()
                .with_intra_threads(threads_eff)
                .map_err(|e| anyhow::anyhow!("全局线程池配置失败: {e}"))?;
            // 自旋保持 ORT 默认（开）：共享池内 encoder/joiner 相位交替，
            // 热线程直接复用，无双池争核；关自旋会拖慢 encoder 的细粒度并行段（实测 +8%）。
            eb.with_global_thread_pool(gtp)
        } else {
            eb
        };
        eb.build()
            .map_err(|e| anyhow::anyhow!("ORT 初始化失败: {e}"))?
    };

    let enc_path = model_file(&args.models, "encoder", &["int8"])?;
    let dec_path = model_file(&args.models, "decoder", &[])?;
    let join_path = model_file(&args.models, "joiner", &["int8"])?;
    let tokens_path = args.models.join("tokens.txt");
    if !tokens_path.exists() {
        bail!("缺 tokens.txt: {}", tokens_path.display());
    }

    // 大核亲和：Encoder 档要在建 encoder 会话之前钉住调用线程（ORT 工作线程继承亲和），
    // 建完即恢复；Self 档/Encoder 档之后再钉一次调用线程，让 fbank/decoder/joiner
    // （都跑在调用线程上）落在大核。详见 device.rs 模块注释。
    let threads_eff = if args.threads == 0 {
        xasr_core::device::auto_threads()
    } else {
        args.threads
    };
    let pin_plan = match &args.pin {
        None => xasr_core::device::PinPlan::None,
        Some(spec) => {
            let topo = xasr_core::device::topology();
            let plan = xasr_core::device::pin_plan(spec, threads_eff, &topo);
            eprintln!("cpu         {topo}");
            eprintln!("pin         {plan:?}");
            plan
        }
    };
    let _enc_pin_guard = match &pin_plan {
        xasr_core::device::PinPlan::Encoder(cpus) => Some(
            xasr_core::device::pin_current_to(cpus)
                .with_context(|| format!("钉线程到 {cpus:?} 失败"))?,
        ),
        _ => None,
    };

    let ep_kind = match args.ep.as_str() {
        "cpu" => xasr_core::encoder::EpKind::Cpu,
        "xnnpack" => xasr_core::encoder::EpKind::Xnnpack,
        "nnapi" => xasr_core::encoder::EpKind::Nnapi,
        "nnapi-nocpu" => xasr_core::encoder::EpKind::NnapiNoCpu,
        other => bail!("未知 --ep: {other}"),
    };
    let enc_session = match (&args.profile, args.cmd.as_str()) {
        (Some(p), "decode") => xasr_core::encoder::open_session_profiled(
            &env,
            enc_path.to_str().unwrap(),
            args.threads,
            p,
        )?,
        (Some(_), _) => bail!("--profile 只支持 decode 子命令"),
        _ => {
            if args.env_pool {
                xasr_core::encoder::open_session_ep_pool(
                    &env,
                    enc_path.to_str().unwrap(),
                    args.threads,
                    ep_kind,
                    true,
                )?
            } else {
                xasr_core::encoder::open_session_ep(
                    &env,
                    enc_path.to_str().unwrap(),
                    args.threads,
                    ep_kind,
                )?
            }
        }
    };
    let dec_session = if args.env_pool {
        xasr_core::encoder::open_session_ep_pool(
            &env,
            dec_path.to_str().unwrap(),
            1,
            ep_kind,
            true,
        )?
    } else {
        xasr_core::encoder::open_session_ep(&env, dec_path.to_str().unwrap(), 1, ep_kind)?
    };
    let join_session = if args.env_pool {
        xasr_core::encoder::open_session_ep_pool(
            &env,
            join_path.to_str().unwrap(),
            args.join_threads,
            ep_kind,
            true,
        )?
    } else {
        xasr_core::encoder::open_session_ep(
            &env,
            join_path.to_str().unwrap(),
            args.join_threads,
            ep_kind,
        )?
    };
    // encoder 会话已建好，ORT 工作线程亲和已继承，恢复调用线程原亲和。
    drop(_enc_pin_guard);
    let _self_pin_guard = match pin_plan.cpus() {
        Some(cpus) => Some(
            xasr_core::device::pin_current_to(cpus)
                .with_context(|| format!("钉调用线程到 {cpus:?} 失败"))?,
        ),
        None => None,
    };
    if args.pin.is_some() {
        let mut threads = xasr_core::device::thread_affinity_summary();
        threads.sort();
        for (name, cpus) in threads {
            eprintln!("thread      {name:<24} cpus={cpus:?}");
        }
    }
    let mut encoder = StreamingEncoder::new(enc_session)?;
    let mut transducer = Transducer::new(dec_session, join_session, tokens_path.to_str().unwrap())?;
    if args.abatch {
        transducer.set_adaptive_batch(true);
    }
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if args.cmd == "stream" {
        let audio = read_wav_16k_mono(args.wav.to_str().unwrap())?;
        let mut samples = audio.samples;
        if let Some(limit) = args.limit_seconds {
            let n = (limit * 16000.0) as usize;
            if samples.len() > n {
                samples.truncate(n);
            }
        }
        let audio_sec = samples.len() as f64 / 16000.0;
        let chunk = (args.chunk_ms as usize * 16).max(160);
        let mut sess = xasr_core::stream::StreamSession::new(encoder, transducer)?;
        let t1 = Instant::now();
        let mut last = String::new();
        let mut updates = 0usize;
        let mut pos = 0usize;
        while pos < samples.len() {
            let end = (pos + chunk).min(samples.len());
            let text = sess.feed(&samples[pos..end])?;
            if text != last {
                updates += 1;
                last = text;
            }
            pos = end;
        }
        let final_text = sess.finish()?;
        let stream_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(p) = &args.txt {
            std::fs::write(p, &final_text).with_context(|| format!("write {}", p.display()))?;
        }
        if !args.quiet {
            println!("cmd         stream (chunk {} ms)", args.chunk_ms);
            println!("models      {}", args.models.display());
            println!("audio       {:.2}s", audio_sec);
            println!(
                "timing      load={:.0}ms stream={:.0}ms total={:.0}ms",
                load_ms, stream_ms, total_ms
            );
            println!("rtf         stream={:.3}", (stream_ms / 1000.0) / audio_sec);
            println!("updates     {}", updates);
            println!("tokens      {}", sess.all_tokens().len());
            println!("text        {final_text}");
        }
        return Ok(());
    }

    if args.cmd == "track" {
        // 与 GIme TrackBuilder 完全同路径：StreamSession::build_track_cb
        let audio = read_wav_16k_mono(args.wav.to_str().unwrap())?;
        let mut samples = audio.samples;
        if let Some(limit) = args.limit_seconds {
            let n = (limit * 16000.0) as usize;
            if samples.len() > n {
                samples.truncate(n);
            }
        }
        let audio_sec = samples.len() as f64 / 16000.0;
        if args.tail_pad > 0.0 {
            samples.resize(samples.len() + (args.tail_pad * 16000.0) as usize, 0.0);
        }
        let mut sess = xasr_core::stream::StreamSession::new(encoder, transducer)?;
        let t1 = Instant::now();
        let segs = sess.build_track_cb(&samples, 18, |_, _| true)?;
        let track_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut json = String::from("[");
        for (i, (s0, s1, t)) in segs.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!(
                "{{\"s\":{:.2},\"e\":{:.2},\"t\":{}}}",
                s0,
                s1,
                serde_json::json!(t)
            ));
        }
        json.push(']');
        if let Some(p) = &args.txt {
            std::fs::write(p, &json).with_context(|| format!("write {}", p.display()))?;
        }
        if !args.quiet {
            println!("cmd         track (build_track_cb, max_chars=18)");
            println!("audio       {:.2}s", audio_sec);
            println!(
                "timing      load={:.0}ms track={:.0}ms total={:.0}ms",
                load_ms, track_ms, total_ms
            );
            println!("rtf         track={:.3}", (track_ms / 1000.0) / audio_sec);
            println!("segs        {}", segs.len());
            if let Some((s0, s1, t)) = segs.last() {
                println!("tail        [{s0:.2}-{s1:.2}] {t}");
            }
        }
        return Ok(());
    }

    let audio = read_wav_16k_mono(args.wav.to_str().unwrap())?;
    let mut samples = audio.samples;
    if let Some(limit) = args.limit_seconds {
        let n = (limit * 16000.0) as usize;
        if samples.len() > n {
            samples.truncate(n);
        }
    }
    let audio_sec = samples.len() as f64 / 16000.0;
    if args.tail_pad > 0.0 {
        samples.resize(samples.len() + (args.tail_pad * 16000.0) as usize, 0.0);
    }

    let t1 = Instant::now();
    let fbank = KaldiFbank::new(FbankConfig::default());
    let (n_frames, feat) = fbank.compute(&samples);
    let fbank_ms = t1.elapsed().as_secs_f64() * 1000.0;
    if let Some(p) = &args.dump_fbank {
        write_bin(p, b"XFB1", n_frames, 80, &feat)?;
    }

    let t2 = Instant::now();
    let (enc_frames, enc) = encoder.encode(n_frames, &feat)?;
    let enc_ms = t2.elapsed().as_secs_f64() * 1000.0;
    if let Some(p) = &args.dump_enc {
        write_bin(p, b"XEN1", enc_frames, encoder.enc_dim(), &enc)?;
    }

    let ctx_model = match (&args.ctx, args.lam > 0.0) {
        (Some(p), true) => Some(
            xasr_core::ctx::CtxNgram::load(p, &transducer.latin_ids(), 0.0)
                .with_context(|| format!("load ctx {}", p.display()))?,
        ),
        _ => None,
    };
    let t3 = Instant::now();
    let ids = transducer.greedy(
        &enc,
        enc_frames,
        encoder.enc_dim(),
        ctx_model.as_ref(),
        args.lam,
        args.topk,
        args.blank_bonus,
    )?;
    let decode_ms = t3.elapsed().as_secs_f64() * 1000.0;

    if args.profile.is_some() {
        let f = encoder.end_profiling()?;
        println!("profile     {f}");
    }

    let text = transducer
        .tokens
        .ids_to_text(&ids.iter().map(|t| t.id).collect::<Vec<_>>());
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(p) = &args.txt {
        std::fs::write(p, &text).with_context(|| format!("write {}", p.display()))?;
    }
    if let Some(p) = &args.dump_tokens {
        let payload = serde_json::json!({
            "ids": ids.iter().map(|t| t.id).collect::<Vec<_>>(),
            "frames": ids.iter().map(|t| t.frame).collect::<Vec<_>>(),
            "text": text,
            "enc_frames": enc_frames,
            "fbank_frames": n_frames,
        });
        std::fs::write(p, serde_json::to_vec_pretty(&payload)?)
            .with_context(|| format!("write {}", p.display()))?;
    }

    let mut tokens = Vec::with_capacity(ids.len());
    for (i, t) in ids.iter().enumerate() {
        let start = t.frame as f64 * FRAME_SEC;
        let end = ids
            .get(i + 1)
            .map(|n| n.frame as f64 * FRAME_SEC)
            .unwrap_or(start + 0.4)
            .max(start + 0.08);
        if let Some(p) = transducer.tokens.piece(t.id) {
            tokens.push(Token {
                text: p.replace('\u{2581}', " "),
                start,
                end,
            });
        }
    }
    let cues = tokens_to_cues(&tokens);
    let mut cues = cues;
    for c in &mut cues {
        c.end = c.end.min(audio_sec);
        if c.end <= c.start {
            c.start = (c.end - 0.30).max(0.0);
        }
    }
    cues.retain(|c| c.end > c.start);
    if let Some(p) = &args.srt {
        std::fs::write(p, to_srt(&cues)).with_context(|| format!("write {}", p.display()))?;
    }

    if !args.quiet {
        println!("models      {}", args.models.display());
        println!("ep          {}", args.ep);
        if let Some(p) = &args.ctx {
            println!(
                "ctx         {} (lam={} topk={})",
                p.display(),
                args.lam,
                args.topk
            );
        }
        println!(
            "audio       {:.2}s  fbank_frames={}  enc_frames={}",
            audio_sec, n_frames, enc_frames
        );
        println!(
            "timing      load={:.0}ms fbank={:.0}ms encode={:.0}ms decode={:.0}ms total={:.0}ms",
            load_ms, fbank_ms, enc_ms, decode_ms, total_ms
        );
        println!(
            "rtf         enc={:.3} total={:.3}",
            (enc_ms / 1000.0) / audio_sec,
            (total_ms / 1000.0) / audio_sec
        );
        println!("tokens      {}", ids.len());
        println!("text        {text}");
        if let Some(mb) = peak_rss_mb() {
            println!("rss         {mb} MB (peak)");
        }
        if let Some(p) = &args.srt {
            println!("srt         {} cues -> {}", cues.len(), p.display());
        }
    }
    Ok(())
}
