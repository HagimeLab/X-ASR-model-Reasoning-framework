//! JNI 桥：给 GIme 的 `AsrEngine` 调用。
//!
//! Java 侧契约（`com.fan.shuatiku.XasrNative`）：
//! ```java
//! static native long create(String modelDir, String ortLibPath, int threads);
//! static native String feed(long handle, float[] pcm);   // 返回当前整句累积文本
//! static native String finish(long handle);
//! static native void reset(long handle);
//! static native void destroy(long handle);
//! ```
//!
//! 设计要点：
//! - handle 是 `Box::into_raw` 的裸指针，Java 侧必须配对调用 destroy
//! - feed 返回 String，避免每次回调整句拼接
//! - ORT 用 load-dynamic，路径由 Java 传（GIme 的 applicationInfo.nativeLibraryDir）

use jni::objects::JFloatArray;
use jni::objects::{JClass, JObject, JString, JValue};
use jni::sys::{jboolean, jint, jlong, jstring};
use jni::JNIEnv;
use std::sync::Once;

use xasr_core::encoder::{open_session_tuned, EpKind, StreamingEncoder};
use xasr_core::stream::StreamSession;
use xasr_core::transducer::{model_file, Transducer};

static ORT_INIT: Once = Once::new();
static ORT_ENV: once_cell::sync::OnceCell<ort::environment::Environment> =
    once_cell::sync::OnceCell::new();

struct Session {
    sess: StreamSession,
}

/// 初始化 ORT 环境（幂等）。
/// `lib` 可以是绝对路径，也可以是 "libonnxruntime.so" 这样的库名 ——
/// 后者走 dlopen 的 soname 解析，兼容 APK 的 extractNativeLibs=false。
fn ensure_env(lib: &str) -> Result<&'static ort::environment::Environment, String> {
    if let Some(e) = ORT_ENV.get() {
        return Ok(e);
    }
    let mut err: Option<String> = None;
    ORT_INIT.call_once(|| match ort::init_from(lib).map(|b| b.build()) {
        Ok(Ok(e)) => {
            let _ = ORT_ENV.set(e);
        }
        Ok(Err(e)) => err = Some(format!("{e}")),
        Err(e) => err = Some(format!("{e}")),
    });
    if let Some(e) = err {
        return Err(e);
    }
    ORT_ENV.get().ok_or_else(|| "ORT env missing".to_string())
}

fn jstr(env: &mut JNIEnv, s: String) -> jstring {
    match env.new_string(s) {
        Ok(v) => v.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// 初始化 ORT（进程内只做一次）。
#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_initOrt(
    mut env: JNIEnv,
    _class: JClass,
    lib_path: JString,
) -> jstring {
    let path: String = match env.get_string(&lib_path) {
        Ok(v) => v.into(),
        Err(e) => return jstr(&mut env, format!("ERR get_string: {e}")),
    };
    match ensure_env(&path) {
        Ok(_) => jstr(&mut env, "ok".into()),
        Err(e) => jstr(&mut env, format!("ERR {e}")),
    }
}

#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_create(
    mut env: JNIEnv,
    _class: JClass,
    model_dir: JString,
    ort_lib: JString,
    threads: jint,
    batch: jint,
    spin: jboolean,
) -> jlong {
    let dir: String = match env.get_string(&model_dir) {
        Ok(v) => v.into(),
        Err(_) => return 0,
    };
    let lib: String = match env.get_string(&ort_lib) {
        Ok(v) => v.into(),
        Err(_) => return 0,
    };

    let env_ref = match ensure_env(&lib) {
        Ok(e) => e,
        Err(e) => {
            log_err(&format!("ORT init failed: {e}"));
            return 0;
        }
    };

    let dir_path = std::path::Path::new(&dir);
    // threads <= 0 表示自适应：按在线核数/2（3..=6），低端 8 核机落 4。
    let n = if threads <= 0 {
        xasr_core::device::auto_threads()
    } else {
        threads as usize
    };
    let join_batch = batch.clamp(1, 32) as usize;
    let spin_on = spin != 0;
    let result = (|| -> anyhow::Result<Session> {
        let enc = model_file(dir_path, "encoder", &["int8"])?;
        let dec = model_file(dir_path, "decoder", &[])?;
        let join = model_file(dir_path, "joiner", &["int8"])?;
        let tokens = dir_path.join("tokens.txt");
        let enc_s = open_session_tuned(env_ref, enc.to_str().unwrap(), n, EpKind::Cpu, spin_on)?;
        let dec_s = open_session_tuned(env_ref, dec.to_str().unwrap(), 1, EpKind::Cpu, spin_on)?;
        let join_s = open_session_tuned(env_ref, join.to_str().unwrap(), 1, EpKind::Cpu, spin_on)?;
        let encoder = StreamingEncoder::new(enc_s)?;
        let transducer = Transducer::new(dec_s, join_s, tokens.to_str().unwrap())?;
        let mut stream = StreamSession::new(encoder, transducer)?;
        stream.set_joiner_batch(join_batch);
        Ok(Session { sess: stream })
    })();

    match result {
        Ok(s) => Box::into_raw(Box::new(s)) as jlong,
        Err(e) => {
            log_err(&format!("create failed: {e}"));
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_feed(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    pcm: JFloatArray,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, String::new());
    }
    let session = unsafe { &mut *(handle as *mut Session) };

    let len = match env.get_array_length(&pcm) {
        Ok(n) => n as usize,
        Err(_) => return jstr(&mut env, String::new()),
    };
    let mut buf = vec![0.0f32; len];
    if env.get_float_array_region(&pcm, 0, &mut buf).is_err() {
        return jstr(&mut env, String::new());
    }

    match session.sess.feed(&buf) {
        Ok(text) => jstr(&mut env, text),
        Err(e) => {
            log_err(&format!("feed failed: {e}"));
            jstr(&mut env, String::new())
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_finish(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, String::new());
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    match session.sess.finish() {
        Ok(text) => jstr(&mut env, text),
        Err(e) => {
            log_err(&format!("finish failed: {e}"));
            jstr(&mut env, String::new())
        }
    }
}

/// 同上，但每推进约 2 秒音频调用一次 `cb.onProgress(done, total)`（前台进度条用）。
/// 回调返回 false 表示取消，立即停止识别。
#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_buildTrackCb(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    pcm: JFloatArray,
    max_chars: jint,
    cb: JObject,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, "[]".into());
    }
    let len = match env.get_array_length(&pcm) {
        Ok(n) => n as usize,
        Err(_) => return jstr(&mut env, "[]".into()),
    };
    let mut buf = vec![0.0f32; len];
    if env.get_float_array_region(&pcm, 0, &mut buf).is_err() {
        return jstr(&mut env, "[]".into());
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    let n = if max_chars <= 0 {
        18
    } else {
        max_chars as usize
    };
    let cb_ref = env.new_global_ref(&cb).ok();
    let res = session.sess.build_track_cb(&buf, n, |done, total| {
        if let Some(g) = &cb_ref {
            let keep = env
                .call_method(
                    g.as_obj(),
                    "onProgress",
                    "(II)Z",
                    &[JValue::Int(done as jint), JValue::Int(total as jint)],
                )
                .ok()
                .and_then(|v| v.z().ok())
                .unwrap_or(true);
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
                return true;
            }
            keep
        } else {
            true
        }
    });
    match res {
        Ok(segs) => {
            let mut out = String::from("[");
            for (i, (s0, s1, t)) in segs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format!(
                    "{{\"s\":{:.2},\"e\":{:.2},\"t\":\"{}\"}}",
                    s0,
                    s1,
                    json_escape(t)
                ));
            }
            out.push(']');
            jstr(&mut env, out)
        }
        Err(e) => {
            if e.downcast_ref::<xasr_core::stream::TrackCanceled>()
                .is_some()
            {
                return jstr(&mut env, "[]".into());
            }
            log_err(&format!("buildTrackCb failed: {e}"));
            jstr(&mut env, "[]".into())
        }
    }
}

/// 整段批量生成字幕轨（离线用，对应 GIme 的 TrackBuilder）。
/// 返回 JSON: [{"s":秒,"e":秒,"t":文本}, ...]
#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_buildTrack(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    pcm: JFloatArray,
    max_chars: jint,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, "[]".into());
    }
    let len = match env.get_array_length(&pcm) {
        Ok(n) => n as usize,
        Err(_) => return jstr(&mut env, "[]".into()),
    };
    let mut buf = vec![0.0f32; len];
    if env.get_float_array_region(&pcm, 0, &mut buf).is_err() {
        return jstr(&mut env, "[]".into());
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    let n = if max_chars <= 0 {
        18
    } else {
        max_chars as usize
    };
    match session.sess.build_track(&buf, n) {
        Ok(segs) => {
            let mut out = String::from("[");
            for (i, (s0, s1, t)) in segs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format!(
                    "{{\"s\":{:.2},\"e\":{:.2},\"t\":\"{}\"}}",
                    s0,
                    s1,
                    json_escape(t)
                ));
            }
            out.push(']');
            jstr(&mut env, out)
        }
        Err(e) => {
            log_err(&format!("buildTrack failed: {e}"));
            jstr(&mut env, "[]".into())
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push(' '),
            c => o.push(c),
        }
    }
    o
}

/// 字幕换行：只推进当前句起点，保留 encoder/decoder 状态。
#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_cut(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    session.sess.mark_utterance();
}

#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_reset(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    let _ = session.sess.reset();
}

#[no_mangle]
pub extern "system" fn Java_com_fan_shuatiku_XasrNative_destroy(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    unsafe {
        drop(Box::from_raw(handle as *mut Session));
    }
}

fn log_err(msg: &str) {
    let _ = msg;
    #[cfg(target_os = "android")]
    {
        use std::ffi::CString;
        if let Ok(c) = CString::new(msg) {
            extern "C" {
                fn __android_log_write(prio: i32, tag: *const u8, text: *const u8) -> i32;
            }
            static TAG: &[u8] = b"XASR_JNI\0";
            unsafe {
                __android_log_write(6, TAG.as_ptr(), c.as_ptr() as *const u8);
            }
        }
    }
}
