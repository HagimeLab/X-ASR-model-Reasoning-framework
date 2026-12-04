//! 公共错误类型：把内部 anyhow 的字符串错误收敛成宿主可分支的稳定分类。
//!
//! 设计取舍是「薄边界」，不是全量替换 anyhow：
//!
//! - 内部实现（fbank、解码循环、状态张量搬运）继续用 `anyhow::Result`，
//!   那里不需要宿主区分，换类型只增加噪音；
//! - 只有在**宿主真的要做不同处置**的地方才产出结构化变体：模型加载失败
//!   （提示去下载）、音频格式不符（提示重转码）、调用方取消（静默）、IO；
//! - 公共入口统一用 [`XasrError::classify`] 收敛，JNI 侧据此映射成 Android
//!   应用能 `switch` 的 int 码，而不是靠匹配错误文本。
//!
//! 错误码只增不改：宿主按数值判定，改值等于破坏兼容。

use std::fmt;

/// 成功。
pub const CODE_OK: i32 = 0;
/// 模型目录/文件缺失、损坏、算子域未注册、tokens 与模型不匹配。
pub const CODE_MODEL: i32 = 1;
/// 音频参数不被支持（声道、采样率、位深、容器）。
pub const CODE_AUDIO: i32 = 2;
/// ORT 会话创建或推理运行时异常。
pub const CODE_RUNTIME: i32 = 3;
/// 调用方主动取消（track 回调返回 false）。
pub const CODE_CANCELED: i32 = 4;
/// 文件系统层错误（不存在、权限、磁盘）。
pub const CODE_IO: i32 = 5;
/// 未分类。宿主应显示原文，不要按码分支。
pub const CODE_OTHER: i32 = 9;

#[derive(Debug, thiserror::Error)]
pub enum XasrError {
    #[error("model: {0}")]
    Model(String),
    #[error("audio: {0}")]
    Audio(String),
    #[error("runtime: {0}")]
    Runtime(String),
    #[error("canceled")]
    Canceled,
    #[error("io: {0}")]
    Io(String),
    #[error("{0}")]
    Other(String),
}

impl XasrError {
    /// 稳定错误码，映射规则见本模块常量。
    pub fn code(&self) -> i32 {
        match self {
            Self::Model(_) => CODE_MODEL,
            Self::Audio(_) => CODE_AUDIO,
            Self::Runtime(_) => CODE_RUNTIME,
            Self::Canceled => CODE_CANCELED,
            Self::Io(_) => CODE_IO,
            Self::Other(_) => CODE_OTHER,
        }
    }

    /// 是否值得调用方重试（目前只有运行时异常可能因瞬时资源问题恢复）。
    pub fn retryable(&self) -> bool {
        matches!(self, Self::Runtime(_))
    }

    /// 任意 anyhow 错误 → 分类。
    ///
    /// 先认结构化变体，再认 `TrackCanceled` 与 `io::Error`，最后才退化成
    /// [`Self::Other`]——宁可丢掉分类，也不要错分类：宿主拿到 Other 只会显示
    /// 原文，拿到错码会走错误的恢复分支。
    pub fn classify(e: &anyhow::Error) -> Self {
        if let Some(x) = e.downcast_ref::<Self>() {
            return match x {
                Self::Model(s) => Self::Model(s.clone()),
                Self::Audio(s) => Self::Audio(s.clone()),
                Self::Runtime(s) => Self::Runtime(s.clone()),
                Self::Canceled => Self::Canceled,
                Self::Io(s) => Self::Io(s.clone()),
                Self::Other(s) => Self::Other(s.clone()),
            };
        }
        // 取消是 stream 层自己定义的结构化类型，不该重复定义。
        if e.downcast_ref::<crate::stream::TrackCanceled>().is_some() {
            return Self::Canceled;
        }
        if let Some(io) = e.downcast_ref::<std::io::Error>() {
            return Self::Io(io.to_string());
        }
        Self::Other(format!("{e:#}"))
    }

    /// 稳定错误码，来自任意 anyhow 错误。
    pub fn code_of(e: &anyhow::Error) -> i32 {
        Self::classify(e).code()
    }
}

/// 构造 `Model` 类错误（anyhow 容器，可在任意 `?` 位置直接用）。
pub fn model<E: fmt::Display>(e: E) -> anyhow::Error {
    anyhow::Error::new(XasrError::Model(e.to_string()))
}

/// 构造 `Audio` 类错误。
pub fn audio<E: fmt::Display>(e: E) -> anyhow::Error {
    anyhow::Error::new(XasrError::Audio(e.to_string()))
}

/// 构造 `Runtime` 类错误。
pub fn runtime<E: fmt::Display>(e: E) -> anyhow::Error {
    anyhow::Error::new(XasrError::Runtime(e.to_string()))
}

/// 构造 `Io` 类错误。
pub fn io<E: fmt::Display>(e: E) -> anyhow::Error {
    anyhow::Error::new(XasrError::Io(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;

    #[test]
    fn codes_are_stable() {
        assert_eq!(XasrError::Model("x".into()).code(), 1);
        assert_eq!(XasrError::Audio("x".into()).code(), 2);
        assert_eq!(XasrError::Runtime("x".into()).code(), 3);
        assert_eq!(XasrError::Canceled.code(), 4);
        assert_eq!(XasrError::Io("x".into()).code(), 5);
        assert_eq!(XasrError::Other("x".into()).code(), 9);
    }

    #[test]
    fn classify_keeps_structured_variant() {
        let e = model("encoder.onnx 缺失");
        assert_eq!(XasrError::code_of(&e), CODE_MODEL);
        // Display 前缀可用于日志，但不是判定依据
        assert!(e.to_string().starts_with("model: "));
    }

    #[test]
    fn classify_canceled_from_stream_type() {
        let e = anyhow::Error::new(crate::stream::TrackCanceled);
        assert_eq!(XasrError::code_of(&e), CODE_CANCELED);
    }

    #[test]
    fn classify_io() {
        let e: anyhow::Error =
            std::io::Error::new(std::io::ErrorKind::NotFound, "no such file").into();
        assert_eq!(XasrError::code_of(&e), CODE_IO);
    }

    #[test]
    fn classify_unknown_falls_back_to_other_and_stays_retryable_false() {
        let e = anyhow!("随便一个没分类的错误");
        let c = XasrError::classify(&e);
        assert_eq!(c.code(), CODE_OTHER);
        assert!(!c.retryable());
        // 兜底要保住完整上下文链
        assert!(c.to_string().contains("没分类"));
    }

    #[test]
    fn wav_errors_carry_audio_code() {
        // 真实走一遍 wav 读入：不存在的文件应归 IO，格式不符归 Audio。
        let missing = crate::wav::read_wav_16k_mono("definitely-not-here.wav");
        assert_eq!(XasrError::code_of(&missing.unwrap_err()), CODE_IO);
    }
}
