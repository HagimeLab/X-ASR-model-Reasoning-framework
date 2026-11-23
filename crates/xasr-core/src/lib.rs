// fbank 的循环下标刻意与 kaldi 参考实现同构（逐位对齐优先于写法）：
// 改成迭代器会改变浮点累加顺序。接口参数多也保持与参考函数签名一致。
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod ctx;
pub mod device;
pub mod encoder;
pub mod fbank;
pub mod srt;
pub mod stream;
pub mod transducer;
pub mod wav;

pub use xasr_kernels::xasr_op_domain;

// 兼容旧路径（`xasr_core::swoosh::…` / `xasr_core::qgemm::…`），
// 让 examples 与下游 JNI 无需一次性改 import。
#[cfg(feature = "ewchain")]
pub use xasr_kernels::ewchain;
#[cfg(feature = "layout")]
pub use xasr_kernels::layout;
#[cfg(feature = "qgemm")]
pub use xasr_kernels::qgemm;
#[cfg(feature = "swoosh")]
pub use xasr_kernels::swoosh;
