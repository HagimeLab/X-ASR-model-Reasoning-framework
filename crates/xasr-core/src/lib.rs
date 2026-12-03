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
