//! com.xasr 自定义算子集合。
//!
//! 这些算子由 `experiments/tools/fuse_*.py` 做图手术后挂进 ONNX encoder，生产路径通过
//! `xasr_core::xasr_op_domain()` 注册。把算子从 `xasr-core` 拆出来，是为了：
//!
//! 1. 生产二进制可以按 feature 裁剪——没有对应算子的模型不需要链接该核；
//! 2. 实验性内核（QGemm/EwChain）不再混在核心推理链路里；
//! 3. 算子只依赖 `ort`，不反向依赖 fbank/encoder/decoder，依赖方向干净。
//!
//! 算子与模型包的对应关系见 `docs/MODELS.md`。

// 数值内核刻意复刻 ORT 的常量与位模式，clippy 的“近似常量/精度过高”提示不适用：
// 这些字面量就是逐位对齐所需的输入，换成 f32::consts 反而会改 ULP。
// 循环下标/div_ceil 等写法也保持与参考实现同构，便于逐行比对。
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::while_let_loop
)]

use ort::operator::OperatorDomain;

#[cfg(feature = "ewchain")]
pub mod ewchain;
#[cfg(feature = "layout")]
pub mod layout;
#[cfg(feature = "qgemm")]
pub mod qgemm;
#[cfg(feature = "swoosh")]
pub mod swoosh;

/// 构建 `com.xasr` 算子域。只注册编译时启用的 feature 对应算子。
///
/// 未启用的算子会让引用它的融合模型在加载时报 `not implemented`——这是预期行为：
/// 模型与算子必须同版本发布，见 `docs/MODELS.md` 的挂载要求。
pub fn xasr_op_domain() -> ort::error::Result<OperatorDomain> {
    let domain = OperatorDomain::new("com.xasr")?;

    #[cfg(feature = "swoosh")]
    let domain = domain
        .add(swoosh::SwooshROp)?
        .add(swoosh::SwooshPreOp)?
        .add(swoosh::SwooshPostOp)?
        .add(swoosh::SwooshPreFfnOp)?
        .add(swoosh::SwooshPostFfnOp)?
        .add(swoosh::SwooshLFullOp)?;

    #[cfg(feature = "ewchain")]
    let domain = domain.add(ewchain::EwChainOp)?;

    #[cfg(feature = "layout")]
    let domain = domain.add(layout::LayoutChainOp)?;

    #[cfg(feature = "qgemm")]
    let domain = domain.add(qgemm::QGemmOp)?;

    Ok(domain)
}
