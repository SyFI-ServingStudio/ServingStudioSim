//! Qwen4Exp（Qwen3.8-Flash-Next-NVFP4）在 vLLM 上的单卡部署，带 MTP 投机解码：`arch/qwen4_exp_vllm_nvfp4_gdn_qsa_moe.rs` 的 DSL
//! 版本，建模逐项照搬（vLLM 源码和 capture 出处见原 arch 的文档）。
//!
//! 每层是 Gated DeltaNet（[`gdn`]）或稀疏 GQA（[`qsa`]）加 MoE（[`moe`]），子层之间是几路残差流的低秩 hyper-connection
//! （[`residual`]，其中一层另加 n-gram embedding）。目标模型之后，同一个 MTP 层先在整批行上跑一遍，再在每个请求的末尾一行上跑
//! draft 数 - 1 遍。
//!
//! 引擎规则（补齐、整图重放、裁短的 verify 归到哪条路）都在 [`batch`]：整个迭代的批次是 QSA 看到的样子，GDN 和 MTP 的后几遍各有一份
//! 命名批次。

mod batch;
pub mod config;
mod gdn;
mod model;
mod moe;
mod qsa;
mod residual;
#[cfg(test)]
mod mixer_tests;
#[cfg(test)]
mod tests;

pub use model::{build, UnisonQwen4ExpModel};

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::dsl::{self, Tensor};

const ACTIVATION: DType = DType::Bf16;

/// bf16 线性层的权重 [输出宽, 输入宽]。
fn linear_weight(name: &str, output_width: Dim, input_width: Dim) -> Tensor {
    dsl::parameter(&format!("{name}.weight"), vec![output_width, input_width], ACTIVATION)
}
