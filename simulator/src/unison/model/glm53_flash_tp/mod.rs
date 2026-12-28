//! GLM-5.3-Flash vLLM TP：`arch/glm53_flash_vllm_fp8_kda_dsa_moe.rs` 的 DSL 版本。

// DP attention 的模型（`glm53_flash_dp_ep`）复用这三个子层。
pub(crate) mod dsa;
pub(crate) mod ffn;
pub(crate) mod kda;
mod model;
pub mod pipeline;

pub(crate) use model::{declare_layer_mhc, with_strided_copy_backends, MHC_STREAM_UPDATE};
pub use model::{build, build_layer_range, KernelPaths, UnisonGlm53FlashTpModel, LAYER_RANGE_PROGRAM};
#[cfg(test)]
mod pipeline_tests;
#[cfg(test)]
mod tests;
