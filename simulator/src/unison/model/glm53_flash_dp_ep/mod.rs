//! GLM-5.3-Flash vLLM DP attention + EP MoE：`arch/glm53_flash_vllm_fp8_dp_attn_ep_moe.rs` 的 DSL 版本，
//! 以及用 DFlash2 draft 做投机解码的部署（[`speculative`]）。

pub mod config;
pub(crate) mod context_parallel;
mod model;
pub mod moe;
pub mod speculative;
#[cfg(test)]
mod speculative_tests;
#[cfg(test)]
mod tests;

pub use model::{build, UnisonGlm53FlashDpEpModel};
