//! Qwen3-235B MoE（GQA + 128 专家），一份组件，几种引擎的走法和几种部署：
//! - [`iterwise`]：整迭代，DP attention × EP FFN。对照 `arch/qwen3_moe_dp_attn_ep_ffn.rs`（bf16）、
//!   `arch/qwen3_moe_fp8_dp_attn_ep_ffn.rs`（fp8）和 `arch/qwen3_vllm_moe_dp_attn_ep_ffn.rs`（vLLM 的 fp8 kernel 和融合边界）；
//! - [`layerwise`]：attention 和 FFN 分开部署（AFD），逐层计价。对照 `arch/qwen3_attn_layerwise.rs`、
//!   `arch/qwen3_ffn_moe_layerwise.rs` 和 `arch/qwen3_fp8_ffn_moe_layerwise.rs`。

pub mod config;
mod experts;
pub mod iterwise;
pub mod layerwise;
mod model;
#[cfg(test)]
pub(in crate::unison) mod tests;
