//! GLM-5.4: DSA indexer + sparse MLA + MoE, 78 layers of which the middle ones run twice (a Loop Transformer). GLM-5.2 and 5.3, without
//! the loop, are another model, in `models/glm52`.
//! Follows vLLM's nightly c314ea5e and its B200 capture of 2026-12-31.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → the [`programs`] entry its `build` calls.

pub mod archs;
mod attention;
mod batch;
pub mod config;
mod ffn;
mod kv_layout;
pub mod programs;

use language::dsl::Tensor;

/// Quantizes a linear layer's input to FP8, one scale for 128 values.
fn quantize_linear_input(name: &str, input: Tensor) -> Tensor {
    op::fp8_per_token_group_quant(name, input, 128, "ue8m0_packed_int32")
}
