//! Qwen3-235B MoE (GQA + 128 experts): one set of components for several engines and deployments.
//! - [`iterwise`]: whole iterations, DP attention × EP FFN, in bf16, fp8, and vLLM's fp8 kernels and fusion boundaries;
//! - [`layerwise`]: attention and FFN deployed apart (AFD), priced layer by layer.

pub mod config;
mod experts;
pub mod iterwise;
pub mod layerwise;
mod model;
#[cfg(test)]
pub(in crate::unison) mod tests;
