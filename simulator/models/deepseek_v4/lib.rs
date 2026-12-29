//! DeepSeek-V4-Flash (vLLM, DP attention + EP experts).
//! Follows the vLLM fork at 8288e1e49, the commit pinned when it was written (2026-08-25); its capture records none.
//!
//! It shares op signatures with V4.1 but not the model: V4's cache is fp8_ds_mla and each kernel does one thing (quantize, norm, RoPE,
//! cache write and attention launch separately), and its experts run as separate Marlin MoE kernels. V4.1 runs other, fused kernels.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → [`DeepseekV4Model::build`] with a [`Deployment`].
//!
//! Modeling decisions:
//! - attention, router and shared experts are priced for the busiest DP rank only (batch [`CRITICAL_RANK`](model::CRITICAL_RANK)); the two
//!   collectives across ranks use every rank's real row count;
//! - experts are priced for the EP rank with the most total popularity; the embedding is not priced; lm_head uses the most requests.

pub mod archs;
pub mod attention;
pub mod config;
pub mod model;
#[cfg(test)]
mod launch_tests;
#[cfg(test)]
mod tests;

pub use model::{DeepseekV4Model, Deployment};
