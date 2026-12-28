//! GLM-5.3-Flash on vLLM with DP attention and EP MoE, and the deployments that add speculative decoding with a DFlash2 draft
//! ([`speculative`]).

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
