//! GLM-5.3-Flash on vLLM with TP.

// The DP attention model (`glm53_flash_dp_ep`) reuses these three sublayers.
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
