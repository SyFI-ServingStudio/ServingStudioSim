//! GLM-5.3-Flash on vLLM with TP.

mod model;
pub mod moe;

pub use model::{build, build_layer_range, KernelPaths, UnisonGlm53FlashTpModel, LAYER_RANGE_PROGRAM};
pub(crate) use model::{backend_defaults_for, graph_batch, Glm53Flash};
#[cfg(test)]
mod tests;
