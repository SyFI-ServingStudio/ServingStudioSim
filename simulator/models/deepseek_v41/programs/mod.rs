//! Whole programs: the layer order, the communication, and which kernels a deployment runs. An [`arch`](crate::archs) picks one.
//!
//! - [`whole_model`]: every GPU runs all layers, under TP or DP attention, vLLM or DeepInfer, alone or with the DSpark / DFlash draft;
//! - [`pipeline`]: `whole_model`'s layers cut into stages, one GPU each.

pub mod pipeline;
pub mod whole_model;
