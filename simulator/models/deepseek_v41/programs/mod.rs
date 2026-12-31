//! Whole programs: the layer order, the communication, and which kernels a deployment runs. An [`arch`](crate::archs) picks one.
//!
//! - [`whole_model`]: every GPU runs all layers, under TP or DP attention, vLLM or DeepInfer, alone or with the DSpark / DFlash draft;
//! - [`pipeline`]: `whole_model`'s layers cut into stages, one GPU each;
//! - [`sglang`]: every GPU runs all layers under TP attention with the DSpark draft, as SGLang launches them. Its launches share no order
//!   with vLLM's, so it has a forward of its own.

pub mod pipeline;
pub mod sglang;
pub mod whole_model;
