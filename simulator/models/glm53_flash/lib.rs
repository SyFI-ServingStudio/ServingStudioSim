//! GLM-5.3-Flash, serving and training: 34 KDA + 11 DSA layers, 3 dense + 42 MoE FFNs, 4-wide mHC; FP8 block and NVFP4 checkpoints.
//! GLM-5.2 / 5.3 is another model, in `models/glm52`.
//! Follows the vLLM fork of its captures, 3f667d7 (0.28.1rc).
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → the [`programs`] entry its `build` calls.
//! [`layers`] holds the building blocks the programs share. [`train`] is on its own: its layers are its own, and no `arch.type` selects it.

pub mod archs;
pub mod config;
pub mod layers;
pub mod programs;
pub mod train;
mod vllm_backends;
mod weights;
