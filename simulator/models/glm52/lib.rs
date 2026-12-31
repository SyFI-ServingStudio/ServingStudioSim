//! GLM-5.2 and GLM-5.3: DSA indexer + sparse MLA + MoE, 78 layers. Their NVFP4 graphs are the same; GLM-5.2 also has bf16 and fp8
//! checkpoints. GLM-5.3-Flash is another model, in `models/glm53_flash`.
//! Follows the vLLM fork of its captures: 0b8edfb56 for GLM-5.2 NVFP4, 3f667d7 (0.28.1rc) for GLM-5.3
//! with DFlash2. The H200 all-to-all program was written against 4492fff9a.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → the [`programs`] entry its `build` calls.
//! [`layers`] holds the building blocks the programs share.

pub mod archs;
pub mod batch;
pub mod config;
pub mod dflash2;
pub mod kv_layout;
pub mod layers;
pub mod loop_config;
pub mod programs;
pub mod vllm_backends;
pub mod vllm_rules;
#[cfg(test)]
mod tests;
