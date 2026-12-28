//! GLM-5.2 and GLM-5.3: DSA indexer + sparse MLA + MoE, 78 layers. Their NVFP4 graphs are the same; GLM-5.2 also has bf16 and fp8
//! checkpoints. GLM-5.3-Flash is another model, in `models/glm53_flash`.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → the [`programs`] entry its `build` calls.
//! [`layers`] holds the building blocks the programs share.

pub mod archs;
pub mod batch;
pub mod config;
pub mod dflash2;
pub mod kv_layout;
pub mod layers;
pub mod programs;
pub mod vllm_backends;
pub mod vllm_rules;
#[cfg(test)]
mod tests;
