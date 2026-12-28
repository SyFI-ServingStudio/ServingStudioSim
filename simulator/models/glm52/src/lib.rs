//! GLM-5.2 / GLM-5.3 (their NVFP4 graphs are the same; GLM-5.2 also has bf16 and fp8 checkpoints): DSA indexer + sparse MLA + MoE, 78
//! layers.
//!
//! The building blocks ([`attention`], [`ffn`], the two ends of the MTP layer) are recorded from one rank's view, for the heads, widths,
//! dtypes and engine kernels the deployment gives. Each deployment has its own file with the layer structure, the communication and the
//! batch rules:
//! - [`tensor_parallel`]: TP = EP, optionally with MTP speculation, or as the target of DFlash2;
//! - [`data_parallel`]: one attention DP rank per GPU, experts split across ranks, optionally with HiSparse or DFlash2;
//! - [`pipeline`]: the layers split into stages, one GPU each;
//! - [`all_to_all`]: bf16 / fp8 checkpoint, DP attention, two-sided all-to-all, optionally with the MTP layer;
//! - [`sglang_tensor_parallel`]: SGLang's TP, where each GPU has a slice of the width of every expert, optionally with the MTP layer.

pub mod all_to_all;
pub mod all_to_all_rules;
pub mod archs;
pub mod attention;
pub mod batch;
pub mod config;
pub mod data_parallel;
pub mod data_parallel_rules;
pub mod ffn;
mod mtp;
pub mod pipeline;
pub mod sglang_rules;
pub mod sglang_tensor_parallel;
pub mod tensor_parallel;
pub mod vllm_rules;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod data_parallel_tests;
#[cfg(test)]
mod pipeline_tests;
#[cfg(test)]
mod all_to_all_tests;
#[cfg(test)]
mod sglang_tensor_parallel_tests;
#[cfg(test)]
mod tensor_parallel_program_tests;
#[cfg(test)]
mod data_parallel_program_tests;
#[cfg(test)]
mod pipeline_program_tests;
#[cfg(test)]
mod sglang_program_tests;
#[cfg(test)]
mod all_to_all_program_tests;
