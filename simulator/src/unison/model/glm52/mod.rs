//! GLM-5.2 / GLM-5.3（NVFP4 的图相同；GLM-5.2 另有 bf16 和 fp8 checkpoint）：DSA indexer + 稀疏 MLA + MoE，78 层。建模逐项照搬手写 arch。
//!
//! 几个块（[`attention`]、[`ffn`]、MTP 的两头）是一个 rank 的视角，按部署给的头数、宽度、精度和引擎的 kernel 组合录；每个部署一个文件，写层
//! 结构、通信边界和批次规则：
//! - [`tensor_parallel`]：TP = EP（`arch/glm52_vllm_nvfp4_dsa_moe.rs`），可以带 MTP 投机，或做 DFlash2 的 target
//!   （`arch/glm53_vllm_nvfp4_dsa_moe_dflash2.rs`）；
//! - [`data_parallel`]：每个 GPU 一个 attention DP rank，专家跨 rank（`arch/glm52_vllm_nvfp4_dp_attn_dsa_moe.rs`），可以带 HiSparse 或 DFlash2
//!   （`arch/glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2.rs`）；
//! - [`pipeline`]：按层切成几段，每段一个 GPU（`arch/glm52_vllm_nvfp4_pp_dsa_moe.rs`）；
//! - [`all_to_all`]：bf16 / fp8 checkpoint，DP attention，双边 all-to-all 收发（`arch/glm52_vllm_dsa_moe.rs`），可以带 MTP 层；
//! - [`sglang_tensor_parallel`]：SGLang 的 TP，每个 GPU 有全部专家、各切一段宽度（`arch/glm52_sglang_nvfp4_tp_dsa_moe.rs`），可以带 MTP 层。

pub mod all_to_all;
pub mod all_to_all_rules;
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
