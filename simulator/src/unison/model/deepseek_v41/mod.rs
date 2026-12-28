//! DeepSeek-V4.1-Flash：一份 forward，部署差异全在 [`Deployment`](model::Deployment) 里：
//!
//! | 原 arch | 部署 |
//! | --- | --- |
//! | `deepseek_v41_vllm` | `Deployment::tensor_parallel` |
//! | `deepseek_v41_vllm_dp_attn_ep_moe`（vLLM 或 DeepInfer 的 kernel） | `Deployment::data_parallel` |
//! | `deepseek_v41_vllm_dspark` | `Deployment::tensor_parallel_dspark` |
//! | `deepseek_v41_vllm_dp_attn_ep_moe_dspark`（DeepInfer 时是 `deepseek_v41_deepinfer_dflash`） | `Deployment::data_parallel_dspark` |
//! | `deepseek_v41_vllm_pp` | [`Pipeline`](pipeline::Pipeline)：每个 stage 一个程序，录同样的层 |

pub mod attention;
pub mod batch;
pub mod config;
pub mod data_parallel;
pub mod deepinfer_dflash;
pub mod draft;
pub mod dspark;
pub mod engram;
pub mod engram_fetch;
pub mod ffn;
pub mod model;
pub mod pipeline;
pub mod plumbing;
pub mod stages;
#[cfg(test)]
mod comparison;
#[cfg(test)]
mod pipeline_tests;
#[cfg(test)]
mod speculative_tests;
#[cfg(test)]
mod launch_tests;
#[cfg(test)]
mod hop_tests;
#[cfg(test)]
mod draft_tests;
#[cfg(test)]
mod tests;
