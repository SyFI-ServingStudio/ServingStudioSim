//! DeepSeek-V4.1-Flash: one forward; everything that differs between deployments is in [`Deployment`](model::Deployment):
//!
//! | arch tag | deployment |
//! | --- | --- |
//! | `deepseek_v41_vllm` | `Deployment::tensor_parallel` |
//! | `deepseek_v41_vllm_dp_attn_ep_moe` (vLLM or DeepInfer kernels) | `Deployment::data_parallel` |
//! | `deepseek_v41_vllm_dspark` | `Deployment::tensor_parallel_dspark` |
//! | `deepseek_v41_vllm_dp_attn_ep_moe_dspark` (with DeepInfer: [`deepinfer_dflash`]) | `Deployment::data_parallel_dspark` |
//! | `deepseek_v41_vllm_pp` | [`Pipeline`](pipeline::Pipeline): one program per stage, recording the same layers |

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
mod test_support;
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
