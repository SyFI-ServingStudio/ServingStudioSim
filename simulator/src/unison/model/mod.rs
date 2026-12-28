//! 用 DSL 写的模型。推理模型每个文件对照一个现有 arch，建模逐项照搬；训练模型（`*_train`）对照 `unison-sketch/prototype` 的训练原型。

pub mod deepseek_v4;
pub mod deepseek_v41;
pub mod dflash2_draft;
pub mod dspark_draft;
pub mod ergo;
pub mod expert_exchange;
#[cfg(test)]
pub(super) mod arch_comparison;
#[cfg(test)]
mod coupling_tests;
#[cfg(test)]
pub(super) mod golden;
mod gqa_blocks;
pub mod iterwise;
pub mod glm52;
pub mod glm53_flash_config;
mod glm53_flash_weights;
mod grouped_experts;
pub mod glm53_flash_dp_ep;
pub mod glm53_flash_tp;
pub mod glm53_flash_train;
pub mod inkling;
pub mod kimi_k31;
pub mod llama3_config;
pub mod llama3_dense;
pub mod llama3_dense_tp;
pub mod llama3_dense_tp_train;
pub mod minimax_m4;
pub mod query_shard;
pub mod mimo_v2;
pub mod qwen35;
pub mod qwen36_local;
pub mod qwen4_exp;
pub mod qwen3_moe;
pub mod pipeline;
