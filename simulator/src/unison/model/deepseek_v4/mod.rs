//! DeepSeek-V4-Flash（vLLM，DP attention + EP 专家）：`arch/deepseek_v4_vllm.rs` 的 DSL 版本，建模逐项照搬。
//!
//! 和 V4.1 不共用模型：V4 的 cache 是 fp8_ds_mla，每个 kernel 只做一件事（量化、norm、RoPE、写 cache、attention 各发射一次），
//! 专家走拆开的 Marlin MoE；V4.1 的对应步骤是另一批融合的 kernel。共用的是 op 库里的签名。
//!
//! 原 arch 的取舍，这里照样：
//! - 只算最忙的 DP rank 的 attention、router 和共享专家（[`CRITICAL_RANK`](model::CRITICAL_RANK) 那份批次）；两次跨 rank 的通信按各 rank 的真实行数；
//! - 专家只算热度总和最大的那个 EP rank；
//! - embedding 不计价；lm_head 按请求最多的 rank 的请求数。

pub mod attention;
pub mod config;
pub mod model;
#[cfg(test)]
mod launch_tests;
#[cfg(test)]
mod tests;

pub use model::{DeepseekV4Model, Deployment};
