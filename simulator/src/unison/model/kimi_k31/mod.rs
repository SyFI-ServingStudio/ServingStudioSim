//! Kimi-K3.1-Pro（NVFP4）+ DSpark 投机解码：TP attention × DP 组 × EP MoE，`arch/kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark.rs`
//! 的 DSL 版本，建模逐项照搬（vLLM 源码和 capture 出处见原 arch 的文档）。
//!
//! 同一批 token 有几种 rank 划分，每种是一份 named batch（[`batch`] 由部署算好），forward 只写在哪份上跑：
//! - 整个迭代的批次：attention 之外一个 GPU 上的行（序列并行时是 DP 组的行再按 TP 切开）；
//! - [`batch::ATTENTION_GROUPS`]：每个 DP 组一份，attention 和 lm_head 用；
//! - [`batch::TENSOR_PARALLEL_RANKS`]：一个 DP 组内每个 TP rank 一份，序列并行的 all-gather / reduce-scatter 用；
//! - [`batch::EXPERT_RANKS`]：每个 EP rank（全部 GPU）一份，MoE 的 dispatch、experts、combine 用；
//! - [`batch::DRAFT`]：每个 DP 组一份 draft 批次，行数是 请求数 × draft 块长。
//!
//! 两种部署：dp = 1 是纯 TP（子层末尾 all-reduce，MoE 在 fused kernel 里路由）；dp > 1 是序列并行（进出 attention 换分片，
//! MoE 走 EP 的 all-gather / reduce-scatter，共享专家在每个 GPU 上是完整一份）。

mod batch;
pub mod config;
mod draft;
mod kda;
mod mla;
mod model;
mod moe;
#[cfg(test)]
mod launch_tests;
#[cfg(test)]
mod tests;

pub use model::{build, UnisonKimiK31Model};
