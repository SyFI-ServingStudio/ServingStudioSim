//! Kimi-K3.1-Pro (NVFP4) with DSpark speculation in the vLLM Kimi-K3 fork: TP attention × DP groups × EP MoE.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → [`build`], whose `forward` is in `model.rs`.
//!
//! The same tokens are split over ranks in several ways, each a named batch that [`batch`] builds; `forward` says which one it runs on:
//! - the iteration's own batch: one GPU's rows outside attention (with sequence parallelism, a DP group's rows split again over TP);
//! - [`batch::ATTENTION_GROUPS`]: one per DP group, for attention and lm_head;
//! - [`batch::TENSOR_PARALLEL_RANKS`]: one per TP rank of a DP group, for the all-gather / reduce-scatter of sequence parallelism;
//! - [`batch::EXPERT_RANKS`]: one per EP rank (every GPU), for the MoE's dispatch, experts and combine;
//! - [`batch::DRAFT`]: one draft batch per DP group, with requests × draft block length rows.
//!
//! dp = 1 (GB200 NVL72, TP16) is TP only: sublayers end in an all-reduce, and the fused MoE kernel does the routing. dp > 1 (two B200
//! nodes, TP8 × DP2, `--all2all-backend allgather_reducescatter`) is sequence parallel: rows are gathered before attention and scattered
//! after it, the MoE uses the EP all-gather / reduce-scatter, and every GPU has the whole shared experts.
//! The version is vLLM main c5db9bd. A graph's padding rows: with dp = 1 the kernel sends them to experts; with dp > 1 the top-k marks them
//! -1 and the experts skip them.
//!
//! Stand-ins: the MXFP4 indexer scores are priced from the rows of an fp8 query (`deepgemm_fp8`), the packed prefill convolution from
//! `causal_conv1d_fn`, SiTU from `silu_and_mul`; the attention residual and the glue copies are byte placeholders. The prefill path's
//! fused o_proj GEMM + all-reduce is priced as a GEMM, then an all-reduce. The RecoverSSM commit is not modeled.

pub mod archs;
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
