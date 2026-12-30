//! DeepSeek-V4.1-Flash: 40 mHC layers of sliding-window + compressed sparse MLA with a token indexer, MXFP4 MoE and two Engram layers.
//! Follows the vLLM fork of its captures: 892da082, and a4109e37d for the DSpark deployments.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → a [`Deployment`](programs::whole_model::Deployment) or
//! the [`Pipeline`](programs::pipeline::Pipeline) that its `build` makes → the one forward, `DeepseekV41` in [`programs::whole_model`].
//!
//! | arch type | program |
//! | --- | --- |
//! | `deepseek_v41_vllm`, `deepseek_v41_vllm_serial_streams` | `Deployment::tensor_parallel` |
//! | `deepseek_v41_vllm_dp_attn_ep_moe` (vLLM or DeepInfer kernels) | `Deployment::data_parallel` |
//! | `deepseek_v41_vllm_dspark` | `Deployment::tensor_parallel_dspark` |
//! | `deepseek_v41_vllm_dp_attn_ep_moe_dspark` (with DeepInfer: [`rules::deepinfer_dflash`]) | `Deployment::data_parallel_dspark` |
//! | `deepseek_v41_vllm_pp` | `Pipeline`: one program per stage, recording the same layers |
//!
//! [`layers`] holds the building blocks both programs share, [`rules`] what the engines decide before a layer runs.
//!
//! For vLLM DP DSpark, `moe_backend: deep_gemm_mega_moe` replaces the default
//! `flashinfer_trtllm` exchange on both models. It retains vLLM's mHC overlap,
//! graph padding and sampler. The fused kernel includes the shared expert and
//! EP exchange. The separate MXFP8 buffer preparation has no timing yet.
//! `num_redundant_experts` and `draft_num_redundant_experts` add
//! physical slots independently. Each total must divide evenly over four ranks.
//! With corpus routing, `mega_moe_prefill_chunk_tokens` overrides the target's
//! sampling window for all batches, including verification. Zero keeps the verify width.
//!
//! Analyzer uses two FFN work locations per layer group across the backends:
//! router with top-k, and routed with shared experts. Only these fused
//! operations need coarser attribution on the default path. Standalone
//! all-gather and reduce-scatter stay outside the compute locations.

pub mod archs;
pub mod config;
pub mod kv_layout;
pub mod layers;
pub mod programs;
pub mod rules;
