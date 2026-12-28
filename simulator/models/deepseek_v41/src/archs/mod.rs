//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model. How the model computes is in [`programs`](crate::programs).

mod deepseek_v41_vllm;
mod deepseek_v41_vllm_dp_attn_ep_moe;
mod deepseek_v41_vllm_dp_attn_ep_moe_dspark;
mod deepseek_v41_vllm_dspark;
mod deepseek_v41_vllm_pp;
mod deepseek_v41_vllm_serial_streams;

use std::path::Path;

use anyhow::{ensure, Context, Result};
use engine::model::routing::ExpertDemandSource;
use engine::model::spec::{ModelSpec, RoutingKind};
use engine::timing::expert_demand::ExpertDemand;
use engine::unison::config_constants::ConfigConstants;
use serde::Deserialize;

pub use deepseek_v41_vllm::DeepseekV41Vllm;
pub use deepseek_v41_vllm_dp_attn_ep_moe::DeepseekV41VllmDpAttnEpMoe;
pub use deepseek_v41_vllm_dp_attn_ep_moe_dspark::DeepseekV41VllmDpAttnEpMoeDspark;
pub use deepseek_v41_vllm_dspark::DeepseekV41VllmDspark;
pub use deepseek_v41_vllm_pp::DeepseekV41VllmPp;
pub use deepseek_v41_vllm_serial_streams::DeepseekV41VllmSerialStreams;

use crate::config::DeepseekV41ModelCfg;
use crate::rules::data_parallel::DeepInferEngine;
use crate::rules::dspark::DsparkCfg;
use crate::rules::engram_fetch::EngramFetch;
use crate::rules::vllm::{vllm_default_cudagraph_capture_sizes, MAX_BATCHED_TOKENS};

/// The `engine` choices ([`DeepseekV41Engine`]'s serde names).
const ENGINES: [&str; 2] = ["vllm", "deepinfer"];

/// Which engine's kernels a data-parallel or pipeline arch composes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeepseekV41Engine {
    #[default]
    Vllm,
    Deepinfer,
}

fn default_decoder_swa_bounded_replay() -> bool {
    true
}

const fn default_deepseek_v41_max_num_batched_tokens() -> u32 {
    MAX_BATCHED_TOKENS
}

fn default_deepseek_v41_cudagraph_capture_sizes() -> Vec<u32> {
    vllm_default_cudagraph_capture_sizes(MAX_BATCHED_TOKENS)
}

const fn default_deepinfer_max_num_seqs() -> u32 {
    256
}

/// DeepSeek-V4.1-Flash's `dspark_block_size`.
const fn default_dspark_draft_tokens() -> u32 {
    5
}

fn model_cfg(spec: &ModelSpec) -> Result<DeepseekV41ModelCfg> {
    DeepseekV41ModelCfg::from_json(Path::new(&spec.model_config), spec).context("loading exact DeepSeek-V4.1-Flash model config")
}

/// Constants of the model config that are only recorded and do not affect the price.
fn constants(spec: &ModelSpec) -> Result<ConfigConstants> {
    ConfigConstants::from_json(Path::new(&spec.model_config))
}

/// The DSpark proposer's config and its MoE's demand, which is uniform: draft routes are not captured.
fn dspark_draft(spec: &ModelSpec, ep_size: u16) -> Result<(DsparkCfg, ExpertDemand)> {
    let cfg = DsparkCfg::from_json(Path::new(&spec.model_config)).context("loading the DSpark config")?;
    let source = ExpertDemandSource {
        kind: RoutingKind::Uniform,
        seed: None,
        num_experts: cfg.num_experts,
        experts_per_token: cfg.top_k,
        ep_size,
        expert_popularity_file: None,
        token_corpus_file: None,
        num_routed_layers: 1,
    };
    let demand = source.demand(0..1, 1)?;
    Ok((cfg, demand))
}

/// The DeepInfer options of an arch, `None` under vLLM; DeepInfer-only fields set under vLLM are an error.
fn deepinfer_engine(
    engine: DeepseekV41Engine,
    num_redundant_experts: u32,
    yoco_keep_tokens: u32,
    engram_fetch: EngramFetch,
    force_load_balance: bool,
    prefill_chunk_tokens: u32,
    max_num_seqs: u32,
) -> Result<Option<DeepInferEngine>> {
    match engine {
        DeepseekV41Engine::Vllm => {
            ensure!(
                num_redundant_experts == 0 && yoco_keep_tokens == 0 && !force_load_balance && prefill_chunk_tokens == 0,
                "num_redundant_experts, yoco_keep_tokens, force_load_balance and \
                 prefill_chunk_tokens are DeepInfer options; set engine: deepinfer"
            );
            Ok(None)
        }
        DeepseekV41Engine::Deepinfer => Ok(Some(DeepInferEngine {
            num_redundant_experts,
            yoco_keep_tokens: (yoco_keep_tokens > 0).then_some(yoco_keep_tokens),
            engram_fetch: engram_fetch.fetches(),
            force_load_balance,
            prefill_chunk_tokens: (prefill_chunk_tokens > 0).then_some(prefill_chunk_tokens),
            max_num_seqs,
        })),
    }
}
