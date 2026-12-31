//! `type: glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2`

use std::path::Path;

use anyhow::{Context, Result};
use kernel::PerfApiBridge;
use model_shared::dflash2_draft::checkpoint::GLM54_DFLASH2;
use model_shared::dflash2_draft::Dflash2DraftChain;
use model_shared::iterwise::sorted_capture_sizes;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, CheckpointFormat, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::dflash2::Dflash2Deployment;
use crate::loop_config::LoopedModelCfg;
use crate::programs::looped_data_parallel::{self, LoopedDataParallel, UnisonLoopedDpModel};

const fn default_parallel_size() -> u16 {
    8
}

const fn default_max_model_len() -> u32 {
    1_048_576
}

/// The DFlash2 block: seven drafts after the token they extend.
const fn default_draft_tokens() -> u32 {
    GLM54_DFLASH2.draft_tokens()
}

const fn default_draft_sliding_window() -> u32 {
    GLM54_DFLASH2.sliding_window
}

/// [`Glm54VllmNvfp4DpAttnEpMoe`](super::Glm54VllmNvfp4DpAttnEpMoe) verifying the drafts of a DFlash2 proposer
/// (`Inferact/GLM-5.4-DFlash2`), one on each attention DP rank.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm54VllmNvfp4DpAttnEpMoeDflash2 {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Data-parallel attention ranks, which are also the expert-parallel group: one GPU each, in one NVLink node.
    #[serde(default = "default_parallel_size")]
    #[param(default = 8, cache_key)]
    pub ep_size: u16,
    /// Configured context cap and padded DSA-logits row stride.
    #[serde(default = "default_max_model_len")]
    #[param(default = 1048576, cache_key)]
    pub max_model_len: u32,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`),
    /// `popularity` (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    /// Measured per-expert popularity captured at the same `ep_size`. Requires `routing = popularity`.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes from a `token_corpus` pass, as a manifest path, with one layer per MoE layer execution.
    /// Requires `routing = corpus`.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM's CUDA-graph capture sizes. When the busiest DP rank's tokens fit a captured size, every rank pads to that graph. `[]`:
    /// every step runs eager, unpadded. Required, so that leaving it out cannot choose a price.
    pub cudagraph_capture_sizes: Vec<u32>,
    /// Tokens drafted per request per iteration, at most the draft's `block_size - 1` (7). The speculative worker's `draft_tokens` must
    /// match.
    #[serde(default = "default_draft_tokens")]
    #[param(default = 7, cache_key)]
    pub draft_tokens: u32,
    /// Longest context each draft layer reads.
    #[serde(default = "default_draft_sliding_window")]
    #[param(default = 2048, cache_key)]
    pub draft_sliding_window: u32,
}

impl Glm54VllmNvfp4DpAttnEpMoeDflash2 {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonLoopedDpModel> {
        GLM54_DFLASH2.ensure_drafts(self.draft_tokens)?;
        self.model.require_weights(CheckpointFormat::Mxfp8Nvfp4Experts)?;
        self.model.require_full_depth()?;
        let looped = LoopedModelCfg::from_json(Path::new(&self.model.model_config)).context("loading the GLM-5.4 config")?;
        let moe_visits = looped.moe_visits();
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: looped.layers.num_experts.get(),
            experts_per_token: looped.layers.router_top_k,
            ep_size: self.ep_size,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: moe_visits,
        };
        // The target verifies the drafted tokens and the one they extend.
        let demand = source.demand(0..moe_visits as usize, self.draft_tokens + 1)?;
        let parallel = LoopedDataParallel {
            ep_size: self.ep_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: sorted_capture_sizes(&self.cudagraph_capture_sizes),
        };
        let dflash2 = Dflash2Deployment { draft_tokens: self.draft_tokens, sliding_window: self.draft_sliding_window, chain: Dflash2DraftChain::default() };
        looped_data_parallel::build(name, &looped, &parallel, &demand, Some(&dflash2), bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm54VllmNvfp4DpAttnEpMoeDflash2 {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }
}
