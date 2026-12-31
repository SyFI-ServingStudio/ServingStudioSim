//! `type: glm54_vllm_nvfp4_dp_attn_ep_moe`

use std::path::Path;

use anyhow::{Context, Result};
use kernel::PerfApiBridge;
use model_shared::iterwise::sorted_capture_sizes;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, CheckpointFormat, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::loop_config::LoopedModelCfg;
use crate::programs::looped_data_parallel::{self, LoopedDataParallel, UnisonLoopedDpModel};

const fn default_parallel_size() -> u16 {
    8
}

const fn default_max_model_len() -> u32 {
    1_048_576
}

/// GLM-5.4 NVFP4 under data-parallel attention and expert-parallel MoE (vLLM `--data-parallel-size ep_size --enable-expert-parallel`,
/// TP1): every GPU is its own engine with its own batch and KV, and a MoE layer is one MegaMoE launch across all of them. The
/// checkpoint's loop span runs once per cycle. MTP is not run.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm54VllmNvfp4DpAttnEpMoe {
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
}

impl Glm54VllmNvfp4DpAttnEpMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonLoopedDpModel> {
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
        let demand = source.demand(0..moe_visits as usize, 1)?;
        let parallel = LoopedDataParallel {
            ep_size: self.ep_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: sorted_capture_sizes(&self.cudagraph_capture_sizes),
        };
        looped_data_parallel::build(name, &looped, &parallel, &demand, None, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm54VllmNvfp4DpAttnEpMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }
}
