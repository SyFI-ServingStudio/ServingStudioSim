//! `type: ergo_vllm_mxfp4_pp`

use model_shared::iterwise::sorted_capture_sizes;
use anyhow::{Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::pipeline::{ErgoPpParallel, Pipeline};

const fn default_pp_size() -> u16 {
    8
}

const fn default_max_model_len() -> u32 {
    131_072
}

const fn default_max_batch_tokens() -> u32 {
    16_384
}

/// Amazon Ergo MXFP4 (`ErgoForCausalLM`, 64 layers: 1 dense + 47 SWA-512 MoE
/// + 16 Global NoPE MoE) under pure pipeline parallelism (`PP`, `TP=1, EP=1`),
/// aligned to vLLM on B200. Runs under `deployment: pp`.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct ErgoVllmMxfp4Pp {
    #[serde(flatten)]
    pub model: ModelSpec,
    #[serde(default = "default_pp_size")]
    #[param(default = 8, cache_key)]
    pub pp_size: u16,
    #[serde(default = "default_max_model_len")]
    #[param(default = 131_072, cache_key)]
    pub max_model_len: u32,
    #[serde(default = "default_max_batch_tokens")]
    #[param(default = 16_384, cache_key)]
    pub max_batch_tokens: u32,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`),
    /// `popularity` (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    #[serde(default)]
    #[param(cache_key)]
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl ErgoVllmMxfp4Pp {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<Pipeline> {
        let model = model_cfg(&self.model)?;
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.num_experts_per_tok,
            ep_size: 1,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_moe_layers(),
        };
        let demand = source.demand(0..model.num_moe_layers() as usize, 1)?;
        let parallel = ErgoPpParallel {
            pp_size: self.pp_size,
            gpu_name: gpu.to_string(),
            max_model_len: self.max_model_len,
            max_batch_tokens: self.max_batch_tokens,
            cudagraph_capture_sizes: sorted_capture_sizes(&self.cudagraph_capture_sizes),
            backends: Default::default(),
        };
        Pipeline::build(name, &model, parallel, &demand, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for ErgoVllmMxfp4Pp {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.max_batch_tokens)
    }
}
