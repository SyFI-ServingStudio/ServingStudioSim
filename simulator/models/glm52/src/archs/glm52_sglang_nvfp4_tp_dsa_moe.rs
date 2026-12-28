//! `type: glm52_sglang_nvfp4_tp_dsa_moe`

use anyhow::{Context, Result};
use engine::model::iterwise::UnisonIterwiseModel;
use engine::model::routing::ExpertDemandSource;
use engine::model::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use engine::timing::PerfApiBridge;
use engine::unison::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{num_sparse_layers, nvfp4_model_cfg, MTP_MODES};
use crate::config::Glm52MtpMode;
use crate::programs::sglang_tensor_parallel::rules::Glm52SglangNvfp4TpDsaMoeParallel;
use crate::programs::sglang_tensor_parallel;

/// SGLang's B200 NVFP4 launch graph under pure tensor parallelism. Every
/// rank owns all experts (EP1) and shards the routed intermediate axis by
/// TP, so there is no expert-parallel or NVLink-domain selector.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm52SglangNvfp4TpDsaMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    #[param(cache_key)]
    pub tp_size: u16,
    /// Configured context cap and padded DSA-logits row stride.
    #[param(cache_key)]
    pub max_model_len: u32,
    #[serde(default)]
    #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(string, default = "off", choices = MTP_MODES, cache_key)]
    pub mtp_mode: Glm52MtpMode,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes from a `token_corpus` pass, as
    /// a manifest path. Requires `routing = corpus`. One artifact covers
    /// every routed layer, so the body MoE and the MTP MoE read slices
    /// of it rather than separate files.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
}

impl Glm52SglangNvfp4TpDsaMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        let model = nvfp4_model_cfg(&self.model)?;
        // Every TP rank owns every expert, so routing is resolved at one expert-parallel rank.
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts.get(),
            experts_per_token: model.router_top_k,
            ep_size: 1,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: num_sparse_layers(&model),
        };
        let demand = source.demand(0..num_sparse_layers(&model) as usize, 1)?;
        let parallel = Glm52SglangNvfp4TpDsaMoeParallel {
            tp_size: self.tp_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
        };
        sglang_tensor_parallel::build(name, &model, &parallel, &demand, self.mtp_mode, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm52SglangNvfp4TpDsaMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }
}
