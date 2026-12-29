//! `type: glm52_vllm_nvfp4_pp_dsa_moe`

use anyhow::{Context, Result};
use model_shared::pipeline::Pipeline;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, CheckpointFormat, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{num_sparse_layers, model_cfg};
use crate::programs::pipeline::{self, Batches, Glm52VllmNvfp4PpParallel};

const fn default_max_model_len() -> u32 {
    1_048_576
}

/// [`Glm52VllmNvfp4DsaMoe`](super::Glm52VllmNvfp4DsaMoe)'s kernels under pure pipeline
/// parallelism. Each of `pp_size` stages is one GPU running a contiguous
/// layer range (vLLM's `get_pp_indices`) at EP1: every head and expert is
/// local, so a stage has no collective. MTP is not run. GLM-5.3 NVFP4 is
/// the same graph. Runs only under deployment `pp`.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm52VllmNvfp4PpDsaMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Pipeline stages, one GPU each.
    #[param(cache_key)]
    pub pp_size: u16,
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
    /// Measured per-expert popularity captured at EP1 (one rank owns all
    /// 256 experts). Requires `routing = popularity`.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes from a `token_corpus` pass, as a
    /// manifest path. Requires `routing = corpus`. Only the body slice is
    /// read: a stage runs no MTP layer.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
}

impl Glm52VllmNvfp4PpDsaMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<Pipeline<Batches>> {
        let model = model_cfg(&self.model, CheckpointFormat::Nvfp4)?;
        // One GPU owns every expert, so a popularity profile must have been captured at expert_parallel_size 1.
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
        let parallel = Glm52VllmNvfp4PpParallel {
            pp_size: self.pp_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
        };
        pipeline::build(name, &model, &parallel, &demand, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm52VllmNvfp4PpDsaMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn is_pipeline(&self) -> bool {
        true
    }
}
