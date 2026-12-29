//! `type: glm52_vllm_dsa_moe`

use anyhow::{Context, Result};
use model_shared::iterwise::UnisonIterwiseModel;
use model_shared::routing::resolve_routing_source;
use model_shared::spec::{ArchParams, CheckpointFormat, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{model_cfg, num_sparse_layers, MTP_MODES};
use crate::config::Glm52MtpMode;
use crate::programs::all_to_all::{self, rules::Glm52VllmDsaMoeParallel};

const fn default_parallel_size() -> u16 {
    8
}

/// GLM-5.2's aligned vLLM execution graph with local TP1 attention and
/// expert parallelism across the replica.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm52VllmDsaMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Expert-parallel ranks and independent local-attention DP groups.
    #[serde(default = "default_parallel_size")]
    #[param(default = 8, cache_key)]
    pub ep_size: u16,
    /// NVLink-domain size for the MoE dispatch/combine split.
    #[serde(default = "default_parallel_size")]
    #[param(default = 8, cache_key)]
    pub nvl_num_gpu: u16,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`)
    /// or `popularity` (measured loads, `expert_popularity_file`).
    #[param(string, choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    /// Seed for `routing = random`; ignored for uniform routing.
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    /// Optional MTP proposer work: off, full-index step 0, or a later
    /// IndexShare step.
    #[serde(default)]
    #[param(string, default = "off", choices = MTP_MODES, cache_key)]
    pub mtp_mode: Glm52MtpMode,
    /// Measured per-expert popularity from a profile pass. Requires
    /// `routing = popularity`; uniform/random routing cannot carry a profile.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
}

impl Glm52VllmDsaMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        let model = model_cfg(&self.model, if self.model.fp8 { CheckpointFormat::Fp8 } else { CheckpointFormat::Unquantized })?;
        let routing = resolve_routing_source(
            self.routing,
            self.routing_seed,
            model.num_experts.get(),
            self.ep_size,
            num_sparse_layers(&model),
            model.router_top_k,
            self.expert_popularity_file.as_deref(),
        )?;
        let parallel = Glm52VllmDsaMoeParallel {
            ep_size: self.ep_size,
            nvl_num_gpu: self.nvl_num_gpu,
            gpu_name: gpu.to_string(),
        };
        all_to_all::build(name, &model, &parallel, &routing, self.model.fp8, self.mtp_mode, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm52VllmDsaMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
