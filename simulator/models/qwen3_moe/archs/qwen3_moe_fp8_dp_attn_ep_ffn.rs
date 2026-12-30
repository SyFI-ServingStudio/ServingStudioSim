//! `type: qwen3_moe_fp8_dp_attn_ep_ffn`

use anyhow::{Context, Result};
use model_shared::iterwise::UnisonIterwiseModel;
use model_shared::routing::resolve_routing_source;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::Qwen3MoeFp8Parallel;
use crate::iterwise;

/// Native FP8 Qwen recipe: per-token/group quantized dense projections,
/// DeepGEMM expert kernels, and ServingStudioSim's P2P EP dispatch/combine graph.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen3MoeFp8DpAttnEpFfn {
    #[serde(flatten)]
    pub model: ModelSpec,
    #[param(default = 4, cache_key)]
    pub attn_tp_size: u16,
    #[param(default = 8, cache_key)]
    pub ep_size: u16,
    #[param(default = 1, cache_key)]
    pub hp_size: u16,
    #[param(default = 8, cache_key)]
    pub nvl_num_gpu: u16,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`)
    /// or `popularity` (measured loads, `expert_popularity_file`).
    #[param(string, choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
}

impl Qwen3MoeFp8DpAttnEpFfn {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        let model = model_cfg(&self.model)?;
        let demand = resolve_routing_source(
            self.routing,
            self.routing_seed,
            model.num_experts.get(),
            self.ep_size,
            model.num_layers,
            model.top_k,
            self.expert_popularity_file.as_deref(),
        )?;
        let parallel = Qwen3MoeFp8Parallel {
            attn_tp_size: self.attn_tp_size,
            ep_size: self.ep_size,
            hp_size: self.hp_size,
            nvl_num_gpu: self.nvl_num_gpu,
            gpu_name: gpu.to_string(),
        };
        let weights = model.weight_layout(u32::from(self.attn_tp_size), u32::from(self.ep_size));
        let built = iterwise::build_fp8(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?;
        Ok(UnisonIterwiseModel { weight_layout: Some(weights), ..built })
    }
}

impl ArchParams for Qwen3MoeFp8DpAttnEpFfn {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
