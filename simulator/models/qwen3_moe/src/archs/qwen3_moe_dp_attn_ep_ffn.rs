//! `type: qwen3_moe_dp_attn_ep_ffn`

use anyhow::{Context, Result};
use engine::model::iterwise::UnisonIterwiseModel;
use engine::model::routing::resolve_routing_source;
use engine::model::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use engine::timing::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::Qwen3MoeParallel;
use crate::iterwise;

/// Qwen3 MoE in bf16: data-parallel attention groups, and experts spread over the whole replica.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen3MoeDpAttnEpFfn {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Attention tensor-parallelism size (heads sharded across these ranks).
    /// `num_dp_groups = ep_size / attn_tp_size`.
    #[param(default = 4, cache_key)]
    pub attn_tp_size: u16,
    /// Expert-parallelism size (FFN expert ranks; spans the whole replica).
    #[param(default = 8, cache_key)]
    pub ep_size: u16,
    /// `ReplicatedHeadParallel` residing-group size on the FFN side
    /// (drives whether the L2 MoE combine bcast/fanout legs are non-zero).
    #[param(default = 1, cache_key)]
    pub hp_size: u16,
    /// NVLink-domain size — partitions `ep_size` ranks into NVL domains
    /// for the intra/inter split of MoE dispatch/combine.
    #[param(default = 8, cache_key)]
    pub nvl_num_gpu: u16,
    /// Expert routing distribution: `uniform` (default) spreads load evenly;
    /// `random` draws a deterministic pseudo-random skew seeded by
    /// `routing_seed`; `popularity` loads `expert_popularity_file`.
    /// Drives the L2 MoE dispatch/combine `BottleneckCurve`
    /// and the L3 grouped-GEMM `local_ppm` shards. Omitted → `uniform`.
    #[serde(default)]
    #[param(string, default = "uniform", choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    /// Seed for `routing = random` (ignored for `uniform`). Fixed so a run is
    /// reproducible (the throughput golden is bit-identical); vary it to
    /// sample a different random skew.
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    /// Optional measured expert-popularity JSON. Its all-layer expert
    /// totals replace the synthetic routing distribution and are split
    /// into one raw `local_ppm` shard per EP rank. The homogeneous iter-wise
    /// arch intentionally uses one aggregate snapshot for every layer.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
}

impl Qwen3MoeDpAttnEpFfn {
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
        let parallel = Qwen3MoeParallel {
            attn_tp_size: self.attn_tp_size,
            ep_size: self.ep_size,
            hp_size: self.hp_size,
            nvl_num_gpu: self.nvl_num_gpu,
            gpu_name: gpu.to_string(),
        };
        let weights = model.weight_layout(u32::from(self.attn_tp_size), u32::from(self.ep_size));
        let built = iterwise::build_bf16(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?;
        Ok(UnisonIterwiseModel { weight_layout: Some(weights), ..built })
    }
}

impl ArchParams for Qwen3MoeDpAttnEpFfn {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
