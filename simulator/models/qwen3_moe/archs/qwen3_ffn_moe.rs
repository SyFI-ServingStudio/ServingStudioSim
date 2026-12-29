//! `type: qwen3_ffn_moe`

use anyhow::{Context, Result};
use model_shared::routing::resolve_routing_source;
use model_shared::spec::{ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::Qwen3FfnMoeParallel;
use crate::layerwise::{self, UnisonQwen3FfnLayerwiseModel};

/// BF16/native Qwen3-MoE FFN side (layer-wise AFD ffn pool): qkv / o_proj (on the attn-TP
/// layout) + post_norm + router + EP MoE, plus the iteration embed / final_norm
/// / lm_head. Mirrors the FFN-side cost of the unified `qwen3_moe_dp_attn_ep_ffn`;
/// pairs with a `qwen3_attn` model whose `fp8` field is false.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen3FfnMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Attention tensor-parallelism size. Drives the qkv / o_proj per-rank
    /// shape AND the MoE combine residing-group width (a token resides on its
    /// qkv/o_proj TP group, so combine fans the reduced output back to all
    /// `attn_tp_size` ranks). Must match the paired attn arch's `attn_tp_size`.
    #[param(default = 4, cache_key)]
    pub attn_tp_size: u16,
    /// Expert-parallelism size (FFN expert ranks; spans the whole replica).
    /// `num_dp_groups = ep_size / attn_tp_size`.
    #[param(default = 8, cache_key)]
    pub ep_size: u16,
    /// NVLink-domain size — partitions `ep_size` ranks into NVL domains for the
    /// intra/inter split of MoE dispatch/combine.
    #[param(default = 8, cache_key)]
    pub nvl_num_gpu: u16,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`)
    /// or `popularity` (measured loads, `expert_popularity_file`).
    #[param(string, choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    /// Seed for `routing = random` (ignored for `uniform`).
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
}

impl Qwen3FfnMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonQwen3FfnLayerwiseModel> {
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
        let parallel = Qwen3FfnMoeParallel {
            attn_tp_size: self.attn_tp_size,
            ep_size: self.ep_size,
            nvl_num_gpu: self.nvl_num_gpu,
            gpu_name: gpu.to_string(),
        };
        layerwise::build_ffn_bf16(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)
    }
}
