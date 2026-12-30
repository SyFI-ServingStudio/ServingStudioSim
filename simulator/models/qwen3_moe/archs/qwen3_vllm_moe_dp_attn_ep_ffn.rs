//! `type: qwen3_vllm_moe_dp_attn_ep_ffn`

use anyhow::{ensure, Context, Result};
use model_shared::iterwise::UnisonIterwiseModel;
use model_shared::routing::resolve_routing_source;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::Qwen3VllmMoeParallel;
use crate::iterwise;

/// Alignment-only Qwen recipe matching the target vLLM execution path:
/// FlashInfer/TensorRT-LLM block-scale expert GEMMs plus local finalize and
/// an EP all-reduce. `qwen3_moe_fp8_dp_attn_ep_ffn` intentionally retains
/// ServingStudioSim's original DeepGEMM + P2P communication recipe.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen3VllmMoeDpAttnEpFfn {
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

impl Qwen3VllmMoeDpAttnEpFfn {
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
        // Without attention DP the attention group is the EP group.
        ensure!(
            self.attn_tp_size == self.ep_size && self.hp_size == 1,
            "qwen3_vllm_moe_dp_attn_ep_ffn needs attn_tp_size == ep_size and hp_size 1, got \
             attn_tp_size {}, ep_size {}, hp_size {}",
            self.attn_tp_size,
            self.ep_size,
            self.hp_size
        );
        let parallel = Qwen3VllmMoeParallel {
            attn_tp_size: self.attn_tp_size,
            ep_size: self.ep_size,
            hp_size: self.hp_size,
            nvl_num_gpu: self.nvl_num_gpu,
            gpu_name: gpu.to_string(),
        };
        let weights = model.weight_layout(u32::from(self.attn_tp_size), u32::from(self.ep_size));
        let built = iterwise::build_vllm_fp8(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?;
        Ok(UnisonIterwiseModel { weight_layout: Some(weights), ..built })
    }
}

impl ArchParams for Qwen3VllmMoeDpAttnEpFfn {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
