//! `type: qwen3_fp8_ffn_moe`

use anyhow::{Context, Result};
use model_shared::routing::resolve_routing;
use model_shared::spec::{ModelSpec, RoutingKind, BUILD_CONTEXT};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{model_cfg, SYNTHETIC_ROUTING_KINDS};
use crate::config::Qwen3Fp8FfnMoeParallel;
use crate::layerwise::{self, UnisonQwen3FfnLayerwiseModel};

/// Native FP8 Qwen3-MoE FFN side. This is a separate provider because its
/// pre/post projection and lm-head slots are quant+GEMM compound ops. It
/// pairs with a `qwen3_attn` model whose `fp8` field is true.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen3Fp8FfnMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    #[param(default = 4, cache_key)]
    pub attn_tp_size: u16,
    #[param(default = 8, cache_key)]
    pub ep_size: u16,
    #[param(default = 8, cache_key)]
    pub nvl_num_gpu: u16,
    /// Which experts tokens go to, both synthetic: `uniform` (even load) or `random` (skewed by `routing_seed`).
    #[param(string, choices = SYNTHETIC_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
}

impl Qwen3Fp8FfnMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonQwen3FfnLayerwiseModel> {
        let model = model_cfg(&self.model)?;
        let demand = resolve_routing(self.routing, self.routing_seed, model.num_experts.get())?;
        let parallel = Qwen3Fp8FfnMoeParallel {
            attn_tp_size: self.attn_tp_size,
            ep_size: self.ep_size,
            nvl_num_gpu: self.nvl_num_gpu,
            gpu_name: gpu.to_string(),
        };
        layerwise::build_ffn_fp8(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)
    }
}
