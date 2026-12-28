//! `type: qwen3_attn_tp`

use anyhow::{Context, Result};
use engine::model::spec::{ArchParams, ModelSpec, BUILD_CONTEXT};
use engine::timing::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::Qwen3AttnParallel;
use crate::layerwise::{self, UnisonQwen3AttnLayerwiseModel};

/// Qwen3-MoE attention side (layer-wise AFD attn pool). **One worker = one DP
/// shard**: attention sharded over `attn_tp_size` head-parallel ranks, with its
/// own KV cache and request stream. Data parallelism is the attn pool's
/// `replicas` (= the unified arch's `ep_size / attn_tp_size`), not an arch
/// param. Pairs with the `qwen3_ffn_moe` ffn arch.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen3AttnTp {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Attention tensor-parallelism size (heads sharded across these ranks).
    #[param(default = 4, cache_key)]
    pub attn_tp_size: u16,
}

impl Qwen3AttnTp {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonQwen3AttnLayerwiseModel> {
        let model = model_cfg(&self.model)?;
        let parallel = Qwen3AttnParallel { attn_tp_size: self.attn_tp_size, gpu_name: gpu.to_string() };
        layerwise::build_attention(name, &model, &parallel, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Qwen3AttnTp {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
