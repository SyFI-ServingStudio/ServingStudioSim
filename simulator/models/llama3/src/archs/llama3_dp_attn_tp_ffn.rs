//! `type: llama3_dp_attn_tp_ffn`

use anyhow::{Context, Result};
use engine::model::iterwise::UnisonIterwiseModel;
use engine::model::spec::{ArchParams, ModelSpec, BUILD_CONTEXT};
use engine::timing::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::{DenseWeightPlacement, DpAttnTpFfnParallel};

/// Dense Llama 3 with data-parallel attention groups and an FFN sharded over the whole replica.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Llama3DpAttnTpFfn {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Attention tensor-parallelism size (heads sharded across these ranks).
    /// DP groups = `ffn_tp_size / attn_tp_size`.
    #[param(default = 4, cache_key)]
    pub attn_tp_size: u16,
    /// FFN tensor-parallelism size (hidden/intermediate sharded; spans the
    /// whole replica).
    #[param(default = 8, cache_key)]
    pub ffn_tp_size: u16,
}

impl Llama3DpAttnTpFfn {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        let model = model_cfg(&self.model)?;
        let weights = model.weight_layout(DenseWeightPlacement { attn_tp: u32::from(self.attn_tp_size), attn_dp: u32::from(self.ffn_tp_size / self.attn_tp_size) });
        let parallel = DpAttnTpFfnParallel { attn_tp_size: self.attn_tp_size, ffn_tp_size: self.ffn_tp_size, gpu_name: gpu.to_string() };
        let built = crate::dense::build_dp_attention_tp_ffn(name, &model, &parallel, bridge).context(BUILD_CONTEXT)?;
        Ok(UnisonIterwiseModel { weight_layout: Some(weights), ..built })
    }
}

impl ArchParams for Llama3DpAttnTpFfn {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
