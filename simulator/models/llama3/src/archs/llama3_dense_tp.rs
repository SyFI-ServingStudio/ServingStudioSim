//! `type: llama3_dense_tp`

use anyhow::{Context, Result};
use engine::model::iterwise::UnisonIterwiseModel;
use engine::model::spec::{ArchParams, ModelSpec, BUILD_CONTEXT};
use engine::timing::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::{DenseTpParallel, DenseWeightPlacement};

/// Megatron TP over dense Llama 3. `tp_size` must divide the KV heads (8).
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Llama3DenseTp {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Tensor parallelism size.
    #[param(default = 2, cache_key)]
    pub tp_size: u16,
}

impl Llama3DenseTp {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        let model = model_cfg(&self.model)?;
        let weights = model.weight_layout(DenseWeightPlacement { attn_tp: u32::from(self.tp_size), attn_dp: 1 });
        let parallel = DenseTpParallel { tp_size: self.tp_size, gpu_name: gpu.to_string() };
        let built = crate::dense_tp::build(name, &model, &parallel, bridge).context(BUILD_CONTEXT)?;
        Ok(UnisonIterwiseModel { weight_layout: Some(weights), ..built })
    }
}

impl ArchParams for Llama3DenseTp {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
