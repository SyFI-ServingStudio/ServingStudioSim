//! `type: llama3_dense`

use anyhow::{Context, Result};
use engine::model::iterwise::UnisonIterwiseModel;
use engine::model::spec::{ArchParams, ModelSpec, BUILD_CONTEXT};
use engine::timing::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::{DenseParallel, DenseWeightPlacement};

/// Dense Llama 3 on one GPU.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Llama3Dense {
    #[serde(flatten)]
    pub model: ModelSpec,
}

impl Llama3Dense {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        let model = model_cfg(&self.model)?;
        let weights = model.weight_layout(DenseWeightPlacement { attn_tp: 1, attn_dp: 1 });
        let parallel = DenseParallel { gpu_name: gpu.to_string() };
        let built = crate::dense::build_local(name, &model, &parallel, bridge).context(BUILD_CONTEXT)?;
        Ok(UnisonIterwiseModel { weight_layout: Some(weights), ..built })
    }
}

impl ArchParams for Llama3Dense {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
