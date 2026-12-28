//! `type: qwen35_vllm_nvfp4_gdn_dense`

use std::path::Path;

use anyhow::{ensure, Context, Result};
use engine::model::iterwise::UnisonIterwiseModel;
use engine::model::spec::{ArchParams, ModelSpec, BUILD_CONTEXT};
use engine::timing::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::config::{Qwen35ModelCfg, Qwen35VllmParallel};

/// The Qwen3.8-27B capture's `--max-model-len`.
const fn default_max_model_len() -> u32 {
    131_072
}

/// Qwen3.5-family hybrid decoders (`Qwen3_5ForConditionalGeneration`,
/// text only) with ModelOpt mixed-precision weights (FP8 per-tensor
/// attention projections, NVFP4 MLP and lm_head) on one GPU under vLLM:
/// Gated DeltaNet and gated-GQA layers (FlashInfer trtllm-gen, FP8 KV),
/// each with a dense SwiGLU MLP. Precisions come from the checkpoint's
/// `quantization_config`; `fp8` is not read.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen35VllmNvfp4GdnDense {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Configured context cap; each request's context is validated
    /// against it.
    #[serde(default = "default_max_model_len")]
    #[param(default = 131072, cache_key)]
    pub max_model_len: u32,
    /// vLLM `--cudagraph-capture-sizes` (FULL_AND_PIECEWISE). The compiled
    /// pieces run on the token count padded up to the next captured size;
    /// a uniform decode replays a FULL graph, so the GDN core and decode
    /// attention run padded too. Empty: no padding (eager).
    #[serde(default)]
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl Qwen35VllmNvfp4GdnDense {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        ensure!(
            self.model.num_layers.is_none() && self.model.sim_num_layers.is_none(),
            "Qwen3.5 GDN architecture rejects num_layers/sim_num_layers overrides; the exact GDN/GQA layer schedule is required"
        );
        let model = Qwen35ModelCfg::from_json(Path::new(&self.model.model_config)).context("loading Qwen3.5 config")?;
        let parallel = Qwen35VllmParallel {
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
        };
        crate::build(name, &model, &parallel, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Qwen35VllmNvfp4GdnDense {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }
}
