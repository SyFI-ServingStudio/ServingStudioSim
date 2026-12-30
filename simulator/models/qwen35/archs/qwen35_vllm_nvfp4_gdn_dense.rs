//! `type: qwen35_vllm_nvfp4_gdn_dense`

use std::path::Path;

use anyhow::{Context, Result};
use model_shared::iterwise::UnisonIterwiseModel;
use model_shared::spec::{ArchParams, CheckpointFormat, ModelSpec, BUILD_CONTEXT};
use kernel::PerfApiBridge;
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
/// Gated DeltaNet and gated-GQA layers (FP8 KV), each with a dense SwiGLU
/// MLP. SM100 runs FlashInfer's kernels; SM90 (H100, H200) runs
/// FlashAttention 3, CUTLASS FP8 and Marlin W4A16; other GPUs are refused.
/// Precisions come from the checkpoint's `quantization_config`; `fp8` is not
/// read.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen35VllmNvfp4GdnDense {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Configured context cap; each request's context is validated
    /// against it.
    #[serde(default = "default_max_model_len")]
    #[param(default = 131072, cache_key)]
    pub max_model_len: u32,
    /// vLLM `--cudagraph-capture-sizes` (FULL_AND_PIECEWISE). The compiled pieces run on the token count padded up to the next captured
    /// size; a uniform decode replays a FULL graph, so the GDN core and decode attention run padded too. `[]`: no padding (eager).
    /// Required, so that leaving it out cannot choose a price.
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl Qwen35VllmNvfp4GdnDense {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        self.model.require_full_depth()?;
        self.model.require_weights(CheckpointFormat::ModelOptMixed)?;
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
