//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model.

mod deepseek_v4_vllm;
mod deepseek_v4_vllm_serial_streams;

use std::path::Path;

use anyhow::{Context, Result};
use engine::model::spec::ModelSpec;
use engine::unison::config_constants::ConfigConstants;

pub use deepseek_v4_vllm::DeepseekV4Vllm;
pub use deepseek_v4_vllm_serial_streams::DeepseekV4VllmSerialStreams;

use crate::config::DeepseekV4ModelCfg;

/// The one expert-parallel width these archs model, over one NVLink domain of as many GPUs: they take no `ep_size`, and routing and the
/// parallel layout both read it from here.
const EP_SIZE: u16 = 4;

fn model_cfg(spec: &ModelSpec) -> Result<DeepseekV4ModelCfg> {
    DeepseekV4ModelCfg::from_json(Path::new(&spec.model_config), spec).context("loading exact DeepSeek V4 model config")
}

/// Constants of the model config that are only recorded and do not affect the price.
fn constants(spec: &ModelSpec) -> Result<ConfigConstants> {
    ConfigConstants::from_json(Path::new(&spec.model_config))
}
