//! The ways this model can be deployed: one file per `arch` type, with its parameters and how they become a built model.

mod llama3_dense;
mod llama3_dense_tp;
mod llama3_dp_attn_tp_ffn;
mod llama3_vllm_neuron_tp;

use std::path::Path;

use anyhow::Result;
use model_shared::spec::{CheckpointFormat, ModelSpec};

pub use llama3_dense::Llama3Dense;
pub use llama3_dense_tp::Llama3DenseTp;
pub use llama3_dp_attn_tp_ffn::Llama3DpAttnTpFfn;
pub use llama3_vllm_neuron_tp::Llama3VllmNeuronTp;

use crate::config::ModelCfg;

/// The checkpoint's config with the layer count that `num_layers` asks for (the layers' shapes stay the same, so it is no cache key).
fn model_cfg(spec: &ModelSpec) -> Result<ModelCfg> {
    spec.require_weights(CheckpointFormat::Unquantized)?;
    let mut cfg = ModelCfg::from_json(Path::new(&spec.model_config))?;
    if let Some(n) = spec.num_layers {
        cfg.num_layers = n;
    }
    Ok(cfg)
}
