//! The ways this model can be deployed: one file per `arch` type, with its parameters and how they become a built model.

mod llama3_dense;
mod llama3_dense_tp;
mod llama3_dp_attn_tp_ffn;

use std::path::Path;

use anyhow::Result;
use engine::model::spec::ModelSpec;

pub use llama3_dense::Llama3Dense;
pub use llama3_dense_tp::Llama3DenseTp;
pub use llama3_dp_attn_tp_ffn::Llama3DpAttnTpFfn;

use crate::config::ModelCfg;

/// The checkpoint's config with the layer count that `sim_num_layers` or `num_layers` asks for (the layers' shapes stay the same, so
/// neither is a cache key).
fn model_cfg(spec: &ModelSpec) -> Result<ModelCfg> {
    let mut cfg = ModelCfg::from_json(Path::new(&spec.model_config))?;
    if let Some(n) = spec.sim_num_layers.or(spec.num_layers) {
        cfg.num_layers = n;
    }
    Ok(cfg)
}
