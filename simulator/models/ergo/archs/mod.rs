//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model.

mod ergo_vllm_mxfp4_pp;
mod ergo_vllm_mxfp4_tp_attn_ep_moe;
mod ergo_vllm_mxfp4_tp_attn_ep_moe_dspark;

use std::path::Path;

use anyhow::{bail, Result};
use common::Fabric;
use model_shared::spec::{CheckpointFormat, ModelSpec};

pub use ergo_vllm_mxfp4_pp::ErgoVllmMxfp4Pp;
pub use ergo_vllm_mxfp4_tp_attn_ep_moe::ErgoVllmMxfp4TpAttnEpMoe;
pub use ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoVllmMxfp4TpAttnEpMoeDspark;

use crate::config::ErgoModelCfg;

/// The checkpoint's config. Layers cannot be cut or scaled: which layers are dense, sliding-window or global is fixed.
fn model_cfg(spec: &ModelSpec) -> Result<ErgoModelCfg> {
    spec.require_full_depth()?;
    spec.require_weights(CheckpointFormat::Mxfp4)?;
    ErgoModelCfg::from_json(Path::new(&spec.model_config))
}

/// The `ep_fabric` param.
fn ep_fabric(name: Option<&str>) -> Result<Fabric> {
    Ok(match name.unwrap_or("nvlink") {
        "nvlink" => Fabric::Nvlink,
        "infiniband" => Fabric::Infiniband,
        other => bail!("ep_fabric must be nvlink or infiniband, got {other:?}"),
    })
}
