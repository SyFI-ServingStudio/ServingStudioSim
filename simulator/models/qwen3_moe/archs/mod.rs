//! The ways this model can be deployed: one file per `arch` type, with its parameters and how they become a built model.
//! `qwen3_attn_tp` is the attention side of a deployment that separates attention and FFN (AFD); `qwen3_ffn_moe` and `qwen3_fp8_ffn_moe`
//! are its FFN side.

mod qwen3_attn_tp;
mod qwen3_ffn_moe;
mod qwen3_fp8_ffn_moe;
mod qwen3_moe_dp_attn_ep_ffn;
mod qwen3_moe_fp8_dp_attn_ep_ffn;
mod qwen3_vllm_moe_dp_attn_ep_ffn;

use std::path::Path;

use anyhow::Result;
use model_shared::spec::{CheckpointFormat, ModelSpec};

pub use qwen3_attn_tp::Qwen3AttnTp;
pub use qwen3_ffn_moe::Qwen3FfnMoe;
pub use qwen3_fp8_ffn_moe::Qwen3Fp8FfnMoe;
pub use qwen3_moe_dp_attn_ep_ffn::Qwen3MoeDpAttnEpFfn;
pub use qwen3_moe_fp8_dp_attn_ep_ffn::Qwen3MoeFp8DpAttnEpFfn;
pub use qwen3_vllm_moe_dp_attn_ep_ffn::Qwen3VllmMoeDpAttnEpFfn;

use crate::config::MoeModelCfg;

/// The `routing` choices of an FFN side, which takes no measured popularity.
const SYNTHETIC_ROUTING_KINDS: [&str; 2] = ["uniform", "random"];

/// The checkpoint's config with the layer count that `num_layers` asks for (the layers' shapes stay the same, so it is no cache key), and the precision that `fp8` selects.
fn model_cfg(spec: &ModelSpec) -> Result<MoeModelCfg> {
    // Qwen3-Coder-480B is priced in FP8 from the unquantized release's config: its FP8 release has the same structure and its config is
    // not in model/config.
    if !(spec.fp8 && CheckpointFormat::of_checkpoint(Path::new(&spec.model_config))? == CheckpointFormat::Unquantized) {
        spec.require_weights(if spec.fp8 { CheckpointFormat::Fp8 } else { CheckpointFormat::Unquantized })?;
    }
    let mut cfg = MoeModelCfg::from_json(Path::new(&spec.model_config))?;
    if let Some(n) = spec.num_layers {
        cfg.num_layers = n;
    }
    Ok(cfg.with_fp8(spec.fp8))
}
