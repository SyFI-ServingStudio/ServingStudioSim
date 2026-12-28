//! The mHC boundaries of a decoder layer.

use engine::op::{MhcBoundary, StreamUpdate};
use engine::timing::bridge::DType;
use engine::timing::Dim;
use engine::unison::config_constants::ConfigConstants;

/// vLLM's `mhc_fused_post_pre_tilelang` does not pass `reuse_residual`, and `mhc_post_tilelang` always allocates its output.
pub(crate) const MHC_STREAM_UPDATE: StreamUpdate = StreamUpdate::NewTensor;

/// mHC weights of a layer's two sublayer boundaries: fn is bf16 in the checkpoint and the engine converts it to fp32.
pub(crate) fn declare_layer_mhc(layer: usize, hc_mult: &Dim, hidden: &Dim, constants: &ConfigConstants) -> [MhcBoundary; 2] {
    let prefix = format!("layers.{layer}");
    [("attn", "input_layernorm"), ("ffn", "post_attention_layernorm")]
        .map(|(sublayer, norm)| MhcBoundary::declare(&prefix, sublayer, norm, hc_mult, hidden, Some(DType::Bf16), constants, MHC_STREAM_UPDATE))
}
