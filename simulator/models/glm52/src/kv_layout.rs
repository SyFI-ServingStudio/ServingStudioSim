//! The bytes and layout of the MLA latent and DSA index caches. How many layers hold each is the engine's rule, so it is in its rules.

use engine::contract::kv_layout::{ElementType, KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use engine::timing::bridge::DType;

pub(crate) const KV_LORA_RANK: u32 = 512;

pub(crate) const ROPE_DIM: u32 = 64;

pub(crate) const INDEX_HEAD_DIM: u32 = 128;

/// One decoder layer's MLA cache for one token on one rank: one FP8
/// (kv_lora_rank + rope_dim) vector.
pub(crate) fn mla_bytes_per_layer_token() -> u64 {
    u64::from(KV_LORA_RANK + ROPE_DIM) * u64::from(DType::Fp8E4m3.size_bytes())
}

/// One indexer layer's DSA index cache for one token on one rank: the FP8
/// index key plus one FP32 scale.
pub(crate) fn indexer_bytes_per_layer_token() -> u64 {
    u64::from(INDEX_HEAD_DIM + DType::Fp32.size_bytes())
}

/// Name of the layout part holding the MLA latent, the part SGLang HiSparse
/// moves to host memory.
pub(crate) const MLA_LATENT_PART: &str = "mla";

/// The MLA latent and DSA index caches of `mla_layers` and `index_layers`
/// layers over an attention TP group of `attn_tp` ranks. vLLM and SGLang
/// replicate both on every rank, so the group keeps `attn_tp` copies.
/// `mla_model` and `index_model` say whose layers each part counts:
/// [`ModelRole::TargetAndDraft`] when it includes an MTP layer.
pub(crate) fn mla_dsa_kv_cache_layout(
    mla_layers: u32,
    index_layers: u32,
    attn_tp: u16,
    mla_model: ModelRole,
    index_model: ModelRole,
) -> KvCacheLayout {
    let replicas = u32::from(attn_tp);
    KvCacheLayout::new()
        .with_part(
            KvCachePart::per_token(
                MLA_LATENT_PART,
                u64::from(mla_layers) * mla_bytes_per_layer_token(),
                KvPrecision::FP8_E4M3,
            )
            .held_by(mla_model)
            .replicated(replicas),
        )
        .with_part(
            KvCachePart::per_token(
                "indexer",
                u64::from(index_layers) * indexer_bytes_per_layer_token(),
                DSA_INDEX_KEY_PRECISION,
            )
            .held_by(index_model)
            .replicated(replicas),
        )
}

/// A DSA index key: FP8 values with one FP32 scale per 128-wide key.
pub(crate) const DSA_INDEX_KEY_PRECISION: KvPrecision =
    KvPrecision::block_scaled(ElementType::Fp8E4m3, ElementType::Fp32, INDEX_HEAD_DIM);
