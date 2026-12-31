//! One rank's KV cache: the MLA latent, the later cycles' window of it, and the indexer's keys.

use contract::kv_layout::{ElementType, KvCacheLayout, KvCachePart, KvElements, KvPrecision, ModelRole};
use model_shared::dflash2_draft::Dflash2Draft;

use crate::config::Glm54ModelCfg;

const KV_LORA_RANK: u32 = 512;
const ROPE_DIM: u32 = 64;
const INDEX_HEAD_DIM: u32 = 128;
/// One MLA layer's NVFP4 latent (a scale byte for 16 values) and FP8 rope key.
const LATENT_BYTES: u64 = (KV_LORA_RANK / 2 + KV_LORA_RANK / 16 + ROPE_DIM) as u64;
/// One indexer layer's FP8 key and its FP32 scale.
const INDEX_KEY_BYTES: u64 = (INDEX_HEAD_DIM + 4) as u64;

/// What the parts that keep every token store of each.
fn unwindowed_token_bytes(model: &Glm54ModelCfg) -> u64 {
    u64::from(model.num_layers) * LATENT_BYTES + model.full_index_layers.len() as u64 * INDEX_KEY_BYTES
}

/// A layer that a later cycle runs again keeps a second, windowed latent; that visit has no index keys.
/// vLLM gives each window its own blocks out of the one pool, and a block has the size the unwindowed parts need, so a
/// window pads to it (`kv_cache_planning.py`, `_get_packed_kv_cache_groups`).
pub fn kv_cache_layout(model: &Glm54ModelCfg) -> KvCacheLayout {
    let latent = || KvPrecision::mixed(&[
        ("latent", KvElements::block_scaled(ElementType::Fp4E2m1, ElementType::Fp8E4m3, 16)),
        ("rope key", KvElements::plain(ElementType::Fp8E4m3)),
    ]);
    let schedule = &model.schedule;
    KvCacheLayout::new()
        .with_part(KvCachePart::per_token("mla", u64::from(model.num_layers) * LATENT_BYTES, latent()))
        .with_part(
            KvCachePart::sliding_window("mla_later_cycle", schedule.window, u64::from(schedule.windowed_visits()) * LATENT_BYTES, latent())
                .padded_to(unwindowed_token_bytes(model)),
        )
        .with_part(KvCachePart::per_token("indexer", model.full_index_layers.len() as u64 * INDEX_KEY_BYTES,
            KvPrecision::block_scaled(ElementType::Fp8E4m3, ElementType::Fp32, INDEX_HEAD_DIM)))
}

/// The draft's own cache, a window that pads like the later cycles'.
pub fn draft_kv_part(model: &Glm54ModelCfg, draft: &Dflash2Draft, sliding_window: u32) -> KvCachePart {
    KvCachePart::sliding_window("dflash2_draft", sliding_window, draft.kv_bytes_per_token(), KvPrecision::of(draft.kv_dtype()))
        .padded_to(unwindowed_token_bytes(model))
        .held_by(ModelRole::Draft)
}
