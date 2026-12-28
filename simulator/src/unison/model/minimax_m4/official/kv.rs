//! Target and draft caches of MiniMax's pinned MSA TP8 decode plans.

use crate::contract::kv_layout::{
    ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, ModelRole, PartStorage,
};
use crate::unison::model::dspark_draft::DsparkConfig;
use crate::unison::model::minimax_m4::attention::index_key_bytes;
use crate::unison::model::minimax_m4::config::MinimaxM4ModelCfg;
use crate::unison::model::minimax_m4::official::config::OfficialStack;

// Storage contracts of the pinned MSA runtime (runtime/state.py, the TP7 page
// allocator): BF16 index-key ring rows per layer and the TP7 page size. Model
// widths and layer counts come from the checkpoint config.
const RANKS: u32 = 8;
const INDEX_RING_ROWS: u64 = 32;
pub(crate) const TP7_PAGE_TOKENS: u32 = 512;

/// One request's caches under `stack`.
///
/// - DCP8 splits target K and the index keys over all eight ranks by
///   sequence (16-token sparse blocks) and keeps one index ring per rank.
/// - TP7-batch keeps the index keys and rings on rank 0 and target K whole
///   on each of ranks 1..8, in a page pool of `pool_pages` 512-token pages
///   that the plan allocates at a fixed size.
///
/// Both keep the DSpark draft's KV in pools of their own on every rank.
/// `planned_slots` index rings are preallocated per plan.
pub(crate) fn layout(
    target: &MinimaxM4ModelCfg,
    draft: &DsparkConfig,
    stack: OfficialStack,
    pool_pages: Option<u64>,
    planned_slots: u32,
) -> KvCacheLayout {
    let layers = u64::from(target.num_hidden_layers);
    let k = KvCachePart::per_token(
        "target_k",
        layers * u64::from(target.num_key_value_heads) * u64::from(target.head_dim),
        KvPrecision::FP8_E4M3,
    );
    let index = KvCachePart::compressed(
        "target_index",
        target.index_compress_ratio,
        layers * u64::from(index_key_bytes(target.index_head_dim)),
        KvPrecision::block_scaled(ElementType::Fp4E2m1, ElementType::Fp8E4m3, 16),
    );
    let ring_bytes = layers * INDEX_RING_ROWS * u64::from(target.index_head_dim) * 2;
    let ring = KvCachePart::per_request("target_index_tail", ring_bytes, KvPrecision::BF16)
        .stored_in(PartStorage::PreallocatedSlots);
    let draft_row = u64::from(draft.num_hidden_layers)
        * u64::from(draft.num_key_value_heads)
        * u64::from(draft.head_dim)
        * 2
        * 2;
    let absolute = KvCachePart::per_token("dspark_absolute_kv", draft_row, KvPrecision::BF16)
        .held_by(ModelRole::Draft)
        .stored_in(PartStorage::OwnPool)
        .replicated(RANKS);
    match stack {
        OfficialStack::Dcp8 => KvCacheLayout::new()
            .with_part(k.sharded(RANKS))
            .with_part(index.sharded(RANKS))
            .with_part(ring.replicated(RANKS))
            .with_part(absolute)
            .with_engine(EngineOverhead {
                block_tokens: Some(target.sparse_block_size),
                fixed_device_bytes: ring_bytes * u64::from(RANKS),
            }),
        OfficialStack::Tp7Batch => {
            let draft_ring = KvCachePart::sliding_window(
                "dspark_batched_ring_kv",
                draft.sliding_window,
                draft_row,
                KvPrecision::BF16,
            )
            .held_by(ModelRole::Draft)
            .stored_in(PartStorage::OwnPool)
            .replicated(RANKS);
            let layout = KvCacheLayout::new()
                .with_part(k.replicated(RANKS - 1).starting_at_rank(1))
                .with_part(index.starting_at_rank(0))
                .with_part(ring.starting_at_rank(0))
                .with_part(absolute)
                .with_part(draft_ring)
                .with_engine(EngineOverhead {
                    block_tokens: Some(TP7_PAGE_TOKENS),
                    fixed_device_bytes: ring_bytes * u64::from(planned_slots),
                });
            match pool_pages {
                Some(pages) => layout.with_pool_blocks(pages),
                None => layout,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::kv_layout::KvGrowth;
    use crate::unison::model::minimax_m4::official::kv::*;
    use std::path::Path;

    fn configs() -> (MinimaxM4ModelCfg, DsparkConfig) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config");
        (
            MinimaxM4ModelCfg::from_json(&dir.join("minimax_m4.json")).unwrap(),
            DsparkConfig::from_json(&dir.join("minimax_m4_dspark.json")).unwrap(),
        )
    }

    /// TP7: one 512-token page holds 8,912,896 B of K on each of ranks 1..8
    /// and 626,688 B of index keys on rank 0 (the plan's allocator); 64 rings
    /// of 557,056 B sit on rank 0 before the pool.
    #[test]
    fn tp7_pages_split_k_and_index_keys_by_rank() {
        let (m, d) = configs();
        let kv = layout(&m, &d, OfficialStack::Tp7Batch, Some(5125), 64);
        kv.check_placement(8).unwrap();
        kv.validate().unwrap();
        let page = |name| {
            let part = kv.parts.iter().find(|p| p.name == name).unwrap();
            let KvGrowth::PerToken { tokens_per_entry } = part.growth else {
                unreachable!("pool parts are per-token")
            };
            part.per_gpu_bytes_per_entry() * f64::from(TP7_PAGE_TOKENS / tokens_per_entry)
        };
        assert_eq!(page("target_k"), 8_912_896.0);
        assert_eq!(page("target_index"), 626_688.0);
        assert_eq!(kv.engine.fixed_device_bytes, 35_651_584);
        assert_eq!(kv.pool_blocks, Some(5125));
        assert_eq!(kv.pool_parts().count(), 2);
    }

    /// DCP8: K and index keys are split over all eight ranks; each rank keeps
    /// its own index ring; nothing in the pool is on a subgroup.
    #[test]
    fn dcp8_splits_every_pool_part_over_eight_ranks() {
        let (m, d) = configs();
        let kv = layout(&m, &d, OfficialStack::Dcp8, None, 1);
        kv.check_placement(8).unwrap();
        kv.validate().unwrap();
        assert!(kv.pool_parts().all(|p| p.placement.shards == 8));
        assert_eq!(kv.engine.block_tokens, Some(16));
        assert_eq!(kv.engine.fixed_device_bytes, 8 * 557_056);
        assert_eq!(kv.pool_blocks, None);
    }
}
