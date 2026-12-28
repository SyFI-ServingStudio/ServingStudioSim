//! vLLM's packed KV cache layout, of the whole model and of one pipeline stage. DeepInfer's is in
//! [`data_parallel`](crate::rules::data_parallel).
use engine::contract::kv_layout::{
    ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, ModelRole,
};
use engine::timing::bridge::DType;
use engine::timing::kernels::compressed_sparse_mla_rope_cast::{
    MXFP8_RECORD_BYTES, NVFP4_RECORD_BYTES,
};
use engine::timing::kernels::kv_compress_store::FP8_INDEXER_ROW_BYTES;
use crate::config::DeepseekV41ModelCfg;

/// `--block-size 128`: one KV page; an index page holds `128 / ratio` keys.
pub(crate) const KV_BLOCK_SIZE: u32 = 128;

/// SWA page of the fused q-norm/rope/KV insert (the profiled kernel identity).
pub(crate) const SWA_BLOCK_SIZE: u32 = 32;

/// One request's cache over the TP group, in vLLM's packed groups (fork
/// `v1/kv_cache_interface.py`, BLHNC layout). Each rank holds the one KV head,
/// so every part is one rank's bytes replicated on each of the `tp_size` ranks,
/// and so is the null block.
///
/// Per 128-token block, the full-attention group packs every KV-source layer's
/// NVFP4 compressed page (288 B per `ratio` tokens) and each owned indexer FP8
/// key page (132 B per `ratio` tokens), each page rounded up to the 512 B TMA
/// stride: with sources 2/8/14 at ratio 2 and 20 at ratio 1 that is 135,168 B
/// per rank (the ratio-2 index pages round 8448 B up to 8704 B). This
/// unaligned block sets how many layers' pages share one block
/// (`states_per_block`). With an MXFP8 KV cache, FlashMLA reads the
/// interleaved SWA (528 B) and compressed (288 B) records as rows of the whole
/// cache, so the block stride is a multiple of `lcm(528, 288)` = 3168 B and of
/// the 512 B page (`attention.py` `packed_block_stride_alignment`): 50,688 B,
/// which rounds the pool's block to 152,064 B. Every block of every group pays
/// that stride; the full-attention parts carry the rounding per token.
///
/// Every layer keeps a 128-token sliding window of 528 B MXFP8 rows in 32-token
/// blocks, eight layers to a group; `extra_swa_layers` adds a drafter's
/// sliding-window-only layers (DSpark: 3) to the same groups. vLLM's SWA
/// bounded replay (on by default) recomputes the window after a prefix hit
/// instead of reusing it. Each ratio-2 source's compressor keeps a ring of
/// eight fp32 [kv, score] rows, one block per request, also never reused.
/// vLLM reserves one null block.
/// The packed full-attention block every KV group's page matches (bytes),
/// and its per-ratio parts `(name, ratio, bytes per entry, padded bytes,
/// precision)`: a compressed KV row is one `nvfp4` record (e2m1 values, an
/// e4m3 scale per 16), an index key one `fp8_indexer` row (fp8 values, one
/// fp32 scale for the 128-wide key).
pub(crate) fn packed_full_block(
    model: &DeepseekV41ModelCfg,
) -> (u64, Vec<(&'static str, u32, u64, u64, KvPrecision)>) {
    const BLOCK_TOKENS: u64 = KV_BLOCK_SIZE as u64;
    let (record, index_row, swa_row) = (
        u64::from(NVFP4_RECORD_BYTES),
        u64::from(FP8_INDEXER_ROW_BYTES),
        u64::from(MXFP8_RECORD_BYTES),
    );
    let sources_at = |ratio: u32, indexed: bool| {
        model
            .kv_source_layer_ids
            .iter()
            .filter(|&&layer| model.compress_ratios[layer as usize] == ratio)
            .filter(|layer| !indexed || model.index_source_layer_ids.contains(layer))
            .count() as u64
    };

    // The unaligned full-attention block (the packing anchor) and its stride.
    let mut block = 0;
    let mut full_parts = Vec::new();
    for (ratio, kv_name, index_name) in [(2, "c2_kv", "c2_indexer"), (1, "c1_kv", "c1_indexer")] {
        let entries = BLOCK_TOKENS / u64::from(ratio);
        let (kv_layers, index_layers) = (sources_at(ratio, false), sources_at(ratio, true));
        let (kv_page, index_page) = (
            kv_page_bytes(entries, record),
            kv_page_bytes(entries, index_row),
        );
        block += kv_layers * kv_page + index_layers * index_page;
        full_parts.push((
            kv_name,
            ratio,
            kv_layers * record,
            kv_layers * kv_page / entries,
            KvPrecision::of(DType::Nvfp4E2m1),
        ));
        full_parts.push((
            index_name,
            ratio,
            index_layers * index_row,
            index_layers * index_page / entries,
            KvPrecision::block_scaled(ElementType::Fp8E4m3, ElementType::Fp32, 128),
        ));
    }
    let stride_align = lcm(KV_PAGE_ALIGN, lcm(swa_row, record));
    let stride = block.div_ceil(stride_align) * stride_align;
    // The stride rounding, per token, carried by the last ratio-1 part.
    let rounding = stride - block;
    assert_eq!(
        rounding % BLOCK_TOKENS,
        0,
        "block stride rounding must split per token"
    );
    if let Some(last) = full_parts.last_mut() {
        last.3 += rounding / BLOCK_TOKENS;
    }
    (block, full_parts)
}

pub(crate) const KV_PAGE_ALIGN: u64 = 512;

pub(crate) fn kv_page_bytes(entries: u64, bytes: u64) -> u64 {
    (entries * bytes).div_ceil(KV_PAGE_ALIGN) * KV_PAGE_ALIGN
}

/// SWA layers (body plus `extra_swa_layers` draft layers) whose 32-token pages
/// pack into page-size-matched KV cache groups: vLLM's
/// `kv cache group sizes (32 x6, 128, 8)` for DSpark.
pub(crate) fn swa_kv_groups(model: &DeepseekV41ModelCfg, extra_swa_layers: u32) -> u32 {
    let (block, _) = packed_full_block(model);
    let swa_layers = model.compress_ratios.len() as u64 + u64::from(extra_swa_layers);
    let pages =
        swa_layers * kv_page_bytes(u64::from(SWA_BLOCK_SIZE), u64::from(MXFP8_RECORD_BYTES));
    pages.div_ceil(block) as u32
}

/// Compressed (ratio > 1) KV sources and the bytes of one layer's compressor
/// ring state (8 rows of `2 x head_dim` fp32).
pub(crate) fn compressor_ring(model: &DeepseekV41ModelCfg) -> (u64, u64) {
    const RING_ROWS: u64 = 8;
    const FP32: u64 = 4;
    let ring_layers = model
        .kv_source_layer_ids
        .iter()
        .filter(|&&layer| model.compress_ratios[layer as usize] > 1)
        .count() as u64;
    (
        ring_layers,
        RING_ROWS * 2 * u64::from(model.head_dim) * FP32,
    )
}

/// KV cache groups by kind: the SWA groups (32-token blocks), the one packed
/// full-attention group (128-token blocks) and the compressor-ring groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeepseekV41KvGroups {
    pub swa: u32,
    pub full: u32,
    pub ring: u32,
}

pub(crate) fn kv_groups(model: &DeepseekV41ModelCfg, extra_swa_layers: u32) -> DeepseekV41KvGroups {
    let (block, _) = packed_full_block(model);
    let (ring_layers, ring_layer_bytes) = compressor_ring(model);
    DeepseekV41KvGroups {
        swa: swa_kv_groups(model, extra_swa_layers),
        full: 1,
        ring: (ring_layers * kv_page_bytes(1, ring_layer_bytes)).div_ceil(block) as u32,
    }
}

/// One pipeline stage's cache: [`kv_cache_layout`]'s page rules applied to
/// the stage's own layers `[start, end)` at TP1 (each PP rank allocates and
/// packs only what it holds), plus a copy of each KV source in `copies`
/// (`(source layer, keeps its index K)`): a source another stage computes
/// whose compressed cache (and index K cache) this stage's layers read. A
/// copy adds its compressed pages but no compressor ring (the compressor runs
/// on the source's own stage). A stage holding no compressed cache (layers
/// 0-1 alone hold only sliding windows) has no full-attention block: its SWA
/// rows sit in 32-token pages with no stride padding.
pub(crate) fn stage_kv_cache_layout(
    model: &DeepseekV41ModelCfg,
    layers: &[u32],
    copies: &[(u32, bool)],
) -> KvCacheLayout {
    assert!(
        !layers.is_empty()
            && layers.windows(2).all(|w| w[0] < w[1])
            && *layers.last().unwrap() < model.num_layers,
        "stage layers {layers:?}"
    );
    // A synthetic layer list: the copied sources first, then the stage's
    // layers in order, so the packing helpers index ratios by position.
    let copied = copies.len() as u32;
    let rebase = |ids: &[u32]| -> Vec<u32> {
        ids.iter()
            .filter_map(|id| layers.iter().position(|l| l == id))
            .map(|position| position as u32 + copied)
            .collect()
    };
    let mut stage = model.clone();
    stage.compress_ratios = copies
        .iter()
        .map(|&(source, _)| model.compress_ratios[source as usize])
        .chain(layers.iter().map(|&l| model.compress_ratios[l as usize]))
        .collect();
    stage.kv_source_layer_ids = (0..copied)
        .chain(rebase(&model.kv_source_layer_ids))
        .collect();
    stage.index_source_layer_ids = copies
        .iter()
        .enumerate()
        .filter(|(_, &(_, indexed))| indexed)
        .map(|(position, _)| position as u32)
        .chain(rebase(&model.index_source_layer_ids))
        .collect();
    let swa_layers = layers.len() as u64;
    if !stage.kv_source_layer_ids.is_empty() {
        let mut own = stage.clone();
        own.kv_source_layer_ids.retain(|&id| id >= copied);
        let (ring_layers, _) = compressor_ring(&own);
        return kv_cache_layout_over(&stage, 1, swa_layers, ModelRole::Target, ring_layers);
    }
    let swa_row = u64::from(MXFP8_RECORD_BYTES);
    KvCacheLayout::new()
        .with_part(
            KvCachePart::sliding_window(
                "swa",
                model.sliding_window,
                swa_layers * swa_row,
                KvPrecision::of(DType::Mxfp8E4m3),
            )
            .not_prefix_reusable()
            .replicated(1),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(KV_BLOCK_SIZE),
            fixed_device_bytes: swa_layers * kv_page_bytes(u64::from(SWA_BLOCK_SIZE), swa_row),
        })
}

pub fn kv_cache_layout(
    model: &DeepseekV41ModelCfg,
    tp_size: u32,
    extra_swa_layers: u32,
) -> KvCacheLayout {
    let swa_layers = model.compress_ratios.len() as u64 + u64::from(extra_swa_layers);
    let swa_model = if extra_swa_layers > 0 {
        ModelRole::TargetAndDraft
    } else {
        ModelRole::Target
    };
    let (ring_layers, _) = compressor_ring(model);
    kv_cache_layout_over(model, tp_size, swa_layers, swa_model, ring_layers)
}

/// [`kv_cache_layout`] with the sliding-window layer count and the
/// compressor-ring layer count given explicitly (a pipeline stage's own
/// layers; a stage holding a copy of another stage's KV source keeps its
/// compressed pages but not its ring). `swa_model` says whose layers the
/// sliding windows are: a drafter's windows join the target's.
pub(crate) fn kv_cache_layout_over(
    model: &DeepseekV41ModelCfg,
    tp_size: u32,
    swa_layers: u64,
    swa_model: ModelRole,
    ring_layers: u64,
) -> KvCacheLayout {
    let page = kv_page_bytes;
    let swa_row = u64::from(MXFP8_RECORD_BYTES);
    let (block, full_parts) = packed_full_block(model);
    let stride_align = lcm(KV_PAGE_ALIGN, lcm(swa_row, u64::from(NVFP4_RECORD_BYTES)));
    let stride = block.div_ceil(stride_align) * stride_align;

    let tp = tp_size;
    let mut layout = KvCacheLayout::new();
    // A pipeline stage may hold no source of one ratio; that part is absent.
    for (name, ratio, bytes, padded, precision) in full_parts.into_iter().filter(|part| part.2 > 0)
    {
        layout = layout.with_part(
            KvCachePart::compressed(name, ratio, bytes, precision)
                .padded_to(padded)
                .replicated(tp),
        );
    }
    // A kind whose layers' pages fill whole groups pays a stride per group.
    let groups = |pages: u64| pages.div_ceil(block);

    let swa_block = u64::from(SWA_BLOCK_SIZE);
    // `swa_kv_groups` for this layer count.
    let swa_groups = (swa_layers * page(swa_block, swa_row)).div_ceil(block);
    let (_, ring_layer_bytes) = compressor_ring(model);
    layout = layout.with_part(
        KvCachePart::sliding_window(
            "swa",
            model.sliding_window,
            swa_layers * swa_row,
            KvPrecision::of(DType::Mxfp8E4m3),
        )
        .held_by(swa_model)
        .padded_to(swa_groups * stride / swa_block)
        .not_prefix_reusable()
        .replicated(tp),
    );
    // A pipeline stage whose sources need no compressor ring has no ring part.
    if ring_layers * ring_layer_bytes > 0 {
        layout = layout.with_part(
            KvCachePart::per_request(
                "compressor_ring",
                ring_layers * ring_layer_bytes,
                KvPrecision::FP32,
            )
            .padded_to(groups(ring_layers * page(1, ring_layer_bytes)) * stride)
            .not_prefix_reusable()
            .replicated(tp),
        );
    }
    layout.with_engine(EngineOverhead {
        block_tokens: Some(KV_BLOCK_SIZE),
        fixed_device_bytes: stride * u64::from(tp),
    })
}

pub(crate) fn lcm(a: u64, b: u64) -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    a / gcd(a, b) * b
}
