//! DP attention with EP experts, under vLLM or DeepInfer: the deployment parameters, the engines' kernels and rules.

use crate::contract::kv_layout::{
    EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, ModelRole, PartStorage,
};
use crate::contract::{ArchGroupInput, UnifiedArchInput};
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::BuildError;
use crate::unison::model::deepseek_v41::config as deepseek_v41_config;
use crate::unison::model::deepseek_v41::config::{
    layer_input, prefill_pairs, replay_rows, BoundedReplay, DeepseekV41AttentionEntry,
    DeepseekV41CudaGraphs, DeepseekV41ModelCfg, DeepseekV41Step, EngineRules, GraphMode,
    LayerInput,
};

/// One rank's view of the layer.
#[derive(Clone, Debug, Default)]
pub struct DeepseekV41MoeFfnDpRankInput {
    /// Rows the rank's dense kernels run (graph padding included).
    pub num_tokens: u32,
    /// Of those, the scheduled (non-padding) rows.
    pub scheduled_tokens: u32,
    /// `mhc_overlap_live(..)` on this rank's rows.
    pub mhc_overlap: bool,
}

/// The group-wide exchange: every rank's rows, and what the collectives move.
#[derive(Clone, Debug, Default)]
pub struct DeepseekV41MoeFfnDpEpWorkletInput {
    pub ranks: Vec<DeepseekV41MoeFfnDpRankInput>,
    /// Rows each rank contributes to the all-gather and receives back.
    pub collective_tokens: Vec<u32>,
}

pub(crate) const ARCH_KIND: &str = "deepseek_v41_vllm_dp_attn_ep_moe";

/// DP ranks of the captured deployment (also its EP group); the default of
/// [`DeepseekV41VllmDpParallel::dp_size`] and the DSpark wrapper's size.
pub(crate) const DP_SIZE: u32 = 4;

pub(crate) const COLLECTIVE_BACKENDS: &[&str] = &["vllm_pynccl"];

/// Rows of the whole Engram table at TP1 (DP4 server log `engram.py:1134`,
/// layer 1: "384006168 rows x 256"): the lookup kind's table identity.
pub(crate) const ENGRAM_TABLE_ROWS_TP1: u64 = 384_006_168;

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

#[derive(Clone, Debug)]
pub struct DeepseekV41VllmDpParallel {
    pub gpu_name: String,
    /// Resolved `--max-model-len` ([`tp_arch::resolve_max_model_len`]).
    pub max_model_len: u32,
    /// vLLM's decoder SWA bounded replay ([`BoundedReplay`], on by default).
    pub decoder_swa_bounded_replay: bool,
    /// `--max-num-batched-tokens` per rank (the chunk size).
    pub max_num_batched_tokens: u32,
    /// `--cudagraph-capture-sizes` per rank (PIECEWISE token sizes; empty =
    /// eager), as for the TP arch ([`DeepseekV41CudaGraphs`]).
    pub cudagraph_capture_sizes: Vec<u32>,
    /// `Some`: the DeepInfer engine's kernels on the same layer skeleton.
    pub deepinfer: Option<DeepInferEngine>,
    /// DP ranks of one replica, which are also its EP group.
    pub dp_size: u32,
}

/// DeepInfer (deepseek-ai/DeepInfer a679bb8) on the DP4/EP4 skeleton: the MoE
/// is DeepGEMM's mega MoE over `num_experts + num_redundant_experts` physical
/// slots, the dense linears are DeepGEMM's MXFP8 GEMM, and YoCo prefill
/// truncation is the bounded-replay cut keeping `yoco_keep_tokens` rows per
/// request (DeepInfer `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS`, its benchmark's
/// `--yoco_clip` 140 = window 128 + 12 backtracking tokens). DeepInfer's own
/// kinds price the mHC boundaries (DeepGEMM `mega_mhc` at every attention and
/// FFN entry, TileKernels' shifted pre and post at layer 0, the Engram layers
/// and the head; no mHC overlap path), the prefill indexer scoring (FP4 MQA
/// logits, the layer-20 candidate scheme, DeepSelect top-k) and the prefill
/// core attention (FlashMLA `fused_norm_rope_attn_rope_cast`). Decode
/// attention and indexer, norms and the remaining small launches keep the
/// vLLM fork's leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepInferEngine {
    /// EPLB redundant expert slots over the EP group (`num_extra_experts`).
    pub num_redundant_experts: u32,
    /// `None`: YoCo truncation off (every layer runs every row).
    pub yoco_keep_tokens: Option<u32>,
    /// Price the Engram table fetch (the prologue's lookups). DeepInfer reads
    /// the tables from host memory over GPU-initiated RDMA (DeepEP
    /// EngramBuffer, NCCL GIN), which this arch does not model: when on, the
    /// vLLM host-UVA lookup stands in. Off leaves the fetch out; the Engram
    /// blocks' own compute stays.
    pub engram_fetch: bool,
    /// The benchmark's forced load balance: uniform random distinct slots
    /// instead of the router's experts (`SlotPlacement::ForcedBalance`).
    pub force_load_balance: bool,
    /// A request's prompt chunk in a prefill batch: the length of the
    /// contiguous corpus segments the mega MoE's routes are drawn in.
    /// `None`: independent tokens.
    pub prefill_chunk_tokens: Option<u32>,
    /// `max_num_seqs`: sizes the reserved state slots
    /// ([`deepinfer_kv_cache_layout`]).
    pub max_num_seqs: u32,
}

/// DeepInfer's KV cache (`worker/cache_engine.py`, `KVCacheManager` and
/// `StateBlock`), for the KV sources a GPU holds: its own `sources` and the
/// `copies` of sources another pipeline stage computes, with a sliding window
/// on `window_layers` body layers and `mtp_window_layers` MTP layers.
///
/// Paged, 128-token blocks: each KV source keeps its compressed rows (V41
/// FP4: `head_dim / 2` data + one e4m3 scale per 16 = 288 B) and, as the
/// index-K source (`index_k_source_layer_ids` defaults to the KV sources,
/// `hugging_face/config.py`), its FP4 indexer K (`index_head_dim / 2` + one
/// UE8M0 per 32 = 68 B), each page 32 B aligned; the block stride rounds to
/// `lcm(128, 288)` (DeepGEMM's 128 B block alignment and the main record).
/// For DeepSeek-V4.1-Flash that is 114,048 B per block, 891 B per token.
///
/// Per sequence, a state slot outside the pool: every layer's sliding window
/// (MXFP8 528 B rows) of `window + backtrack` rows, plus under YoCo the
/// prefill-store extra (128) and the kept rows; and each owning ratio-2
/// source's compressor ring of `ratio + backtrack - 1` fp32 `[kv, score]`
/// rows (the `use_kproj` indexer keeps no state). The slot rounds to
/// `lcm(32, 528)`. DeepInfer reserves `int(1.2 x max_num_seqs) + 1` slots
/// twice (state store and copy buffer, `worker/base.py`) before sizing the
/// pool, and one block and one slot are never handed out: the engine's fixed
/// bytes.
///
/// The slot's contents are listed as the model's parts, stored in
/// [`PartStorage::PreallocatedSlots`]: `swa`, the model's window of every
/// layer (MTP layers included, so target and draft), and `compressor_ring`,
/// the rings as the slot sizes them. The engine's extras (backtrack and YoCo
/// rows, alignment, the 1.2x + 1 slots twice) are only in the fixed bytes,
/// which is all the pool is charged for the slots.
pub(crate) fn deepinfer_kv_cache_layout(
    model: &DeepseekV41ModelCfg,
    sources: &[u32],
    copies: &[u32],
    window_layers: u64,
    mtp_window_layers: u64,
    engine: &DeepInferEngine,
) -> KvCacheLayout {
    let swa_layers = window_layers + mtp_window_layers;
    // DeepInfer engine defaults (`environ.py`): DEEPINFER_USE_NEXTN_DECODE 5,
    // so backtracking max(1, 5 + 1); DEEPINFER_PREFILL_STORE_EXTRA_SIZE 128
    // (on whenever YoCo truncates, `examples/benchmark.py`);
    // DEEPINFER_NUM_STATE_SLOTS_RATIO 1.2.
    const BACKTRACK: u64 = 6;
    const STORE_EXTRA: u64 = 128;
    const BLOCK_TOKENS: u64 = 128;
    const BLOCK_ALIGN: u64 = 128;
    const FP32: u64 = 4;
    let head_dim = u64::from(model.head_dim);
    let record = head_dim / 2 + head_dim / 16;
    let index_row = u64::from(model.index_head_dim) / 2 + u64::from(model.index_head_dim) / 32;
    let swa_row = head_dim + head_dim / 32;
    debug_assert_eq!(
        record,
        u64::from(crate::timing::kernels::compressed_sparse_mla_rope_cast::NVFP4_RECORD_BYTES)
    );
    let align = |n: u64, to: u64| n.div_ceil(to) * to;

    let held: Vec<u32> = copies.iter().chain(sources).copied().collect();
    let mut block = 0;
    let mut parts = Vec::new();
    for (ratio, kv_name, index_name) in [(2, "c2_kv", "c2_indexer"), (1, "c1_kv", "c1_indexer")] {
        let n = held
            .iter()
            .filter(|&&layer| model.compress_ratios[layer as usize] == ratio)
            .count() as u64;
        let entries = BLOCK_TOKENS / u64::from(ratio);
        let (kv_page, index_page) = (align(entries * record, 32), align(entries * index_row, 32));
        block += n * (kv_page + index_page);
        parts.push((
            kv_name,
            ratio,
            n * record,
            n * kv_page / entries,
            KvPrecision::of(DType::Nvfp4E2m1),
        ));
        parts.push((
            index_name,
            ratio,
            n * index_row,
            n * index_page / entries,
            KvPrecision::of(DType::Mxfp4E2m1),
        ));
    }
    let stride = align(block, lcm_u64(BLOCK_ALIGN, record));
    let rounding = stride - block;
    assert_eq!(
        rounding % BLOCK_TOKENS,
        0,
        "block stride rounding must split per token"
    );
    if let Some(last) = parts.iter_mut().rev().find(|part| part.2 > 0) {
        last.3 += rounding / BLOCK_TOKENS;
    }

    let keep = engine
        .yoco_keep_tokens
        .map_or(0, |keep| STORE_EXTRA + u64::from(keep));
    let window_rows = u64::from(model.sliding_window) + BACKTRACK + keep;
    let rings = sources
        .iter()
        .filter(|&&layer| model.compress_ratios[layer as usize] > 1)
        .map(|&layer| {
            (u64::from(model.compress_ratios[layer as usize]) + BACKTRACK - 1) * 2 * head_dim * FP32
        })
        .sum::<u64>();
    let slot = align(
        swa_layers * align(window_rows * swa_row, 32) + rings,
        lcm_u64(32, swa_row),
    );
    let slots = u64::from(engine.max_num_seqs) * 6 / 5 + 1;

    let mut layout = KvCacheLayout::new();
    for (name, ratio, bytes, padded, precision) in parts.into_iter().filter(|part| part.2 > 0) {
        layout = layout
            .with_part(KvCachePart::compressed(name, ratio, bytes, precision).padded_to(padded));
    }
    if swa_layers > 0 {
        let window_model = match mtp_window_layers {
            0 => ModelRole::Target,
            _ => ModelRole::TargetAndDraft,
        };
        layout = layout.with_part(
            KvCachePart::sliding_window(
                "swa",
                model.sliding_window,
                swa_layers * swa_row,
                KvPrecision::of(DType::Mxfp8E4m3),
            )
            .held_by(window_model)
            .not_prefix_reusable()
            .stored_in(PartStorage::PreallocatedSlots),
        );
    }
    if rings > 0 {
        layout = layout.with_part(
            KvCachePart::per_request("compressor_ring", rings, KvPrecision::FP32)
                .not_prefix_reusable()
                .stored_in(PartStorage::PreallocatedSlots),
        );
    }
    layout.with_engine(EngineOverhead {
        block_tokens: Some(BLOCK_TOKENS as u32),
        fixed_device_bytes: 2 * slots * slot + stride,
    })
}

pub(crate) fn lcm_u64(a: u64, b: u64) -> u64 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

/// DeepGEMM `fp8_fp4_gemm_nt` with MXFP8 activations and weights (DeepInfer
/// `layers/linear.py` `apply_weight_fp8`).
pub(crate) const DEEPINFER_GEMM_BACKENDS: &[&str] = &["deepgemm_mxfp8"];

/// The grouped o_a projection: DeepGEMM `fp8_einsum` with an FP8 output pair
/// (DeepInfer's V4 attention `wv`).
pub(crate) const DEEPINFER_WO_A_BACKENDS: &[&str] =
    &["deepgemm_mxfp8_einsum_grouped_o_proj_fp8_out"];

pub(crate) const DEEPINFER_MEGA_MOE_BACKENDS: &[&str] = &["deepgemm_sm100"];

/// DeepGEMM `bf16_mega_gate` (DeepInfer `v4_modules/mlp.py` `use_mega_gate`).
pub(crate) const DEEPINFER_MEGA_GATE_BACKENDS: &[&str] = &["deepgemm_sm100"];

/// TileKernels `engram_gate_fwd` (DeepInfer `v4_modules/engram.py`).
pub(crate) const DEEPINFER_ENGRAM_GATE_BACKENDS: &[&str] = &["tile_kernels"];

/// DeepGEMM `mega_mhc` with the FP8 cast (DeepInfer `hc.py` `_mega_mhc`).
pub(crate) const DEEPINFER_MEGA_MHC_BACKENDS: &[&str] = &["deepgemm_sm100"];

/// TileKernels' unfused `mhc_post_fwd` and shifted pre (DeepInfer `hc.py`).
pub(crate) const DEEPINFER_MHC_UNFUSED_BACKENDS: &[&str] = &["tile_kernels"];

/// FlashMLA `fused_norm_rope_attn_rope_cast.prefill`.
pub(crate) const DEEPINFER_PREFILL_ATTN_BACKENDS: &[&str] = &["flashmla_deepinfer"];

/// DeepGEMM `fp8_fp4_(sparse_)mqa_logits` and the sparse schedule.
pub(crate) const DEEPINFER_INDEX_LOGITS_BACKENDS: &[&str] = &["deepgemm_sm100"];

/// `deep_gemm.bf16_gemm_nt` into fp32 logits: DeepGEMM hands the plain-store
/// case to cuBLASLt (`smxx_cublaslt.hpp`).
pub(crate) const DEEPINFER_LM_HEAD_BACKENDS: &[&str] = &["deepgemm_cublaslt"];

/// DeepInfer's FlashMLA decode (`compressed_sparse_mla_rope_cast` mode decode).
pub(crate) const DEEPINFER_DECODE_ATTN_BACKENDS: &[&str] = &["flashmla_deepinfer"];

/// DeepGEMM's FP4 paged decode logits (`fp8_fp4_paged_mqa_logits`).
pub(crate) const DEEPINFER_INDEX_DECODE_LOGITS_BACKENDS: &[&str] = &["deepgemm_fp4"];

pub(crate) const DEEPINFER_CANDIDATE_BLOCK_MAX_BACKENDS: &[&str] = &["tilelang"];

pub(crate) const DEEPINFER_TOPK_BACKENDS: &[&str] = &["deep_select"];

/// DeepInfer's TileLang KV launches around the prefill attention (paged loads
/// and stores, fused norm/RoPE/cast, compressor, index assembly, `_norm_kernel`).
pub(crate) const DEEPINFER_KV_BACKENDS: &[&str] = &["tilelang"];

/// The `kv_swa_cur.copy_` DtoD memcpy.
pub(crate) const DEEPINFER_MEMCPY_BACKENDS: &[&str] = &["torch_memcpy_deepinfer"];

/// DeepInfer's KV page (`ModelMetadata.resolved_tokens_per_block`).
pub(crate) const DEEPINFER_BLOCK_SIZE: u32 = 128;

/// `DEEPINFER_MAX_BACKTRACKING_TOKENS`' default, `max(v, nextn + 1)` with
/// `nextn` 5 (`environ.py`): each request's SWA ring holds this many tokens
/// past the window.
pub(crate) const DEEPINFER_BACKTRACKING_TOKENS: u32 = 6;

/// The checks DP attention + EP experts needs, and its rules: vLLM's, or DeepInfer's.
pub(crate) fn engine_rules(
    model: &DeepseekV41ModelCfg,
    parallel: &DeepseekV41VllmDpParallel,
    demand: &ExpertDemand,
) -> std::result::Result<EngineRules, BuildError> {
    if !(1..=model.max_position_embeddings).contains(&parallel.max_model_len) {
        return Err(fit_failed(format!(
            "max_model_len must be 1..={} (max_position_embeddings), got {}",
            model.max_position_embeddings, parallel.max_model_len
        )));
    }
    let dp_size = parallel.dp_size;
    if model.num_experts % dp_size != 0 {
        return Err(fit_failed(format!(
            "{} routed experts must split over {dp_size} EP ranks",
            model.num_experts
        )));
    }
    if let Some(engine) = &parallel.deepinfer {
        let slots = model.num_experts + engine.num_redundant_experts;
        if slots % dp_size != 0 {
            return Err(fit_failed(format!(
                "{slots} physical expert slots ({} experts + {} redundant) must split over \
                 {dp_size} EP ranks",
                model.num_experts, engine.num_redundant_experts
            )));
        }
    }
    if demand.num_experts() != model.num_experts as usize {
        return Err(fit_failed(format!(
            "expert demand covers {} experts, expected {}",
            demand.num_experts(),
            model.num_experts
        )));
    }
    if parallel.deepinfer.is_some() {
        // The mega MoE prices each layer from its own routes.
        for layer in 0..model.num_layers {
            demand
                .layer(layer as usize)
                .map_err(|err| fit_failed(format!("mega MoE demand: {err:#}")))?;
        }
    }
    let first = model.layer_kind(0);
    if first.engram || first.attention.entry != DeepseekV41AttentionEntry::Layer0Pre {
        return Err(fit_failed("layer 0 must be the plain layer-0 entry"));
    }
    let replay_on = match &parallel.deepinfer {
        Some(engine) => engine.yoco_keep_tokens.is_some(),
        None => parallel.decoder_swa_bounded_replay,
    };
    let replay = if replay_on {
        let mut rule = BoundedReplay::from_model(model)?;
        if let Some(keep) = parallel
            .deepinfer
            .and_then(|engine| engine.yoco_keep_tokens)
        {
            if keep < rule.window {
                return Err(fit_failed(format!(
                    "yoco_keep_tokens {keep} must cover the sliding window {}",
                    rule.window
                )));
            }
            rule.window = keep;
        }
        Some(rule)
    } else {
        None
    };
    Ok(EngineRules {
        replay,
        kv_cache_layout: match &parallel.deepinfer {
            Some(engine) => deepinfer_kv_cache_layout(
                model,
                &model.kv_source_layer_ids,
                &[],
                // DeepInfer keeps a window slot for each MTP layer too.
                u64::from(model.num_layers),
                u64::from(deepseek_v41_config::MTP_LAYERS),
                engine,
            ),
            None => deepseek_v41_config::kv_cache_layout(model, 1, 0),
        },
        graphs: DeepseekV41CudaGraphs::new(
            &parallel.cudagraph_capture_sizes,
            deepseek_v41_config::MAX_NUM_SEQS,
            &[1],
        ),
    })
}

pub(crate) fn ffn_rank_input(rank: &LayerInput) -> DeepseekV41MoeFfnDpRankInput {
    DeepseekV41MoeFfnDpRankInput {
        num_tokens: rank.rows,
        scheduled_tokens: rank.scheduled_rows,
        mhc_overlap: rank.attention.mhc_overlap,
    }
}

/// One batch (the whole step, or the replay batch) on every rank, and the
/// collectives' per-rank inputs.
#[derive(Clone, Debug)]
pub(crate) struct DpLayerInput {
    pub ranks: Vec<LayerInput>,
    pub exchange: DeepseekV41MoeFfnDpEpWorkletInput,
}

impl DpLayerInput {
    pub(crate) fn new(ranks: Vec<LayerInput>) -> Self {
        let ffn: Vec<_> = ranks.iter().map(ffn_rank_input).collect();
        Self {
            exchange: DeepseekV41MoeFfnDpEpWorkletInput {
                collective_tokens: ffn.iter().map(|rank| rank.num_tokens).collect(),
                ranks: ffn,
            },
            ranks,
        }
    }

    /// No rank runs a row (an empty deferred back pass).
    pub(crate) fn idle(&self) -> bool {
        self.ranks.iter().all(|rank| rank.rows == 0)
    }
}

/// A DP step, normalized: the graph mode every rank agreed on, the batch
/// before the replay cut (the whole forward when nothing replays), the replay
/// batch, and each rank's logits rows.
#[derive(Clone, Debug)]
pub(crate) struct DpStep {
    /// For a wrapper (the DSpark drafter) that follows the target's graph.
    #[allow(dead_code)]
    pub mode: GraphMode,
    pub full: DpLayerInput,
    pub replay: Option<DpLayerInput>,
    pub logits_rows: Vec<u32>,
    /// The replay batch is a deferred back pass (see
    /// [`tp_arch::NormalizedInput::deferred`]).
    pub deferred: bool,
}

/// One rank's no-spec step: each decode request is one row after its
/// resident KV.
pub(crate) fn rank_step(
    rank: usize,
    group: &ArchGroupInput,
    max_model_len: u32,
) -> std::result::Result<DeepseekV41Step, String> {
    let prefill = prefill_pairs(&group.prefill_chunk_pairs, max_model_len)
        .map_err(|reason| format!("rank {rank}: {reason}"))?;
    let prefill_tokens: u32 = prefill.iter().map(|&(q, _)| q).sum();
    let decode = group
        .decode_kv_lens
        .iter()
        .enumerate()
        .map(|(request, &kv)| {
            if (1..max_model_len).contains(&kv) {
                Ok((1, kv + 1))
            } else {
                Err(format!(
                    "rank {rank} decode request {request} resident KV {kv} must be in \
                     1..{max_model_len}"
                ))
            }
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let decode_tokens = decode.len() as u32;
    if group.prefill_tokens != prefill_tokens
        || group.decode_tokens != decode_tokens
        || group.batch_tokens != prefill_tokens + decode_tokens
    {
        return Err(format!("rank {rank} token accounting is inconsistent"));
    }
    Ok(DeepseekV41Step { prefill, decode })
}

pub(crate) fn query_lens(step: &DeepseekV41Step) -> Vec<u32> {
    step.prefill
        .iter()
        .chain(&step.decode)
        .map(|&(q, _)| q)
        .collect()
}

/// vLLM's DP step agreement over per-rank steps (`dp_utils.py`
/// `sync_cudagraph_and_dp_padding`): an idle rank joins with a dummy uniform
/// decode of one request at `uniform_query_len` rows (`execute_dummy_batch`,
/// no sampled row); if any rank must run eager
/// every rank runs eager on its own rows (ragged collectives); a FULL decode
/// graph only when every rank's step is a uniform decode, all padded to the
/// busiest rank's FULL request count; otherwise every rank pads to the
/// busiest rank's PIECEWISE token size. `uniform_query_len` is 1 without
/// speculation and the verify width with it; `logits_rows` gives each rank's
/// sampled rows.
///
/// Bounded replay: the ranks replay together (the replay batch is one more
/// graph launch around the collectives), when any rank's step replays by the
/// TP rule ([`replay_rows`]); every rank then keeps its requests' last
/// `window` rows (a dummy keeps its `uniform_query_len` rows) and pads to
/// the busiest rank's replay graph ([`DeepseekV41CudaGraphs::replay_rows`]).
pub(crate) fn normalize_dp_steps(
    graphs: &DeepseekV41CudaGraphs,
    steps: &[DeepseekV41Step],
    uniform_query_len: u32,
    logits_rows: Vec<u32>,
    replay: Option<&BoundedReplay>,
) -> DpStep {
    // `execute_dummy_batch` -> `_dummy_run(uniform_decode_query_len,
    // uniform_decode=True)`: one request of `uniform_query_len` rows, a
    // uniform decode, so it never knocks the step out of a FULL graph. Its
    // rows attend after one resident token.
    let dummy = DeepseekV41Step {
        prefill: Vec::new(),
        decode: vec![(uniform_query_len, uniform_query_len + 1)],
    };
    let steps: Vec<&DeepseekV41Step> = steps
        .iter()
        .map(|step| {
            if step.request_count() == 0 {
                &dummy
            } else {
                step
            }
        })
        .collect();
    let lens: Vec<Vec<u32>> = steps.iter().map(|step| query_lens(step)).collect();
    let modes: Vec<GraphMode> = lens
        .iter()
        .map(|lens| graphs.step_graph(lens, uniform_query_len).0)
        .collect();
    let tokens: Vec<u32> = lens.iter().map(|lens| lens.iter().sum()).collect();
    let mode = if modes.contains(&GraphMode::Eager) {
        GraphMode::Eager
    } else if modes.iter().all(|&mode| mode == GraphMode::Full) {
        GraphMode::Full
    } else {
        GraphMode::Piecewise
    };
    let busiest_tokens = tokens.iter().copied().max().unwrap_or(0);
    let rows: Vec<u32> = match mode {
        GraphMode::Eager => tokens,
        GraphMode::Full => {
            let requests = steps.iter().map(|s| s.request_count()).max().unwrap_or(1);
            let padded = graphs
                .full_decode_requests(requests, uniform_query_len)
                .expect("every rank holds a FULL graph, so the busiest one does");
            vec![padded * uniform_query_len; steps.len()]
        }
        GraphMode::Piecewise => {
            let padded = graphs
                .piecewise_rows(busiest_tokens)
                .expect("no rank runs eager, so the busiest one fits a graph");
            vec![padded; steps.len()]
        }
    };
    // MRV2 builds an idle rank's dummy batch with every row marked padding
    // (`InputBatch.make_dummy(..., is_padding=not is_profile)`): nothing it
    // runs is scheduled.
    let idle: Vec<bool> = steps
        .iter()
        .map(|&step| std::ptr::eq(step, &dummy))
        .collect();
    let unscheduled = |mut layer: LayerInput, idle: bool| {
        if idle {
            layer.scheduled_rows = 0;
        }
        layer
    };
    let full = DpLayerInput::new(
        steps
            .iter()
            .zip(&rows)
            .zip(&idle)
            .map(|((step, &rows), &idle)| {
                unscheduled(
                    layer_input(mode, rows, step.prefill.clone(), &step.decode),
                    idle,
                )
            })
            .collect(),
    );
    let replay = replay
        .filter(|rule| {
            steps
                .iter()
                .zip(&rows)
                .any(|(step, &rows)| replay_rows(graphs, rule, mode, rows, step).is_some())
        })
        .map(|rule| {
            let trimmed: Vec<(Vec<(u32, u32)>, u32)> = steps
                .iter()
                .map(|step| {
                    let prefill: Vec<(u32, u32)> = step
                        .prefill
                        .iter()
                        .map(|&(q, context)| (q.min(rule.window), context))
                        .collect();
                    let kept = prefill.iter().map(|&(q, _)| q).sum::<u32>()
                        + step
                            .decode
                            .iter()
                            .map(|&(q, _)| q.min(rule.window))
                            .sum::<u32>();
                    (prefill, kept)
                })
                .collect();
            let busiest = trimmed.iter().map(|&(_, kept)| kept).max().unwrap_or(0);
            let late_rows = graphs.replay_rows(busiest, rule.window);
            DpLayerInput::new(
                steps
                    .iter()
                    .zip(trimmed)
                    .zip(&idle)
                    .map(|((step, (prefill, _)), &idle)| {
                        unscheduled(
                            layer_input(GraphMode::Piecewise, late_rows, prefill, &step.decode),
                            idle,
                        )
                    })
                    .collect(),
            )
        });
    DpStep {
        mode,
        full,
        replay,
        logits_rows,
        deferred: false,
    }
}

/// [`normalize_dp_steps`] with a deferred back pass (`back`, one list of
/// `(query, context)` pairs per rank): every rank's front batch is its own
/// step (idle ranks run the dummy), the late batch each rank's stashed rows
/// plus its decodes, padded to the busiest rank's replay graph (no rows on
/// any rank when nothing is flushed).
pub(crate) fn normalize_dp_deferred(
    graphs: &DeepseekV41CudaGraphs,
    steps: &[DeepseekV41Step],
    rule: &BoundedReplay,
    back: &[Vec<(u32, u32)>],
) -> DpStep {
    let logits_rows: Vec<u32> = steps
        .iter()
        .zip(back)
        .map(|(step, back)| back.len() as u32 + step.decode.len() as u32)
        .collect();
    let mut step = normalize_dp_steps(graphs, steps, 1, logits_rows, None);
    let kept: Vec<u32> = steps
        .iter()
        .zip(back)
        .map(|(step, back)| {
            back.iter().map(|&(q, _)| q).sum::<u32>()
                + step
                    .decode
                    .iter()
                    .map(|&(q, _)| q.min(rule.window))
                    .sum::<u32>()
        })
        .collect();
    let late_rows = match kept.iter().copied().max().unwrap_or(0) {
        0 => 0,
        busiest => graphs.replay_rows(busiest, rule.window),
    };
    step.replay = Some(DpLayerInput::new(
        steps
            .iter()
            .zip(back)
            .zip(&kept)
            .map(|((rank, back), &kept)| {
                let mut layer =
                    layer_input(GraphMode::Piecewise, late_rows, back.clone(), &rank.decode);
                layer.scheduled_rows = kept.min(late_rows);
                layer
            })
            .collect(),
    ));
    step.deferred = true;
    step
}

pub(crate) fn normalize_ranks(
    graphs: &DeepseekV41CudaGraphs,
    input: &UnifiedArchInput,
    dp: usize,
    max_model_len: u32,
    replay: Option<&BoundedReplay>,
) -> std::result::Result<DpStep, String> {
    if input.groups.len() != dp {
        return Err(format!(
            "expected one attention group per DP rank ({dp}), got {}",
            input.groups.len()
        ));
    }
    let steps = input
        .groups
        .iter()
        .enumerate()
        .map(|(rank, group)| rank_step(rank, group, max_model_len))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if !input.tokens_per_source_rank.is_empty() {
        let expected: Vec<u32> = input.groups.iter().map(|g| g.batch_tokens).collect();
        if input.tokens_per_source_rank != expected {
            return Err(format!(
                "tokens_per_source_rank {:?} must equal the groups' batch tokens {expected:?}",
                input.tokens_per_source_rank
            ));
        }
    }
    let back = match &input.back_pass {
        None => None,
        Some(groups) if groups.len() == dp => Some(
            groups
                .iter()
                .map(|entries| deepseek_v41_config::back_pairs(entries, max_model_len))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        ),
        Some(groups) => {
            return Err(format!(
                "back pass has {} groups, expected one per DP rank ({dp})",
                groups.len()
            ))
        }
    };
    let flushes = back
        .as_ref()
        .is_some_and(|back| back.iter().any(|entries| !entries.is_empty()));
    // A back-batching caller (`back_pass: Some`) may run an empty step: the
    // stash's knee probe prices its base `probe(∅)` that way.
    if steps.iter().all(|step| step.request_count() == 0) && back.is_none() {
        return Err("an iteration must carry at least one token".into());
    }
    if let Some(back) = back.filter(|_| flushes || steps.iter().any(|s| !s.prefill.is_empty())) {
        let rule = replay.ok_or("a deferred back pass needs the bounded-replay cut")?;
        return Ok(normalize_dp_deferred(graphs, &steps, rule, &back));
    }
    let logits_rows = steps.iter().map(DeepseekV41Step::request_count).collect();
    Ok(normalize_dp_steps(graphs, &steps, 1, logits_rows, replay))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch_selector::config::ModelSpec;
    use crate::unison::model::deepseek_v41::config::{mark_deepinfer_schedules, LayerKind};
    use crate::unison::op::compound::deepseek_v41_indexer::DeepseekV41CandidateRole;
    use std::path::Path;

    const CONFIG: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/config/deepseek_v41_flash.json"
    );

    fn cfg() -> DeepseekV41ModelCfg {
        let spec = ModelSpec {
            model_config: CONFIG.into(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
            unison: false,
        };
        DeepseekV41ModelCfg::from_json(Path::new(CONFIG), &spec).unwrap()
    }

    fn parallel() -> DeepseekV41VllmDpParallel {
        DeepseekV41VllmDpParallel {
            gpu_name: "NVIDIA B200".into(),
            max_model_len: 131_072,
            decoder_swa_bounded_replay: true,
            max_num_batched_tokens: 2048,
            cudagraph_capture_sizes: deepseek_v41_config::vllm_default_cudagraph_capture_sizes(
                2048,
            ),
            deepinfer: None,
            dp_size: DP_SIZE,
        }
    }

    fn graphs() -> DeepseekV41CudaGraphs {
        let p = parallel();
        DeepseekV41CudaGraphs::new(
            &p.cudagraph_capture_sizes,
            deepseek_v41_config::MAX_NUM_SEQS,
            &[1],
        )
    }

    fn uniform_demand() -> ExpertDemand {
        ExpertDemand::Popularity {
            layerwise_global_ppm: vec![vec![1_000_000 / 384; 384]; 40],
        }
    }

    fn group(prefill: &[(u32, u32)], decode: &[u32]) -> ArchGroupInput {
        let prefill_tokens: u32 = prefill.iter().map(|&(_, append)| append).sum();
        ArchGroupInput {
            prefill_chunk_pairs: prefill.to_vec(),
            decode_kv_lens: decode.to_vec(),
            prefill_tokens,
            decode_tokens: decode.len() as u32,
            batch_tokens: prefill_tokens + decode.len() as u32,
            ..Default::default()
        }
    }

    fn input(groups: Vec<ArchGroupInput>) -> UnifiedArchInput {
        UnifiedArchInput {
            groups,
            ..Default::default()
        }
    }

    fn normalize_input(
        graphs: &DeepseekV41CudaGraphs,
        input: &UnifiedArchInput,
        max_model_len: u32,
        replay: Option<&BoundedReplay>,
    ) -> std::result::Result<DpStep, String> {
        normalize_ranks(graphs, input, DP_SIZE as usize, max_model_len, replay)
    }

    fn engine(num_redundant_experts: u32) -> DeepInferEngine {
        DeepInferEngine {
            num_redundant_experts,
            yoco_keep_tokens: Some(140),
            engram_fetch: false,
            force_load_balance: false,
            prefill_chunk_tokens: None,
            max_num_seqs: 256,
        }
    }

    #[test]
    fn deepinfer_replays_its_kept_rows_and_needs_even_expert_slots() {
        let mut p = parallel();
        p.deepinfer = Some(engine(32));
        let rules = engine_rules(&cfg(), &p, &uniform_demand()).unwrap();
        assert_eq!(rules.replay.unwrap().window, 140);
        // 384 + 30 slots do not split over 4 ranks.
        p.deepinfer = Some(engine(30));
        assert!(engine_rules(&cfg(), &p, &uniform_demand()).is_err());
    }

    /// Catches the sparse candidate schedule priced on every consumer: they
    /// share one folded body unless the first one is its own kind.
    #[test]
    fn deepinfer_builds_the_candidate_schedule_on_the_first_consumer_only() {
        let model = cfg();
        let mut layers: Vec<_> = (0..40).map(|l| (l, model.layer_kind(l))).collect();
        assert!(layers.iter().all(|(_, kind)| !kind.candidate_metadata));
        mark_deepinfer_schedules(&mut layers);
        let with = |test: &dyn Fn(&LayerKind) -> bool| -> Vec<u32> {
            let held = layers.iter().filter(|(_, kind)| test(kind));
            held.map(|&(layer, _)| layer).collect()
        };
        assert_eq!(with(&|kind| kind.candidate_metadata), [24]);
        assert_eq!(
            with(&|kind| kind.attention.candidate == DeepseekV41CandidateRole::Consumer),
            [24, 28, 32, 36]
        );
    }

    #[test]
    fn kv_layout_is_one_rank_of_the_tp_layout() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let rules = engine_rules(&cfg(), &parallel(), &uniform_demand()).unwrap();
        let stride = 152_064;
        // Nothing replicated: one rank's packed block and null block.
        assert_eq!(rules.kv_cache_layout.engine.fixed_device_bytes, stride);
        // DP4/EP4 + DSpark capture (fork 5629b26146, 1017 checkpoint): rank 0
        // fit 493,892 blocks and logged "GPU KV cache size: 35,510,374 tokens,
        // Maximum concurrency for 131,072 tokens per request: 270.92x".
        let dspark = deepseek_v41_config::kv_cache_layout(&cfg(), 1, 3);
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&dspark, options, 493_892 * stride).unwrap();
        let concurrency = accounting.concurrency_at(131_072);
        assert!(
            (concurrency / 270.92 - 1.0).abs() < 0.005,
            "{concurrency} vs 270.92"
        );
    }

    #[test]
    fn idle_ranks_join_with_a_dummy_token_and_graph_steps_pad_to_the_busiest() {
        // Decode-only: ranks of 12, 5, 0 and 1 requests pad to graph 16.
        let step = normalize_input(
            &graphs(),
            &input(vec![
                group(&[], &[100; 12]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(step.mode, GraphMode::Full);
        assert!(step.full.ranks.iter().all(|rank| rank.rows == 16));
        assert_eq!(step.full.exchange.collective_tokens, vec![16; 4]);
        assert_eq!(step.logits_rows, vec![12, 5, 0, 1]);
        assert_eq!(step.full.ranks[2].attention.decode_kv_lens, vec![1]);
        // FULL graph at 16 rows: aux stream and mHC overlap on every rank.
        assert!(step.full.ranks.iter().all(|r| r.attention.aux_stream_live));
        assert!(step.full.exchange.ranks.iter().all(|r| r.mhc_overlap));
        // 17 requests on one rank: FULL graph 24 (no overlap above 16 rows).
        let wide = normalize_input(
            &graphs(),
            &input(vec![
                group(&[], &[100; 17]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(wide.mode, GraphMode::Full);
        assert!(wide.full.ranks.iter().all(|rank| rank.rows == 24));
        assert!(wide.full.exchange.ranks.iter().all(|r| !r.mhc_overlap));

        // One prefill rank makes the step PIECEWISE: no aux stream, no overlap.
        let mixed = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 1000)], &[100; 3]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(mixed.mode, GraphMode::Piecewise);
        assert!(mixed.full.ranks.iter().all(|r| r.rows == 1008));
        assert!(mixed
            .full
            .ranks
            .iter()
            .all(|r| !r.attention.aux_stream_live));
        assert!(mixed.full.exchange.ranks.iter().all(|r| !r.mhc_overlap));
        assert!(mixed.replay.is_none());
    }

    #[test]
    fn ranks_replay_together_padded_to_the_busiest_replay_graph() {
        let rule = BoundedReplay::from_model(&cfg()).unwrap();
        // One 1000-row prefill pads every rank to PIECEWISE 1008 >= 768, so
        // the step replays: rank 0 keeps 128 + 3 rows, the others their decode
        // rows (the dummy its one row at q = 1); all pad to the 256-row replay graph.
        let step = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 1000)], &[100; 3]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            Some(&rule),
        )
        .unwrap();
        let late = step.replay.as_ref().unwrap();
        assert!(late.ranks.iter().all(|rank| rank.rows == 256));
        assert_eq!(late.exchange.collective_tokens, vec![256; 4]);
        assert_eq!(
            late.ranks[0].attention.prefill_query_context_pairs,
            vec![(128, 1000)]
        );
        assert_eq!(late.ranks[2].attention.decode_kv_lens, vec![1]);
        // A small PIECEWISE step does not replay on any rank.
        let small = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 500)], &[100; 3]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            Some(&rule),
        )
        .unwrap();
        assert!(small.replay.is_none());
        // Eager: only rank 0 has a > 128-row prefill, yet every rank replays.
        let eager = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 2100)], &[]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            Some(&rule),
        )
        .unwrap();
        assert_eq!(eager.mode, GraphMode::Eager);
        assert_eq!(eager.full.exchange.collective_tokens, vec![2100, 5, 1, 1]);
        assert_eq!(
            eager.replay.unwrap().exchange.collective_tokens,
            vec![128; 4]
        );
    }

    #[test]
    fn no_captured_graphs_run_every_rank_eager() {
        let eager = DeepseekV41CudaGraphs::new(&[], deepseek_v41_config::MAX_NUM_SEQS, &[1]);
        let step = normalize_input(
            &eager,
            &input(vec![
                group(&[], &[100; 12]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(step.mode, GraphMode::Eager);
        assert_eq!(step.full.exchange.collective_tokens, vec![12, 5, 1, 1]);
        let mut parallel = parallel();
        parallel.cudagraph_capture_sizes = Vec::new();
        let rules = engine_rules(&cfg(), &parallel, &uniform_demand()).unwrap();
        assert_eq!(rules.graphs.max_tokens(), 0);
    }

    #[test]
    fn a_spec_dummy_is_one_uniform_request_and_keeps_the_full_graph() {
        let spec = DeepseekV41CudaGraphs::new(
            &deepseek_v41_config::vllm_default_cudagraph_capture_sizes(2048),
            deepseek_v41_config::MAX_NUM_SEQS,
            &[6],
        );
        let busy = DeepseekV41Step {
            prefill: Vec::new(),
            decode: vec![(6, 1000); 5],
        };
        let idle = DeepseekV41Step::default();
        let step = normalize_dp_steps(
            &spec,
            &[busy.clone(), busy.clone(), idle, busy],
            6,
            vec![30, 30, 0, 30],
            None,
        );
        assert_eq!(step.mode, GraphMode::Full);
        let padded = spec.full_decode_requests(5, 6).unwrap() * 6;
        assert!(step.full.ranks.iter().all(|rank| rank.rows == padded));
        assert_eq!(
            step.full.ranks[2].attention.decode_kv_lens,
            vec![1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn invalid_inputs_are_refused() {
        assert!(normalize_input(&graphs(), &input(vec![group(&[], &[1])]), 131_072, None).is_err());
        let idle = vec![group(&[], &[]); 4];
        assert!(normalize_input(&graphs(), &input(idle), 131_072, None).is_err());
        let too_long = vec![
            group(&[(131_000, 1000)], &[]),
            group(&[], &[1]),
            group(&[], &[1]),
            group(&[], &[1]),
        ];
        assert!(normalize_input(&graphs(), &input(too_long), 131_072, None).is_err());
    }

    /// DeepInfer's own layout on the 1017 config (`examples/benchmark.py`
    /// env: YoCo keep 140): `cache_engine.py` logs a 114,048 B block and a
    /// 9,213,600 B state slot (77 slots at max_num_seqs 64, 149 at 124), and
    /// the DP4 B200 captures size 633,898 / 567,746 blocks from what the
    /// memory rule leaves (`base.py`: kv_cache_size after 2 x the slots).
    #[test]
    fn deepinfer_layout_matches_the_engine_log() {
        let model = cfg();
        let engine = |max_num_seqs| DeepInferEngine {
            num_redundant_experts: 32,
            yoco_keep_tokens: Some(140),
            engram_fetch: false,
            force_load_balance: false,
            prefill_chunk_tokens: None,
            max_num_seqs,
        };
        const BLOCK: u64 = 114_048;
        const SLOT: u64 = 9_213_600;
        for (max_num_seqs, slots, blocks) in [(64u32, 77u64, 633_898u64), (124, 149, 567_746)] {
            let layout = deepinfer_kv_cache_layout(
                &model,
                &model.kv_source_layer_ids,
                &[],
                u64::from(model.num_layers),
                u64::from(deepseek_v41_config::MTP_LAYERS),
                &engine(max_num_seqs),
            );
            // 890 B per token of pages, 891 with the 128 B stride rounding.
            assert_eq!(layout.per_token_bytes(), 890);
            assert_eq!(padded_per_token(&layout), BLOCK / 128);
            assert_eq!(layout.engine.block_tokens, Some(128));
            assert_eq!(layout.engine.fixed_device_bytes, 2 * slots * SLOT + BLOCK);
            // The budget the engine had: its blocks plus both state copies.
            let budget = blocks * BLOCK + 2 * slots * SLOT;
            let usable = (budget - layout.engine.fixed_device_bytes) / BLOCK;
            assert_eq!(usable, blocks - 1, "one block is the engine's");
            // The slot's contents are the model's parts, kept in the slots:
            // the pool charges them only as the fixed bytes above.
            let slotted: Vec<_> = layout
                .parts
                .iter()
                .filter(|part| !part.in_shared_pool())
                .map(|part| (part.name, part.model, part.overhead.stored_in))
                .collect();
            assert_eq!(
                slotted,
                [
                    (
                        "swa",
                        ModelRole::TargetAndDraft,
                        PartStorage::PreallocatedSlots
                    ),
                    (
                        "compressor_ring",
                        ModelRole::Target,
                        PartStorage::PreallocatedSlots
                    ),
                ]
            );
            assert!(layout.pool_parts().all(|part| matches!(
                part.growth,
                crate::contract::kv_layout::KvGrowth::PerToken { .. }
            )));
        }
        // Without YoCo the window holds only window + backtracking rows.
        let plain = DeepInferEngine {
            yoco_keep_tokens: None,
            ..engine(64)
        };
        let layout = deepinfer_kv_cache_layout(
            &model,
            &model.kv_source_layer_ids,
            &[],
            u64::from(model.num_layers),
            u64::from(deepseek_v41_config::MTP_LAYERS),
            &plain,
        );
        assert_eq!(layout.engine.fixed_device_bytes, 2 * 77 * 3_128_928 + BLOCK);
        // The DP deployment carries it under engine: deepinfer.
        let mut p = parallel();
        p.deepinfer = Some(engine(64));
        let rules = engine_rules(&model, &p, &uniform_demand()).unwrap();
        assert_eq!(padded_per_token(&rules.kv_cache_layout), BLOCK / 128);
    }

    /// Charged bytes per token: each per-token part's padded entry over its
    /// tokens per entry.
    fn padded_per_token(layout: &KvCacheLayout) -> u64 {
        layout
            .parts
            .iter()
            .map(|part| match part.growth {
                crate::contract::kv_layout::KvGrowth::PerToken { tokens_per_entry } => {
                    part.overhead
                        .padded_bytes_per_entry
                        .unwrap_or(part.bytes_per_entry)
                        / u64::from(tokens_per_entry)
                }
                _ => 0,
            })
            .sum()
    }
}
