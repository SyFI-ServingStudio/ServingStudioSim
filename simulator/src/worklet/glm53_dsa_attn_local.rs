//! GLM-5.3-Flash DeepSeek-sparse-attention (DSA) sublayer on one TP rank.
//!
//! Starts after the mHC pre boundary and ends before the TP all-reduce, which
//! the arch owns. Launch order follows the vLLM fork
//! (`glm5next/nvidia/attention.py`, `sparse_attn_indexer_kpool.py`,
//! `mla_attention.py`):
//!
//! * BF16 projections (`quant_config=None`): `fused_qkv_a`, `q_b`, the
//!   indexer's `wq_b`, `wk_weights`, `gate_score`, and `o_proj`; the indexer
//!   head weights are recomputed by an fp32 `torch.mm`.
//! * The pooled (kpool) indexer: FWHT-128 + FP8 quant of q, the kpool cache
//!   update, paged MQA logits and persistent top-k over `ceil(ctx / 4)` pools
//!   (decode rows), the prefill MQA logits and per-row top-k over each row's
//!   `(pos + 1) / 4` pools, and the pool-to-token expansion. The indexer
//!   replicates its 32 heads on every rank. vLLM runs the prefill logits and
//!   top-k once per chunk of its metadata builder's plan: requests packed while
//!   `rows x pools` fp32 logits fit `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`, and a
//!   longer request split along its queries (31 calls for 16,384 rows over
//!   245,760 pools at the 512 MiB default).
//! * MLA: `W_UK` absorb, the FP8 query quant, the kpool sparse-MLA compound op
//!   (cache append, remap, token-sparse attention for prefill and decode rows),
//!   and `W_UV`.
//!
//! Byte-sized elementwise placeholders stand in for the small indexer kernels
//! (b2-dsa section 7 byte formulas) and the framework glue (index plumbing, the query concat, the output copy). The
//! indexer k LayerNorm and the weights x q-scale multiply are Inductor-fused
//! elementwise kernels with their own leaves. Copies that run far below
//! streaming bandwidth (the transposed query concat, the output masked fill,
//! the Hadamard quant) carry an effective-bandwidth byte factor anchored to
//! the measured T = 2048 kernels, and a prefill-bearing iteration adds its
//! `[rows, selected_k]` index plumbing (`prefill_glue`).
//! [`DsaGlue::ForkLaunchList`] prices the glue by the fork's own launches
//! instead, and [`Glm53DsaFront`] replaces groups of the fork's
//! launches with fused kernels; the replaced slots stay in the tree and bill
//! zero.
//!
//! A decode batch's indexer and attention shapes collapse to the batch's MAX
//! context (the measured decode grids are uniform in context). Under
//! [`DsaDecodeIndexer::PerRequest`] the indexer follows each request's own
//! context instead: the MQA logits price at the batch's mean context and the
//! top-k list-schedules the rows over the SMs.

use std::sync::{Arc, Mutex};

use crate::common::gpu::{compute_capability, sm_count};
use crate::op::attention::vllm_prefill_chunks::{
    build_packed_topk, eval_chunk_topk, plan_prefill_chunks, PrefillChunk, VllmPrefillBudget,
};
use crate::op::attention::{
    Glm53KpoolSparseMlaConfig, Glm53KpoolSparseMlaInput, Glm53KpoolSparseMlaOp,
};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::sparse_indexer_topk::COOPERATIVE_MAX_ROWS;
use crate::timing::kernels::{
    BatchedGemmKernel, BatchedGemmKernelConfig, BatchedGemmKernelInput,
    BatchedGemmStaticFp8QuantKernel, BatchedGemmStaticFp8QuantKernelConfig,
    BatchedGemmStaticFp8QuantKernelInput, DsaFp32SplitStateUpdateKernel,
    DsaFp32SplitStateUpdateKernelConfig, DsaFp32SplitStateUpdateKernelInput,
    DsaMqaLogitsPrefillKernel, DsaMqaLogitsPrefillKernelConfig, DsaMqaLogitsPrefillKernelInput,
    DsaPagedMqaLogitsDecodeKernel, DsaPagedMqaLogitsDecodeKernelConfig,
    DsaPagedMqaLogitsDecodeKernelInput, DsaPersistentTopkDecodeKernel,
    DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeKernelInput,
    DsaPooledIndexCacheUpdateKernel, DsaPooledIndexCacheUpdateKernelConfig,
    DsaPooledIndexCacheUpdateKernelInput, DsaPooledTopkPageTableKernel,
    DsaPooledTopkPageTableKernelConfig, DsaPooledTopkPageTableKernelInput, DsaTopkPrefillKernel,
    DsaTopkPrefillKernelConfig, ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput,
    Fp32RowSplitLayerNormKernel, Fp32RowSplitLayerNormKernelConfig,
    Fp32RowSplitLayerNormKernelInput, GemmFp32OutputKernel, GemmFp32OutputKernelConfig,
    GemmFp32OutputKernelInput, HadamardFp8QuantKernel, HadamardFp8QuantKernelConfig,
    HadamardFp8QuantKernelInput, HadamardFp8QuantWeightScaleKernel,
    HadamardFp8QuantWeightScaleKernelConfig, HadamardFp8QuantWeightScaleKernelInput,
    MlaCacheAppendKernel, MlaCacheAppendKernelConfig, MlaCacheAppendKernelInput, QKvRmsNormKernel,
    QKvRmsNormKernelConfig, QKvRmsNormKernelInput, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput, StaticFp8QuantKernel, StaticFp8QuantKernelConfig,
    StaticFp8QuantKernelInput,
};
use crate::timing::slot_input::DsaIndexerPrefillLog;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, CoverageFlags, Dim, Evaluator, LeafMetrics,
    PerfApiBridge, Probe, SlotInput,
};

use super::glm53_common::{atomic, elementwise, push_or_zero, repeated};

/// Small launches of index/mask plumbing present in every iteration.
const GLUE_LAUNCHES: u32 = 17;
const GLUE_BYTES_PER_TOKEN: u32 = 64;
/// Extra index/mask plumbing of a prefill-bearing iteration: copies, compares
/// and masked fills over `[rows, selected_k]` int32 index rows (vLLM's prefill
/// topk/remap path). Capture 20260924_0 (T = 2048) has ~25 glue launches per
/// DSA layer, 73.7 us in total, against ~12 launches and 20 us in decode.
const PREFILL_GLUE_LAUNCHES: u32 = 8;
/// Effective-bandwidth factors for copies that run far below streaming
/// bandwidth. The placeholder still reads and writes the real tensor; the
/// factor scales those bytes to the measured time at T = 2048
/// (capture 20260924_0, iteration 886), because the elementwise curve is a
/// streaming kernel.
///
/// * `q_concat`: `torch.cat((ql_nope.transpose(0, 1), q_pe))` with an empty
///   `q_pe` (rope 0) is a `CatArrayBatchedCopy` of a transposed `[H, T, L]`
///   view: 64 MiB in 98.4 us, ~1/10 of streaming bandwidth.
const Q_CONCAT_EFFECTIVE_FACTOR: u32 = 10;
/// * `output_copy`: the non-vectorized `masked_fill_` over the `[T, H, L]`
///   attention output: 64 MiB in 32.2 us, ~1/3.5 of streaming bandwidth
///   (applied as 7/2).
const OUTPUT_COPY_EFFECTIVE_NUM: u32 = 7;
const OUTPUT_COPY_EFFECTIVE_DEN: u32 = 2;
/// * the `q_fwht_quant` placeholder: the Hadamard-128 + ue8m0 quant is not a
///   streaming kernel; 16.8 us at T = 2048 for 25 MiB of real traffic. The
///   factor matches the prefill-bearing time; decode (5.5 us at T = 32) stays
///   latency-bound above any elementwise row, which the measured
///   `hadamard_fp8_quant` kind prices.
const FWHT_EFFECTIVE_FACTOR: u32 = 5;
/// `k[idx]` and `gate_score[idx]` gathers ahead of the prefill kpool write.
const PREFILL_GATHER_LAUNCHES: u32 = 2;

/// A launch priced by its measured kernel kind, or by a byte-sized elementwise
/// placeholder when the config names no backend for that kind. The slot keeps
/// its name either way.
#[derive(Clone, Debug)]
pub enum MeasuredOrPlaceholder<M, P> {
    Measured(M),
    Placeholder(P),
}

pub type MeasuredConfig<C> = MeasuredOrPlaceholder<C, ElementwiseKernelConfig>;
pub type MeasuredOp<K> = MeasuredOrPlaceholder<Op<K>, Op<ElementwiseKernel>>;

impl<C> MeasuredConfig<C> {
    /// `measured` on `backends`, or `placeholder` when there are none.
    fn new(
        backends: &[&'static str],
        measured: impl FnOnce(Vec<&'static str>) -> C,
        placeholder: ElementwiseKernelConfig,
    ) -> Self {
        if backends.is_empty() {
            Self::Placeholder(placeholder)
        } else {
            Self::Measured(measured(backends.to_vec()))
        }
    }
}

impl<K: Probe> MeasuredOp<K> {
    fn build<C>(
        prefix: &str,
        suffix: &str,
        config: MeasuredConfig<C>,
        build_kernel: impl FnOnce(String, C, &PerfApiBridge) -> Result<K, BuildError>,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Ok(match config {
            MeasuredOrPlaceholder::Measured(config) => {
                Self::Measured(atomic(prefix, suffix, config, build_kernel, bridge)?)
            }
            MeasuredOrPlaceholder::Placeholder(config) => Self::Placeholder(atomic(
                prefix,
                suffix,
                config,
                ElementwiseKernel::build,
                bridge,
            )?),
        })
    }

    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Measured(op) => op.compile(builder),
            Self::Placeholder(op) => op.compile(builder),
        }
    }

    /// Push the launch at the measured kind's `input`, or at the
    /// placeholder's `placeholder_tokens`.
    fn push_or_zero(&self, input: K::Input, placeholder_tokens: u32, zero: bool, ev: &mut Evaluator)
    where
        K::Input: Clone + Into<SlotInput>,
    {
        match self {
            Self::Measured(op) => push_or_zero(op, input, zero, ev),
            Self::Placeholder(op) => {
                let input = ElementwiseKernelInput {
                    num_tokens: placeholder_tokens,
                };
                push_or_zero(op, input, zero, ev)
            }
        }
    }
}

/// Which launch list prices the per-iteration elementwise glue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DsaGlue {
    /// `GLUE_LAUNCHES` launches of `GLUE_BYTES_PER_TOKEN` per token.
    #[default]
    Placeholder,
    /// The fork's launches one by one, at their real counts and bytes
    /// ([`fork_glue_launches`]).
    ForkLaunchList,
}

/// Fused launches that replace groups of the fork's DSA launches, each priced
/// only by rows of the backend it names (a run-config override of its slot to
/// another backend fails the build). The default is the fork's launches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glm53DsaFront {
    /// The projections that read the hidden state (`fused_qkv_a`,
    /// `wk_weights`, `kpool_gate_score`, and the fp32 `head_weights` with its
    /// input cast) as one fp32-output GEMM over every column
    /// (`gemm_fp32_output` on `fp32_gemm_backends`, slot `hidden_gemm`). Its
    /// epilogue runs on this backend: decode rows take one state-update
    /// launch (`dsa_fp32_split_state_update`, slot `hidden_state_writer`)
    /// that rounds the bf16 column groups, LayerNorms the indexer k,
    /// RMS-norms q and kv, appends the kv rows to the FP8 MLA cache, casts the
    /// kpool positions and runs the kpool decode update
    /// ([`SPLIT_STATE_WRITER_ABSORBS`]); prefill rows take one row-split
    /// launch (`fp32_row_split_layer_norm`, slot `hidden_row_split`) and keep
    /// the fork's norm and cache append. Absorbs the separate projections,
    /// `indexer.k_norm` and the fork glue's hidden-state cast.
    pub hidden_split_state_writer: Option<&'static str>,
    /// `q_b` and the indexer's `wq_b`, which both read the normed q latent, as
    /// one bf16 GEMM over concatenated weights (their callable and backends at
    /// the summed width, slot `q_lora_gemm`), plus one epilogue launch on this
    /// backend that reads the indexer query heads in place from the
    /// concatenated output, Hadamard-rotates and FP8-quantizes them and
    /// scales the head weights (`hadamard_fp8_quant_weight_scale`, slot
    /// `q_lora_epilogue`). Absorbs `q_b_proj`, `indexer.wq_b`,
    /// `indexer.q_fwht_quant` and `indexer.weight_scale`; the q/kv RMS norm
    /// stays.
    pub q_lora_hadamard_epilogue: Option<&'static str>,
    /// `q_absorb`'s batched GEMM with the static FP8 quant of its output in
    /// the epilogue (`batched_gemm_static_fp8_quant`, slot `q_absorb_fp8`).
    /// Absorbs `q_absorb` and `q_fp8_quant`.
    pub q_absorb_fp8: Option<&'static str>,
    /// The decode rows' selected pools to the final physical page table and
    /// valid counts in one launch after the decode top-k
    /// (`dsa_pooled_topk_page_table`, slot `indexer.topk_page_table`), priced
    /// at the batch's longest context. Absorbs the decode rows' pool expand
    /// and index remap, and the fork glue's top-k buffer fill, pool-id cast,
    /// sequence-length `+ 1` and buffer copy ([`PAGE_TABLE_ABSORBS`]).
    /// Prefill rows keep the fork's expand and remap.
    pub topk_page_table: Option<&'static str>,
}

/// The decode-row launches [`Glm53DsaFront::hidden_split_state_writer`]
/// takes over beyond the projections (worklet slot suffixes): the q/kv RMS
/// norm, the MLA cache append, the kpool position cast (one of the fork
/// glue's two position casts; the top-k sequence lengths' stays) and the
/// kpool decode update.
pub const SPLIT_STATE_WRITER_ABSORBS: [&str; 4] = [
    "q_kv_a_norm",
    "sparse_mla.mla_cache_append",
    "glue.positions_to_int32",
    "indexer.kpool_decode_update",
];

/// The decode-row launches [`Glm53DsaFront::topk_page_table`] replaces
/// (worklet slot suffixes).
pub const PAGE_TABLE_ABSORBS: [&str; 6] = [
    "indexer.expand_pools",
    "sparse_mla.index_remap",
    "glue.topk_buffer_fill",
    "glue.pool_ids_to_int64",
    "glue.seq_lens_plus_one",
    "glue.topk_buffer_copy",
];

/// How a decode batch of unequal contexts prices its indexer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DsaDecodeIndexer {
    /// MQA logits and top-k at the batch's longest context, the top-k on
    /// uniform-random score rows.
    #[default]
    LongestContext,
    /// Each kernel by how it spreads unequal requests. DeepGEMM's paged MQA
    /// logits balances the SMs over each request's own context, so it prices
    /// at the batch's mean pool count. The top-k runs one CTA per row on rows
    /// drawn from the measured logit distribution: one wave at the longest
    /// row, and past the GPU's SM count list-scheduled row by row.
    PerRequest,
}

#[derive(Clone, Debug)]
pub struct Glm53DsaAttnLocalWorkletConfig {
    pub hidden: Dim,
    /// MLA query heads on this rank.
    pub num_heads: Dim,
    pub q_lora_rank: Dim,
    pub kv_lora_rank: Dim,
    pub qk_nope_head_dim: Dim,
    pub v_head_dim: Dim,
    pub index_num_heads: Dim,
    pub index_head_dim: Dim,
    pub index_topk: u32,
    pub index_kpool: u32,
    /// Sparse page-table width, `round_up(index_topk + index_kpool - 1, 128)`.
    pub selected_k: u32,
    pub max_model_len: u32,
    pub cache_block_size: u32,
    pub rms_eps: f64,
    pub gpu_name: String,
    pub bf16_gemm_backends: Vec<&'static str>,
    pub fp32_gemm_backends: Vec<&'static str>,
    pub qkv_norm_backends: Vec<&'static str>,
    pub mla_bmm_q_absorb_backends: Vec<&'static str>,
    pub mla_bmm_v_up_backends: Vec<&'static str>,
    pub mqa_logits_backends: Vec<&'static str>,
    pub topk_backends: Vec<&'static str>,
    /// vLLM's `cooperative_topk`, which the fork's "auto" decode top-k runs
    /// for at most 64 rows (`model_executor/layers/indexer_topk.py`). Empty
    /// prices every decode batch on `topk_backends`.
    pub cooperative_topk_backends: Vec<&'static str>,
    pub mqa_logits_prefill_backends: Vec<&'static str>,
    pub topk_prefill_backends: Vec<&'static str>,
    pub sparse_attention_backends: Vec<&'static str>,
    pub mla_cache_append_backends: Vec<&'static str>,
    pub index_remap_backends: Vec<&'static str>,
    /// The indexer query's Hadamard-128 + per-row UE8M0 FP8 quant
    /// (`hadamard_fp8_quant`). Empty prices `indexer.q_fwht_quant` by its
    /// elementwise placeholder.
    pub hadamard_quant_backends: Vec<&'static str>,
    /// The absorbed query's static per-tensor FP8 quant, one `QuantFP8` launch
    /// (`static_fp8_quant`). Empty prices `q_fp8_quant` by its placeholder.
    pub static_quant_backends: Vec<&'static str>,
    /// The pooled indexer key cache's decode update, one program per request
    /// (`dsa_pooled_index_cache_update`). Empty prices
    /// `indexer.kpool_decode_update` by its placeholder.
    pub pooled_index_update_backends: Vec<&'static str>,
    pub elementwise_backends: Vec<&'static str>,
    /// The launches of [`DsaGlue::ForkLaunchList`] that move index rows
    /// ([`GlueBackends::EagerTorch`]): the fork runs them as eager torch ops
    /// (`torch_vllm`). Empty prices them on `elementwise_backends`, like the
    /// list's other launches.
    pub fork_glue_backends: Vec<&'static str>,
    /// The fork's head-major MLA layout copies (`q_concat`, `output_copy`).
    /// Current vLLM writes `ql_nope` token-major through `bmm(out=)` and
    /// skips the empty-query `masked_fill_` unless DCP or HiSparse is on, so
    /// `false` zeroes both.
    pub mla_layout_copies: bool,
    /// vLLM's prefill-indexer logits budget (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`
    /// in bytes): the fp32 `[rows, pools]` matrix of one MQA-logits call stays
    /// within it, and each call is followed by its own top-k.
    pub indexer_max_logits_bytes: u64,
    /// Query rows per decode request: 1 for plain decode, `k + 1` for a
    /// speculative verify, whose rows sit at the request's last `k + 1`
    /// positions. The decode indexer scores a request's rows in one group
    /// (DeepGEMM `fp8_paged_mqa_logits` at `next_n`, one read of the request's
    /// index keys) and its top-k selects per row; every other leaf, sparse MLA
    /// included, bills the flattened rows.
    pub decode_next_n: u32,
    pub decode_indexer: DsaDecodeIndexer,
    pub glue: DsaGlue,
    pub front: Glm53DsaFront,
}

/// The backends one glue launch prices on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlueBackends {
    /// `elementwise_backends`.
    Elementwise,
    /// `fork_glue_backends`.
    EagerTorch,
}

/// Which rows of an iteration one glue launch covers. A launch over no rows
/// does not happen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlueRows {
    /// Every row, unless the split state writer takes the hidden projections.
    HiddenCast,
    /// Every row whose top-k buffer is still filled: a fused page table
    /// leaves the prefill rows.
    TopkBuffer,
    Prefill,
    /// A quarter of the prefill rows, rounded up: launches of 2 bytes in and
    /// 1 byte out per row, priced on the measured (8, 4) byte rows.
    PrefillQuarter,
    /// `index_kpool` elements, whatever the batch.
    OnePool,
    /// The prefill rows, when the prefill indexer is skipped.
    ShortPrefill,
    /// One launch per prefill indexer chunk, over its rows.
    IndexerChunks,
    /// One launch per prefill indexer pack, over its pools.
    IndexerPacks,
    Decode,
    /// The decode rows a top-k selected pools for, unless a fused page table
    /// takes them.
    SelectedDecode,
    /// The decode rows, when the decode indexer is skipped.
    ShortDecode,
}

/// One entry of the fork's glue launch list ([`fork_glue_launches`]).
#[derive(Clone, Debug)]
pub struct GlueLaunchConfig {
    /// Slot suffix under the worklet.
    pub slot: &'static str,
    pub rows: GlueRows,
    /// Launches per iteration (per chunk or pack for those rows).
    pub launches: u32,
    pub kernel: ElementwiseKernelConfig,
}

/// The per-iteration glue of [`DsaGlue`].
#[derive(Clone, Debug)]
pub enum DsaGlueConfigs {
    Placeholder {
        every_iteration: ElementwiseKernelConfig,
        with_prefill: ElementwiseKernelConfig,
    },
    ForkLaunchList(Vec<GlueLaunchConfig>),
}

/// The eager torch launches around the fork's DSA kernels, in launch order
/// (`glm5next/nvidia/sparse_indexer.py`, vLLM 5629b2614). `glue.*` runs for
/// decode rows (the first two for every row), `prefill_glue.*` for prefill
/// rows. Bytes are per row; an operand that broadcasts counts at its broadcast
/// size.
fn fork_glue_launches(cfg: &Glm53DsaAttnLocalWorkletConfig) -> Vec<GlueLaunchConfig> {
    use GlueBackends::{EagerTorch, Elementwise};
    use GlueRows::*;
    let hidden = cfg.hidden.get();
    let pools = cfg.index_topk / cfg.index_kpool;
    let window = cfg.index_topk + cfg.index_kpool - 1;
    let selected_k = cfg.selected_k;
    let pool_row = 8 * cfg.index_kpool;
    let pool_key = cfg.index_head_dim.get() + 4;
    // `_fill_causal_indices` over `[rows, selected_k]` buffer rows, averaged
    // over its launches: the broadcast copy of `arange` writes 4 bytes a lane,
    // the `range > position` compare reads them and writes a 1-byte mask, the
    // masked fill reads that mask and writes the row.
    let causal_fill = (
        5 * selected_k / CAUSAL_FILL_LAUNCHES,
        9 * selected_k / CAUSAL_FILL_LAUNCHES,
    );
    // The kpool update's cast and the top-k sequence lengths'; the split state
    // writer reads the int64 positions, so the update's is gone.
    let position_casts = if cfg.front.hidden_split_state_writer.is_some() {
        1
    } else {
        2
    };
    let launch = |slot, rows, launches, backends, (input, output): (u32, u32)| GlueLaunchConfig {
        slot,
        rows,
        launches,
        kernel: elementwise(
            match backends {
                EagerTorch if !cfg.fork_glue_backends.is_empty() => &cfg.fork_glue_backends,
                _ => &cfg.elementwise_backends,
            },
            &cfg.gpu_name,
            input,
            output,
        ),
    };
    vec![
        // `hidden_states.float()` ahead of `head_weights`.
        launch(
            "glue.hidden_fp32_cast",
            HiddenCast,
            1,
            EagerTorch,
            (2 * hidden, 4 * hidden),
        ),
        // The pool write: each prefill row's `[first .. first + kpool)` gather
        // indices and whether it completes a pool.
        launch("prefill_glue.row_arange", Prefill, 1, Elementwise, (0, 8)),
        launch(
            "prefill_glue.pool_mask_compares",
            Prefill,
            2,
            Elementwise,
            (8, 1),
        ),
        launch(
            "prefill_glue.pool_mask_and",
            PrefillQuarter,
            1,
            Elementwise,
            (8, 4),
        ),
        launch(
            "prefill_glue.pool_offsets_arange",
            OnePool,
            1,
            Elementwise,
            (0, 8),
        ),
        // Subtract `kpool - 1`, then clamp at 0.
        launch(
            "prefill_glue.pool_first_row",
            Prefill,
            2,
            Elementwise,
            (8, 8),
        ),
        launch(
            "prefill_glue.pool_rows",
            Prefill,
            1,
            Elementwise,
            (pool_row, pool_row),
        ),
        // `topk_indices_buffer[:rows] = -1`.
        launch(
            "glue.topk_buffer_fill",
            TopkBuffer,
            1,
            EagerTorch,
            (0, 4 * selected_k),
        ),
        // `cp_gather_indexer_k_quant_cache`: a pack's pool keys and scales.
        launch(
            "prefill_glue.pool_key_gather",
            IndexerPacks,
            1,
            Elementwise,
            (pool_key, pool_key),
        ),
        launch(
            "prefill_glue.row_pool_counts",
            IndexerChunks,
            1,
            Elementwise,
            (8, 4),
        ),
        launch(
            "prefill_glue.row_starts",
            IndexerChunks,
            1,
            Elementwise,
            (0, 4),
        ),
        launch(
            "prefill_glue.pool_ids_to_int64",
            IndexerChunks,
            1,
            EagerTorch,
            (4 * pools, 8 * pools),
        ),
        launch(
            "prefill_glue.positions_to_int32",
            IndexerChunks,
            1,
            EagerTorch,
            (8, 4),
        ),
        launch(
            "prefill_glue.seq_lens_plus_one",
            IndexerChunks,
            1,
            EagerTorch,
            (4, 4),
        ),
        launch(
            "prefill_glue.topk_buffer_copy",
            IndexerChunks,
            1,
            EagerTorch,
            (4 * window, 4 * window),
        ),
        launch(
            "prefill_glue.short_positions_to_int32",
            ShortPrefill,
            1,
            EagerTorch,
            (8, 4),
        ),
        launch(
            "prefill_glue.short_causal_fill",
            ShortPrefill,
            CAUSAL_FILL_LAUNCHES,
            EagerTorch,
            causal_fill,
        ),
        launch(
            "glue.positions_to_int32",
            Decode,
            position_casts,
            EagerTorch,
            (8, 4),
        ),
        launch(
            "glue.pool_ids_to_int64",
            SelectedDecode,
            1,
            EagerTorch,
            (4 * pools, 8 * pools),
        ),
        launch(
            "glue.seq_lens_plus_one",
            SelectedDecode,
            1,
            EagerTorch,
            (4, 4),
        ),
        launch(
            "glue.topk_buffer_copy",
            SelectedDecode,
            1,
            EagerTorch,
            (4 * window, 4 * window),
        ),
        launch(
            "glue.short_decode_causal_fill",
            ShortDecode,
            CAUSAL_FILL_LAUNCHES,
            EagerTorch,
            causal_fill,
        ),
    ]
}

#[derive(Clone, Debug)]
pub struct Glm53DsaAttnLocalWorkletResolved {
    pub raw_cfg: Glm53DsaAttnLocalWorkletConfig,
    pub fused_qkv_a: SingleGemmKernelConfig,
    pub q_kv_norm: QKvRmsNormKernelConfig,
    pub q_b: SingleGemmKernelConfig,
    pub index_wq_b: SingleGemmKernelConfig,
    pub index_wk_weights: SingleGemmKernelConfig,
    pub index_head_weights: GemmFp32OutputKernelConfig,
    pub index_k_norm: ElementwiseKernelConfig,
    pub index_q_fwht_quant: MeasuredConfig<HadamardFp8QuantKernelConfig>,
    pub index_weight_scale: ElementwiseKernelConfig,
    pub kpool_gate_score: SingleGemmKernelConfig,
    pub prefill_gather: ElementwiseKernelConfig,
    pub kpool_decode_update: MeasuredConfig<DsaPooledIndexCacheUpdateKernelConfig>,
    pub kpool_prefill_write: ElementwiseKernelConfig,
    pub kpool_tail_seed: ElementwiseKernelConfig,
    pub mqa_logits_decode: DsaPagedMqaLogitsDecodeKernelConfig,
    pub topk_decode: DsaPersistentTopkDecodeKernelConfig,
    /// `topk_decode` on the cooperative backends (`None` when there are none).
    pub topk_decode_cooperative: Option<DsaPersistentTopkDecodeKernelConfig>,
    pub mqa_logits_prefill: DsaMqaLogitsPrefillKernelConfig,
    pub topk_prefill: DsaTopkPrefillKernelConfig,
    pub expand_pools: ElementwiseKernelConfig,
    pub q_absorb: BatchedGemmKernelConfig,
    pub q_concat: ElementwiseKernelConfig,
    pub q_fp8_quant: MeasuredConfig<StaticFp8QuantKernelConfig>,
    pub mla_cache_append: MlaCacheAppendKernelConfig,
    pub sparse_mla: Glm53KpoolSparseMlaConfig,
    pub output_copy: ElementwiseKernelConfig,
    pub v_up: BatchedGemmKernelConfig,
    pub o_proj: SingleGemmKernelConfig,
    pub glue: DsaGlueConfigs,
    pub hidden_gemm: Option<GemmFp32OutputKernelConfig>,
    pub hidden_row_split: Option<Fp32RowSplitLayerNormKernelConfig>,
    pub hidden_state_writer: Option<DsaFp32SplitStateUpdateKernelConfig>,
    pub q_lora_gemm: Option<SingleGemmKernelConfig>,
    pub q_lora_epilogue: Option<HadamardFp8QuantWeightScaleKernelConfig>,
    pub q_absorb_fp8: Option<BatchedGemmStaticFp8QuantKernelConfig>,
    pub topk_page_table: Option<DsaPooledTopkPageTableKernelConfig>,
}

/// One iteration's DSA work on this rank.
#[derive(Clone, Debug, Default)]
pub struct Glm53DsaAttnLocalWorkletInput {
    /// `(prefix, append)` per prefill request.
    pub prefill_chunk_pairs: Vec<(u32, u32)>,
    /// KV length per decode request, including every query row it presents
    /// (`decode_next_n` of them, ending at this length).
    pub decode_kv_lens: Vec<u32>,
    /// The iteration replays a full CUDA graph (a uniform decode batch within
    /// the captured sizes). The graph was captured on the decode indexer's
    /// long path, so a replay runs its MQA logits and top-k at any context;
    /// an eager or piecewise iteration takes the indexer's host-side
    /// short-context branch ([`Glm53DsaAttnLocalWorklet::eval`]).
    pub decode_graph_replay: bool,
}

pub struct Glm53DsaAttnLocalWorklet {
    pub name: String,
    pub fused_qkv_a: Op<SingleGemmKernel>,
    pub q_kv_norm: Op<QKvRmsNormKernel>,
    pub q_b: Op<SingleGemmKernel>,
    pub index_wq_b: Op<SingleGemmKernel>,
    pub index_wk_weights: Op<SingleGemmKernel>,
    pub index_head_weights: Op<GemmFp32OutputKernel>,
    pub index_k_norm: Op<ElementwiseKernel>,
    pub index_q_fwht_quant: MeasuredOp<HadamardFp8QuantKernel>,
    pub index_weight_scale: Op<ElementwiseKernel>,
    pub kpool_gate_score: Op<SingleGemmKernel>,
    pub prefill_gather: Op<ElementwiseKernel>,
    pub kpool_decode_update: MeasuredOp<DsaPooledIndexCacheUpdateKernel>,
    pub kpool_prefill_write: Op<ElementwiseKernel>,
    pub kpool_tail_seed: Op<ElementwiseKernel>,
    pub mqa_logits_decode: Op<DsaPagedMqaLogitsDecodeKernel>,
    pub topk_decode: Op<DsaPersistentTopkDecodeKernel>,
    pub mqa_logits_prefill: Op<DsaMqaLogitsPrefillKernel>,
    pub topk_prefill: Op<DsaTopkPrefillKernel>,
    /// Top-k for launches that pack several requests: `topk_prefill`'s
    /// backends that take row starts (`dsa_topk_prefill::takes_row_starts`),
    /// when some of them do not. Its time lands in the `topk_prefill` slot.
    topk_prefill_packed: Option<Arc<DsaTopkPrefillKernel>>,
    /// Rows `topk_decode` runs at once under [`DsaDecodeIndexer::PerRequest`]
    /// (the GPU's SM count, one CTA per row). `None` prices every batch as one
    /// wave: the longest-context pricing, or a GPU whose SM count the catalog
    /// does not record.
    topk_decode_slots: Option<u32>,
    /// `eval_decode_topk`'s per-row cost by pool count, filled on first use
    /// (NaN: not yet). A pure function of the kernel and the pool count; only
    /// lookups inside the measured grid are kept, so an off-grid one is
    /// looked up (and flagged) every time. A `Mutex` only because built
    /// models are `Sync`.
    topk_row_ms: Mutex<Vec<f64>>,
    /// `cooperative_topk`, which the fork's "auto" dispatch runs for at most
    /// [`COOPERATIVE_MAX_ROWS`] rows; its time lands in the `topk_decode`
    /// slot. `None` without cooperative backends, on a GPU the fork's dispatch
    /// skips (below SM90, or the SM12x family), or when `topk_decode` is
    /// overridden to a backend outside [`LONG_ROW_BACKENDS`].
    topk_decode_cooperative: Option<Arc<DsaPersistentTopkDecodeKernel>>,
    /// The prefill rows' expand, one launch per indexer chunk.
    pub prefill_expand_pools: Op<ElementwiseKernel>,
    /// The decode rows' expand.
    pub expand_pools: Op<ElementwiseKernel>,
    pub mla_cache_append: Op<MlaCacheAppendKernel>,
    pub q_absorb: Op<BatchedGemmKernel>,
    pub q_concat: Op<ElementwiseKernel>,
    pub q_fp8_quant: MeasuredOp<StaticFp8QuantKernel>,
    pub sparse_mla: Glm53KpoolSparseMlaOp,
    pub output_copy: Op<ElementwiseKernel>,
    pub v_up: Op<BatchedGemmKernel>,
    pub o_proj: Op<SingleGemmKernel>,
    pub glue: DsaGlueOps,
    pub hidden_gemm: Option<Op<GemmFp32OutputKernel>>,
    pub hidden_row_split: Option<Op<Fp32RowSplitLayerNormKernel>>,
    pub hidden_state_writer: Option<Op<DsaFp32SplitStateUpdateKernel>>,
    pub q_lora_gemm: Option<Op<SingleGemmKernel>>,
    pub q_lora_epilogue: Option<Op<HadamardFp8QuantWeightScaleKernel>>,
    pub q_absorb_fp8: Option<Op<BatchedGemmStaticFp8QuantKernel>>,
    pub topk_page_table: Option<Op<DsaPooledTopkPageTableKernel>>,
    resolved: Glm53DsaAttnLocalWorkletResolved,
}

/// The ops of [`DsaGlueConfigs`].
pub enum DsaGlueOps {
    Placeholder {
        every_iteration: Op<ElementwiseKernel>,
        with_prefill: Op<ElementwiseKernel>,
    },
    ForkLaunchList(Vec<(GlueLaunchConfig, Op<ElementwiseKernel>)>),
}

/// `_fill_causal_indices`: `arange`, the broadcast copy of that range into
/// every row, the `range > position` compare, and the masked fill of `-1`.
const CAUSAL_FILL_LAUNCHES: u32 = 4;

/// Push the sum of one launch per entry of `rows`, logged at their total;
/// zero when there are none.
fn push_launches(op: &Op<ElementwiseKernel>, rows: impl Iterator<Item = u32>, ev: &mut Evaluator) {
    let mut metrics = LeafMetrics::ZERO;
    let mut total = 0;
    for num_tokens in rows.filter(|&rows| rows > 0) {
        metrics.add_fanin(op.kernel.eval(&ElementwiseKernelInput { num_tokens }));
        total += num_tokens;
    }
    ev.push(metrics, || {
        ElementwiseKernelInput { num_tokens: total }.into()
    });
}

impl Glm53DsaAttnLocalWorklet {
    pub fn resolve_config(
        cfg: &Glm53DsaAttnLocalWorkletConfig,
    ) -> Glm53DsaAttnLocalWorkletResolved {
        let bf16 = DType::Bf16;
        let heads = cfg.num_heads.get();
        let latent = cfg.kv_lora_rank.get();
        let index_heads = cfg.index_num_heads.get();
        let index_dim = cfg.index_head_dim.get();
        let kpool = cfg.index_kpool;
        let gemm = |n: u32, k: Dim| SingleGemmKernelConfig {
            backends: cfg.bf16_gemm_backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            n: n.into(),
            k,
            dtype: bf16,
        };
        let ew = |input: u32, output: u32| {
            elementwise(&cfg.elementwise_backends, &cfg.gpu_name, input, output)
        };
        let bmm = |backends: &[&'static str], n: Dim, k: Dim| BatchedGemmKernelConfig {
            backends: backends.to_vec(),
            gpu_name: cfg.gpu_name.clone(),
            num_batches: cfg.num_heads.clone(),
            n,
            k,
            dtype: bf16,
        };
        let max_model_len = Dim::param("max_model_len", cfg.max_model_len);
        // The per-head latent query, bf16.
        let latent_q_bytes = heads * latent * bf16.size_bytes();
        let window = cfg.index_topk + kpool - 1;
        let topk_decode = DsaPersistentTopkDecodeKernelConfig {
            backends: cfg.topk_backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            next_n: cfg.decode_next_n,
            max_model_len: max_model_len.clone(),
            top_k: cfg.index_topk / kpool,
            logits_row_stride: max_model_len.clone(),
            logits_dtype: DType::Fp32,
            index_dtype: "int32".into(),
            context_mode: match cfg.decode_indexer {
                DsaDecodeIndexer::LongestContext => "uniform",
                // Scores drawn from the measured logit distribution: real
                // GLM-5.3-Flash rows replay within ~5% of it, against
                // 1.1-1.2x for uniform random scores.
                DsaDecodeIndexer::PerRequest => "uniform_measured",
            }
            .into(),
        };
        let q_absorb = bmm(
            &cfg.mla_bmm_q_absorb_backends,
            cfg.kv_lora_rank.clone(),
            cfg.qk_nope_head_dim.clone(),
        );
        let front = cfg.front;
        Glm53DsaAttnLocalWorkletResolved {
            fused_qkv_a: gemm(cfg.q_lora_rank.get() + latent, cfg.hidden.clone()),
            q_kv_norm: QKvRmsNormKernelConfig {
                backends: cfg.qkv_norm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                q_dim: cfg.q_lora_rank.clone(),
                kv_dim: cfg.kv_lora_rank.clone(),
                rms_eps_bits: cfg.rms_eps.to_bits(),
                dtype: bf16,
            },
            q_b: gemm(heads * cfg.qk_nope_head_dim.get(), cfg.q_lora_rank.clone()),
            index_wq_b: gemm(index_heads * index_dim, cfg.q_lora_rank.clone()),
            // Indexer k plus one weight per indexer head.
            index_wk_weights: gemm(index_dim + index_heads, cfg.hidden.clone()),
            index_head_weights: GemmFp32OutputKernelConfig {
                backends: cfg.fp32_gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: cfg.index_num_heads.clone(),
                k: cfg.hidden.clone(),
                input_dtype: DType::Fp32,
            },
            // Inductor-fused fp32 LayerNorm of the indexer k: reads and writes
            // one bf16 D row per token.
            index_k_norm: ew(2 * index_dim, 2 * index_dim),
            index_q_fwht_quant: MeasuredConfig::new(
                &cfg.hadamard_quant_backends,
                |backends| HadamardFp8QuantKernelConfig {
                    backends,
                    gpu_name: cfg.gpu_name.clone(),
                    head_dim: index_dim,
                    input_dtype: bf16,
                },
                // b2-dsa 7: reads 2*D*Hi, writes (D+4)*Hi per token.
                ew(
                    FWHT_EFFECTIVE_FACTOR * 2 * index_dim * index_heads,
                    FWHT_EFFECTIVE_FACTOR * (index_dim + 4) * index_heads,
                ),
            ),
            // `weights * q_scale * scale`: two fp32 Hi rows in, one out.
            index_weight_scale: ew(2 * 4 * index_heads, 4 * index_heads),
            kpool_gate_score: gemm(index_dim, cfg.hidden.clone()),
            // 2*P*2D bytes gathered per prefill token, split over two launches.
            prefill_gather: ew(kpool * 2 * index_dim, kpool * 2 * index_dim),
            kpool_decode_update: MeasuredConfig::new(
                &cfg.pooled_index_update_backends,
                // One program per request walks its next_n rows in order; the
                // tail ring holds one pool (`index_kpool` slots), as the fork's
                // KpoolTailSpec(block_size = index_kpool).
                |backends| DsaPooledIndexCacheUpdateKernelConfig {
                    backends,
                    gpu_name: cfg.gpu_name.clone(),
                    next_n: cfg.decode_next_n,
                    pool_size: kpool,
                    tail_ring: kpool,
                    index_dim: cfg.index_head_dim.clone(),
                    block_size: cfg.cache_block_size,
                    input_dtype: bf16,
                    cache_dtype: DType::Fp8E4m3,
                },
                // Per decode row: 524 read + 1536 per completed pool (1 in P
                // rows), 512 stashed + (D+4) per completed pool.
                ew(524 + 1536 / kpool, 512 + (index_dim + 4) / kpool),
            ),
            // Per prefill token: 9 + P*2*2D/P read, (D+4)/P written.
            kpool_prefill_write: ew(9 + 4 * index_dim, (index_dim + 4) / kpool),
            // Reads each prefill token's position; the < P tail rows are noise.
            kpool_tail_seed: ew(8, 4),
            mqa_logits_decode: DsaPagedMqaLogitsDecodeKernelConfig {
                backends: cfg.mqa_logits_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                next_n: cfg.decode_next_n,
                max_model_len: max_model_len.clone(),
                num_heads: cfg.index_num_heads.clone(),
                head_dim: cfg.index_head_dim.clone(),
                block_size: cfg.cache_block_size,
                q_dtype: DType::Fp8E4m3,
                cache_dtype: DType::Fp8E4m3,
                scale_dtype: DType::Fp32,
                weight_dtype: DType::Fp32,
                output_dtype: DType::Fp32,
                context_mode: "uniform".into(),
                page_mapping: "unique_scattered".into(),
                cache_format: "page_planar_fp8_fp32_scale".into(),
                clean_logits: false,
            },
            topk_decode_cooperative: (!cfg.cooperative_topk_backends.is_empty()).then(|| {
                DsaPersistentTopkDecodeKernelConfig {
                    backends: cfg.cooperative_topk_backends.clone(),
                    ..topk_decode.clone()
                }
            }),
            topk_decode,
            // One launch per iteration over every prefill row; each row spans
            // its own pool-granular context (`compress_ratio == index_kpool`).
            mqa_logits_prefill: DsaMqaLogitsPrefillKernelConfig {
                backends: cfg.mqa_logits_prefill_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_sequences: 1,
                num_heads: cfg.index_num_heads.clone(),
                head_dim: cfg.index_head_dim.clone(),
                q_dtype: DType::Fp8E4m3,
                k_dtype: DType::Fp8E4m3,
                k_scale_dtype: DType::Fp32,
                weight_dtype: DType::Fp32,
                output_dtype: DType::Fp32,
                span_mode: "single_causal_tail".into(),
                clean_logits: false,
                queries_per_key: Some(cfg.index_kpool),
            },
            topk_prefill: DsaTopkPrefillKernelConfig {
                backends: cfg.topk_prefill_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_sequences: 1,
                top_k: cfg.index_topk / kpool,
                logits_dtype: DType::Fp32,
                index_dtype: "int32".into(),
                span_mode: "single_causal_tail".into(),
                queries_per_key: Some(cfg.index_kpool),
            },
            // Per row: int64 pool ids in, `index_topk + P - 1` int32 slots out.
            expand_pools: ew(8 * cfg.index_topk / kpool + 4, 4 * window),
            q_concat: ew(
                Q_CONCAT_EFFECTIVE_FACTOR * latent_q_bytes,
                Q_CONCAT_EFFECTIVE_FACTOR * latent_q_bytes,
            ),
            q_fp8_quant: MeasuredConfig::new(
                &cfg.static_quant_backends,
                // One static per-tensor quant over the token-major
                // `[tokens, heads * latent]` query.
                |backends| StaticFp8QuantKernelConfig {
                    backends,
                    gpu_name: cfg.gpu_name.clone(),
                    hidden_dim: (heads * latent).into(),
                    gated: false,
                    dtype: bf16,
                },
                // The bf16 query in, its FP8 copy with one fp32 scale per head
                // out.
                ew(latent_q_bytes, heads * (latent + 4)),
            ),
            mla_cache_append: MlaCacheAppendKernelConfig {
                backends: cfg.mla_cache_append_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                kv_lora_rank: cfg.kv_lora_rank.clone(),
                rope_dim: Dim::param("qk_rope_head_dim", 0),
                block_size: cfg.cache_block_size,
                input_dtype: bf16,
                kv_dtype: DType::Fp8E4m3,
                cache_format: "plain".into(),
            },
            sparse_mla: Glm53KpoolSparseMlaConfig {
                sparse_attention_backends: cfg.sparse_attention_backends.clone(),
                index_remap_backends: cfg.index_remap_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_heads: cfg.num_heads.clone(),
                latent_dim: cfg.kv_lora_rank.clone(),
                rope_dim: Dim::param("qk_rope_head_dim", 0),
                selected_k: cfg.selected_k,
                index_topk: cfg.index_topk,
                index_kpool: kpool,
                softmax_scale_denominator: integer_sqrt(cfg.qk_nope_head_dim.get()),
                q_dtype: DType::Fp8E4m3,
                cache_dtype: DType::Fp8E4m3,
                output_dtype: bf16,
                index_dtype: "int32".into(),
                index_distribution: "unique_scattered_pages".into(),
                cache_layout: "hnd_paged_mqa_fp8_latent".into(),
                mla_cache_block_size: cfg.cache_block_size,
                page_table_mapping: "interleaved_requests".into(),
                max_model_len: cfg.max_model_len,
            },
            output_copy: ew(
                latent_q_bytes * OUTPUT_COPY_EFFECTIVE_NUM / OUTPUT_COPY_EFFECTIVE_DEN,
                latent_q_bytes * OUTPUT_COPY_EFFECTIVE_NUM / OUTPUT_COPY_EFFECTIVE_DEN,
            ),
            v_up: bmm(
                &cfg.mla_bmm_v_up_backends,
                cfg.v_head_dim.clone(),
                cfg.kv_lora_rank.clone(),
            ),
            o_proj: gemm(cfg.hidden.get(), (heads * cfg.v_head_dim.get()).into()),
            glue: match cfg.glue {
                DsaGlue::Placeholder => DsaGlueConfigs::Placeholder {
                    every_iteration: ew(GLUE_BYTES_PER_TOKEN, GLUE_BYTES_PER_TOKEN),
                    // One int32 index row of `selected_k` lanes in and out per row.
                    with_prefill: ew(4 * cfg.selected_k, 4 * cfg.selected_k),
                },
                DsaGlue::ForkLaunchList => DsaGlueConfigs::ForkLaunchList(fork_glue_launches(cfg)),
            },
            // [q_a | kv_a | k | gate score | head weights] in fp32.
            hidden_gemm: front
                .hidden_split_state_writer
                .map(|_| GemmFp32OutputKernelConfig {
                    backends: cfg.fp32_gemm_backends.clone(),
                    gpu_name: cfg.gpu_name.clone(),
                    n: (cfg.q_lora_rank.get() + latent + 2 * index_dim + index_heads).into(),
                    k: cfg.hidden.clone(),
                    input_dtype: bf16,
                }),
            hidden_row_split: front.hidden_split_state_writer.map(|backend| {
                Fp32RowSplitLayerNormKernelConfig {
                    backends: vec![backend],
                    gpu_name: cfg.gpu_name.clone(),
                    bf16_lead_cols: (cfg.q_lora_rank.get() + latent).into(),
                    norm_cols: index_dim.into(),
                    bf16_trail_cols: index_dim.into(),
                    fp32_tail_cols: index_heads.into(),
                }
            }),
            // The same row; the pooled index update's geometry is
            // `kpool_decode_update`'s.
            hidden_state_writer: front.hidden_split_state_writer.map(|backend| {
                DsaFp32SplitStateUpdateKernelConfig {
                    backends: vec![backend],
                    gpu_name: cfg.gpu_name.clone(),
                    next_n: cfg.decode_next_n,
                    q_lora_cols: cfg.q_lora_rank.clone(),
                    kv_lora_cols: cfg.kv_lora_rank.clone(),
                    index_dim: cfg.index_head_dim.clone(),
                    fp32_tail_cols: cfg.index_num_heads.clone(),
                    pool_size: kpool,
                    tail_ring: kpool,
                    block_size: cfg.cache_block_size,
                }
            }),
            // [q_b | wq_b] over the normed q latent; the indexer heads follow
            // `q_b`'s columns in the concatenated row.
            q_lora_gemm: front.q_lora_hadamard_epilogue.map(|_| {
                gemm(
                    heads * cfg.qk_nope_head_dim.get() + index_heads * index_dim,
                    cfg.q_lora_rank.clone(),
                )
            }),
            q_lora_epilogue: front.q_lora_hadamard_epilogue.map(|backend| {
                HadamardFp8QuantWeightScaleKernelConfig {
                    backends: vec![backend],
                    gpu_name: cfg.gpu_name.clone(),
                    num_heads: cfg.index_num_heads.clone(),
                    head_dim: cfg.index_head_dim.clone(),
                    lead_cols: (heads * cfg.qk_nope_head_dim.get()).into(),
                    input_dtype: bf16,
                }
            }),
            // `q_absorb`'s shape, its output quantized in the epilogue.
            q_absorb_fp8: front
                .q_absorb_fp8
                .map(|backend| BatchedGemmStaticFp8QuantKernelConfig {
                    backends: vec![backend],
                    gpu_name: q_absorb.gpu_name.clone(),
                    num_batches: q_absorb.num_batches.clone(),
                    n: q_absorb.n.clone(),
                    k: q_absorb.k.clone(),
                    dtype: q_absorb.dtype,
                }),
            q_absorb,
            // Compiled for `index_topk / kpool` pools, `selected_k` slots and
            // the MLA cache block; the block table spans `max_model_len`.
            topk_page_table: front.topk_page_table.map(|backend| {
                DsaPooledTopkPageTableKernelConfig {
                    backends: vec![backend],
                    gpu_name: cfg.gpu_name.clone(),
                    next_n: cfg.decode_next_n,
                    max_model_len: max_model_len.clone(),
                    top_k: cfg.index_topk / kpool,
                    kpool,
                    page_table_width: cfg.selected_k,
                    block_size: cfg.cache_block_size,
                    index_dtype: "int32".into(),
                }
            }),
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        resolved: Glm53DsaAttnLocalWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let r = resolved.clone();
        let topk_decode_slots = match r.raw_cfg.decode_indexer {
            DsaDecodeIndexer::LongestContext => None,
            DsaDecodeIndexer::PerRequest => sm_count(&r.raw_cfg.gpu_name),
        };
        let n = name.as_str();
        let ew = |suffix: &str, config| atomic(n, suffix, config, ElementwiseKernel::build, bridge);
        let gemm =
            |suffix: &str, config| atomic(n, suffix, config, SingleGemmKernel::build, bridge);
        let mut worklet = Self {
            fused_qkv_a: gemm("fused_qkv_a", r.fused_qkv_a)?,
            q_kv_norm: atomic(
                n,
                "q_kv_a_norm",
                r.q_kv_norm,
                QKvRmsNormKernel::build,
                bridge,
            )?,
            q_b: gemm("q_b_proj", r.q_b)?,
            index_wq_b: gemm("indexer.wq_b", r.index_wq_b)?,
            index_wk_weights: gemm("indexer.wk_weights", r.index_wk_weights)?,
            index_head_weights: atomic(
                n,
                "indexer.head_weights",
                r.index_head_weights,
                GemmFp32OutputKernel::build,
                bridge,
            )?,
            index_k_norm: ew("indexer.k_norm", r.index_k_norm)?,
            index_q_fwht_quant: MeasuredOp::build(
                n,
                "indexer.q_fwht_quant",
                r.index_q_fwht_quant,
                HadamardFp8QuantKernel::build,
                bridge,
            )?,
            index_weight_scale: ew("indexer.weight_scale", r.index_weight_scale)?,
            kpool_gate_score: gemm("indexer.kpool_gate_score", r.kpool_gate_score)?,
            prefill_gather: ew("indexer.prefill_gather", r.prefill_gather)?,
            kpool_decode_update: MeasuredOp::build(
                n,
                "indexer.kpool_decode_update",
                r.kpool_decode_update,
                DsaPooledIndexCacheUpdateKernel::build,
                bridge,
            )?,
            kpool_prefill_write: ew("indexer.kpool_prefill_write", r.kpool_prefill_write)?,
            kpool_tail_seed: ew("indexer.kpool_tail_seed", r.kpool_tail_seed)?,
            mqa_logits_decode: atomic(
                n,
                "indexer.mqa_logits_decode",
                r.mqa_logits_decode,
                DsaPagedMqaLogitsDecodeKernel::build,
                bridge,
            )?,
            topk_decode: atomic(
                n,
                "indexer.topk_decode",
                r.topk_decode,
                DsaPersistentTopkDecodeKernel::build,
                bridge,
            )?,
            mqa_logits_prefill: atomic(
                n,
                "indexer.mqa_logits_prefill",
                r.mqa_logits_prefill,
                DsaMqaLogitsPrefillKernel::build,
                bridge,
            )?,
            topk_prefill_packed: None,
            topk_decode_slots,
            topk_row_ms: Mutex::new(Vec::new()),
            topk_decode_cooperative: None,
            topk_prefill: atomic(
                n,
                "indexer.topk_prefill",
                r.topk_prefill,
                DsaTopkPrefillKernel::build,
                bridge,
            )?,
            prefill_expand_pools: ew("indexer.prefill_expand_pools", r.expand_pools.clone())?,
            expand_pools: ew("indexer.expand_pools", r.expand_pools)?,
            mla_cache_append: atomic(
                n,
                "sparse_mla.mla_cache_append",
                r.mla_cache_append,
                MlaCacheAppendKernel::build,
                bridge,
            )?,
            q_absorb: atomic(n, "q_absorb", r.q_absorb, BatchedGemmKernel::build, bridge)?,
            q_concat: ew("q_concat", r.q_concat)?,
            q_fp8_quant: MeasuredOp::build(
                n,
                "q_fp8_quant",
                r.q_fp8_quant,
                StaticFp8QuantKernel::build,
                bridge,
            )?,
            sparse_mla: Glm53KpoolSparseMlaOp::build(
                format!("{n}.sparse_mla"),
                r.sparse_mla,
                bridge,
            )?,
            output_copy: ew("output_copy", r.output_copy)?,
            v_up: atomic(n, "v_up", r.v_up, BatchedGemmKernel::build, bridge)?,
            o_proj: gemm("o_proj", r.o_proj)?,
            glue: match r.glue {
                DsaGlueConfigs::Placeholder {
                    every_iteration,
                    with_prefill,
                } => DsaGlueOps::Placeholder {
                    every_iteration: ew("glue", every_iteration)?,
                    with_prefill: ew("prefill_glue", with_prefill)?,
                },
                DsaGlueConfigs::ForkLaunchList(launches) => DsaGlueOps::ForkLaunchList(
                    launches
                        .into_iter()
                        .map(|launch| {
                            let op = ew(launch.slot, launch.kernel.clone())?;
                            Ok((launch, op))
                        })
                        .collect::<Result<_, BuildError>>()?,
                ),
            },
            hidden_gemm: r
                .hidden_gemm
                .map(|c| atomic(n, "hidden_gemm", c, GemmFp32OutputKernel::build, bridge))
                .transpose()?,
            hidden_row_split: r
                .hidden_row_split
                .map(|c| {
                    atomic(
                        n,
                        "hidden_row_split",
                        c,
                        Fp32RowSplitLayerNormKernel::build,
                        bridge,
                    )
                })
                .transpose()?,
            hidden_state_writer: r
                .hidden_state_writer
                .map(|c| {
                    atomic(
                        n,
                        "hidden_state_writer",
                        c,
                        DsaFp32SplitStateUpdateKernel::build,
                        bridge,
                    )
                })
                .transpose()?,
            q_lora_gemm: r.q_lora_gemm.map(|c| gemm("q_lora_gemm", c)).transpose()?,
            q_lora_epilogue: r
                .q_lora_epilogue
                .map(|c| {
                    atomic(
                        n,
                        "q_lora_epilogue",
                        c,
                        HadamardFp8QuantWeightScaleKernel::build,
                        bridge,
                    )
                })
                .transpose()?,
            q_absorb_fp8: r
                .q_absorb_fp8
                .map(|c| {
                    atomic(
                        n,
                        "q_absorb_fp8",
                        c,
                        BatchedGemmStaticFp8QuantKernel::build,
                        bridge,
                    )
                })
                .transpose()?,
            topk_page_table: r
                .topk_page_table
                .map(|c| {
                    atomic(
                        n,
                        "indexer.topk_page_table",
                        c,
                        DsaPooledTopkPageTableKernel::build,
                        bridge,
                    )
                })
                .transpose()?,
            name,
            resolved,
        };
        worklet.check_front_backends()?;
        let topk = &worklet.topk_prefill;
        worklet.topk_prefill_packed = build_packed_topk(&topk.kernel, &topk.name, bridge)?;
        // The fork's "auto" chain runs `cooperative_topk` up to 64 rows and
        // its long-row kernel past it; checked on the backends as built, after
        // any run-config override.
        let topk = &worklet.topk_decode.kernel.config;
        let cooperative_capable =
            compute_capability(&topk.gpu_name).is_some_and(|(major, _)| major >= 9 && major != 12);
        let auto_chain = topk
            .backends
            .iter()
            .all(|backend| LONG_ROW_BACKENDS.contains(backend));
        if let (Some(config), true) = (
            &r.topk_decode_cooperative,
            cooperative_capable && auto_chain,
        ) {
            worklet.topk_decode_cooperative = Some(Arc::new(DsaPersistentTopkDecodeKernel::build(
                format!("{}.indexer.topk_decode.cooperative", worklet.name),
                config.clone(),
                bridge,
            )?));
        }
        Ok(worklet)
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let cfg = &self.resolved.raw_cfg;
        CostNode::Labeled {
            label: format!(
                "{} (Glm53DsaAttnLocalWorklet) [TP rank; H={}, index heads={} replicated, \
                 kpool top-{} x {}]",
                self.name, cfg.num_heads, cfg.index_num_heads, cfg.index_topk, cfg.index_kpool
            ),
            child: Box::new(CostNode::Sum(self.compile_slots(builder))),
        }
    }

    /// The fork's launches, then each enabled [`Glm53DsaFront`] fusion (the
    /// launches it replaces bill zero in `eval`), then the glue.
    fn compile_slots(&self, builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        let mut slots = vec![
            self.fused_qkv_a.compile(builder),
            self.q_kv_norm.compile(builder),
            self.q_b.compile(builder),
            self.index_wq_b.compile(builder),
            self.index_wk_weights.compile(builder),
            self.index_head_weights.compile(builder),
            self.index_k_norm.compile(builder),
            self.index_q_fwht_quant.compile(builder),
            self.index_weight_scale.compile(builder),
            self.kpool_gate_score.compile(builder),
            repeated(&self.prefill_gather, PREFILL_GATHER_LAUNCHES, builder),
            self.kpool_decode_update.compile(builder),
            self.kpool_prefill_write.compile(builder),
            self.kpool_tail_seed.compile(builder),
            self.mqa_logits_decode.compile(builder),
            self.topk_decode.compile(builder),
            self.mqa_logits_prefill.compile(builder),
            self.topk_prefill.compile(builder),
            self.prefill_expand_pools.compile(builder),
            self.expand_pools.compile(builder),
            self.mla_cache_append.compile(builder),
            self.q_absorb.compile(builder),
            self.q_concat.compile(builder),
            self.q_fp8_quant.compile(builder),
            self.sparse_mla.compile(builder),
            self.output_copy.compile(builder),
            self.v_up.compile(builder),
            self.o_proj.compile(builder),
        ];
        slots.extend(self.hidden_gemm.as_ref().map(|op| op.compile(builder)));
        slots.extend(self.hidden_row_split.as_ref().map(|op| op.compile(builder)));
        slots.extend(
            self.hidden_state_writer
                .as_ref()
                .map(|op| op.compile(builder)),
        );
        slots.extend(self.q_lora_gemm.as_ref().map(|op| op.compile(builder)));
        slots.extend(self.q_lora_epilogue.as_ref().map(|op| op.compile(builder)));
        slots.extend(self.q_absorb_fp8.as_ref().map(|op| op.compile(builder)));
        slots.extend(self.topk_page_table.as_ref().map(|op| op.compile(builder)));
        match &self.glue {
            DsaGlueOps::Placeholder {
                every_iteration,
                with_prefill,
            } => slots.extend([
                repeated(every_iteration, GLUE_LAUNCHES, builder),
                repeated(with_prefill, PREFILL_GLUE_LAUNCHES, builder),
            ]),
            DsaGlueOps::ForkLaunchList(launches) => {
                slots.extend(
                    launches
                        .iter()
                        .map(|(launch, op)| repeated(op, launch.launches, builder)),
                );
            }
        }
        slots
    }

    pub fn eval(&self, input: &Glm53DsaAttnLocalWorkletInput, ev: &mut Evaluator) {
        let cfg = &self.resolved.raw_cfg;
        let w = derive_work(
            input,
            cfg.decode_next_n,
            cfg.index_topk,
            &self.indexer_budget(),
        )
        .unwrap_or_else(|reason| panic!("invalid Glm53DsaAttnLocalWorkletInput: {reason}"));
        let rows = SingleGemmKernelInput { m: w.total_tokens };
        let tokens = |num_tokens| ElementwiseKernelInput { num_tokens };
        let all = tokens(w.total_tokens);
        let no_prefill = w.prefill_tokens == 0;
        let no_decode = w.decode_rows == 0;
        // vLLM's kpool indexer (`_fill_short_decode_causal_indices`) skips the
        // decode MQA logits and top-k when no request in the batch holds more
        // than `index_topk` tokens: every causal index is selected, so it
        // writes them directly. The branch is host-side, so a full-graph
        // replay keeps the captured long path.
        let short_decode =
            !no_decode && !input.decode_graph_replay && w.max_seq_len <= cfg.index_topk;
        let no_decode_topk = no_decode || short_decode;
        let front = cfg.front;
        // The split state writer takes the decode rows' q/kv norm, cache
        // append, kpool position cast and kpool update; prefill rows keep them.
        let split_writer = front.hidden_split_state_writer.is_some();
        let q_lora_merged = front.q_lora_hadamard_epilogue.is_some();
        let absorb_fused = front.q_absorb_fp8.is_some();
        let page_table = front.topk_page_table.is_some();
        push_or_zero(&self.fused_qkv_a, rows.clone(), split_writer, ev);
        let norm_tokens = if split_writer {
            w.prefill_tokens
        } else {
            w.total_tokens
        };
        push_or_zero(
            &self.q_kv_norm,
            QKvRmsNormKernelInput {
                num_tokens: norm_tokens,
            },
            split_writer && no_prefill,
            ev,
        );
        push_or_zero(&self.q_b, rows.clone(), q_lora_merged, ev);
        push_or_zero(&self.index_wq_b, rows.clone(), q_lora_merged, ev);
        push_or_zero(&self.index_wk_weights, rows.clone(), split_writer, ev);
        push_or_zero(
            &self.index_head_weights,
            GemmFp32OutputKernelInput { m: w.total_tokens },
            split_writer,
            ev,
        );
        push_or_zero(&self.index_k_norm, all.clone(), split_writer, ev);
        self.index_q_fwht_quant.push_or_zero(
            HadamardFp8QuantKernelInput {
                num_rows: w.total_tokens * cfg.index_num_heads.get(),
            },
            w.total_tokens,
            q_lora_merged,
            ev,
        );
        push_or_zero(&self.index_weight_scale, all.clone(), q_lora_merged, ev);
        push_or_zero(&self.kpool_gate_score, rows.clone(), split_writer, ev);
        push_or_zero(
            &self.prefill_gather,
            tokens(w.prefill_tokens),
            no_prefill,
            ev,
        );
        // Logged as the requests (rows) this slot bills.
        let (update_requests, update_rows) = if split_writer {
            (0, 0)
        } else {
            (w.decode_requests, w.decode_rows)
        };
        self.kpool_decode_update.push_or_zero(
            DsaPooledIndexCacheUpdateKernelInput {
                num_requests: update_requests,
            },
            update_rows,
            update_rows == 0,
            ev,
        );
        push_or_zero(
            &self.kpool_prefill_write,
            tokens(w.prefill_tokens),
            no_prefill,
            ev,
        );
        push_or_zero(
            &self.kpool_tail_seed,
            tokens(w.prefill_tokens),
            no_prefill,
            ev,
        );
        push_or_zero(
            &self.mqa_logits_decode,
            DsaPagedMqaLogitsDecodeKernelInput {
                batch_size: w.decode_requests,
                context_len: match cfg.decode_indexer {
                    DsaDecodeIndexer::LongestContext => w.decode_pools,
                    DsaDecodeIndexer::PerRequest => w.decode_mean_pools,
                },
            },
            no_decode_topk,
            ev,
        );
        self.eval_decode_topk(&input.decode_kv_lens, &w, short_decode, ev);
        self.eval_prefill_indexer(&w.prefill_indexer_chunks, ev);
        push_launches(
            &self.prefill_expand_pools,
            w.prefill_indexer_chunks.iter().map(|chunk| chunk.rows),
            ev,
        );
        let expand_rows = if page_table || short_decode {
            0
        } else {
            w.decode_rows
        };
        push_or_zero(
            &self.expand_pools,
            tokens(expand_rows),
            expand_rows == 0,
            ev,
        );
        let append_rows = if split_writer {
            w.prefill_tokens
        } else {
            w.total_tokens
        };
        push_or_zero(
            &self.mla_cache_append,
            MlaCacheAppendKernelInput {
                num_tokens: append_rows,
            },
            append_rows == 0,
            ev,
        );
        push_or_zero(
            &self.q_absorb,
            BatchedGemmKernelInput { m: w.total_tokens },
            absorb_fused,
            ev,
        );
        push_or_zero(&self.q_concat, all.clone(), !cfg.mla_layout_copies, ev);
        self.q_fp8_quant.push_or_zero(
            StaticFp8QuantKernelInput {
                num_tokens: w.total_tokens,
            },
            w.total_tokens,
            absorb_fused,
            ev,
        );
        self.sparse_mla.eval(
            &Glm53KpoolSparseMlaInput {
                prefill_query_cache_pairs: input
                    .prefill_chunk_pairs
                    .iter()
                    .map(|&(prefix, append)| (append, prefix + append))
                    .collect(),
                decode_context_lens: decode_row_context_lens(
                    &input.decode_kv_lens,
                    cfg.decode_next_n,
                ),
                decode_remap_elsewhere: page_table,
            },
            ev,
        );
        push_or_zero(&self.output_copy, all.clone(), !cfg.mla_layout_copies, ev);
        push_or_zero(
            &self.v_up,
            BatchedGemmKernelInput { m: w.total_tokens },
            false,
            ev,
        );
        push_or_zero(&self.o_proj, rows.clone(), false, ev);
        if let Some(op) = &self.hidden_gemm {
            let input = GemmFp32OutputKernelInput { m: w.total_tokens };
            push_or_zero(op, input, false, ev);
        }
        if let Some(op) = &self.hidden_row_split {
            let input = Fp32RowSplitLayerNormKernelInput {
                num_tokens: w.prefill_tokens,
            };
            push_or_zero(op, input, no_prefill, ev);
        }
        if let Some(op) = &self.hidden_state_writer {
            let input = DsaFp32SplitStateUpdateKernelInput {
                num_requests: w.decode_requests,
            };
            push_or_zero(op, input, no_decode, ev);
        }
        if let Some(op) = &self.q_lora_gemm {
            push_or_zero(op, rows.clone(), false, ev);
        }
        if let Some(op) = &self.q_lora_epilogue {
            let input = HadamardFp8QuantWeightScaleKernelInput {
                num_tokens: w.total_tokens,
            };
            push_or_zero(op, input, false, ev);
        }
        if let Some(op) = &self.q_absorb_fp8 {
            let input = BatchedGemmStaticFp8QuantKernelInput { m: w.total_tokens };
            push_or_zero(op, input, false, ev);
        }
        if let Some(op) = &self.topk_page_table {
            let input = DsaPooledTopkPageTableKernelInput {
                batch_size: w.decode_requests,
                context_len: w.decode_pools,
            };
            push_or_zero(op, input, no_decode, ev);
        }
        match &self.glue {
            DsaGlueOps::Placeholder {
                every_iteration,
                with_prefill,
            } => {
                push_or_zero(every_iteration, all.clone(), false, ev);
                push_or_zero(with_prefill, all, no_prefill, ev);
            }
            DsaGlueOps::ForkLaunchList(launches) => {
                let chunks = &w.prefill_indexer_chunks;
                let when = |runs: bool, rows: u32| if runs { rows } else { 0 };
                for (launch, op) in launches {
                    let rows = match launch.rows {
                        GlueRows::IndexerChunks => {
                            push_launches(op, chunks.iter().map(|chunk| chunk.rows), ev);
                            continue;
                        }
                        GlueRows::IndexerPacks => {
                            push_launches(op, chunks.iter().map(|chunk| chunk.gathered_keys), ev);
                            continue;
                        }
                        GlueRows::HiddenCast => when(!split_writer, w.total_tokens),
                        GlueRows::TopkBuffer => w.prefill_tokens + when(!page_table, w.decode_rows),
                        GlueRows::Prefill => w.prefill_tokens,
                        GlueRows::PrefillQuarter => w.prefill_tokens.div_ceil(4),
                        GlueRows::OnePool => when(!no_prefill, cfg.index_kpool),
                        GlueRows::ShortPrefill => {
                            when(w.prefill_indexer_rows == 0, w.prefill_tokens)
                        }
                        GlueRows::Decode => w.decode_rows,
                        GlueRows::SelectedDecode => {
                            when(!page_table && !short_decode, w.decode_rows)
                        }
                        GlueRows::ShortDecode => when(short_decode, w.decode_rows),
                    };
                    push_or_zero(op, tokens(rows), rows == 0, ev);
                }
            }
        }
    }
}

impl Glm53DsaAttnLocalWorklet {
    /// Each [`Glm53DsaFront`] fusion is priced by its named backend's rows or
    /// not at all: a run-config override would price another kernel under
    /// its name.
    fn check_front_backends(&self) -> Result<(), BuildError> {
        let front = self.resolved.raw_cfg.front;
        let pinned = [
            (
                front.hidden_split_state_writer,
                self.hidden_row_split
                    .as_ref()
                    .map(|op| (&op.name, &op.kernel.config.backends, op.kernel.kind())),
            ),
            (
                front.hidden_split_state_writer,
                self.hidden_state_writer
                    .as_ref()
                    .map(|op| (&op.name, &op.kernel.config.backends, op.kernel.kind())),
            ),
            (
                front.q_lora_hadamard_epilogue,
                self.q_lora_epilogue
                    .as_ref()
                    .map(|op| (&op.name, &op.kernel.config.backends, op.kernel.kind())),
            ),
            (
                front.q_absorb_fp8,
                self.q_absorb_fp8
                    .as_ref()
                    .map(|op| (&op.name, &op.kernel.config.backends, op.kernel.kind())),
            ),
            (
                front.topk_page_table,
                self.topk_page_table
                    .as_ref()
                    .map(|op| (&op.name, &op.kernel.config.backends, op.kernel.kind())),
            ),
        ];
        for (backend, op) in pinned {
            if let (Some(backend), Some((role, built, kind))) = (backend, op) {
                if built.as_slice() != [backend] {
                    return Err(BuildError::NoBackendForLaunch {
                        kind,
                        role: role.clone(),
                        backends: built.clone(),
                        launch: "a fused DSA launch, which only its configured backend prices",
                    });
                }
            }
        }
        Ok(())
    }

    fn indexer_budget(&self) -> VllmPrefillBudget {
        let cfg = &self.resolved.raw_cfg;
        VllmPrefillBudget::new(
            cfg.index_kpool,
            cfg.indexer_max_logits_bytes,
            cfg.max_model_len,
        )
    }

    /// The decode top-k runs one CTA per row. A batch that fits one wave of
    /// `topk_decode_slots` rows takes as long as its longest row: the uniform
    /// grid at the batch's max context. A larger batch is list-scheduled: rows
    /// go in order to the earliest-free slot, each costing its own context's
    /// per-row share of a one-wave launch, plus that launch's fixed part once.
    /// Against real B200 batches of 120-644 rows this lands within +1..+6%
    /// median and +9% p90, where the max context overprices by up to 2.4x and
    /// the mean context underprices by 10-43%.
    ///
    /// `skipped` (a short decode outside a graph replay) bills it zero.
    fn eval_decode_topk(&self, kv_lens: &[u32], w: &Work, skipped: bool, ev: &mut Evaluator) {
        let input = |batch_size, context_len| DsaPersistentTopkDecodeKernelInput {
            batch_size,
            context_len,
        };
        let longest = input(w.decode_requests, w.decode_pools);
        if skipped {
            return push_or_zero(&self.topk_decode, longest, true, ev);
        }
        if let Some(cooperative) = &self.topk_decode_cooperative {
            if w.decode_rows > 0 && w.decode_rows <= COOPERATIVE_MAX_ROWS {
                // One wave of CTA clusters over every row: the longest row
                // sets the time. The pick is not one of the slot's backends.
                let mut metrics = cooperative.eval(&longest);
                metrics.backend_index = LeafMetrics::NO_BACKEND;
                return ev.push(metrics, || longest.into());
            }
        }
        let kernel = &self.topk_decode.kernel;
        let slots = match self.topk_decode_slots {
            Some(slots) if w.decode_rows > slots => slots,
            _ => return push_or_zero(&self.topk_decode, longest, w.decode_rows == 0, ev),
        };
        let cfg = &self.resolved.raw_cfg;
        let next_n = cfg.decode_next_n;
        // The one-wave launch the per-row costs come from: as many requests as
        // fill `TOPK_WAVE_ROWS` rows.
        let wave = (TOPK_WAVE_ROWS / next_n).max(1);
        let fixed = kernel.eval(&input(wave, cfg.index_topk / cfg.index_kpool));
        let fixed_ms = f64::from(fixed.m.time_ms);
        // Taken once per batch; the sim thread is its only user.
        let mut cache = self
            .topk_row_ms
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let per_row_ms = |pools: u32| {
            let index = pools as usize;
            if let Some(&row_ms) = cache.get(index).filter(|row_ms| !row_ms.is_nan()) {
                return row_ms;
            }
            let one_wave = kernel.eval(&input(wave, pools));
            let row_ms = (f64::from(one_wave.m.time_ms) - fixed_ms).max(0.0);
            if one_wave.coverage == CoverageFlags::EMPTY && fixed.coverage == CoverageFlags::EMPTY {
                if cache.len() <= index {
                    cache.resize(index + 1, f64::NAN);
                }
                cache[index] = row_ms;
            }
            row_ms
        };
        let time_ms = fixed_ms
            + list_schedule_ms(
                kv_lens
                    .iter()
                    .map(|&kv| decode_pool_count(kv, cfg.index_kpool)),
                next_n,
                slots,
                per_row_ms,
            );
        // Bytes and FLOPs follow the batch's total pools.
        let mut metrics = kernel.eval(&input(w.decode_requests, w.decode_mean_pools));
        let scale = time_ms as f32 / metrics.m.time_ms;
        metrics.m.time_ms = time_ms as f32;
        if scale.is_finite() {
            metrics.m.energy_j *= scale;
        }
        ev.push(metrics, || longest.into());
    }

    /// One MQA-logits and one top-k launch per indexer chunk, each slot summing
    /// its launches. A chunk packing several requests runs its top-k on
    /// `topk_prefill_packed` when the configured backends cannot take it.
    fn eval_prefill_indexer(&self, chunks: &[PrefillChunk], ev: &mut Evaluator) {
        let mut logits = LeafMetrics::ZERO;
        let mut topk = LeafMetrics::ZERO;
        for chunk in chunks {
            logits.add_fanin(self.mqa_logits_prefill.kernel.eval(
                &DsaMqaLogitsPrefillKernelInput {
                    num_queries: chunk.rows,
                    num_keys: chunk.keys,
                },
            ));
            topk.add_fanin(eval_chunk_topk(
                &self.topk_prefill.kernel,
                self.topk_prefill_packed.as_deref(),
                chunk,
            ));
        }
        let shapes = || {
            SlotInput::from(DsaIndexerPrefillLog {
                prefill_query_key_pairs: chunks.iter().map(|c| (c.rows, c.keys)).collect(),
            })
        };
        ev.push(logits, shapes);
        ev.push(topk, shapes);
    }
}

struct Work {
    total_tokens: u32,
    prefill_tokens: u32,
    /// `decode_requests * decode_next_n`.
    decode_rows: u32,
    decode_requests: u32,
    /// Pools of the longest decode context ([`decode_pool_count`]).
    decode_pools: u32,
    /// `ceil(sum of the requests' pool counts / decode_requests)`:
    /// the uniform context with the batch's total pools. Ragged B200 batches
    /// of DeepGEMM's paged MQA logits match a uniform batch at this mean
    /// within a few percent, against 3-5x at the max context.
    decode_mean_pools: u32,
    /// Every prefill row once any prefill context exceeds `index_topk`, else
    /// 0: vLLM skips the prefill indexer only when every context fits, and
    /// otherwise scores and selects for all prefill rows.
    prefill_indexer_rows: u32,
    /// The logits + top-k launches over those rows (empty when skipped).
    prefill_indexer_chunks: Vec<PrefillChunk>,
    /// vLLM's `max_seq_len`: the longest context of any request in the
    /// batch, prefill or decode.
    max_seq_len: u32,
}

/// The `topk_decode` backends that run past [`COOPERATIVE_MAX_ROWS`] behind
/// the cooperative kernel. `vllm_cuda` (persistent_topk) is the fork's "auto"
/// chain. `deep_select` there is the same chain with its long-row kernel
/// swapped, not the fork's explicit `deep_select` setting, which runs every
/// batch on DeepSelect. Any other backend runs every batch on itself.
pub(crate) const LONG_ROW_BACKENDS: [&str; 2] = ["vllm_cuda", "deep_select"];

/// Rows of the one-wave uniform launch `eval_decode_topk` prices each row
/// from: below the SM count, so the measured batch axis does not straddle a
/// wave edge (next_n 4 at 32 requests, next_n 8 at 16, both grid knots).
pub(crate) const TOPK_WAVE_ROWS: u32 = 128;

/// Greedy in-order dispatch of each request's `next_n` rows onto `slots`
/// parallel slots, a row costing `row_ms(pools)`; the makespan.
pub(crate) fn list_schedule_ms(
    pools: impl Iterator<Item = u32>,
    next_n: u32,
    slots: u32,
    mut row_ms: impl FnMut(u32) -> f64,
) -> f64 {
    // Each row goes to an earliest-free slot. Which of two equally free
    // slots takes it cannot change the multiset of free times, so the
    // makespan is the same for any such pick. A winner tree over the slots
    // keeps, in each node, the earliest free time below it and its slot, so
    // the pick is the root and a row replays one leaf-to-root path, each
    // step comparing two adjacent siblings. Free times start at +0.0 and
    // only grow by non-negative costs, so their bits order them as
    // `total_cmp` does.
    let slots = slots as usize;
    let leaves = slots.next_power_of_two();
    // Node `i` has children `2i` and `2i + 1`; leaf `slot` is node `leaves + slot`.
    let mut time = vec![u64::MAX; 2 * leaves];
    let mut slot_of = vec![0u32; 2 * leaves];
    for slot in 0..leaves {
        slot_of[leaves + slot] = slot as u32;
    }
    // The first wave: while a slot is still untouched at +0.0, it is an
    // earliest-free one, so row `i` of the first `slots` rows takes slot `i`
    // (0.0 + cost is the cost) and the tree is built once after it.
    let mut pools = pools;
    let mut pending = (0u32, 0.0f64);
    let mut filled = 0;
    'wave: while filled < slots {
        let Some(pools) = pools.next() else { break };
        let cost = row_ms(pools);
        for row in 0..next_n {
            if filled == slots {
                pending = (next_n - row, cost);
                break 'wave;
            }
            time[leaves + filled] = (0.0f64 + cost).to_bits();
            filled += 1;
        }
    }
    for slot in filled..slots {
        time[leaves + slot] = 0.0f64.to_bits();
    }
    let settle = |time: &mut [u64], slot_of: &mut [u32], node: usize| {
        let left = 2 * node;
        let pick = if time[left + 1] < time[left] {
            left + 1
        } else {
            left
        };
        time[node] = time[pick];
        slot_of[node] = slot_of[pick];
    };
    for node in (1..leaves).rev() {
        settle(&mut time, &mut slot_of, node);
    }
    let (left_over, left_over_cost) = pending;
    let rows = std::iter::once((left_over, left_over_cost))
        .chain(pools.map(|pools| (next_n, row_ms(pools))));
    for (count, cost) in rows {
        for _ in 0..count {
            let slot = if leaves == 1 { 0 } else { slot_of[1] as usize };
            let mut node = leaves + slot;
            time[node] = (f64::from_bits(time[node]) + cost).to_bits();
            node /= 2;
            while node >= 1 {
                settle(&mut time, &mut slot_of, node);
                node /= 2;
            }
        }
    }
    time[leaves..leaves + slots]
        .iter()
        .map(|&bits| f64::from_bits(bits))
        .fold(0.0, f64::max)
}

fn derive_work(
    input: &Glm53DsaAttnLocalWorkletInput,
    decode_next_n: u32,
    index_topk: u32,
    budget: &VllmPrefillBudget,
) -> Result<Work, String> {
    let index_kpool = budget.index_kpool;
    let mut prefill_tokens = 0_u32;
    let mut needs_prefill_indexer = false;
    let mut max_prefill_seq_len = 0_u32;
    for (index, &(prefix, append)) in input.prefill_chunk_pairs.iter().enumerate() {
        if append == 0 {
            return Err(format!("prefill request {index} append must be positive"));
        }
        let context = prefix
            .checked_add(append)
            .ok_or("prefill context overflows u32")?;
        prefill_tokens = prefill_tokens
            .checked_add(append)
            .ok_or("prefill token sum overflows u32")?;
        needs_prefill_indexer |= context > index_topk;
        max_prefill_seq_len = max_prefill_seq_len.max(context);
    }
    let (prefill_indexer_rows, prefill_indexer_chunks) = if needs_prefill_indexer {
        (
            prefill_tokens,
            plan_prefill_chunks(&input.prefill_chunk_pairs, budget)?,
        )
    } else {
        (0, Vec::new())
    };
    let decode_requests = input.decode_kv_lens.len() as u32;
    if input.decode_kv_lens.iter().any(|&kv| kv < decode_next_n) {
        return Err(format!(
            "decode KV lengths must cover their decode_next_n {decode_next_n} query rows"
        ));
    }
    let decode_rows = decode_requests
        .checked_mul(decode_next_n)
        .ok_or("decode row count overflows u32")?;
    let max_decode = input.decode_kv_lens.iter().copied().max().unwrap_or(0);
    let total_decode_pools: u64 = input
        .decode_kv_lens
        .iter()
        .map(|&context| u64::from(decode_pool_count(context, index_kpool)))
        .sum();
    let decode_mean_pools = if decode_requests == 0 {
        0
    } else {
        u32::try_from(total_decode_pools.div_ceil(u64::from(decode_requests)))
            .map_err(|_| "decode mean pools overflow u32")?
    };
    let total_tokens = prefill_tokens
        .checked_add(decode_rows)
        .ok_or("token sum overflows u32")?;
    if total_tokens == 0 {
        return Err("an iteration must carry at least one token".into());
    }
    Ok(Work {
        total_tokens,
        prefill_tokens,
        decode_rows,
        decode_requests,
        decode_pools: decode_pool_count(max_decode, index_kpool),
        decode_mean_pools,
        prefill_indexer_rows,
        prefill_indexer_chunks,
        max_seq_len: max_decode.max(max_prefill_seq_len),
    })
}

/// Pools a decode request scores: the completed ones (vLLM's indexer metadata
/// floors `seq_lens //= compress_ratio`), at least one so the launch has a shape.
fn decode_pool_count(context: u32, kpool: u32) -> u32 {
    (context / kpool).max(u32::from(context > 0))
}

/// Each request's query rows, at its last `next_n` positions.
fn decode_row_context_lens(kv_lens: &[u32], next_n: u32) -> Vec<u32> {
    kv_lens
        .iter()
        .flat_map(|&kv_len| kv_len + 1 - next_n..=kv_len)
        .collect()
}

fn integer_sqrt(value: u32) -> u32 {
    let root = f64::from(value).sqrt().round() as u32;
    assert_eq!(root * root, value, "softmax scale needs a square head dim");
    root
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::op::attention::vllm_prefill_chunks::key_prefix_sum;
    use crate::timing::CoverageFlags;

    pub(crate) fn cfg() -> Glm53DsaAttnLocalWorkletConfig {
        Glm53DsaAttnLocalWorkletConfig {
            hidden: 4096.into(),
            num_heads: 16.into(),
            q_lora_rank: 1536.into(),
            kv_lora_rank: 512.into(),
            qk_nope_head_dim: 256.into(),
            v_head_dim: 256.into(),
            index_num_heads: 32.into(),
            index_head_dim: 128.into(),
            index_topk: 2048,
            index_kpool: 4,
            selected_k: 2176,
            max_model_len: 8192,
            cache_block_size: 64,
            rms_eps: 1e-5,
            gpu_name: "NVIDIA B200".into(),
            bf16_gemm_backends: vec!["torch_linear_vllm"],
            fp32_gemm_backends: vec!["torch_cublas"],
            qkv_norm_backends: vec!["vllm_triton"],
            mla_bmm_q_absorb_backends: vec!["torch_mla_q_absorb_no_rope"],
            mla_bmm_v_up_backends: vec!["torch_mla_v_up_unpadded"],
            mqa_logits_backends: vec!["deepgemm_fp8"],
            topk_backends: vec!["vllm_cuda"],
            cooperative_topk_backends: Vec::new(),
            mqa_logits_prefill_backends: vec!["deepgemm_fp8"],
            topk_prefill_backends: vec!["vllm_cuda"],
            sparse_attention_backends: vec!["flashinfer_trtllm_fp8"],
            mla_cache_append_backends: vec!["vllm_cuda"],
            index_remap_backends: vec!["vllm_triton"],
            hadamard_quant_backends: Vec::new(),
            static_quant_backends: Vec::new(),
            pooled_index_update_backends: Vec::new(),
            elementwise_backends: vec!["triton"],
            fork_glue_backends: Vec::new(),
            mla_layout_copies: true,
            indexer_max_logits_bytes: 512 << 20,
            decode_next_n: 1,
            decode_indexer: DsaDecodeIndexer::LongestContext,
            glue: DsaGlue::Placeholder,
            front: Glm53DsaFront::default(),
        }
    }

    /// vLLM's defaults: 512 MiB of fp32 logits, `40 * 1M` workspace pools.
    fn budget() -> VllmPrefillBudget {
        VllmPrefillBudget::new(4, 512 << 20, 1 << 20)
    }

    fn work(prefill_chunk_pairs: Vec<(u32, u32)>, decode_kv_lens: Vec<u32>) -> Work {
        derive_work(
            &Glm53DsaAttnLocalWorkletInput {
                prefill_chunk_pairs,
                decode_kv_lens,
                decode_graph_replay: true,
            },
            1,
            2048,
            &budget(),
        )
        .unwrap()
    }

    /// The worklet of `cfg()` after `edit`, under run-config backend
    /// overrides of `(role, backend)`.
    fn build_with(
        edit: impl FnOnce(&mut Glm53DsaAttnLocalWorkletConfig),
        overrides: &[(&str, &str)],
    ) -> Result<Glm53DsaAttnLocalWorklet, BuildError> {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let map: HashMap<String, Vec<String>> = overrides
            .iter()
            .map(|(role, backend)| (role.to_string(), vec![backend.to_string()]))
            .collect();
        let _scope = bridge.with_backend_overrides("main", Some(&map));
        let mut config = cfg();
        edit(&mut config);
        Glm53DsaAttnLocalWorklet::build(
            "m.dsa".into(),
            Glm53DsaAttnLocalWorklet::resolve_config(&config),
            &bridge,
        )
    }

    /// `(name, kind)` of every compiled slot, in order.
    fn slots(worklet: &Glm53DsaAttnLocalWorklet) -> Vec<(String, String)> {
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        let tree = builder.finish(root);
        tree.slots
            .iter()
            .map(|slot| (slot.name.clone(), slot.kind.clone()))
            .collect()
    }

    /// Each slot's logged input after one eval (structure-only kernels
    /// answer zero time, so the logged sizes are what a test can read).
    fn eval_inputs(
        worklet: &Glm53DsaAttnLocalWorklet,
        input: &Glm53DsaAttnLocalWorkletInput,
    ) -> HashMap<String, serde_json::Value> {
        let names = slots(worklet);
        let mut metrics = vec![LeafMetrics::MISS; names.len()];
        let mut inputs = Vec::new();
        let mut ev = Evaluator::with_inputs(&mut metrics, &mut inputs);
        worklet.eval(input, &mut ev);
        assert_eq!(ev.filled(), names.len());
        names
            .into_iter()
            .zip(inputs)
            .map(|((name, _), input)| (name, serde_json::to_value(input).unwrap()))
            .collect()
    }

    /// Slots `worklet` bills zero on `input` that `base` bills (a
    /// structure-only kernel answers a miss, a zeroed slot answers zero).
    fn newly_zeroed(
        worklet: &Glm53DsaAttnLocalWorklet,
        base: &Glm53DsaAttnLocalWorklet,
        input: &Glm53DsaAttnLocalWorkletInput,
    ) -> Vec<String> {
        let zeroed = |w: &Glm53DsaAttnLocalWorklet| -> Vec<String> {
            let names = slots(w);
            let mut metrics = vec![LeafMetrics::MISS; names.len()];
            let mut ev = Evaluator::new(&mut metrics);
            w.eval(input, &mut ev);
            names
                .into_iter()
                .zip(metrics)
                .filter(|(_, m)| m.coverage == CoverageFlags::EMPTY)
                .map(|((name, _), _)| name)
                .collect()
        };
        let base = zeroed(base);
        zeroed(worklet)
            .into_iter()
            .filter(|name| !base.contains(name))
            .collect()
    }

    /// Catches a measured kind that prices the wrong count: the Hadamard
    /// quant runs per indexer head row, the pooled index update per request
    /// (not per verify row), the static quant per token. Without a backend
    /// each slot keeps its per-token placeholder.
    #[test]
    fn measured_kinds_replace_the_placeholders_where_backends_are_named() {
        const SLOTS: [(&str, &str, &str); 3] = [
            (
                "m.dsa.indexer.q_fwht_quant",
                "hadamard_fp8_quant",
                "num_rows",
            ),
            (
                "m.dsa.indexer.kpool_decode_update",
                "dsa_pooled_index_cache_update",
                "num_requests",
            ),
            ("m.dsa.q_fp8_quant", "static_fp8_quant", "num_tokens"),
        ];
        let input = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: vec![(0, 5)],
            decode_kv_lens: vec![4000, 5000],
            decode_graph_replay: true,
        };
        let placeholder = build_with(|c| c.decode_next_n = 4, &[]).unwrap();
        let measured = build_with(
            |c| {
                c.decode_next_n = 4;
                c.hadamard_quant_backends = vec!["vllm_triton"];
                c.static_quant_backends = vec!["vllm_cuda"];
                c.pooled_index_update_backends = vec!["vllm_fork_triton"];
            },
            &[],
        )
        .unwrap();
        let kind = |worklet: &Glm53DsaAttnLocalWorklet, name: &str| {
            let slots = slots(worklet);
            assert_eq!(slots.len(), 32);
            slots.into_iter().find(|(n, _)| n == name).unwrap().1
        };
        let (placeholder_inputs, measured_inputs) = (
            eval_inputs(&placeholder, &input),
            eval_inputs(&measured, &input),
        );
        // 5 prefill rows and 2 requests of 4 rows; 32 indexer heads.
        for ((name, measured_kind, field), (tokens, count)) in
            SLOTS.into_iter().zip([(13, 13 * 32), (8, 2), (13, 13)])
        {
            assert_eq!(kind(&placeholder, name), "elementwise", "{name}");
            assert_eq!(placeholder_inputs[name]["num_tokens"], tokens, "{name}");
            assert_eq!(kind(&measured, name), measured_kind, "{name}");
            assert_eq!(measured_inputs[name][field], count, "{name}");
        }
        let MeasuredOrPlaceholder::Measured(update) = &measured.resolved.kpool_decode_update else {
            panic!("named backend")
        };
        assert_eq!(
            (update.next_n, update.pool_size, update.tail_ring),
            (4, 4, 4)
        );
    }

    #[test]
    fn projections_and_indexer_shapes_match_the_tp4_checkpoint() {
        let r = Glm53DsaAttnLocalWorklet::resolve_config(&cfg());
        let nk = |g: &SingleGemmKernelConfig| (g.n.get(), g.k.get());
        assert_eq!(nk(&r.fused_qkv_a), (2048, 4096));
        assert_eq!(nk(&r.q_b), (4096, 1536));
        assert_eq!(nk(&r.index_wq_b), (4096, 1536));
        assert_eq!(nk(&r.index_wk_weights), (160, 4096));
        assert_eq!(nk(&r.kpool_gate_score), (128, 4096));
        assert_eq!(nk(&r.o_proj), (4096, 4096));
        assert_eq!(
            (
                r.index_head_weights.n.get(),
                r.index_head_weights.input_dtype
            ),
            (32, DType::Fp32)
        );
        assert_eq!(r.topk_decode.top_k, 512);
        assert_eq!((r.q_absorb.n.get(), r.q_absorb.k.get()), (512, 256));
        assert_eq!((r.v_up.n.get(), r.v_up.k.get()), (256, 512));
        assert_eq!(r.sparse_mla.softmax_scale_denominator, 16);
        assert_eq!(r.expand_pools.output_bytes_per_token.get(), 4 * 2051);
    }

    /// Catches a verify graph whose indexer bills each query row as its own
    /// request (re-reading the index keys `next_n` times) or that loses rows.
    #[test]
    fn a_verify_request_scores_its_rows_in_one_indexer_group() {
        let input = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: vec![1000, 4001],
            decode_graph_replay: true,
        };
        let w = derive_work(&input, 8, 2048, &budget()).unwrap();
        assert_eq!(
            (w.decode_requests, w.decode_rows, w.total_tokens),
            (2, 16, 16)
        );
        assert_eq!(w.decode_pools, 1000);
        // 250 + 1000 complete pools over two requests; the partial one is not scored.
        assert_eq!(w.decode_mean_pools, 625);
        assert_eq!(
            decode_row_context_lens(&[10, 50], 4),
            [7, 8, 9, 10, 47, 48, 49, 50]
        );
        let short = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: vec![7],
            decode_graph_replay: true,
        };
        assert!(derive_work(&short, 8, 2048, &budget()).is_err());
        let mut config = cfg();
        config.decode_next_n = 8;
        let r = Glm53DsaAttnLocalWorklet::resolve_config(&config);
        assert_eq!((r.mqa_logits_decode.next_n, r.topk_decode.next_n), (8, 8));
    }

    /// Catches a decode top-k that prices a batch past one wave at its longest
    /// row (each slot then holds one row) or at the total work over the slots
    /// (ignoring that one long row bounds the makespan).
    #[test]
    fn decode_topk_list_schedules_rows_onto_slots() {
        let row_ms = |pools: u32| f64::from(pools);
        // Two slots, two rows per request: each slot takes 10, 1, 1.
        assert_eq!(list_schedule_ms([10, 1, 1].into_iter(), 2, 2, row_ms), 12.0);
        // One long request on its own slot bounds the makespan.
        assert_eq!(
            list_schedule_ms([1, 1, 1, 20].into_iter(), 1, 2, row_ms),
            21.0
        );
        assert_eq!(list_schedule_ms(std::iter::empty(), 4, 148, row_ms), 0.0);
    }

    /// The winner tree matches a heap of f64 slots (the previous
    /// implementation) bit for bit, ties and one slot included.
    #[test]
    fn decode_topk_list_schedule_matches_a_heap() {
        use std::collections::BinaryHeap;
        struct Free(f64);
        impl Ord for Free {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                other.0.total_cmp(&self.0)
            }
        }
        impl PartialOrd for Free {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl PartialEq for Free {
            fn eq(&self, other: &Self) -> bool {
                self.cmp(other).is_eq()
            }
        }
        impl Eq for Free {}
        let heap_ms = |pools: &[u32], next_n: u32, slots: u32, row_ms: &dyn Fn(u32) -> f64| {
            let mut heap: BinaryHeap<Free> = (0..slots).map(|_| Free(0.0)).collect();
            for &pools in pools {
                let cost = row_ms(pools);
                for _ in 0..next_n {
                    heap.peek_mut().unwrap().0 += cost;
                }
            }
            heap.into_iter().map(|free| free.0).fold(0.0, f64::max)
        };
        let row_ms = |pools: u32| (f64::from(pools) * 0.0137 + 0.001).max(0.0);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for case in 0..400u32 {
            let slots = [1, 2, 3, 7, 64, 148, 170][case as usize % 7];
            let next_n = 1 + case % 8;
            let len = (case * 37) % 900;
            let pools: Vec<u32> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    // Few distinct values, so slots tie often.
                    (state % 40) as u32 * if case % 3 == 0 { 1 } else { 97 }
                })
                .collect();
            let tree = list_schedule_ms(pools.iter().copied(), next_n, slots, row_ms);
            let heap = heap_ms(&pools, next_n, slots, &row_ms);
            assert_eq!(tree.to_bits(), heap.to_bits(), "case {case}");
        }
    }

    /// The per-request pricing is opt-in: the default keeps the uniform
    /// score rows and one wave on every GPU.
    #[test]
    fn per_request_indexer_pricing_takes_measured_rows_and_sm_waves() {
        let build = |decode_indexer, gpu: &str| {
            let bridge = PerfApiBridge::new_uninit_for_test();
            bridge.enable_enumerate();
            let mut config = cfg();
            config.decode_indexer = decode_indexer;
            config.gpu_name = gpu.into();
            Glm53DsaAttnLocalWorklet::build(
                "m.dsa".into(),
                Glm53DsaAttnLocalWorklet::resolve_config(&config),
                &bridge,
            )
            .unwrap()
        };
        let longest = build(DsaDecodeIndexer::LongestContext, "NVIDIA B200");
        assert_eq!(longest.resolved.topk_decode.context_mode, "uniform");
        assert_eq!(longest.topk_decode_slots, None);
        let per_request = build(DsaDecodeIndexer::PerRequest, "NVIDIA B200");
        assert_eq!(
            per_request.resolved.topk_decode.context_mode,
            "uniform_measured"
        );
        assert_eq!(per_request.topk_decode_slots, Some(148));
        // No SM count in the catalog: one wave.
        let a100 = build(DsaDecodeIndexer::PerRequest, "A100-SXM4-80GB");
        assert_eq!(a100.topk_decode_slots, None);
    }

    #[test]
    fn decode_indexer_counts_pools_and_short_prefill_skips_its_indexer() {
        let w = work(vec![(0, 2019)], vec![1000, 4001]);
        assert_eq!(
            (w.total_tokens, w.prefill_tokens, w.decode_rows),
            (2021, 2019, 2)
        );
        assert_eq!(w.decode_pools, 1000);
        assert_eq!(w.prefill_indexer_rows, 0);
        assert!(w.prefill_indexer_chunks.is_empty());
        let long = work(vec![(2000, 100)], Vec::new());
        assert_eq!(long.prefill_indexer_rows, 100);
        // Rows at positions 2000..2099 span 500..=525 pools, the pooled tail
        // over the request's 525 pools.
        assert_eq!(
            long.prefill_indexer_chunks,
            vec![PrefillChunk {
                rows: 100,
                keys: 525,
                gathered_keys: 525,
                single_request: true
            }]
        );
    }

    #[test]
    fn one_long_context_sends_every_prefill_row_through_the_indexer() {
        // 2048 rows x (250 + 65542) pools is just over 2^27 logits, so the two
        // requests are separate launches.
        let w = work(vec![(0, 1000), (261_120, 1048)], vec![500]);
        assert_eq!(w.prefill_indexer_rows, 2048);
        let [short, long] = w.prefill_indexer_chunks[..] else {
            panic!("expected two launches, got {:?}", w.prefill_indexer_chunks);
        };
        assert_eq!(
            (short.rows, short.keys, short.single_request),
            (1000, 250, true)
        );
        // 262,168 tokens are 65,542 pools.
        assert_eq!((long.rows, long.keys), (1048, 65_542));
        let short = work(vec![(2048, 2048)], Vec::new());
        assert_eq!(
            short.prefill_indexer_chunks,
            vec![PrefillChunk {
                rows: 2048,
                keys: 1024,
                gathered_keys: 1024,
                single_request: true
            }]
        );
    }

    #[test]
    fn a_long_request_splits_into_vllm_query_slices() {
        // vLLM at its 512 MiB default: 245,760 pools leave 2^27 / 245,760 =
        // 546 rows per call, so a 16,384-row request is 30 slices of 546 and
        // one of 4 (the 31 logits + 31 top-k launches measured on B200).
        let prefix = 245_760 * 4 - 16_384;
        let w = work(vec![(prefix, 16_384)], Vec::new());
        let chunks = &w.prefill_indexer_chunks;
        assert_eq!(chunks.len(), 31);
        assert!(chunks[..30].iter().all(|c| c.rows == 546));
        assert_eq!(chunks[30].rows, 16_384 - 30 * 546);
        assert!(chunks.iter().all(|c| c.single_request));
        // A slice spans the pools completed at its last row: position 967,201
        // for the first (its partial pool rounds up), 983,039 for the last.
        assert_eq!(chunks[0].keys, 241_801);
        assert_eq!(chunks[30].keys, 245_760);
        // Every slice's logits fit the budget.
        assert!(chunks
            .iter()
            .all(|c| u64::from(c.rows) * 245_760 <= (512 << 20) / 4));
    }

    #[test]
    fn short_requests_pack_into_one_launch_with_row_starts() {
        // Three 1k-row requests at 8k context: 3000 rows x 6000 pools fit
        // 2^27 elements, so vLLM scores them in one call whose second and
        // third requests start past key 0 (no DeepSelect).
        let w = work(vec![(7000, 1000); 3], Vec::new());
        assert_eq!(w.prefill_indexer_chunks.len(), 1);
        let chunk = w.prefill_indexer_chunks[0];
        assert_eq!(chunk.rows, 3000);
        assert!(!chunk.single_request);
        // Per request: rows at 7000..7999 span 1750..=2000 pools.
        let pairs = 3 * (key_prefix_sum(8000, 4) - key_prefix_sum(7000, 4));
        let (r, k) = (3000_u64, u64::from(chunk.keys));
        assert!((r * k - key_prefix_sum(3000 + 2, 4)).abs_diff(pairs) < r);
    }

    #[test]
    fn a_pack_closes_before_the_request_that_would_overflow_it() {
        // 2000 rows over 30k pools fit 2^27 elements; two such requests do
        // not, so the first closes alone. A 3-token request (no completed
        // pool) still joins the next pack and gives it nonzero row starts.
        let w = work(vec![(118_000, 2000), (118_000, 2000), (0, 3)], Vec::new());
        let shape: Vec<(u32, bool)> = w
            .prefill_indexer_chunks
            .iter()
            .map(|c| (c.rows, c.single_request))
            .collect();
        assert_eq!(shape, vec![(2000, true), (2003, false)]);
        // Alone, a request with no completed pool is no launch at all.
        let w = work(vec![(983_616, 16_384), (0, 3)], Vec::new());
        assert_eq!(w.prefill_indexer_rows, 16_387);
        assert!(w.prefill_indexer_chunks.iter().all(|c| c.single_request));
        let rows: u32 = w.prefill_indexer_chunks.iter().map(|c| c.rows).sum();
        assert_eq!(rows, 16_384);
    }

    #[test]
    fn compile_has_fixed_slots() {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let worklet = Glm53DsaAttnLocalWorklet::build(
            "m.dsa".into(),
            Glm53DsaAttnLocalWorklet::resolve_config(&cfg()),
            &bridge,
        )
        .unwrap();
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        let tree = builder.finish(root);
        assert_eq!(tree.slots.len(), 32);
        assert!(tree
            .slots
            .iter()
            .any(|slot| slot.name == "m.dsa.prefill_glue"));
        assert!(tree
            .slots
            .iter()
            .any(|slot| slot.name == "m.dsa.sparse_mla.decode"));
    }

    /// The launch list on the fork's three host-side paths: which launches run,
    /// how often, and over how many rows.
    #[test]
    fn fork_glue_lists_each_launch_with_its_rows() {
        let w = build_with(|c| c.glue = DsaGlue::ForkLaunchList, &[]).unwrap();
        let DsaGlueOps::ForkLaunchList(launches) = &w.glue else {
            panic!("launch list")
        };
        let run = |prefill_chunk_pairs: Vec<(u32, u32)>, decode_kv_lens: Vec<u32>| {
            let inputs = eval_inputs(
                &w,
                &Glm53DsaAttnLocalWorkletInput {
                    prefill_chunk_pairs,
                    decode_kv_lens,
                    decode_graph_replay: false,
                },
            );
            launches
                .iter()
                .map(|(launch, op)| {
                    let rows = inputs[op.name.as_str()]["num_tokens"].as_u64().unwrap();
                    (launch.slot, launch.launches, rows)
                })
                .filter(|&(_, _, rows)| rows > 0)
                .collect::<Vec<_>>()
        };
        let pool_write = |rows: u64| {
            [
                ("prefill_glue.row_arange", 1, rows),
                ("prefill_glue.pool_mask_compares", 2, rows),
                ("prefill_glue.pool_mask_and", 1, rows / 4),
                ("prefill_glue.pool_offsets_arange", 1, 4),
                ("prefill_glue.pool_first_row", 2, rows),
                ("prefill_glue.pool_rows", 1, rows),
            ]
        };
        let selected = |rows: u64| {
            [
                ("glue.positions_to_int32", 2, rows),
                ("glue.pool_ids_to_int64", 1, rows),
                ("glue.seq_lens_plus_one", 1, rows),
                ("glue.topk_buffer_copy", 1, rows),
            ]
        };
        let mut expected = vec![("glue.hidden_fp32_cast", 1, 4098)];
        expected.extend(pool_write(4096));
        expected.extend([
            ("glue.topk_buffer_fill", 1, 4098),
            ("prefill_glue.pool_key_gather", 1, 1024),
            ("prefill_glue.row_pool_counts", 1, 4096),
            ("prefill_glue.row_starts", 1, 4096),
            ("prefill_glue.pool_ids_to_int64", 1, 4096),
            ("prefill_glue.positions_to_int32", 1, 4096),
            ("prefill_glue.seq_lens_plus_one", 1, 4096),
            ("prefill_glue.topk_buffer_copy", 1, 4096),
        ]);
        expected.extend(selected(2));
        assert_eq!(run(vec![(0, 4096)], vec![4000, 5000]), expected);

        let mut expected = vec![("glue.hidden_fp32_cast", 1, 1000)];
        expected.extend(pool_write(1000));
        expected.extend([
            ("glue.topk_buffer_fill", 1, 1000),
            ("prefill_glue.short_positions_to_int32", 1, 1000),
            ("prefill_glue.short_causal_fill", 4, 1000),
        ]);
        assert_eq!(run(vec![(0, 1000)], Vec::new()), expected);

        assert_eq!(
            run(Vec::new(), vec![1000, 2000]),
            [
                ("glue.hidden_fp32_cast", 1, 2),
                ("glue.topk_buffer_fill", 1, 2),
                ("glue.positions_to_int32", 2, 2),
                ("glue.short_decode_causal_fill", 4, 2),
            ]
        );
    }

    /// A request sliced along its queries gathers its pool keys once.
    #[test]
    fn a_sliced_request_gathers_its_pool_keys_once() {
        let chunks = plan_prefill_chunks(&[(983_040 - 16_384, 16_384)], &budget()).unwrap();
        let gathered: Vec<u32> = chunks.iter().map(|chunk| chunk.gathered_keys).collect();
        assert_eq!((chunks.len(), gathered[0]), (31, 245_760));
        assert!(gathered[1..].iter().all(|&pools| pools == 0));
    }

    /// Catches a q-latent concat that drops or double-counts a projection, an
    /// epilogue that prices the wrong span or kind, keeps the absorbed FWHT
    /// quant and weight scale, or drifts to another backend.
    #[test]
    fn q_lora_concat_is_one_gemm_and_one_hadamard_epilogue() {
        let front = Glm53DsaFront {
            q_lora_hadamard_epilogue: Some("post_kernel"),
            ..Default::default()
        };
        let w = build_with(|c| c.front = front, &[]).unwrap();
        let r = &w.resolved;
        let q_lora = r.q_lora_gemm.as_ref().unwrap();
        assert_eq!(q_lora.n.get(), r.q_b.n.get() + r.index_wq_b.n.get());
        assert_eq!((q_lora.k.get(), q_lora.dtype), (1536, DType::Bf16));
        assert_eq!(q_lora.backends, r.q_b.backends);
        let epi = r.q_lora_epilogue.as_ref().unwrap();
        assert_eq!(
            (epi.num_heads.get(), epi.head_dim.get(), epi.lead_cols.get()),
            (32, 128, r.q_b.n.get())
        );
        assert_eq!(epi.input_dtype, DType::Bf16);
        let base = slots(&build_with(|_| {}, &[]).unwrap());
        let added: Vec<_> = slots(&w)
            .into_iter()
            .filter(|slot| !base.contains(slot))
            .collect();
        assert_eq!(
            added,
            [
                ("m.dsa.q_lora_gemm".to_string(), "single_gemm".to_string()),
                (
                    "m.dsa.q_lora_epilogue".to_string(),
                    "hadamard_fp8_quant_weight_scale".to_string()
                ),
            ]
        );
        let input = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: vec![(0, 5)],
            decode_kv_lens: vec![4000, 5000],
            decode_graph_replay: true,
        };
        assert_eq!(
            newly_zeroed(&w, &build_with(|_| {}, &[]).unwrap(), &input),
            [
                "m.dsa.q_b_proj",
                "m.dsa.indexer.wq_b",
                "m.dsa.indexer.q_fwht_quant",
                "m.dsa.indexer.weight_scale",
            ]
        );
        let inputs = eval_inputs(&w, &input);
        assert_eq!(inputs["m.dsa.q_lora_gemm"]["m"], 7);
        assert_eq!(inputs["m.dsa.q_lora_epilogue"]["num_tokens"], 7);
        assert!(matches!(
            build_with(
                |c| c.front = front,
                &[("m.dsa.q_lora_epilogue", "vllm_triton")]
            ),
            Err(BuildError::NoBackendForLaunch { .. })
        ));
    }

    /// Catches the split state writer double-billing or dropping a launch:
    /// the fp32 GEMM spans every hidden-state column, decode rows' state
    /// launches move into the writer, prefill rows keep the fork's norm and
    /// cache append and take the row split, one position cast stays, and the
    /// epilogues run only on the named backend.
    #[test]
    fn split_state_writer_takes_the_projections_and_the_decode_state_launches() {
        let edit = |front: Glm53DsaFront| {
            move |c: &mut Glm53DsaAttnLocalWorkletConfig| {
                c.glue = DsaGlue::ForkLaunchList;
                c.front = front;
            }
        };
        let front = Glm53DsaFront {
            hidden_split_state_writer: Some("triton"),
            ..Default::default()
        };
        let w = build_with(edit(front), &[]).unwrap();
        let fork = build_with(edit(Glm53DsaFront::default()), &[]).unwrap();
        let r = &w.resolved;
        let gemm = r.hidden_gemm.as_ref().unwrap();
        // [q_a | kv_a | k | gate score | head weights].
        assert_eq!(
            (gemm.n.get(), gemm.k.get(), gemm.input_dtype),
            (1536 + 512 + 128 + 128 + 32, 4096, DType::Bf16)
        );
        assert_eq!(gemm.backends, r.index_head_weights.backends);
        let split = r.hidden_row_split.as_ref().unwrap();
        assert_eq!(
            (
                split.bf16_lead_cols.get(),
                split.norm_cols.get(),
                split.bf16_trail_cols.get(),
                split.fp32_tail_cols.get()
            ),
            (2048, 128, 128, 32)
        );
        let writer = r.hidden_state_writer.as_ref().unwrap();
        assert_eq!(
            (
                writer.q_lora_cols.get(),
                writer.kv_lora_cols.get(),
                writer.index_dim.get(),
                writer.fp32_tail_cols.get()
            ),
            (1536, 512, 128, 32)
        );
        assert_eq!(
            (
                writer.next_n,
                writer.pool_size,
                writer.tail_ring,
                writer.block_size
            ),
            (1, 4, 4, 64)
        );
        let base = slots(&fork);
        let names = slots(&w);
        for absorbed in SPLIT_STATE_WRITER_ABSORBS {
            let name = format!("m.dsa.{absorbed}");
            assert!(
                names.iter().any(|(n, _)| *n == name),
                "{name} left the tree"
            );
        }
        let added: Vec<_> = names
            .iter()
            .filter(|slot| !base.contains(slot))
            .map(|(name, kind)| (name.as_str(), kind.as_str()))
            .collect();
        assert_eq!(
            added,
            [
                ("m.dsa.hidden_gemm", "gemm_fp32_output"),
                ("m.dsa.hidden_row_split", "fp32_row_split_layer_norm"),
                ("m.dsa.hidden_state_writer", "dsa_fp32_split_state_update"),
            ]
        );
        let position_casts = |worklet: &Glm53DsaAttnLocalWorklet| {
            let DsaGlueOps::ForkLaunchList(launches) = &worklet.glue else {
                panic!("launch list")
            };
            let cast =
                |(launch, _): &&(GlueLaunchConfig, _)| launch.slot == "glue.positions_to_int32";
            launches.iter().find(cast).unwrap().0.launches
        };
        assert_eq!((position_casts(&fork), position_casts(&w)), (2, 1));

        let decode = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: vec![4000, 5000],
            decode_graph_replay: true,
        };
        let mixed = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: vec![(0, 5)],
            ..decode.clone()
        };
        let mut zeroed = newly_zeroed(&w, &fork, &mixed);
        zeroed.sort();
        assert_eq!(
            zeroed,
            [
                "m.dsa.fused_qkv_a",
                "m.dsa.glue.hidden_fp32_cast",
                "m.dsa.indexer.head_weights",
                "m.dsa.indexer.k_norm",
                "m.dsa.indexer.kpool_decode_update",
                "m.dsa.indexer.kpool_gate_score",
                "m.dsa.indexer.wk_weights",
            ]
        );
        let mut zeroed = newly_zeroed(&w, &fork, &decode);
        zeroed.sort();
        assert_eq!(
            zeroed,
            [
                "m.dsa.fused_qkv_a",
                "m.dsa.glue.hidden_fp32_cast",
                "m.dsa.hidden_row_split",
                "m.dsa.indexer.head_weights",
                "m.dsa.indexer.k_norm",
                "m.dsa.indexer.kpool_decode_update",
                "m.dsa.indexer.kpool_gate_score",
                "m.dsa.indexer.wk_weights",
                "m.dsa.q_kv_a_norm",
                "m.dsa.sparse_mla.mla_cache_append",
            ]
        );
        let size = |m: &HashMap<String, serde_json::Value>, s: &str| {
            let v = &m[&format!("m.dsa.{s}")];
            ["num_tokens", "num_requests", "m"]
                .iter()
                .find_map(|k| v.get(*k).and_then(|x| x.as_u64()))
                .unwrap_or_else(|| panic!("{s}: {v}"))
        };
        let (d, m) = (eval_inputs(&w, &decode), eval_inputs(&w, &mixed));
        // (slot, billed on the decode / mixed input)
        for (s, on_decode, on_mixed) in [
            ("q_kv_a_norm", 0, 5),
            ("sparse_mla.mla_cache_append", 0, 5),
            ("indexer.kpool_decode_update", 0, 0),
            ("hidden_row_split", 0, 5),
            ("glue.positions_to_int32", 2, 2),
            ("hidden_gemm", 2, 7),
            ("hidden_state_writer", 2, 2),
        ] {
            assert_eq!((size(&d, s), size(&m, s)), (on_decode, on_mixed), "{s}");
        }
        for role in ["m.dsa.hidden_row_split", "m.dsa.hidden_state_writer"] {
            assert!(
                matches!(
                    build_with(edit(front), &[(role, "torch")]),
                    Err(BuildError::NoBackendForLaunch { .. })
                ),
                "{role}"
            );
        }
    }

    /// Catches fusions that overlap when combined (as the ladder's final
    /// rungs run them): a decode step under all four zeroes exactly the union
    /// of what each zeroes alone.
    #[test]
    fn front_fusions_compose_without_overlap() {
        let with = |front: Glm53DsaFront| {
            build_with(
                move |c| {
                    c.glue = DsaGlue::ForkLaunchList;
                    c.front = front;
                },
                &[],
            )
            .unwrap()
        };
        let parts = [
            Glm53DsaFront {
                hidden_split_state_writer: Some("triton"),
                ..Default::default()
            },
            Glm53DsaFront {
                q_lora_hadamard_epilogue: Some("triton"),
                ..Default::default()
            },
            Glm53DsaFront {
                q_absorb_fp8: Some("cuda_tcgen05"),
                ..Default::default()
            },
            Glm53DsaFront {
                topk_page_table: Some("cuda_row_scan_compact"),
                ..Default::default()
            },
        ];
        let all = Glm53DsaFront {
            hidden_split_state_writer: Some("triton"),
            q_lora_hadamard_epilogue: Some("triton"),
            q_absorb_fp8: Some("cuda_tcgen05"),
            topk_page_table: Some("cuda_row_scan_compact"),
        };
        let fork = with(Glm53DsaFront::default());
        let decode = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: vec![4000, 5000],
            decode_graph_replay: true,
        };
        let mut union: Vec<String> = parts
            .into_iter()
            .flat_map(|front| newly_zeroed(&with(front), &fork, &decode))
            .collect();
        let mut combined = newly_zeroed(&with(all), &fork, &decode);
        union.sort();
        combined.sort();
        let distinct = {
            let mut d = union.clone();
            d.dedup();
            d
        };
        assert_eq!(distinct, union, "two fusions zero the same slot");
        assert_eq!(combined, union);
    }

    /// Catches a page-table launch that double-bills or misses a launch: it
    /// zeroes exactly the decode rows' post-top-k launches (each of which is
    /// in the tree), keeps them for prefill rows, adds only its own slot on
    /// its named backend, and prices at the longest context.
    #[test]
    fn topk_page_table_absorbs_exactly_the_decode_post_topk_launches() {
        let edit = |front: Glm53DsaFront| {
            move |c: &mut Glm53DsaAttnLocalWorkletConfig| {
                c.glue = DsaGlue::ForkLaunchList;
                c.front = front;
            }
        };
        let front = Glm53DsaFront {
            topk_page_table: Some("e_kernel"),
            ..Default::default()
        };
        let w = build_with(edit(front), &[]).unwrap();
        let fork = build_with(edit(Glm53DsaFront::default()), &[]).unwrap();
        let base = slots(&fork);
        let names = slots(&w);
        for absorbed in PAGE_TABLE_ABSORBS {
            let name = format!("m.dsa.{absorbed}");
            assert!(
                names.iter().any(|(n, _)| *n == name),
                "{name} left the tree"
            );
        }
        let added: Vec<_> = names.iter().filter(|slot| !base.contains(slot)).collect();
        assert_eq!(
            added,
            [&(
                "m.dsa.indexer.topk_page_table".to_string(),
                "dsa_pooled_topk_page_table".to_string()
            )]
        );
        let cfg = w.resolved.topk_page_table.as_ref().unwrap();
        assert_eq!(
            (
                cfg.top_k,
                cfg.kpool,
                cfg.page_table_width,
                cfg.block_size,
                cfg.next_n
            ),
            (512, 4, 2176, 64, 1)
        );
        assert_eq!(cfg.max_model_len.get(), 8192);

        let decode = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: vec![4000, 5000],
            decode_graph_replay: true,
        };
        let mut zeroed = newly_zeroed(&w, &fork, &decode);
        zeroed.sort();
        let mut absorbed: Vec<String> = PAGE_TABLE_ABSORBS
            .iter()
            .map(|slot| format!("m.dsa.{slot}"))
            .collect();
        absorbed.sort();
        assert_eq!(zeroed, absorbed);
        let inputs = eval_inputs(&w, &decode);
        let table = &inputs["m.dsa.indexer.topk_page_table"];
        assert_eq!(
            (table["batch_size"].as_u64(), table["context_len"].as_u64()),
            (Some(2), Some(1250))
        );
        // A prefill row keeps the fork's expand and remap.
        let one_long = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: vec![(0, 8000)],
            decode_kv_lens: vec![4000, 5000],
            decode_graph_replay: true,
        };
        let inputs = eval_inputs(&w, &one_long);
        let fork_inputs = eval_inputs(&fork, &one_long);
        let rows = |inputs: &HashMap<String, serde_json::Value>, slot: &str| {
            inputs[&format!("m.dsa.{slot}")]["num_tokens"].as_u64()
        };
        for (slot, fused, separate) in [
            ("indexer.expand_pools", 0, 2),
            ("indexer.prefill_expand_pools", 8000, 8000),
            ("glue.topk_buffer_fill", 8000, 8002),
        ] {
            assert_eq!(rows(&inputs, slot), Some(fused), "{slot}");
            assert_eq!(rows(&fork_inputs, slot), Some(separate), "{slot}");
        }
        assert!(matches!(
            build_with(edit(front), &[("m.dsa.indexer.topk_page_table", "torch")]),
            Err(BuildError::NoBackendForLaunch { .. })
        ));
    }

    /// Catches a fused q_absorb priced as the bf16 `batched_gemm` (no FP8
    /// output), at another width than `q_absorb`, alongside the launches it
    /// replaces, or on another backend than the one named.
    #[test]
    fn q_absorb_fp8_is_the_static_fp8_quant_kind_at_q_absorb_width() {
        let front = Glm53DsaFront {
            q_absorb_fp8: Some("tc_kernel"),
            ..Default::default()
        };
        let w = build_with(|c| c.front = front, &[]).unwrap();
        let c = w.resolved.q_absorb_fp8.as_ref().unwrap();
        let a = &w.resolved.q_absorb;
        assert_eq!(
            (c.num_batches.get(), c.n.get(), c.k.get(), c.dtype),
            (16, 512, 256, DType::Bf16)
        );
        assert_eq!(
            (a.num_batches.get(), a.n.get(), a.k.get(), a.dtype),
            (16, 512, 256, DType::Bf16)
        );
        let base = slots(&build_with(|_| {}, &[]).unwrap());
        let added: Vec<_> = slots(&w)
            .into_iter()
            .filter(|slot| !base.contains(slot))
            .collect();
        assert_eq!(
            added,
            [(
                "m.dsa.q_absorb_fp8".to_string(),
                "batched_gemm_static_fp8_quant".to_string()
            )]
        );
        assert_eq!(
            w.q_absorb_fp8.as_ref().unwrap().kernel.config.backends,
            ["tc_kernel"]
        );
        let replaced = ["m.dsa.q_absorb", "m.dsa.q_fp8_quant"];
        let input = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: vec![(0, 5)],
            decode_kv_lens: vec![4000, 5000],
            decode_graph_replay: true,
        };
        assert_eq!(
            newly_zeroed(&w, &build_with(|_| {}, &[]).unwrap(), &input),
            replaced
        );
        assert!(matches!(
            build_with(|c| c.front = front, &[("m.dsa.q_absorb_fp8", "torch")]),
            Err(BuildError::NoBackendForLaunch { .. })
        ));
    }

    #[test]
    fn decode_topk_takes_the_cooperative_kernel_only_ahead_of_a_long_row_kernel() {
        // The fork's "auto" decode top-k runs cooperative_topk up to 64 rows,
        // also with DeepSelect for the longer batches; torch or a pre-SM90 GPU
        // never does, and neither does a config that names no cooperative
        // backend.
        let build = |cooperative: Vec<&'static str>, topk: Option<Vec<&str>>, gpu: &str| {
            let bridge = PerfApiBridge::new_uninit_for_test();
            bridge.enable_enumerate();
            let map: HashMap<String, Vec<String>> = topk
                .into_iter()
                .map(|backends| {
                    let backends = backends.iter().map(|b| b.to_string()).collect();
                    ("m.dsa.indexer.topk_decode".to_string(), backends)
                })
                .collect();
            let _scope = bridge.with_backend_overrides("main", Some(&map));
            let mut config = cfg();
            config.cooperative_topk_backends = cooperative;
            config.decode_indexer = DsaDecodeIndexer::PerRequest;
            config.gpu_name = gpu.into();
            Glm53DsaAttnLocalWorklet::build(
                "m.dsa".into(),
                Glm53DsaAttnLocalWorklet::resolve_config(&config),
                &bridge,
            )
            .unwrap()
        };
        let cooperative = || vec!["vllm_cuda_cooperative"];
        let worklet = build(cooperative(), None, "NVIDIA B200");
        let kernel = worklet.topk_decode_cooperative.as_ref().unwrap();
        assert_eq!(kernel.config.backends, vec!["vllm_cuda_cooperative"]);
        // The same rows as the long-row kernel.
        assert_eq!(kernel.config.context_mode, "uniform_measured");
        assert!(
            build(cooperative(), Some(vec!["deep_select"]), "NVIDIA B200")
                .topk_decode_cooperative
                .is_some()
        );
        assert!(build(cooperative(), Some(vec!["torch"]), "NVIDIA B200")
            .topk_decode_cooperative
            .is_none());
        assert!(build(cooperative(), None, "A100-SXM4-80GB")
            .topk_decode_cooperative
            .is_none());
        assert!(build(Vec::new(), None, "NVIDIA B200")
            .topk_decode_cooperative
            .is_none());
        // Its time lands in the topk_decode slot: no extra leaf.
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        assert_eq!(builder.finish(root).slots.len(), 25 + 4 + 3);
    }

    #[test]
    fn packed_launches_run_on_the_backends_that_take_row_starts() {
        // DeepSelect takes no row starts, so a pack of several requests prices
        // its top-k on the other candidates, inside the same slot. The
        // candidates are the backends as built, after any override.
        let build = |overrides: Option<Vec<&str>>| {
            let bridge = PerfApiBridge::new_uninit_for_test();
            bridge.enable_enumerate();
            let map: HashMap<String, Vec<String>> = overrides
                .into_iter()
                .map(|backends| {
                    let backends = backends.iter().map(|b| b.to_string()).collect();
                    ("m.dsa.indexer.topk_prefill".to_string(), backends)
                })
                .collect();
            let _scope = bridge.with_backend_overrides("main", Some(&map));
            Glm53DsaAttnLocalWorklet::build(
                "m.dsa".into(),
                Glm53DsaAttnLocalWorklet::resolve_config(&cfg()),
                &bridge,
            )
        };
        assert!(build(None).unwrap().topk_prefill_packed.is_none());
        let worklet = build(Some(vec!["deep_select", "vllm_cuda"])).unwrap();
        let packed = worklet.topk_prefill_packed.as_ref().unwrap();
        assert_eq!(packed.config.backends, vec!["vllm_cuda"]);
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        assert_eq!(builder.finish(root).slots.len(), 25 + 4 + 3);
        assert!(matches!(
            build(Some(vec!["deep_select"])),
            Err(BuildError::NoBackendForLaunch { .. })
        ));
    }

    /// Catches the decode indexer billed on a batch the fork's host-side
    /// short-context branch skips (no request past `index_topk` tokens, no
    /// full-graph replay), or skipped where it runs: inside a graph replay,
    /// or when any request in the batch, a prefill included, is longer.
    #[test]
    fn a_short_eager_decode_skips_the_indexer_logits_and_top_k() {
        let w = build_with(|c| c.glue = DsaGlue::ForkLaunchList, &[]).unwrap();
        let zeroed = |input: &Glm53DsaAttnLocalWorkletInput| -> Vec<String> {
            let names = slots(&w);
            let mut metrics = vec![LeafMetrics::MISS; names.len()];
            let mut ev = Evaluator::new(&mut metrics);
            w.eval(input, &mut ev);
            names
                .into_iter()
                .zip(metrics)
                .filter(|(_, m)| m.coverage == CoverageFlags::EMPTY)
                .map(|((name, _), _)| name)
                .collect()
        };
        let index_topk = cfg().index_topk;
        let replay = Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: vec![100, index_topk],
            decode_graph_replay: true,
        };
        let eager = Glm53DsaAttnLocalWorkletInput {
            decode_graph_replay: false,
            ..replay.clone()
        };
        let base = zeroed(&replay);
        assert!(base.contains(&"m.dsa.glue.short_decode_causal_fill".to_string()));
        let mut skipped: Vec<String> = zeroed(&eager)
            .into_iter()
            .filter(|name| !base.contains(name))
            .collect();
        skipped.sort();
        assert_eq!(
            skipped,
            [
                "m.dsa.glue.pool_ids_to_int64",
                "m.dsa.glue.seq_lens_plus_one",
                "m.dsa.glue.topk_buffer_copy",
                "m.dsa.indexer.expand_pools",
                "m.dsa.indexer.mqa_logits_decode",
                "m.dsa.indexer.topk_decode",
            ]
        );
        assert!(!zeroed(&eager).contains(&"m.dsa.glue.short_decode_causal_fill".to_string()));

        // One longer request anywhere in the batch keeps the long path.
        for long in [
            Glm53DsaAttnLocalWorkletInput {
                decode_kv_lens: vec![100, index_topk + 1],
                ..eager.clone()
            },
            Glm53DsaAttnLocalWorkletInput {
                prefill_chunk_pairs: vec![(index_topk, 64)],
                ..eager.clone()
            },
        ] {
            let z = zeroed(&long);
            assert!(!z.contains(&"m.dsa.indexer.topk_decode".to_string()));
            assert!(!z.contains(&"m.dsa.indexer.mqa_logits_decode".to_string()));
            assert!(z.contains(&"m.dsa.glue.short_decode_causal_fill".to_string()));
        }
    }
}
