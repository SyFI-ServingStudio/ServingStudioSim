//! vLLM's kernels and rules: what it can deploy, its CUDA graphs, bounded replay, and how it reads an iteration.
use contract::kv_layout::KvCacheLayout;
use contract::UnifiedArchInput;
use kernel::expert_demand::ExpertDemand;
use kernel::BuildError;
use anyhow::{ensure, Result};
use crate::config::{DeepseekV41AttentionEntry, DeepseekV41ModelCfg, ARCH_KIND};
use crate::kv_layout::kv_cache_layout;

#[derive(Clone, Debug, Default)]
pub struct DeepseekV41AttentionInput {
    /// Rows the dense spine runs (scheduled tokens, CUDA-graph padding included).
    pub num_tokens: u32,
    /// `(query_len, context_len)` per prefill request.
    pub prefill_query_context_pairs: Vec<(u32, u32)>,
    /// Resident KV length before each one-token decode row.
    pub decode_kv_lens: Vec<u32>,
    /// `attention_aux_stream_live(..)`: the stage-B aux stream exists.
    pub aux_stream_live: bool,
    /// The forward replays a FULL CUDA graph (decode only): its attention
    /// metadata, and so the decode segment's launch rows, are `num_tokens`.
    pub full_graph: bool,
    /// `mhc_overlap_live(..)`: the entry takes the mHC overlap path.
    pub mhc_overlap: bool,
}

/// `MHC_OVERLAP_MAX_TOKENS` (fork `models/deepseek_v41/nvidia/ops/mhc.py:36`):
/// the decoder layer moves the mHC coefficient generation to a side stream
/// only for `0 < T <= 16` rows, and only inside FULL CUDA graphs
/// (`nvidia/model.py` `DeepseekV4DecoderLayer.forward`, the `mhc_stream` gate).
pub const MHC_OVERLAP_MAX_TOKENS: u32 = 16;

/// Whether a forward of `rows` (graph-padded) rows takes the mHC overlap path.
pub fn mhc_overlap_live(full_graph: bool, rows: u32) -> bool {
    full_graph && rows > 0 && rows <= MHC_OVERLAP_MAX_TOKENS
}

/// `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` (fork `envs.py:299`, read in
/// `model_executor/layers/fused_moe/runner/shared_experts.py:111-116`): the
/// shared expert runs on the auxiliary stream only up to this many tokens.
/// 256 is a CUDA-graph capture size, so padding cannot cross it.
pub const SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: u32 = 256;

/// `VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD` (fork `envs.py:300`, the
/// `enable=` of `execute_in_parallel` in `models/deepseek_v41/attention.py`
/// `_run_parallel_input_projections`): the compressor and indexer-weight input
/// GEMMs fan out beside `fused_wqa_wkv` only up to this many tokens.
pub const MULTI_STREAM_GEMM_TOKEN_THRESHOLD: u32 = 1024;

/// The one attention-TP and expert-parallel width the graph models, over the
/// same four ranks; the selectors take neither, and the builder reads both here.
pub const TP_SIZE: u32 = 4;

pub const EP_SIZE: u32 = 4;

// Deployment identity (capture 2 `profile.yaml` / server log). Its
// `--max-model-len 131072` is the selector's `max_model_len`, which the
// capture presets pin; see [`resolve_max_model_len`].
/// Index-cache page used to price ratio-1 index layers. Production pages hold
/// `128 / ratio` keys (128 at ratio 1), but the `dsa_paged_mqa_logits_decode`
/// DeepGEMM runner only builds 64-key pages (`_BLOCK_SIZE = 64`), so ratio-1
/// scoring is priced on 64-key pages: the same keys in twice the pages.
pub(crate) const RATIO1_INDEX_PAGE_FALLBACK: u32 = 64;

/// FlashMLA's padded per-rank Q width.
pub(crate) const PADDED_HEADS: u32 = 64;

/// Mega-attention prefill chunking (the profiled op identity).
pub(crate) const PREFILL_CHUNK_SIZE: u32 = 4;

/// Rows of TP rank 0's Engram table slice (`part_num_embeddings`, server log
/// `engram.py:269`, layer 1): the lookup kind's exact table identity.
pub(crate) const ENGRAM_TABLE_ROWS_RANK0: u64 = 96_000_564;

pub(crate) const MHC_BACKENDS: &[&str] = &["deepgemm_mega"];

pub(crate) const MHC_TILELANG_BACKENDS: &[&str] = &["vllm_tilelang"];

pub(crate) const MXFP8_GEMM_BACKENDS: &[&str] = &["flashinfer_mxfp8"];

/// The MXFP8 linear on an activation its producer already quantized.
pub(crate) const MXFP8_PREQUANTIZED_GEMM_BACKENDS: &[&str] = &["flashinfer_mxfp8_prequantized"];

pub(crate) const FP32_GEMM_BACKENDS: &[&str] = &["torch_cublas"];

pub(crate) const KV_INSERT_BACKENDS: &[&str] = &["vllm_cuda"];

pub(crate) const MEGA_ATTN_BACKENDS: &[&str] = &["flashmla_mega"];

/// vLLM's swap-AB decode kernel, which takes small decode steps of compressed
/// layers at 16 or 32 live heads (TP4 / TP2 of the 64-head checkpoint).
pub(crate) const SWAPAB_ATTN_BACKENDS: &[&str] = &["swapab_cutedsl"];

pub(crate) const WO_A_BACKENDS: &[&str] = &["deepgemm_mxfp8_einsum_grouped_o_proj"];

pub(crate) const ALL_REDUCE_BACKENDS: &[&str] = &["flashinfer_mnnvl"];

pub(crate) const ALL_GATHER_PROXY_BACKENDS: &[&str] = &["nccl"];

pub(crate) const INDEX_LOGITS_BACKENDS: &[&str] = &["deepgemm_fp8"];
pub(crate) const INDEX_TOPK_BACKENDS: &[&str] = &["vllm_cuda"];

/// Candidate block selection of a build with DeepSelect, and of one without.
pub(crate) const CANDIDATE_DEEP_SELECT_BACKENDS: &[&str] = &["vllm_deep_select"];
pub(crate) const CANDIDATE_TORCH_TOPK_BACKENDS: &[&str] = &["vllm_torch_topk"];
pub(crate) const CANDIDATE_MASK_BACKENDS: &[&str] = &["vllm_triton"];

pub(crate) const ELEMENTWISE_BACKENDS: &[&str] = &["triton"];

pub(crate) const MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_sm100_mxfp4"];

/// The most rows vLLM hands one launch of the MXFP4 experts (`layers/fused_moe/experts/trtllm_mxfp4_moe.py`,
/// `TrtLlmMxfp4ExpertsModularBase._max_supported_tokens`): with more, the expert GEMM's grid could pass CUDA's 65535. Only these
/// experts split; vLLM's FP8, NVFP4 and bf16 TRT-LLM experts and the MXFP4 ones that route inside the call always launch once.
pub(crate) fn moe_rows_per_launch(top_k: u32, num_experts: u32) -> u32 {
    const MAX_GRID_Y: u32 = 65535;
    const MIN_TILE_ROWS: u32 = 8;
    ((MAX_GRID_Y - num_experts) * MIN_TILE_ROWS / top_k).clamp(1, 300_000)
}

pub(crate) const ENGRAM_LOOKUP_BACKENDS: &[&str] = &["vllm_triton"];

pub(crate) const LM_HEAD_BACKENDS: &[&str] = &["torch_linear"];

#[derive(Clone, Debug)]
pub struct DeepseekV41VllmParallel {
    pub tp_size: u32,
    pub ep_size: u32,
    pub gpu_name: String,
    /// The serial-stream counterfactual: every gated side branch runs serial.
    pub serialize_streams: bool,
    /// Decoder SWA bounded replay (vLLM default on; see [`BoundedReplay`]).
    pub decoder_swa_bounded_replay: bool,
    /// Resolved `--max-model-len` (see [`resolve_max_model_len`]).
    pub max_model_len: u32,
    /// `--max-num-batched-tokens` (the chunk size): the mega attention's
    /// prefill workspace identity.
    pub max_num_batched_tokens: u32,
    /// `--max-num-seqs`: the most requests a FULL decode graph holds.
    pub max_num_seqs: u32,
    /// `--cudagraph-capture-sizes` (PIECEWISE token sizes; empty = eager).
    pub cudagraph_capture_sizes: Vec<u32>,
}

/// The selector's `max_model_len`, defaulted to the checkpoint's
/// `max_position_embeddings` as vLLM does. vLLM refuses a larger value without
/// `VLLM_ALLOW_LONG_MAX_MODEL_LEN`, and nothing past the trained positions is
/// modeled, so neither is it accepted here.
///
/// The value is a timing input, not only an admission bound: the FlashMLA
/// prefill planner sizes its compressed-KV workspace for `max_model_len /
/// ratio` keys and the indexer's decode logits rows are padded to it, so the
/// capture presets pin the captured 131072 to reproduce its rows.
pub fn resolve_max_model_len(
    requested: Option<u32>,
    max_position_embeddings: u32,
) -> Result<u32> {
    let max_model_len = requested.unwrap_or(max_position_embeddings);
    ensure!(
        (1..=max_position_embeddings).contains(&max_model_len),
        "{ARCH_KIND}: max_model_len must be 1..={max_position_embeddings} \
         (the checkpoint's max_position_embeddings), got {max_model_len}"
    );
    Ok(max_model_len)
}

/// vLLM's decoder-side SWA bounded replay (fork
/// `models/deepseek_v41/decoder_replay_layers.py`, `nvidia/model.py`
/// `decoder_replay_start`, `nvidia/model_state.py` `_prepare_replay_batch`),
/// on by default (`cache_config.swa_bounded_replay`).
///
/// The cut is the last KV-source layer (`max(kv_source_layer_ids)`, layer 20
/// on V4.1-Flash). Layers past it own only sliding-window KV, so on a replay
/// step the cut layer first writes its KV for every row (`write_kv`: entry
/// mHC, input projections, norms and the KV/compressor/index-K stores, no
/// attention), then the cut layer and every later layer run on each
/// request's last `min(query_len, window)` rows only, gathered into a replay
/// batch and scattered back to batch rows after the last layer's hc post.
///
/// Which steps replay ([`replay_rows`]): FULL decode graphs and PIECEWISE
/// graphs under `trim_threshold` padded tokens run the whole batch; PIECEWISE
/// graphs at or above it always break out to the replay batch; eager steps
/// replay when some prefilling request has more than `window` query rows.
/// The replay batch runs in a PIECEWISE replay graph sized to a multiple of
/// `window` up to the capture limit, eager above it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundedReplay {
    /// First layer of the replay batch; it also runs `write_kv` on every row.
    pub cut_layer: u32,
    /// Rows kept per request (`sliding_window`, 128).
    pub window: u32,
    /// `decoder_replay_trim_threshold`: PIECEWISE graphs of this many padded
    /// tokens or more break out to the replay batch.
    pub trim_threshold: u32,
}

/// `decoder_replay_trim_threshold` of the fork's MRV2 model state.
pub const DECODER_REPLAY_TRIM_THRESHOLD: u32 = 768;

impl BoundedReplay {
    /// The cut and the fork's preconditions (`_decoder_replay_supported`, the
    /// `cut < end_layer - 1` and `compress_ratio <= 1` asserts): a layer past
    /// the cut, no Engram layer at or after it, and a cut whose compressed KV
    /// (if any) is written row by row.
    pub fn from_model(model: &DeepseekV41ModelCfg) -> std::result::Result<Self, BuildError> {
        let cut_layer =
            *model.kv_source_layer_ids.iter().max().ok_or_else(|| {
                fit_failed("decoder SWA bounded replay needs kv_source_layer_ids")
            })?;
        if cut_layer + 1 >= model.num_layers {
            return Err(fit_failed(format!(
                "decoder SWA bounded replay: cut layer {cut_layer} leaves no layer after it"
            )));
        }
        if model.compress_ratios[cut_layer as usize] > 1 {
            return Err(fit_failed(format!(
                "decoder SWA bounded replay: cut layer {cut_layer} compresses at ratio {}",
                model.compress_ratios[cut_layer as usize]
            )));
        }
        if let Some(layer) = model.engram_layer_ids.iter().find(|&&l| l >= cut_layer) {
            return Err(fit_failed(format!(
                "decoder SWA bounded replay: Engram layer {layer} sits at or after the cut \
                 layer {cut_layer}"
            )));
        }
        Ok(Self {
            cut_layer,
            window: model.sliding_window,
            trim_threshold: DECODER_REPLAY_TRIM_THRESHOLD,
        })
    }
}

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

/// What the engine fixes about a deployment, besides its kernels.
pub struct EngineRules {
    pub(crate) replay: Option<BoundedReplay>,
    pub kv_cache_layout: KvCacheLayout,
    pub(crate) graphs: DeepseekV41CudaGraphs,
}

/// The checks the vLLM graph needs, and its rules, for TP attention + EP experts on the same ranks.
pub(crate) fn engine_rules(
    model: &DeepseekV41ModelCfg,
    parallel: &DeepseekV41VllmParallel,
    demand: &ExpertDemand,
) -> std::result::Result<EngineRules, BuildError> {
    // The graph's per-rank shapes (padded heads, Engram table slices, local
    // experts) are written for TP4 attention + EP4 experts on the same ranks.
    if parallel.tp_size != TP_SIZE || parallel.ep_size != EP_SIZE {
        return Err(fit_failed(format!(
            "the DeepSeek-V4.1-Flash graph is TP{TP_SIZE} attention + EP{EP_SIZE} experts, \
             got TP{} + EP{}",
            parallel.tp_size, parallel.ep_size
        )));
    }
    // The GPU is not pinned: a GPU without rows is a profile.db gap the
    // cache reports. Only the fused all-reduce needs vLLM's FlashInfer budget.
    if let Some(reason) = op::fused_all_reduce_refusal(ALL_REDUCE_BACKENDS, &parallel.gpu_name, TP_SIZE)
    {
        return Err(fit_failed(reason));
    }
    if !(1..=model.max_position_embeddings).contains(&parallel.max_model_len) {
        return Err(fit_failed(format!(
            "max_model_len must be 1..={} (max_position_embeddings), got {}",
            model.max_position_embeddings, parallel.max_model_len
        )));
    }
    if demand.num_experts() != model.num_experts as usize {
        return Err(fit_failed(format!(
            "expert demand covers {} experts, expected {}",
            demand.num_experts(),
            model.num_experts
        )));
    }
    let first = model.layer_kind(0);
    if first.engram || first.attention.entry != DeepseekV41AttentionEntry::Layer0Pre {
        return Err(fit_failed("layer 0 must be the plain layer-0 entry"));
    }
    Ok(EngineRules {
        replay: parallel
            .decoder_swa_bounded_replay
            .then(|| BoundedReplay::from_model(model))
            .transpose()?,
        kv_cache_layout: kv_cache_layout(model, parallel.tp_size, 0),
        graphs: DeepseekV41CudaGraphs::new(&parallel.cudagraph_capture_sizes, parallel.max_num_seqs, &[1]),
    })
}

/// How vLLM's MRV2 runner launches a step (`v1/worker/gpu/cudagraph_utils.py`
/// `CudaGraphManager.dispatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphMode {
    /// A uniform decode batch replays the FULL graph of its padded request count.
    Full,
    /// Any other batch up to the capture limit replays the PIECEWISE graph of
    /// its padded token count.
    Piecewise,
    /// Larger batches run eager at their own size.
    Eager,
}

/// The token-keyed graph sizes vLLM captures by default for a
/// `max_cudagraph_capture_size` of `max`: 1, 2, 4, then every 8 to 256 and
/// every 16 above (the server log's `prefill_cudagraph_capture_token_sizes`
/// at 2048). The selector default is this list at 2048.
pub fn vllm_default_cudagraph_capture_sizes(max: u32) -> Vec<u32> {
    [1, 2, 4]
        .into_iter()
        .chain((8..=256).step_by(8))
        .chain((272..=max.max(256)).step_by(16))
        .filter(|&s| s <= max)
        .collect()
}

/// The CUDA graphs vLLM's MRV2 runner captures for one deployment
/// (`config/vllm.py` capture-size defaults, `config/compilation.py`
/// `decode_cudagraph_capture_shapes`, `v1/worker/gpu/cudagraph_utils.py`
/// `CudaGraphManager.dispatch`), derived from `--cudagraph-capture-sizes`,
/// `--max-num-seqs` and the target's decode query lengths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepseekV41CudaGraphs {
    /// PIECEWISE token sizes, ascending; the last one is the capture limit.
    token_sizes: Vec<u32>,
    max_num_seqs: u32,
    /// Per decode query length, the FULL graphs' request counts, ascending.
    decode: Vec<(u32, Vec<u32>)>,
}

impl DeepseekV41CudaGraphs {
    /// An empty `capture_sizes` captures nothing: every step runs eager.
    pub fn new(capture_sizes: &[u32], max_num_seqs: u32, decode_query_lens: &[u32]) -> Self {
        let mut token_sizes: Vec<u32> = capture_sizes.iter().copied().filter(|&s| s > 0).collect();
        token_sizes.sort_unstable();
        token_sizes.dedup();
        let max_tokens = token_sizes.last().copied().unwrap_or(0);
        // `decode_cudagraph_capture_request_sizes`: the request counts each
        // query length rounds the shared sizes up to, within the shared bound.
        let mut request_sizes: Vec<u32> = token_sizes
            .iter()
            .flat_map(|&s| {
                decode_query_lens
                    .iter()
                    .filter(move |&&q| q > 0 && s.div_ceil(q) * q <= max_tokens)
                    .map(move |&q| s.div_ceil(q).min(max_num_seqs))
            })
            .collect();
        request_sizes.sort_unstable();
        request_sizes.dedup();
        // `decode_cudagraph_capture_shapes`: per query length up to the most
        // requests it holds; the first size above the limit is captured at it.
        let decode = decode_query_lens
            .iter()
            .filter(|&&q| q > 0)
            .map(|&q| {
                let limit = max_num_seqs.min(max_tokens / q);
                let reachable = request_sizes.partition_point(|&n| n < limit) + 1;
                let mut shapes: Vec<u32> = request_sizes
                    .iter()
                    .take(reachable)
                    .map(|&n| n.min(limit))
                    .filter(|_| limit >= 1)
                    .collect();
                shapes.dedup();
                (q, shapes)
            })
            .collect();
        Self {
            token_sizes,
            max_num_seqs,
            decode,
        }
    }

    /// The largest PIECEWISE graph (0 when nothing is captured).
    pub fn max_tokens(&self) -> u32 {
        self.token_sizes.last().copied().unwrap_or(0)
    }

    pub fn max_num_seqs(&self) -> u32 {
        self.max_num_seqs
    }

    /// The PIECEWISE graph a batch of `tokens` pads to, `None` past the limit.
    pub fn piecewise_rows(&self, tokens: u32) -> Option<u32> {
        let index = self.token_sizes.partition_point(|&s| s < tokens);
        self.token_sizes.get(index).copied()
    }

    /// The FULL decode graphs' request counts for query length `q`.
    pub fn decode_request_sizes(&self, q: u32) -> &[u32] {
        self.decode
            .iter()
            .find(|(query_len, _)| *query_len == q)
            .map_or(&[], |(_, sizes)| sizes.as_slice())
    }

    /// The padded request count of the FULL decode graph a uniform batch of
    /// `requests` requests with `q` rows each replays (the smallest that holds
    /// it), or `None` when none does.
    pub fn full_decode_requests(&self, requests: u32, q: u32) -> Option<u32> {
        if requests == 0 {
            return None;
        }
        let sizes = self.decode_request_sizes(q);
        sizes.get(sizes.partition_point(|&n| n < requests)).copied()
    }

    /// The graph a step of `query_lens` (one entry per request) launches and
    /// the rows its dense spine runs. A step is a uniform decode when every
    /// request has exactly `uniform_query_len` rows.
    pub fn step_graph(&self, query_lens: &[u32], uniform_query_len: u32) -> (GraphMode, u32) {
        let tokens: u32 = query_lens.iter().sum();
        let requests = query_lens.len() as u32;
        if query_lens.iter().all(|&q| q == uniform_query_len) {
            if let Some(padded) = self.full_decode_requests(requests, uniform_query_len) {
                return (GraphMode::Full, padded * uniform_query_len);
            }
        }
        match self.piecewise_rows(tokens) {
            Some(rows) if tokens > 0 => (GraphMode::Piecewise, rows),
            _ => (GraphMode::Eager, tokens),
        }
    }

    /// The rows a replay batch of `kept` tokens runs at
    /// (`decoder_replay_cudagraph.py`): its graphs step by `window` up to
    /// `min(max_tokens, max_num_seqs * window)` (wider intervals by 1/8 of the
    /// power of two); a larger batch runs eager at its size.
    pub fn replay_rows(&self, kept: u32, window: u32) -> u32 {
        let bound = self.max_tokens().min(self.max_num_seqs * window);
        if bound == 0 || window == 0 || kept > bound {
            return kept;
        }
        let mut size = window;
        while size < bound {
            if size >= kept {
                return size;
            }
            size += window.max(1 << (32 - size.leading_zeros()).saturating_sub(4));
        }
        bound
    }
}

/// One step's requests as the target sees them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeepseekV41Step {
    /// `(query_len, context_len)` per prefilling request, context including
    /// the query.
    pub prefill: Vec<(u32, u32)>,
    /// `(query_len, kv_len)` per decode request: 1 row without speculation,
    /// the verify width with it; `kv_len` includes every query row.
    pub decode: Vec<(u32, u32)>,
}

impl DeepseekV41Step {
    pub fn request_count(&self) -> u32 {
        (self.prefill.len() + self.decode.len()) as u32
    }

    /// A no-spec batch: each decode request is one row after its resident KV.
    pub fn from_unified(input: &UnifiedArchInput, max_model_len: u32) -> Result<Self, String> {
        if input.groups.len() != 1 {
            return Err(format!(
                "TP4 attention takes exactly one group, got {}",
                input.groups.len()
            ));
        }
        let group = &input.groups[0];
        let prefill = prefill_pairs(&group.prefill_chunk_pairs, max_model_len)?;
        let prefill_tokens: u32 = prefill.iter().map(|&(q, _)| q).sum();
        let decode_tokens =
            u32::try_from(group.decode_kv_lens.len()).map_err(|_| "decode count exceeds u32")?;
        if group.prefill_tokens != prefill_tokens
            || group.decode_tokens != decode_tokens
            || group.batch_tokens != prefill_tokens + decode_tokens
        {
            return Err("group token accounting is inconsistent".into());
        }
        let decode = group
            .decode_kv_lens
            .iter()
            .map(|&kv| {
                kv.checked_add(1)
                    .map(|kv| (1, kv))
                    .ok_or_else(|| "decode kv length overflows u32".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { prefill, decode })
    }
}

/// `(prefix, append)` chunks as `(query, context)` pairs, bounded by
/// `max_model_len`.
pub(crate) fn prefill_pairs(
    chunks: &[(u32, u32)],
    max_model_len: u32,
) -> Result<Vec<(u32, u32)>, String> {
    let mut tokens = 0_u32;
    chunks
        .iter()
        .enumerate()
        .map(|(request, &(prefix, append))| {
            let context = prefix
                .checked_add(append)
                .ok_or_else(|| format!("prefill request {request} context overflows u32"))?;
            if append == 0 || context > max_model_len {
                return Err(format!(
                    "prefill request {request} ({prefix}, {append}) must append \
                     1..=max_model_len {max_model_len}"
                ));
            }
            tokens = tokens
                .checked_add(append)
                .ok_or("prefill token sum overflows u32")?;
            Ok((append, context))
        })
        .collect()
}

/// One layer group's input: the rows its dense launches run and its attention
/// batch (whose `mhc_overlap` also gates the FFN's boundary).
#[derive(Clone, Debug)]
pub struct LayerInput {
    /// Rows the layer's kernels run: the scheduled rows plus graph padding.
    pub rows: u32,
    /// Of `rows`, the scheduled ones (the rest are padding the runner marks).
    pub scheduled_rows: u32,
    pub attention: DeepseekV41AttentionInput,
}

/// A step, normalized: the batch the layers before the replay cut (and the
/// whole forward when nothing replays) run, the replay batch, and the logits
/// rows.
#[derive(Clone, Debug)]
pub struct NormalizedInput {
    pub mode: GraphMode,
    pub full: LayerInput,
    /// `Some` when the step runs the layers from the cut on the replay batch.
    pub replay: Option<LayerInput>,
    pub logits_rows: u32,
    /// The replay batch is a deferred back pass
    /// ([`UnifiedArchInput::back_pass`]): it carries stashed rows, not this
    /// step's, so nothing scatters back and the head runs on its rows.
    pub deferred: bool,
}

impl NormalizedInput {
    /// Rows the head's hc collapse and final norm run: the batch after the
    /// scatter, or the back pass's rows.
    pub fn head_rows(&self) -> u32 {
        match &self.replay {
            Some(late) if self.deferred => late.rows,
            _ => self.full.rows,
        }
    }

    /// Rows the replay scatter writes back: the whole batch on an inline
    /// replay step, none otherwise.
    pub fn scatter_rows(&self) -> u32 {
        match &self.replay {
            Some(_) if !self.deferred => self.full.rows,
            _ => 0,
        }
    }
}

/// A deferred back pass's `(prefix, rows)` entries as `(query, context)`
/// pairs, validated as prefill chunks are.
pub(crate) fn back_pairs(
    entries: &[(u32, u32)],
    max_model_len: u32,
) -> Result<Vec<(u32, u32)>, String> {
    prefill_pairs(entries, max_model_len).map_err(|reason| format!("back pass: {reason}"))
}

/// The deferred back pass of a one-group input, as `(query, context)` pairs.
pub(crate) fn group_back_pairs(
    input: &UnifiedArchInput,
    max_model_len: u32,
) -> Result<Option<Vec<(u32, u32)>>, String> {
    match &input.back_pass {
        None => Ok(None),
        Some(groups) if groups.len() == input.groups.len() => {
            back_pairs(&groups[0], max_model_len).map(Some)
        }
        Some(groups) => Err(format!(
            "back pass has {} groups, the batch {}",
            groups.len(),
            input.groups.len()
        )),
    }
}

/// Decode requests as one-token attention rows: a request of `q` rows ending
/// at `kv` attends from resident lengths `kv - q .. kv - 1` (the decode
/// segment flattens each verify row into its own request).
pub(crate) fn decode_rows(decode: &[(u32, u32)]) -> Vec<u32> {
    decode
        .iter()
        .flat_map(|&(q, kv)| (0..q).map(move |i| kv - q + i))
        .collect()
}

pub(crate) fn layer_input(
    mode: GraphMode,
    rows: u32,
    prefill: Vec<(u32, u32)>,
    decode: &[(u32, u32)],
) -> LayerInput {
    let full_graph = mode == GraphMode::Full;
    let scheduled_rows = prefill
        .iter()
        .chain(decode)
        .map(|&(q, _)| q)
        .sum::<u32>()
        .min(rows);
    LayerInput {
        rows,
        scheduled_rows,
        attention: DeepseekV41AttentionInput {
            num_tokens: rows,
            prefill_query_context_pairs: prefill,
            decode_kv_lens: decode_rows(decode),
            // The attention aux stream exists only outside breakable capture
            // (`utils/multi_stream_utils.py`), i.e. in FULL graphs.
            aux_stream_live: full_graph && rows > 0,
            full_graph,
            mhc_overlap: mhc_overlap_live(full_graph, rows),
        },
    }
}

/// Normalize a step: graph mode and padded rows, the replay batch
/// ([`BoundedReplay`]), and the attention batches. `uniform_query_len` is 1
/// without speculation and the verify width with it.
///
/// With a deferred back pass (`back`, `(query, context)` pairs) every step
/// that prefills or carries stashed rows splits at the cut: the step's own
/// rows (and decodes) run up to it, the cut layer's `write_kv` runs on them,
/// and the later layers run on the stashed rows plus the decodes, padded as a
/// replay batch. A step with neither is an ordinary decode step.
pub(crate) fn normalize_step(
    graphs: &DeepseekV41CudaGraphs,
    step: &DeepseekV41Step,
    uniform_query_len: u32,
    logits_rows: u32,
    replay: Option<&BoundedReplay>,
    back: Option<&[(u32, u32)]>,
) -> NormalizedInput {
    if let Some(back) = back.filter(|back| !back.is_empty() || !step.prefill.is_empty()) {
        let rule = replay.expect("a deferred back pass needs the bounded-replay cut");
        return normalize_deferred(graphs, step, uniform_query_len, rule, back);
    }
    let query_lens: Vec<u32> = step
        .prefill
        .iter()
        .chain(&step.decode)
        .map(|&(q, _)| q)
        .collect();
    let (mode, rows) = graphs.step_graph(&query_lens, uniform_query_len);
    let full = layer_input(mode, rows, step.prefill.clone(), &step.decode);
    let replay = replay
        .and_then(|rule| replay_rows(graphs, rule, mode, rows, step))
        .map(|(late_rows, prefill)| {
            layer_input(GraphMode::Piecewise, late_rows, prefill, &step.decode)
        });
    NormalizedInput {
        mode,
        full,
        replay,
        logits_rows,
        deferred: false,
    }
}

/// [`normalize_step`] with a deferred back pass: the front batch is the
/// step's own rows (none on a back-only step), the late batch the stashed
/// rows plus the decodes (none when the stash is held), and each back entry
/// and decode row owns one logits row.
pub(crate) fn normalize_deferred(
    graphs: &DeepseekV41CudaGraphs,
    step: &DeepseekV41Step,
    uniform_query_len: u32,
    rule: &BoundedReplay,
    back: &[(u32, u32)],
) -> NormalizedInput {
    let query_lens: Vec<u32> = step
        .prefill
        .iter()
        .chain(&step.decode)
        .map(|&(q, _)| q)
        .collect();
    let (mode, rows) = if query_lens.is_empty() {
        (GraphMode::Eager, 0)
    } else {
        graphs.step_graph(&query_lens, uniform_query_len)
    };
    let full = layer_input(mode, rows, step.prefill.clone(), &step.decode);
    let kept = back.iter().map(|&(q, _)| q).sum::<u32>()
        + step
            .decode
            .iter()
            .map(|&(q, _)| q.min(rule.window))
            .sum::<u32>();
    let late_rows = match kept {
        0 => 0,
        kept => graphs.replay_rows(kept, rule.window),
    };
    let late = layer_input(GraphMode::Piecewise, late_rows, back.to_vec(), &step.decode);
    NormalizedInput {
        mode,
        full,
        replay: Some(late),
        logits_rows: back.len() as u32 + step.decode.iter().map(|&(q, _)| q).sum::<u32>(),
        deferred: true,
    }
}

/// Whether a step replays (`_prepare_replay_batch`), and the replay batch's
/// rows and trimmed prefill pairs. Decode requests keep all their rows
/// (`min(q, window)` with `q <= window`).
pub(crate) fn replay_rows(
    graphs: &DeepseekV41CudaGraphs,
    rule: &BoundedReplay,
    mode: GraphMode,
    rows: u32,
    step: &DeepseekV41Step,
) -> Option<(u32, Vec<(u32, u32)>)> {
    let replays = match mode {
        GraphMode::Full => false,
        GraphMode::Piecewise => rows >= rule.trim_threshold,
        GraphMode::Eager => step.prefill.iter().any(|&(q, _)| q > rule.window),
    };
    if !replays {
        return None;
    }
    let prefill: Vec<(u32, u32)> = step
        .prefill
        .iter()
        .map(|&(q, context)| (q.min(rule.window), context))
        .collect();
    let kept: u32 = prefill.iter().map(|&(q, _)| q).sum::<u32>()
        + step
            .decode
            .iter()
            .map(|&(q, _)| q.min(rule.window))
            .sum::<u32>();
    Some((graphs.replay_rows(kept, rule.window), prefill))
}

#[cfg(test)]
mod tests {
    use super::*;
    use model_testing::test_support::config_file;
    use contract::ArchGroupInput;
    use model_shared::spec::ModelSpec;

    /// The GPU of the capture the profile rows were measured for.
    const GPU_NAME: &str = "NVIDIA B200";
    /// The capture's `--max-model-len`, which its profile rows are keyed on.
    const CAPTURED_MAX_MODEL_LEN: u32 = 131_072;
    const CONFIG: &str = "deepseek_v41_flash.json";

    fn spec() -> ModelSpec {
        ModelSpec {
            model_config: config_file(CONFIG).display().to_string(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
        }
    }

    fn model_cfg() -> DeepseekV41ModelCfg {
        DeepseekV41ModelCfg::from_json(&config_file(CONFIG), &spec()).unwrap()
    }

    fn parallel() -> DeepseekV41VllmParallel {
        DeepseekV41VllmParallel {
            tp_size: 4,
            ep_size: 4,
            gpu_name: GPU_NAME.into(),
            serialize_streams: false,
            decoder_swa_bounded_replay: true,
            max_model_len: CAPTURED_MAX_MODEL_LEN,
            max_num_batched_tokens: 2048,
            max_num_seqs: 64,
            cudagraph_capture_sizes: vllm_default_cudagraph_capture_sizes(2048),
        }
    }

    fn uniform_demand() -> ExpertDemand {
        ExpertDemand::Popularity {
            layerwise_global_ppm: vec![vec![1_000_000 / 384; 384]; 40],
        }
    }

    #[test]
    fn the_deployments_max_num_seqs_bounds_its_full_decode_graphs() {
        for max_num_seqs in [32, 64, 128] {
            let deployment = DeepseekV41VllmParallel { max_num_seqs, ..parallel() };
            let graphs = engine_rules(&model_cfg(), &deployment, &uniform_demand()).unwrap().graphs;
            let mode = |decodes: u32| graphs.step_graph(&vec![1; decodes as usize], 1).0;
            assert_eq!((mode(max_num_seqs), mode(max_num_seqs + 1)), (GraphMode::Full, GraphMode::Piecewise));
        }
    }

    /// The replay cut layer (20: ratio 1, KV source, index owner, candidate
    /// writer) shares its kind with no other tail layer, so no fold puts it in
    /// a body with another one.
    #[test]
    fn the_replay_cut_layer_kind_is_unique_in_the_tail() {
        let cfg = model_cfg();
        let cut = BoundedReplay::from_model(&cfg).unwrap().cut_layer;
        assert_eq!(cut, 20);
        for layer in (1..40).filter(|&layer| layer != cut) {
            assert_ne!(cfg.layer_kind(layer), cfg.layer_kind(cut), "layer {layer}");
        }
    }

    #[test]
    fn build_configs_threads_the_deployment_and_rejects_others() {
        let cfg = model_cfg();
        let rules = engine_rules(&cfg, &parallel(), &uniform_demand()).unwrap();
        // Three ratio-2 sources with their indexers and one ratio-1 source,
        // replicated on 4 ranks.
        assert_eq!(
            rules.kv_cache_layout.per_token_bytes(),
            (3 * (288 + 132) / 2 + 288 + 132) * 4
        );
        // Bounded replay is on by default, cut at the last KV source.
        assert_eq!(rules.replay.unwrap().cut_layer, 20);

        // No GPU pin; only a GPU vLLM's FlashInfer all-reduce has no budget for.
        let mut b300 = parallel();
        b300.gpu_name = "NVIDIA B300".into();
        assert!(engine_rules(&cfg, &b300, &uniform_demand()).is_ok());
        let mut a100 = parallel();
        a100.gpu_name = "NVIDIA A100".into();
        assert!(engine_rules(&cfg, &a100, &uniform_demand()).is_err());
        let mut ep8 = parallel();
        ep8.ep_size = 8;
        assert!(engine_rules(&cfg, &ep8, &uniform_demand()).is_err());
        let narrow = ExpertDemand::Popularity {
            layerwise_global_ppm: vec![vec![1_000_000 / 256; 256]],
        };
        assert!(engine_rules(&cfg, &parallel(), &narrow).is_err());
    }

    fn group(prefill: Vec<(u32, u32)>, decode: Vec<u32>) -> ArchGroupInput {
        let prefill_tokens = prefill.iter().map(|&(_, a)| a).sum::<u32>();
        let decode_tokens = decode.len() as u32;
        ArchGroupInput {
            batch_tokens: prefill_tokens + decode_tokens,
            prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs: prefill,
            total_kv_len: decode.iter().sum(),
            decode_kv_lens: decode,
        }
    }

    #[test]
    fn input_pads_to_the_graph_size_and_gates_the_aux_stream() {
        let normalize = |prefill, decode| normalize_input(&one_group(prefill, decode), None);
        let decode = normalize(vec![], vec![1000; 48]).unwrap();
        assert_eq!(decode.mode, GraphMode::Full);
        assert_eq!((decode.full.rows, decode.logits_rows), (48, 48));
        assert!(decode.full.attention.aux_stream_live && decode.full.attention.full_graph);
        assert!(!decode.full.attention.mhc_overlap);
        // The decode segment sees each row's resident KV.
        assert_eq!(decode.full.attention.decode_kv_lens, vec![1000; 48]);

        let mixed = normalize(vec![(512, 126)], vec![900; 48]).unwrap();
        assert_eq!(mixed.mode, GraphMode::Piecewise);
        assert_eq!((mixed.full.rows, mixed.logits_rows), (176, 49));
        assert!(!mixed.full.attention.aux_stream_live && !mixed.full.attention.full_graph);
        assert_eq!(
            mixed.full.attention.prefill_query_context_pairs,
            [(126, 638)]
        );

        // 65 decodes exceed max_num_seqs: no FULL graph holds them.
        let big_decode = normalize(vec![], vec![10; 65]).unwrap();
        assert_eq!(big_decode.mode, GraphMode::Piecewise);
        assert_eq!(big_decode.full.rows, 72);
        assert!(!big_decode.full.attention.aux_stream_live);

        let eager = normalize(vec![(0, 2049)], vec![]).unwrap();
        assert_eq!((eager.mode, eager.full.rows), (GraphMode::Eager, 2049));

        assert!(normalize_input(
            &UnifiedArchInput {
                redistributed_prefix_tokens: Vec::new(),
                groups: vec![ArchGroupInput::default(), ArchGroupInput::default()],
                tokens_per_source_rank: vec![],
                back_pass: None,
            },
            None,
        )
        .is_err());
    }

    #[test]
    fn full_decode_graphs_are_keyed_by_request_count() {
        // Server log `decode_cudagraph_capture_request_sizes` (TP4 + DSpark).
        assert_eq!(
            graphs(&[6]).decode_request_sizes(6),
            [
                1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 22, 23, 24, 26, 27, 28,
                30, 31, 32, 34, 35, 36, 38, 39, 40, 42, 43, 46, 48, 51, 54, 56, 59, 62, 64
            ]
        );
        let plain = graphs(&[1]);
        assert_eq!(
            plain.decode_request_sizes(1),
            [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
        );
        assert_eq!(plain.full_decode_requests(65, 1), None);
        assert_eq!(plain.full_decode_requests(0, 1), None);
        assert_eq!(plain.full_decode_requests(5, 1), Some(8));

        let spec = graphs(&[6]);
        // A verify batch of 5 requests x 6 rows replays the 6-request graph.
        assert_eq!(spec.step_graph(&[6; 5], 6), (GraphMode::Full, 36));
        // A clipped request breaks uniformity: PIECEWISE by tokens.
        assert_eq!(spec.step_graph(&[6, 6, 4], 6), (GraphMode::Piecewise, 16));
        assert_eq!(plain.step_graph(&[1; 3], 1), (GraphMode::Full, 4));
        assert_eq!(plain.step_graph(&[2049], 1), (GraphMode::Eager, 2049));

        // The sizes follow the configured list: every 128 up to 8192 (the
        // alignment pack's chunk-8192 capture) makes 8192 tokens PIECEWISE,
        // and max_num_seqs bounds the FULL graphs.
        let wide: Vec<u32> = (1..=64).map(|i| i * 128).collect();
        let wide = DeepseekV41CudaGraphs::new(&wide, 64, &[1, 6]);
        assert_eq!(wide.max_tokens(), 8192);
        assert_eq!(wide.step_graph(&[8000], 1), (GraphMode::Piecewise, 8064));
        // One request-count list serves every query length (`config/vllm.py`).
        assert_eq!(wide.decode_request_sizes(1), [22, 43, 64]);
        assert_eq!(wide.full_decode_requests(3, 6), Some(22));
        assert_eq!(wide.decode_request_sizes(6), [22, 43, 64]);
        let narrow =
            DeepseekV41CudaGraphs::new(&vllm_default_cudagraph_capture_sizes(2048), 16, &[1]);
        assert_eq!(narrow.full_decode_requests(17, 1), None);
        assert_eq!(narrow.full_decode_requests(9, 1), Some(16));
        // Nothing captured: every step runs eager.
        let eager = DeepseekV41CudaGraphs::new(&[], 64, &[1]);
        assert_eq!(eager.step_graph(&[1; 8], 1), (GraphMode::Eager, 8));
    }

    #[test]
    fn replay_graphs_step_by_the_window_up_to_the_bound() {
        let default = graphs(&[1]);
        assert_eq!(default.replay_rows(1, 128), 128);
        assert_eq!(default.replay_rows(264, 128), 384);
        assert_eq!(default.replay_rows(2048, 128), 2048);
        assert_eq!(default.replay_rows(2049, 128), 2049);
        // Past 2048 the steps widen to 1/8 of the power-of-two interval
        // (256 in [2048, 4096)); the bound is max_num_seqs x window = 8192.
        let wide: Vec<u32> = (1..=64).map(|i| i * 128).collect();
        let wide = DeepseekV41CudaGraphs::new(&wide, 64, &[1]);
        assert_eq!(wide.replay_rows(2049, 128), 2304);
        assert_eq!(wide.replay_rows(4097, 128), 4608);
        assert_eq!(wide.replay_rows(8192, 128), 8192);
        assert_eq!(wide.replay_rows(8193, 128), 8193);
    }

    #[test]
    fn verify_rows_flatten_and_small_full_graphs_take_the_mhc_overlap() {
        let step = DeepseekV41Step {
            prefill: vec![],
            decode: vec![(6, 106), (6, 10)],
        };
        let input = normalize_step(&graphs(&[6]), &step, 6, 12, None, None);
        assert_eq!((input.mode, input.full.rows), (GraphMode::Full, 12));
        assert_eq!(
            input.full.attention.decode_kv_lens,
            [100, 101, 102, 103, 104, 105, 4, 5, 6, 7, 8, 9]
        );
        assert!(input.full.attention.mhc_overlap && input.full.attention.aux_stream_live);
        // 3 requests pad to the 3-request graph, 18 rows: past the overlap.
        let three = DeepseekV41Step {
            prefill: vec![],
            decode: vec![(6, 50); 3],
        };
        let input = normalize_step(&graphs(&[6]), &three, 6, 18, None, None);
        assert_eq!(input.full.rows, 18);
        assert!(!input.full.attention.mhc_overlap);
        // PIECEWISE steps never take it.
        let mixed = normalize_input(&one_group(vec![(0, 4)], vec![9; 4]), None).unwrap();
        assert_eq!((mixed.mode, mixed.full.rows), (GraphMode::Piecewise, 8));
        assert!(!mixed.full.attention.mhc_overlap);
        let small = normalize_input(&one_group(vec![], vec![9; 16]), None).unwrap();
        assert!(small.full.attention.mhc_overlap);
    }

    /// `max_model_len` defaults to the checkpoint's 1M positions, refuses more,
    /// and bounds each prefill request's context.
    #[test]
    fn max_model_len_defaults_to_the_positions_and_bounds_requests() {
        let cfg = model_cfg();
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        let default = resolve_max_model_len(None, cfg.max_position_embeddings).unwrap();
        assert_eq!(default, 1_048_576);
        assert_eq!(
            resolve_max_model_len(Some(131_072), cfg.max_position_embeddings).unwrap(),
            131_072
        );
        for bad in [0, 1_048_577] {
            assert!(resolve_max_model_len(Some(bad), cfg.max_position_embeddings).is_err());
            let over = DeepseekV41VllmParallel {
                max_model_len: bad,
                ..parallel()
            };
            assert!(engine_rules(&cfg, &over, &uniform_demand()).is_err());
        }
        // A request whose context is exactly max_model_len is served; one
        // token more is refused.
        let last_chunk = one_group(vec![(default - 2048, 2048)], vec![]);
        assert!(DeepseekV41Step::from_unified(&last_chunk, default).is_ok());
        let past = one_group(vec![(default - 2047, 2048)], vec![]);
        let error = DeepseekV41Step::from_unified(&past, default).err().unwrap();
        assert!(error.contains("max_model_len 1048576"), "{error}");
        // The capture's pin refuses what the default serves.
        assert!(DeepseekV41Step::from_unified(&last_chunk, CAPTURED_MAX_MODEL_LEN).is_err());
    }

    fn no_replay_parallel() -> DeepseekV41VllmParallel {
        DeepseekV41VllmParallel {
            decoder_swa_bounded_replay: false,
            ..parallel()
        }
    }

    fn one_group(prefill: Vec<(u32, u32)>, decode: Vec<u32>) -> UnifiedArchInput {
        UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![group(prefill, decode)],
            tokens_per_source_rank: vec![],
            back_pass: None,
        }
    }

    fn normalize_input(
        batch: &UnifiedArchInput,
        replay: Option<&BoundedReplay>,
    ) -> std::result::Result<NormalizedInput, String> {
        let step = DeepseekV41Step::from_unified(batch, CAPTURED_MAX_MODEL_LEN)?;
        Ok(normalize_step(
            &graphs(&[1]),
            &step,
            1,
            step.request_count(),
            replay,
            None,
        ))
    }

    fn graphs(decode_query_lens: &[u32]) -> DeepseekV41CudaGraphs {
        DeepseekV41CudaGraphs::new(
            &vllm_default_cudagraph_capture_sizes(2048),
            64,
            decode_query_lens,
        )
    }

    #[test]
    fn bounded_replay_cuts_at_the_last_kv_source() {
        let cfg = model_cfg();
        let replay = |parallel| {
            engine_rules(&cfg, &parallel, &uniform_demand())
                .unwrap()
                .replay
        };
        assert!(replay(no_replay_parallel()).is_none());
        assert_eq!(
            replay(parallel()).unwrap(),
            BoundedReplay {
                cut_layer: 20,
                window: 128,
                trim_threshold: 768,
            }
        );
    }

    #[test]
    fn bounded_replay_follows_the_fork_preconditions() {
        let mut engram = model_cfg();
        engram.engram_layer_ids.push(30);
        assert!(BoundedReplay::from_model(&engram).is_err());
        let mut no_sources = model_cfg();
        no_sources.kv_source_layer_ids.clear();
        assert!(BoundedReplay::from_model(&no_sources).is_err());
        let mut compressing_cut = model_cfg();
        compressing_cut.compress_ratios[20] = 2;
        assert!(BoundedReplay::from_model(&compressing_cut).is_err());
        let mut last = model_cfg();
        last.kv_source_layer_ids.push(39);
        assert!(BoundedReplay::from_model(&last).is_err());
        // A later last source moves the cut with it.
        let mut later = model_cfg();
        later.kv_source_layer_ids.push(24);
        assert_eq!(BoundedReplay::from_model(&later).unwrap().cut_layer, 24);
    }

    #[test]
    fn replay_trims_eager_and_large_piecewise_steps_only() {
        let rule = BoundedReplay::from_model(&model_cfg()).unwrap();
        let reduce = |prefill, decode| normalize_input(&one_group(prefill, decode), Some(&rule));

        // A full 2048-token chunk: PIECEWISE 2048 >= 768 -> 128 replay rows.
        let cold = reduce(vec![(0, 2048)], vec![]).unwrap();
        assert_eq!((cold.mode, cold.full.rows), (GraphMode::Piecewise, 2048));
        let late = cold.replay.as_ref().unwrap();
        assert_eq!(late.rows, 128);
        assert_eq!(late.attention.prefill_query_context_pairs, [(128, 2048)]);
        assert!(!late.attention.aux_stream_live && !late.attention.mhc_overlap);

        // Mixed at 2048 rows: 45 decodes + 128 + 91 = 264 kept -> 384 rows.
        let mixed = reduce(vec![(0, 1912), (4005, 91)], vec![300; 45]).unwrap();
        let late = mixed.replay.as_ref().unwrap();
        assert_eq!((mixed.full.rows, late.rows), (2048, 384));
        assert_eq!(
            late.attention.prefill_query_context_pairs,
            [(128, 1912), (91, 4096)]
        );
        assert_eq!(late.attention.decode_kv_lens, vec![300; 45]);

        // Forced at the threshold even with nothing to trim: 768 rows of
        // decodes and short chunks keep every row (768 -> 768).
        let forced = reduce(vec![(0, 100); 7], vec![50; 68]).unwrap();
        assert_eq!(forced.full.rows, 768);
        assert_eq!(forced.replay.as_ref().unwrap().rows, 768);

        // Under the threshold the whole batch runs.
        assert!(reduce(vec![(0, 700)], vec![]).unwrap().replay.is_none());
        // FULL decode graphs never replay.
        assert!(reduce(vec![], vec![1000; 48]).unwrap().replay.is_none());

        // Eager steps replay only when a prefilling request exceeds the window.
        let eager = reduce(vec![(0, 4096)], vec![]).unwrap();
        assert_eq!(eager.mode, GraphMode::Eager);
        assert_eq!(eager.replay.as_ref().unwrap().rows, 128);
        let short = reduce(vec![(0, 100); 21], vec![]).unwrap();
        assert_eq!(short.mode, GraphMode::Eager);
        assert!(short.replay.is_none());
        // A replay batch past the replay graphs runs eager at its size.
        let many = reduce(vec![(0, 200); 17], vec![]).unwrap();
        assert_eq!(many.replay.as_ref().unwrap().rows, 17 * 128);
    }

    #[test]
    fn piecewise_rows_follow_the_capture_sizes() {
        let default = graphs(&[1]);
        assert_eq!(
            vllm_default_cudagraph_capture_sizes(2048).len(),
            147,
            "the logged prefill_cudagraph_capture_token_sizes"
        );
        let sizes = [
            (1, Some(1)),
            (3, Some(4)),
            (5, Some(8)),
            (48, Some(48)),
            (49, Some(56)),
            (174, Some(176)),
            (257, Some(272)),
            (2048, Some(2048)),
            (2049, None),
        ];
        for (tokens, rows) in sizes {
            assert_eq!(default.piecewise_rows(tokens), rows, "{tokens}");
        }
    }
}
