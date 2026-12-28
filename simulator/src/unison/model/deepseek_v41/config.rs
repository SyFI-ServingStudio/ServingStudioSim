//! DeepSeek-V4.1: the checkpoint config, vLLM's kernels and rules, the KV cache layout and how an iteration is read.

use crate::arch_selector::config::ModelSpec;
use crate::contract::kv_layout::{
    ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, ModelRole,
};
use crate::contract::UnifiedArchInput;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::all_reduce_fusion::fused_all_reduce_refusal;
use crate::timing::kernels::compressed_sparse_mla_rope_cast::{
    MXFP8_RECORD_BYTES, NVFP4_RECORD_BYTES,
};
use crate::timing::kernels::kv_compress_store::FP8_INDEXER_ROW_BYTES;
use crate::timing::BuildError;
use crate::unison::op::compound::deepseek_v41_indexer::DeepseekV41CandidateRole;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepseekV41AttentionEntry {
    /// Layer 0: hc-copy expand (`nvidia/model.py:434`) and the non-fused pre
    /// (`mhc_pre_delayed_tilelang`, `:435`).
    Layer0Pre,
    /// Engram layers: the Engram worklet already ran the non-fused pre
    /// (`nvidia/model.py:480`).
    AfterEngram,
    /// One DeepGEMM `mega_mhc` (`nvidia/model.py:497`).
    FusedPostPre,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepseekV41IndexRole {
    None,
    /// Owns its index K cache: `wk` + K store on top of the Q path.
    Owner,
    /// Scores against layer 20's K cache: Q path only.
    NonOwner,
}

/// One layer's attention type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepseekV41AttentionLayer {
    pub entry: DeepseekV41AttentionEntry,
    /// 0 (SWA only), 1 or 2.
    pub compress_ratio: u32,
    pub kv_source: bool,
    pub index: DeepseekV41IndexRole,
    pub candidate: DeepseekV41CandidateRole,
}

#[derive(Clone, Debug, Default)]
pub struct DeepseekV41AttentionTpWorkletInput {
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
    /// Only the KV-writing launches run (the bounded-replay cut layer's
    /// `write_kv` over every row).
    pub write_kv_only: bool,
    /// The cut layer's `write_kv` already stored this layer's main and index
    /// KV this step (DeepInfer `store_kv=not yoco_full_kv_stored`).
    pub kv_written: bool,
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

pub(crate) const ARCH_KIND: &str = "deepseek_v41_vllm";

/// The one attention-TP and expert-parallel width the graph models, over the
/// same four ranks; the selectors take neither, and the builder reads both here.
pub(crate) const TP_SIZE: u32 = 4;

pub(crate) const EP_SIZE: u32 = 4;

// Checkpoint identity (HF text_config); `from_json` rejects anything else.
pub(crate) const BODY_LAYERS: u32 = 40;

pub(crate) const MTP_LAYERS: u32 = 3;

pub(crate) const HIDDEN: u32 = 5120;

pub(crate) const NUM_EXPERTS: u32 = 384;

pub(crate) const TOP_K: u32 = 6;

pub(crate) const EXPERT_WIDTH: u32 = 2304;

pub(crate) const VOCAB_SIZE: u32 = 129_280;

pub(crate) const KV_SOURCE_LAYERS: [u32; 4] = [2, 8, 14, 20];

pub(crate) const INDEX_SOURCE_LAYERS: [u32; 8] = [2, 8, 14, 20, 24, 28, 32, 36];

pub(crate) const CANDIDATE_SOURCE_LAYER: u32 = 20;

pub(crate) const ENGRAM_LAYERS: [u32; 2] = [1, 14];

// Deployment identity (capture 2 `profile.yaml` / server log). Its
// `--max-model-len 131072` is the selector's `max_model_len`, which the
// capture presets pin; see [`resolve_max_model_len`].
/// Default `--max-num-batched-tokens` (= `chunk_size` 2048 of the base
/// captures); the selector's `max_num_batched_tokens` overrides it.
pub(crate) const MAX_BATCHED_TOKENS: u32 = 2048;

/// `--block-size 128`: one KV page; an index page holds `128 / ratio` keys.
pub(crate) const KV_BLOCK_SIZE: u32 = 128;

/// Index-cache page used to price ratio-1 index layers. Production pages hold
/// `128 / ratio` keys (128 at ratio 1), but the `dsa_paged_mqa_logits_decode`
/// DeepGEMM runner only builds 64-key pages (`_BLOCK_SIZE = 64`), so ratio-1
/// scoring is priced on 64-key pages: the same keys in twice the pages.
pub(crate) const RATIO1_INDEX_PAGE_FALLBACK: u32 = 64;

/// SWA page of the fused q-norm/rope/KV insert (the profiled kernel identity).
pub(crate) const SWA_BLOCK_SIZE: u32 = 32;

/// FlashMLA's padded per-rank Q width.
pub(crate) const PADDED_HEADS: u32 = 64;

/// Mega-attention prefill chunking (the profiled op identity).
pub(crate) const PREFILL_CHUNK_SIZE: u32 = 4;

/// `--max-num-seqs 64`: the most requests a FULL decode graph holds.
pub(crate) const MAX_NUM_SEQS: u32 = 64;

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

pub(crate) const ELEMENTWISE_BACKENDS: &[&str] = &["triton"];

pub(crate) const MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_sm100_mxfp4"];

pub(crate) const ENGRAM_LOOKUP_BACKENDS: &[&str] = &["vllm_triton"];

pub(crate) const LM_HEAD_BACKENDS: &[&str] = &["torch_linear"];

/// The checkpoint facts this arch reads, validated against the exact V4.1-Flash
/// identity.
#[derive(Clone, Debug)]
pub struct DeepseekV41ModelCfg {
    pub num_layers: u32,
    pub hidden_size: u32,
    pub hc_mult: u32,
    pub num_attention_heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub q_lora_rank: u32,
    pub o_lora_rank: u32,
    pub o_groups: u32,
    pub sliding_window: u32,
    pub index_num_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub moe_intermediate_size: u32,
    pub num_shared_experts: u32,
    pub vocab_size: u32,
    /// The longest context the checkpoint is trained for, and vLLM's default
    /// `--max-model-len`.
    pub max_position_embeddings: u32,
    /// Body layers only (the three MTP entries are dropped); 0, 1 or 2.
    pub compress_ratios: Vec<u32>,
    pub kv_source_layer_ids: Vec<u32>,
    pub index_source_layer_ids: Vec<u32>,
    pub candidate_source_layer_id: u32,
    /// Candidate blocks the source layer keeps per query row.
    pub candidate_topk_blocks: u32,
    /// Tokens per candidate block before compression.
    pub candidate_block_size: u32,
    pub engram_layer_ids: Vec<u32>,
    /// Hash columns = `(engram_max_ngram_size - 1) * engram_n_heads` (24).
    pub engram_hash_heads: u32,
    /// Prior tokens each request's n-gram hash looks back on:
    /// `engram_max_ngram_size - 1` (fork `common/engram.py:444`).
    pub engram_lookback_depth: u32,
    pub engram_head_dim: u32,
}

#[derive(Deserialize)]
pub(crate) struct JsonQuantization {
    quant_method: String,
    expert_dtype: String,
}

#[derive(Deserialize)]
pub(crate) struct JsonDeepseekV41Config {
    architectures: Vec<String>,
    model_type: String,
    torch_dtype: String,
    quantization_config: JsonQuantization,
    hidden_size: u32,
    hc_mult: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    qk_rope_head_dim: u32,
    q_lora_rank: u32,
    o_lora_rank: u32,
    o_groups: u32,
    sliding_window: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    index_topk: u32,
    n_routed_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    n_shared_experts: u32,
    vocab_size: u32,
    max_position_embeddings: u32,
    /// Absent on V4.1 (V4 routed its first three layers by token hash).
    #[serde(default)]
    num_hash_layers: u32,
    num_nextn_predict_layers: u32,
    scoring_func: String,
    topk_method: String,
    norm_topk_prob: bool,
    compress_ratios: Vec<u32>,
    kv_source_layer_ids: Vec<u32>,
    index_source_layer_ids: Vec<u32>,
    candidate_source_layer_id: u32,
    candidate_topk_blocks: u32,
    candidate_block_size: u32,
    engram_layer_ids: Vec<u32>,
    engram_max_ngram_size: u32,
    engram_n_heads: u32,
    engram_head_dim: u32,
}

impl DeepseekV41ModelCfg {
    pub fn from_json(path: &Path, spec: &ModelSpec) -> Result<Self> {
        ensure!(
            spec.fp8,
            "{ARCH_KIND} requires fp8=true (MXFP8 dense GEMMs, FP8 KV)"
        );
        ensure!(
            spec.num_layers.is_none() && spec.sim_num_layers.is_none(),
            "{ARCH_KIND} requires the exact heterogeneous 40-layer schedule"
        );
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading DeepSeek V4.1 config {}", path.display()))?;
        let raw: JsonDeepseekV41Config = serde_json::from_str(&text).context("parsing JSON")?;
        Self::from_raw(raw)
    }

    pub(crate) fn from_raw(raw: JsonDeepseekV41Config) -> Result<Self> {
        ensure!(raw.architectures == ["DeepseekV41ForCausalLM"]);
        ensure!(raw.model_type == "deepseek_v41_text");
        ensure!(raw.torch_dtype == "bfloat16");
        ensure!(raw.quantization_config.quant_method == "fp8");
        ensure!(raw.quantization_config.expert_dtype == "fp4");
        ensure!(raw.scoring_func == "sqrtsoftplus");
        ensure!(raw.topk_method == "noaux_tc" && raw.norm_topk_prob);
        for (name, actual, expected) in [
            ("hidden_size", raw.hidden_size, HIDDEN),
            ("hc_mult", raw.hc_mult, 4),
            ("num_hidden_layers", raw.num_hidden_layers, BODY_LAYERS),
            ("num_attention_heads", raw.num_attention_heads, 64),
            ("num_key_value_heads", raw.num_key_value_heads, 1),
            ("head_dim", raw.head_dim, 512),
            ("qk_rope_head_dim", raw.qk_rope_head_dim, 64),
            ("q_lora_rank", raw.q_lora_rank, 1280),
            ("o_lora_rank", raw.o_lora_rank, 1024),
            ("o_groups", raw.o_groups, 8),
            ("sliding_window", raw.sliding_window, 128),
            ("index_n_heads", raw.index_n_heads, 32),
            ("index_head_dim", raw.index_head_dim, 128),
            ("index_topk", raw.index_topk, 512),
            ("n_routed_experts", raw.n_routed_experts, NUM_EXPERTS),
            ("num_experts_per_tok", raw.num_experts_per_tok, TOP_K),
            (
                "moe_intermediate_size",
                raw.moe_intermediate_size,
                EXPERT_WIDTH,
            ),
            ("n_shared_experts", raw.n_shared_experts, 1),
            ("vocab_size", raw.vocab_size, VOCAB_SIZE),
            (
                "max_position_embeddings",
                raw.max_position_embeddings,
                1_048_576,
            ),
            ("num_hash_layers", raw.num_hash_layers, 0),
            (
                "num_nextn_predict_layers",
                raw.num_nextn_predict_layers,
                MTP_LAYERS,
            ),
            (
                "candidate_source_layer_id",
                raw.candidate_source_layer_id,
                CANDIDATE_SOURCE_LAYER,
            ),
            ("candidate_topk_blocks", raw.candidate_topk_blocks, 2048),
            ("candidate_block_size", raw.candidate_block_size, 8),
            ("engram_max_ngram_size", raw.engram_max_ngram_size, 4),
            ("engram_n_heads", raw.engram_n_heads, 8),
            ("engram_head_dim", raw.engram_head_dim, 256),
        ] {
            ensure!(
                actual == expected,
                "{name} must be {expected}, got {actual}"
            );
        }
        ensure!(
            raw.kv_source_layer_ids == KV_SOURCE_LAYERS,
            "kv_source_layer_ids must be {KV_SOURCE_LAYERS:?}, got {:?}",
            raw.kv_source_layer_ids
        );
        ensure!(
            raw.index_source_layer_ids == INDEX_SOURCE_LAYERS,
            "index_source_layer_ids must be {INDEX_SOURCE_LAYERS:?}, got {:?}",
            raw.index_source_layer_ids
        );
        ensure!(
            raw.engram_layer_ids == ENGRAM_LAYERS,
            "engram_layer_ids must be {ENGRAM_LAYERS:?}, got {:?}",
            raw.engram_layer_ids
        );
        let body = BODY_LAYERS as usize;
        ensure!(
            raw.compress_ratios.len() == body + MTP_LAYERS as usize
                && raw.compress_ratios[body..].iter().all(|&r| r == 0),
            "compress_ratios must list 40 body layers then 3 zero MTP entries"
        );
        let ratios = raw.compress_ratios[..body].to_vec();
        ensure!(
            ratios.iter().enumerate().all(|(layer, &ratio)| ratio
                == match layer {
                    0..=1 => 0,
                    2..=19 => 2,
                    _ => 1,
                }),
            "compress_ratios must be 0 x2, 2 x18, 1 x20, got {ratios:?}"
        );
        Ok(Self {
            num_layers: raw.num_hidden_layers,
            hidden_size: raw.hidden_size,
            hc_mult: raw.hc_mult,
            num_attention_heads: raw.num_attention_heads,
            head_dim: raw.head_dim,
            rope_dim: raw.qk_rope_head_dim,
            q_lora_rank: raw.q_lora_rank,
            o_lora_rank: raw.o_lora_rank,
            o_groups: raw.o_groups,
            sliding_window: raw.sliding_window,
            index_num_heads: raw.index_n_heads,
            index_head_dim: raw.index_head_dim,
            index_topk: raw.index_topk,
            num_experts: raw.n_routed_experts,
            top_k: raw.num_experts_per_tok,
            moe_intermediate_size: raw.moe_intermediate_size,
            num_shared_experts: raw.n_shared_experts,
            vocab_size: raw.vocab_size,
            max_position_embeddings: raw.max_position_embeddings,
            compress_ratios: ratios,
            kv_source_layer_ids: raw.kv_source_layer_ids,
            index_source_layer_ids: raw.index_source_layer_ids,
            candidate_source_layer_id: raw.candidate_source_layer_id,
            candidate_topk_blocks: raw.candidate_topk_blocks,
            candidate_block_size: raw.candidate_block_size,
            engram_layer_ids: raw.engram_layer_ids,
            engram_hash_heads: (raw.engram_max_ngram_size - 1) * raw.engram_n_heads,
            engram_lookback_depth: raw.engram_max_ngram_size - 1,
            engram_head_dim: raw.engram_head_dim,
        })
    }

    /// One body layer's type, read off the config's layer lists.
    pub fn layer_kind(&self, layer: u32) -> LayerKind {
        let kv_source = self.kv_source_layer_ids.contains(&layer);
        let index_source = self.index_source_layer_ids.contains(&layer);
        let engram = self.engram_layer_ids.contains(&layer);
        LayerKind {
            attention: DeepseekV41AttentionLayer {
                entry: if layer == 0 {
                    DeepseekV41AttentionEntry::Layer0Pre
                } else if engram {
                    DeepseekV41AttentionEntry::AfterEngram
                } else {
                    DeepseekV41AttentionEntry::FusedPostPre
                },
                compress_ratio: self.compress_ratios[layer as usize],
                kv_source,
                index: match (index_source, kv_source) {
                    (false, _) => DeepseekV41IndexRole::None,
                    (true, true) => DeepseekV41IndexRole::Owner,
                    (true, false) => DeepseekV41IndexRole::NonOwner,
                },
                candidate: if layer == self.candidate_source_layer_id {
                    DeepseekV41CandidateRole::Writer
                } else if index_source && !kv_source {
                    DeepseekV41CandidateRole::Consumer
                } else {
                    DeepseekV41CandidateRole::None
                },
            },
            engram,
            candidate_metadata: false,
            paged_metadata: false,
        }
    }
}

/// DeepInfer builds each indexer schedule once per forward and reuses it
/// (`index_attn.py` `_get_sparse_prefill_metadata`, `_get_decode_metadata`):
/// the first candidate consumer builds the sparse one, and the first dense
/// scorer (non-consumer index source) of each compress ratio the paged decode one.
pub fn mark_deepinfer_schedules(layers: &mut [(u32, LayerKind)]) {
    if let Some((_, kind)) = layers
        .iter_mut()
        .find(|(_, kind)| kind.attention.candidate == DeepseekV41CandidateRole::Consumer)
    {
        kind.candidate_metadata = true;
    }
    let mut seen = Vec::new();
    for (_, kind) in layers.iter_mut() {
        let a = &kind.attention;
        if a.index != DeepseekV41IndexRole::None
            && a.candidate != DeepseekV41CandidateRole::Consumer
            && !seen.contains(&a.compress_ratio)
        {
            seen.push(a.compress_ratio);
            kind.paged_metadata = true;
        }
    }
}

/// Everything that decides a body layer's launches. Equal kinds cost the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerKind {
    pub attention: DeepseekV41AttentionLayer,
    /// An Engram block runs before this layer's attention.
    pub engram: bool,
    /// The layer builds the step's sparse candidate-logits schedule. Only
    /// DeepInfer has one (its first candidate consumer builds it, the later
    /// consumers reuse it); always false under vLLM.
    pub candidate_metadata: bool,
    /// The layer builds its compress ratio's dense decode schedule (DeepInfer
    /// only, see [`mark_deepinfer_schedules`]).
    pub paged_metadata: bool,
}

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
pub(crate) fn resolve_max_model_len(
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

    /// Whether a body runs on the replay batch. A body may not straddle the cut.
    pub(crate) fn is_late(&self, layers: &[u32]) -> std::result::Result<bool, BuildError> {
        let late = layers.iter().filter(|&&l| l >= self.cut_layer).count();
        match late {
            0 => Ok(false),
            n if n == layers.len() => Ok(true),
            _ => Err(fit_failed(format!(
                "body for layers {layers:?} straddles the replay cut layer {}",
                self.cut_layer
            ))),
        }
    }
}

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

/// What the engine fixes about a deployment, besides its kernels.
pub(crate) struct EngineRules {
    pub(crate) replay: Option<BoundedReplay>,
    pub(crate) kv_cache_layout: KvCacheLayout,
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
    if let Some(reason) = fused_all_reduce_refusal(ALL_REDUCE_BACKENDS, &parallel.gpu_name, TP_SIZE)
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
        graphs: DeepseekV41CudaGraphs::new(&parallel.cudagraph_capture_sizes, MAX_NUM_SEQS, &[1]),
    })
}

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

pub(crate) fn kv_cache_layout(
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
    pub attention: DeepseekV41AttentionTpWorkletInput,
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
        attention: DeepseekV41AttentionTpWorkletInput {
            num_tokens: rows,
            prefill_query_context_pairs: prefill,
            decode_kv_lens: decode_rows(decode),
            // The attention aux stream exists only outside breakable capture
            // (`utils/multi_stream_utils.py`), i.e. in FULL graphs.
            aux_stream_live: full_graph && rows > 0,
            full_graph,
            mhc_overlap: mhc_overlap_live(full_graph, rows),
            write_kv_only: false,
            kv_written: false,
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
    use crate::contract::ArchGroupInput;

    /// The GPU of the capture the profile rows were measured for.
    const GPU_NAME: &str = "NVIDIA B200";
    /// The capture's `--max-model-len`, which its profile rows are keyed on.
    const CAPTURED_MAX_MODEL_LEN: u32 = 131_072;
    const CONFIG: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/config/deepseek_v41_flash.json"
    );

    fn spec() -> ModelSpec {
        ModelSpec {
            model_config: CONFIG.into(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
            unison: false,
        }
    }

    fn model_cfg() -> DeepseekV41ModelCfg {
        DeepseekV41ModelCfg::from_json(Path::new(CONFIG), &spec()).unwrap()
    }

    fn raw_json() -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(CONFIG).unwrap()).unwrap()
    }

    fn parallel() -> DeepseekV41VllmParallel {
        DeepseekV41VllmParallel {
            tp_size: 4,
            ep_size: 4,
            gpu_name: GPU_NAME.into(),
            serialize_streams: false,
            decoder_swa_bounded_replay: true,
            max_model_len: CAPTURED_MAX_MODEL_LEN,
            max_num_batched_tokens: MAX_BATCHED_TOKENS,
            cudagraph_capture_sizes: vllm_default_cudagraph_capture_sizes(2048),
        }
    }

    fn uniform_demand() -> ExpertDemand {
        ExpertDemand::Popularity {
            layerwise_global_ppm: vec![vec![1_000_000 / 384; 384]; 40],
        }
    }

    #[test]
    fn checkpoint_config_loads_with_the_exact_v41_identity() {
        let cfg = model_cfg();
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(
            (cfg.num_experts, cfg.top_k, cfg.moe_intermediate_size),
            (384, 6, 2304)
        );
        assert_eq!(
            (cfg.q_lora_rank, cfg.index_num_heads, cfg.index_topk),
            (1280, 32, 512)
        );
        assert_eq!(cfg.compress_ratios.len(), 40);
        assert_eq!(cfg.engram_hash_heads, 24);
        assert_eq!(cfg.engram_layer_ids, [1, 14]);
    }

    #[test]
    fn config_drift_is_rejected() {
        for (field, value) in [
            ("hidden_size", serde_json::json!(4096)),
            ("num_hidden_layers", serde_json::json!(43)),
            ("n_routed_experts", serde_json::json!(256)),
            ("index_n_heads", serde_json::json!(64)),
            ("num_hash_layers", serde_json::json!(3)),
            ("kv_source_layer_ids", serde_json::json!([2, 8, 14])),
            ("index_source_layer_ids", serde_json::json!([2, 8, 14, 20])),
            ("candidate_source_layer_id", serde_json::json!(24)),
            ("engram_layer_ids", serde_json::json!([1])),
            ("engram_n_heads", serde_json::json!(4)),
        ] {
            let mut json = raw_json();
            json[field] = value;
            let raw: JsonDeepseekV41Config = serde_json::from_value(json).unwrap();
            assert!(
                DeepseekV41ModelCfg::from_raw(raw).is_err(),
                "{field} drift must be rejected"
            );
        }
        let mut json = raw_json();
        json["compress_ratios"][5] = serde_json::json!(1);
        let raw: JsonDeepseekV41Config = serde_json::from_value(json).unwrap();
        assert!(DeepseekV41ModelCfg::from_raw(raw).is_err());
        let mut truncated = spec();
        truncated.num_layers = Some(4);
        assert!(DeepseekV41ModelCfg::from_json(Path::new(CONFIG), &truncated).is_err());
    }

    /// Layers whose attention entry is the Engram's non-fused pre.
    const ENGRAM_LAYERS: [u32; 2] = [1, 14];
    /// Layers that own a compressor and the compressed KV cache.
    const KV_SOURCE_LAYERS: [u32; 4] = [2, 8, 14, 20];
    /// Layers that score the indexer. The first four own their index K cache;
    /// 24/28/32/36 share layer 20's.
    const INDEX_SOURCE_LAYERS: [u32; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
    const CANDIDATE_WRITER_LAYER: u32 = 20;

    /// The DeepSeek-V4.1-Flash checkpoint's 40-layer schedule: layers 0-1 ratio 0,
    /// 2-19 ratio 2, 20-39 ratio 1.
    fn production_layer(layer: u32) -> DeepseekV41AttentionLayer {
        assert!(
            layer < 40,
            "DeepSeek-V4.1-Flash has 40 body layers, got {layer}"
        );
        let kv_source = KV_SOURCE_LAYERS.contains(&layer);
        let index_source = INDEX_SOURCE_LAYERS.contains(&layer);
        DeepseekV41AttentionLayer {
            entry: if layer == 0 {
                DeepseekV41AttentionEntry::Layer0Pre
            } else if ENGRAM_LAYERS.contains(&layer) {
                DeepseekV41AttentionEntry::AfterEngram
            } else {
                DeepseekV41AttentionEntry::FusedPostPre
            },
            compress_ratio: match layer {
                0..=1 => 0,
                2..=19 => 2,
                _ => 1,
            },
            kv_source,
            index: match (index_source, kv_source) {
                (false, _) => DeepseekV41IndexRole::None,
                (true, true) => DeepseekV41IndexRole::Owner,
                (true, false) => DeepseekV41IndexRole::NonOwner,
            },
            candidate: if layer == CANDIDATE_WRITER_LAYER {
                DeepseekV41CandidateRole::Writer
            } else if index_source && !kv_source {
                DeepseekV41CandidateRole::Consumer
            } else {
                DeepseekV41CandidateRole::None
            },
        }
    }

    #[test]
    fn production_schedule_matches_the_checkpoint_layer_types() {
        let ratio: Vec<u32> = (0..40)
            .map(|l| production_layer(l).compress_ratio)
            .collect();
        assert_eq!(ratio.iter().filter(|&&r| r == 0).count(), 2);
        assert_eq!(ratio.iter().filter(|&&r| r == 2).count(), 18);
        assert_eq!(ratio.iter().filter(|&&r| r == 1).count(), 20);
        assert_eq!(
            production_layer(0).entry,
            DeepseekV41AttentionEntry::Layer0Pre
        );
        assert_eq!(
            production_layer(14).entry,
            DeepseekV41AttentionEntry::AfterEngram
        );
        assert_eq!(production_layer(14).index, DeepseekV41IndexRole::Owner);
        assert_eq!(
            production_layer(20).candidate,
            DeepseekV41CandidateRole::Writer
        );
        assert_eq!(production_layer(28).index, DeepseekV41IndexRole::NonOwner);
        assert_eq!(
            production_layer(28).candidate,
            DeepseekV41CandidateRole::Consumer
        );
        assert_eq!(production_layer(21).index, DeepseekV41IndexRole::None);
    }

    #[test]
    fn config_layer_kinds_match_the_worklet_production_schedule() {
        let cfg = model_cfg();
        for layer in 0..40 {
            let kind = cfg.layer_kind(layer);
            assert_eq!(kind.attention, production_layer(layer), "layer {layer}");
            assert_eq!(kind.engram, [1, 14].contains(&layer), "layer {layer}");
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
    fn kv_cache_layout_reproduces_vllms_packed_groups() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let layout = kv_cache_layout(&model_cfg(), 4, 0);
        let part = |name: &str| {
            layout
                .parts
                .iter()
                .find(|part| part.name == name)
                .unwrap()
                .clone()
        };
        let padded = |name: &str| part(name).overhead.padded_bytes_per_entry.unwrap();
        // vLLM block of 128 tokens: 3 x (18432 + 8704) + (36864 + 16896)
        // = 135168 B per rank packs the groups; the MXFP8 stride alignment
        // lcm(528, 288, 512) = 50688 B rounds the block to 152064 B
        // (1188 B/token), replicated on 4 ranks.
        let (anchor, stride) = (135_168, 152_064);
        assert_eq!(layout.engine.fixed_device_bytes, 4 * stride);
        assert_eq!(
            padded("c2_kv") / 2 + padded("c2_indexer") / 2 + padded("c1_kv") + padded("c1_indexer"),
            4 * stride / 128
        );
        // Five SWA groups of eight layers (by the unaligned anchor), each
        // paying the aligned stride per 32-token block.
        assert_eq!(anchor / (32 * 528), 8);
        assert_eq!(padded("swa"), 4 * 5 * stride / 32);
        assert_eq!(part("swa").bytes_per_entry, 4 * 40 * 528);
        // Three compressor rings of 32 KiB share one block per request.
        assert_eq!(
            (
                part("compressor_ring").bytes_per_entry,
                padded("compressor_ring")
            ),
            (4 * 3 * 32_768, 4 * stride)
        );
        assert!(!part("swa").prefix_reusable && !part("compressor_ring").prefix_reusable);

        // The DSpark drafter's three SWA layers make 43: six SWA groups.
        let dspark = kv_cache_layout(&model_cfg(), 4, 3);
        let dspark_swa = dspark
            .parts
            .iter()
            .find(|part| part.name == "swa")
            .unwrap()
            .clone();
        assert_eq!(dspark_swa.bytes_per_entry, 4 * 43 * 528);
        assert_eq!(
            dspark_swa.overhead.padded_bytes_per_entry.unwrap(),
            4 * 6 * stride / 32
        );
        // TP4 + DSpark capture (fork 5629b26146, 1017 checkpoint): 566,723
        // blocks (80.26 GiB) per rank logged "GPU KV cache size: 40,746,855
        // tokens, Maximum concurrency for 131,072 tokens per request: 310.87x".
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&dspark, options, 4 * 566_723 * stride).unwrap();
        let concurrency = accounting.concurrency_at(131_072);
        assert!(
            (concurrency / 310.87 - 1.0).abs() < 0.005,
            "{concurrency} vs 310.87"
        );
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
            MAX_NUM_SEQS,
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
        let replay = BoundedReplay::from_model(&model_cfg()).unwrap();
        assert!(replay.is_late(&[19, 20]).is_err());
        assert_eq!(replay.is_late(&[20, 39]).ok(), Some(true));
        assert_eq!(replay.is_late(&[1, 19]).ok(), Some(false));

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
