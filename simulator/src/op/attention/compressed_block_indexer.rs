//! Compressed-key multi-head block indexer: one layer's block selection for
//! block-sparse attention whose index keys are pooled `compress_ratio`:1 and
//! whose candidates are fixed-size token blocks (MiniMax-M4 MSA2 Index Branch,
//! tech report §2.1 eq. 3-5, §3.1 "KV block size").
//!
//! Per step, after the index projections (priced by the caller as GEMMs):
//!
//! | leaf | kernel kind / backend | rows | what it stands for |
//! |---|---|---|---|
//! | `q_quant` | `fused_norm_rope_cast` / `tilelang` (`quantized`, MXFP4) | prefill + decode rows | per-head norm, partial RoPE, FP4 block-scaled index q |
//! | `k_compress` | `compress_state_prefill` / `tilelang` | prefill rows | the learned-query softmax pooling of every `compress_ratio` keys (eq. 4) + partial-window state |
//! | `k_compress_decode` | `elementwise` placeholder, two launches | decode rows | the decode compressor's state update (as DeepInfer's V4.1 decode compressor is priced) |
//! | `k_store` | `fused_norm_rope_cast` / `tilelang` (`cache`, MXFP4) | compressed keys completed this step | norm, partial RoPE, FP4 quant and paged index-cache write |
//! | `logits` | `mqa_logits_prefill_chunk` / `deepgemm_sm100` | prefill rows, per chunk | FP4 MQA logits of every row against its compressed keys |
//! | `block_max` | `candidate_block_max` / `tilelang` | prefill rows, per chunk | max over each block's `select_block_size / compress_ratio` keys; the last valid (local) block forced in |
//! | `block_topk` | `deep_select_topk` / `deep_select` | prefill rows, per chunk | top-`select_topk_blocks` blocks of each row |
//! | `prefill_fused` | `fused_block_indexer_prefill` / `persistent_tiles` | one causal request piece | prices the complete exact paged selection as an alternative to the three packed-chunk leaves |
//! | `decode_stream` | `fused_block_indexer_decode` / `persistent_tiles` | decode requests | persistent scoring and compact-rank selection, with a request grid through 2048 |
//! | `decode_metadata` | `paged_mqa_logits_metadata` | decode requests (once per step) | DeepGEMM's paged schedule, built by one layer per step |
//! | `decode_logits` | `dsa_paged_mqa_logits_decode` / `deepgemm_fp4` | decode requests x `next_n` | paged FP4 logits |
//! | `decode_block_max` | `candidate_block_max` | decode rows | as `block_max` |
//! | `decode_topk` | `deep_select_topk` | decode rows | as `block_topk` |
//!
//! For supported geometry, `decode_fused` prices the complete selection using
//! MXFP4 dots, the exact head and block maxima, and deterministic FP16 top-k.
//! The faster of this leaf and the three decode chain leaves wins at each input.
//!
//! Proxies in the unfused path (each an epilogue or ordering difference over the same
//! data movement and GEMM work):
//!
//! - The logits kernels reduce heads as DSA does (`Σ_h w_h · ReLU(q_h · k)`);
//!   MSA2 takes `max_h q_h · k / sqrt(d)`. Same FP4 GEMM, same bf16 logits row.
//! - The report's FP16 selection scores packed with 16-bit block ids are bf16
//!   rows here: the same 2 bytes per candidate into the same DeepSelect top-k.
//! - MSA2 normalizes and rotates every index key before pooling; DeepInfer's
//!   index-key path (which the two key leaves are) pools first and then
//!   normalizes, rotates, quantizes and stores the pooled key. The pooling
//!   kernel also reads fp32 per-element scores where MSA2 has one scalar weight
//!   per key (`q_hat · k`). Both stay small, memory-bound launches.
//! - The pooling launch runs at ratio 2 for wider windows (DeepInfer's TileLang
//!   compressor asserts ratio 1 or 2): the same per-row read and state store,
//!   twice the (small) pooled-row write.
//! - The first block (always selected by MSA2) is not forced: one more score
//!   write per row.
//!
//! Not priced here: the conversion of selected block ids to cache pages. With
//! 16-token pages equal to the selection block, the attention kernel reads
//! `block_table[block]` itself (the attention op's concern).
//!
//! Coordinates follow [`super::deepseek_v41_deepinfer_indexer`] (whose chunk
//! plan, mean-window chunk pricing and decode collapse this op reuses): a row
//! with context `x` (own token included) scores `floor(x / ratio)` compressed
//! keys and `ceil(keys / keys_per_block)` candidate blocks.

use std::sync::Arc;

use crate::common::gpu::compute_capability;
use crate::op::attention::byte_rate_placeholder_shape;
use crate::op::attention::deepseek_v41_deepinfer_indexer::{chunk_plan, chunk_rows, ChunkWork};
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    CandidateBlockMaxKernel, CandidateBlockMaxKernelConfig, CandidateBlockMaxKernelInput,
    CompressStatePrefillKernel, CompressStatePrefillKernelConfig, CompressStatePrefillKernelInput,
    DeepSelectTopkKernel, DeepSelectTopkKernelConfig, DeepSelectTopkKernelInput,
    DsaPagedMqaLogitsDecodeKernel, DsaPagedMqaLogitsDecodeKernelConfig,
    DsaPagedMqaLogitsDecodeKernelInput, ElementwiseKernel, ElementwiseKernelConfig,
    ElementwiseKernelInput, FusedBlockIndexerDecodeKernel, FusedBlockIndexerDecodeKernelConfig,
    FusedBlockIndexerDecodeKernelInput, FusedBlockIndexerPrefillKernel,
    FusedBlockIndexerPrefillKernelConfig, FusedBlockIndexerPrefillKernelInput,
    FusedNormRopeCastKernel, FusedNormRopeCastKernelConfig, FusedNormRopeCastKernelInput,
    MqaLogitsPrefillChunkKernel, MqaLogitsPrefillChunkKernelConfig,
    MqaLogitsPrefillChunkKernelInput, PagedMqaLogitsMetadataKernel,
    PagedMqaLogitsMetadataKernelConfig, PagedMqaLogitsMetadataKernelInput,
    QkNormRopeFp8KvWriteKernelConfig,
};
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, CoverageFlags, Dim, Evaluator, LeafMetrics,
    PerfApiBridge, Probe, SlotInput,
};

/// The widest window DeepInfer's prefill compressor (`compress_state_prefill`)
/// takes (`compress_and_update_state_prefill_tl` asserts 1 or 2).
const MAX_COMPRESSOR_RATIO: u32 = 2;
/// The DeepGEMM SM100 paged logits kernel's page sizes, in index keys.
const PAGED_LOGITS_PAGE_KEYS: [u32; 3] = [32, 64, 128];

/// One layer's indexer geometry and backends. All dims are per rank: the
/// caller replicates the indexer (TP attention) or gives it the rank's own
/// requests (DP attention).
#[derive(Clone, Debug)]
pub struct CompressedBlockIndexerOpConfig {
    pub gpu_name: String,
    /// Index query heads (16) and the width of each head and key (128).
    pub num_heads: u32,
    pub head_dim: u32,
    /// Elements of each index head RoPE rotates (64).
    pub rope_dim: u32,
    /// Index keys pooled into one compressed key (4).
    pub compress_ratio: u32,
    /// Tokens per selection block (16) and blocks kept per row (128).
    pub select_block_size: u32,
    pub select_topk_blocks: u32,
    /// Compressed keys per index-cache page: a DeepGEMM paged page (32/64/128).
    pub index_page_keys: u32,
    /// Query rows per decode request: 1, or the speculative verify width.
    pub decode_next_n: u32,
    /// This layer builds the step's decode schedule (one layer per step: every
    /// layer has the same compressed-key counts).
    pub paged_metadata: bool,
    /// Longest context and the most rows one step puts on the rank.
    pub max_model_len: u32,
    pub max_tokens_per_rank: u32,
    /// `fused_norm_rope_cast` / `compress_state_prefill` (`tilelang`).
    pub kv_backends: Vec<&'static str>,
    /// `mqa_logits_prefill_chunk` and `paged_mqa_logits_metadata` (`deepgemm_sm100`).
    pub logits_backends: Vec<&'static str>,
    /// `dsa_paged_mqa_logits_decode` (`deepgemm_fp4`).
    pub decode_logits_backends: Vec<&'static str>,
    /// `candidate_block_max` (`tilelang`).
    pub block_max_backends: Vec<&'static str>,
    /// `deep_select_topk` (`deep_select`).
    pub topk_backends: Vec<&'static str>,
    /// The decode compressor placeholder (`elementwise`, e.g. `triton`).
    pub elementwise_backends: Vec<&'static str>,
}

/// One step's rows on the rank.
#[derive(Clone, Debug, Default)]
pub struct CompressedBlockIndexerOpInput {
    /// `(query_len, context_len)` per prefill request, context including the query.
    pub prefill_query_context_pairs: Vec<(u32, u32)>,
    /// Resident KV before each live decode row, in request order.
    pub decode_kv_lens: Vec<u32>,
    /// Decode rows the launches cover: a graph's padded rows, else the live rows.
    pub decode_rows: u32,
}

/// The sub-kernel configs [`CompressedBlockIndexerOpConfig`] expands into.
#[derive(Clone, Debug)]
pub struct CompressedBlockIndexerOpResolved {
    pub compress_ratio: u32,
    /// Compressed keys per selection block.
    pub keys_per_block: u32,
    pub decode_next_n: u32,
    pub chunk_rows: u32,
    pub q_quant: FusedNormRopeCastKernelConfig,
    pub k_compress: CompressStatePrefillKernelConfig,
    pub k_compress_decode: ElementwiseKernelConfig,
    pub k_store: FusedNormRopeCastKernelConfig,
    pub logits: MqaLogitsPrefillChunkKernelConfig,
    pub block_max: CandidateBlockMaxKernelConfig,
    pub block_topk: DeepSelectTopkKernelConfig,
    pub prefill_fused: Option<FusedBlockIndexerPrefillKernelConfig>,
    pub decode_metadata: Option<PagedMqaLogitsMetadataKernelConfig>,
    pub decode_logits: DsaPagedMqaLogitsDecodeKernelConfig,
    pub decode_fused: Option<FusedBlockIndexerDecodeKernelConfig>,
}

pub struct CompressedBlockIndexerOp {
    pub name: String,
    pub q_quant: Arc<FusedNormRopeCastKernel>,
    pub k_compress: Arc<CompressStatePrefillKernel>,
    pub k_compress_decode: Arc<ElementwiseKernel>,
    pub k_store: Arc<FusedNormRopeCastKernel>,
    pub logits: Arc<MqaLogitsPrefillChunkKernel>,
    pub block_max: Arc<CandidateBlockMaxKernel>,
    pub block_topk: Arc<DeepSelectTopkKernel>,
    pub prefill_fused: Option<Arc<FusedBlockIndexerPrefillKernel>>,
    pub decode_metadata: Option<Arc<PagedMqaLogitsMetadataKernel>>,
    pub decode_logits: Arc<DsaPagedMqaLogitsDecodeKernel>,
    pub decode_fused: Option<Arc<FusedBlockIndexerDecodeKernel>>,
    pub decode_stream: Option<Arc<FusedBlockIndexerDecodeKernel>>,
    pub decode_block_max: Arc<CandidateBlockMaxKernel>,
    pub decode_topk: Arc<DeepSelectTopkKernel>,
    resolved: CompressedBlockIndexerOpResolved,
}

impl CompressedBlockIndexerOp {
    pub fn resolve(cfg: &CompressedBlockIndexerOpConfig) -> CompressedBlockIndexerOpResolved {
        let ratio = cfg.compress_ratio;
        assert!(ratio >= 1, "compress_ratio must be positive");
        assert_eq!(
            cfg.select_block_size % ratio,
            0,
            "a selection block must hold whole compressed keys"
        );
        let keys_per_block = cfg.select_block_size / ratio;
        assert!(
            cfg.decode_next_n > 0,
            "decode rows per request must be positive"
        );
        assert!(
            PAGED_LOGITS_PAGE_KEYS.contains(&cfg.index_page_keys),
            "index_page_keys must be one of {PAGED_LOGITS_PAGE_KEYS:?}, got {}",
            cfg.index_page_keys
        );
        let max_keys = cfg.max_model_len / ratio;
        let gpu = cfg.gpu_name.clone();
        let rows = cfg.max_tokens_per_rank;
        let fp4 = DType::Mxfp4E2m1;
        let paged_selection = matches!(compute_capability(&gpu), Some((10, 0 | 3)))
            && (
                cfg.num_heads,
                cfg.head_dim,
                ratio,
                cfg.select_block_size,
                cfg.index_page_keys,
                cfg.select_topk_blocks,
            ) == (16, 128, 4, 16, 64, 128)
            && cfg.max_model_len <= 1 << 20;
        let fused = |heads: u32, output: &str, block: u32| FusedNormRopeCastKernelConfig {
            backends: cfg.kv_backends.clone(),
            gpu_name: gpu.clone(),
            num_heads: heads,
            head_dim: cfg.head_dim,
            rope_dim: cfg.rope_dim,
            norm: true,
            cast_format: "mxfp4".to_string(),
            output: output.to_string(),
            block_size: block,
            dtype: DType::Bf16,
            max_tokens_per_rank: rows,
        };
        // A decode row reads its key and the fp32 window state and writes the
        // state back (DeepInfer's V4.1 decode compressor placeholder shape).
        let (state_in, state_out) =
            byte_rate_placeholder_shape(2 * cfg.head_dim * 4, 2 * cfg.head_dim * 4);
        CompressedBlockIndexerOpResolved {
            compress_ratio: ratio,
            keys_per_block,
            decode_next_n: cfg.decode_next_n,
            chunk_rows: chunk_rows(max_keys.max(1)),
            q_quant: fused(cfg.num_heads, "quantized", 0),
            k_compress: CompressStatePrefillKernelConfig {
                backends: cfg.kv_backends.clone(),
                gpu_name: gpu.clone(),
                head_dim: cfg.head_dim,
                // DeepInfer's TileLang compressor asserts ratio 1 or 2. Past 2 the
                // ratio-2 launch is the proxy: the same fp32 read of every row
                // and state store; it writes 2x the pooled rows (bf16, small).
                compress_ratio: ratio.min(MAX_COMPRESSOR_RATIO),
                // The open window plus the tokens a rejected verify rolls back.
                state_size: ratio + cfg.decode_next_n - 1,
                max_tokens_per_rank: rows,
            },
            k_compress_decode: ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: gpu.clone(),
                input_bytes_per_token: state_in.into(),
                output_bytes_per_token: state_out.into(),
            },
            k_store: fused(1, "cache", cfg.index_page_keys),
            logits: MqaLogitsPrefillChunkKernelConfig {
                backends: cfg.logits_backends.clone(),
                gpu_name: gpu.clone(),
                compress_ratio: ratio,
                num_heads: Dim::from(cfg.num_heads),
                head_dim: Dim::from(cfg.head_dim),
                dtype: fp4,
                max_context_len: cfg.max_model_len,
            },
            block_max: CandidateBlockMaxKernelConfig {
                backends: cfg.block_max_backends.clone(),
                gpu_name: gpu.clone(),
                compress_ratio: ratio,
                block_size: keys_per_block,
                dtype: DType::Bf16,
                max_context_len: cfg.max_model_len,
            },
            block_topk: DeepSelectTopkKernelConfig {
                backends: cfg.topk_backends.clone(),
                gpu_name: gpu.clone(),
                top_k: cfg.select_topk_blocks,
                dtype: DType::Bf16,
                max_row_len: cfg.max_model_len.div_ceil(cfg.select_block_size),
            },
            decode_metadata: cfg
                .paged_metadata
                .then(|| PagedMqaLogitsMetadataKernelConfig {
                    backends: cfg.logits_backends.clone(),
                    gpu_name: gpu.clone(),
                    next_n: cfg.decode_next_n,
                    block_size: cfg.index_page_keys,
                }),
            prefill_fused: paged_selection.then(|| FusedBlockIndexerPrefillKernelConfig {
                backends: vec!["persistent_tiles"],
                gpu_name: gpu.clone(),
                num_heads: cfg.num_heads,
                head_dim: cfg.head_dim,
                compress_ratio: ratio,
                block_size: cfg.select_block_size,
                page_size: cfg.index_page_keys,
                top_k: cfg.select_topk_blocks,
                dtype: fp4,
                max_context_len: cfg.max_model_len,
            }),
            decode_fused: (paged_selection && (1..=9).contains(&cfg.decode_next_n)).then(|| {
                FusedBlockIndexerDecodeKernelConfig {
                    backends: vec!["split_context", "cooperative_grid"],
                    gpu_name: gpu.clone(),
                    next_n: cfg.decode_next_n,
                    max_batch_size: 512,
                    num_heads: cfg.num_heads,
                    head_dim: cfg.head_dim,
                    compress_ratio: ratio,
                    block_size: cfg.select_block_size,
                    page_size: cfg.index_page_keys,
                    top_k: cfg.select_topk_blocks,
                    dtype: fp4,
                    max_context_len: cfg.max_model_len,
                }
            }),
            decode_logits: DsaPagedMqaLogitsDecodeKernelConfig {
                backends: cfg.decode_logits_backends.clone(),
                gpu_name: gpu.clone(),
                next_n: cfg.decode_next_n,
                max_model_len: max_keys.max(1).into(),
                num_heads: Dim::from(cfg.num_heads),
                head_dim: Dim::from(cfg.head_dim),
                block_size: cfg.index_page_keys,
                q_dtype: fp4,
                cache_dtype: fp4,
                scale_dtype: fp4,
                weight_dtype: DType::Bf16,
                output_dtype: DType::Bf16,
                context_mode: "uniform".to_string(),
                page_mapping: "unique_scattered".to_string(),
                cache_format: "page_planar_fp4_ue8m0_scale".to_string(),
                clean_logits: false,
            },
        }
    }

    pub fn build(
        name: String,
        resolved: CompressedBlockIndexerOpResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let slot = |suffix: &str| format!("{name}.{suffix}");
        let r = &resolved;
        Ok(Self {
            q_quant: Arc::new(FusedNormRopeCastKernel::build(
                slot("q_quant"),
                r.q_quant.clone(),
                bridge,
            )?),
            k_compress: Arc::new(CompressStatePrefillKernel::build(
                slot("k_compress"),
                r.k_compress.clone(),
                bridge,
            )?),
            k_compress_decode: Arc::new(ElementwiseKernel::build(
                slot("k_compress_decode"),
                r.k_compress_decode.clone(),
                bridge,
            )?),
            k_store: Arc::new(FusedNormRopeCastKernel::build(
                slot("k_store"),
                r.k_store.clone(),
                bridge,
            )?),
            logits: Arc::new(MqaLogitsPrefillChunkKernel::build(
                slot("logits"),
                r.logits.clone(),
                bridge,
            )?),
            block_max: Arc::new(CandidateBlockMaxKernel::build(
                slot("block_max"),
                r.block_max.clone(),
                bridge,
            )?),
            block_topk: Arc::new(DeepSelectTopkKernel::build(
                slot("block_topk"),
                r.block_topk.clone(),
                bridge,
            )?),
            decode_metadata: r
                .decode_metadata
                .clone()
                .map(|c| PagedMqaLogitsMetadataKernel::build(slot("decode_metadata"), c, bridge))
                .transpose()?
                .map(Arc::new),
            prefill_fused: optional_profile(r.prefill_fused.as_ref().map(|cfg| {
                FusedBlockIndexerPrefillKernel::build(slot("prefill_fused"), cfg.clone(), bridge)
            }))?,
            decode_fused: optional_profile(r.decode_fused.as_ref().map(|cfg| {
                FusedBlockIndexerDecodeKernel::build(slot("decode_fused"), cfg.clone(), bridge)
            }))?,
            decode_stream: optional_profile(r.decode_fused.as_ref().map(|cfg| {
                let mut cfg = cfg.clone();
                cfg.backends = vec!["persistent_tiles"];
                cfg.max_batch_size = 2048;
                FusedBlockIndexerDecodeKernel::build(slot("decode_stream"), cfg, bridge)
            }))?,
            decode_logits: Arc::new(DsaPagedMqaLogitsDecodeKernel::build(
                slot("decode_logits"),
                r.decode_logits.clone(),
                bridge,
            )?),
            decode_block_max: Arc::new(CandidateBlockMaxKernel::build(
                slot("decode_block_max"),
                r.block_max.clone(),
                bridge,
            )?),
            decode_topk: Arc::new(DeepSelectTopkKernel::build(
                slot("decode_topk"),
                r.block_topk.clone(),
                bridge,
            )?),
            resolved,
            name,
        })
    }

    pub fn resolved(&self) -> &CompressedBlockIndexerOpResolved {
        &self.resolved
    }

    pub(crate) fn compile_write(&self, b: &mut CostTreeBuilder) -> Vec<CostNode> {
        let name = &self.name;
        vec![
            leaf(b, name, "q_quant", &*self.q_quant),
            leaf(b, name, "k_compress", &*self.k_compress),
            // `compress_and_update_state_decode`: two launches.
            CostNode::Scale {
                n: 2,
                child: Box::new(leaf(b, name, "k_compress_decode", &*self.k_compress_decode)),
            },
            leaf(b, name, "k_store", &*self.k_store),
        ]
    }

    pub(crate) fn compile_prefill_search(&self, b: &mut CostTreeBuilder) -> Vec<CostNode> {
        let name = &self.name;
        let mut leaves = vec![
            leaf(b, name, "logits", &*self.logits),
            leaf(b, name, "block_max", &*self.block_max),
            leaf(b, name, "block_topk", &*self.block_topk),
        ];
        if let Some(k) = &self.prefill_fused {
            leaves.push(leaf(b, name, "prefill_fused", &**k));
        }
        leaves
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let name = &self.name;
        let mut leaves = self.compile_write(b);
        leaves.extend(self.compile_prefill_search(b));
        if let Some(k) = &self.decode_metadata {
            leaves.push(leaf(b, name, "decode_metadata", &**k));
        }
        leaves.push(leaf(b, name, "decode_logits", &*self.decode_logits));
        leaves.push(leaf(b, name, "decode_block_max", &*self.decode_block_max));
        leaves.push(leaf(b, name, "decode_topk", &*self.decode_topk));
        if let Some(k) = &self.decode_fused {
            leaves.push(leaf(b, name, "decode_fused", &**k));
        }
        if let Some(k) = &self.decode_stream {
            leaves.push(leaf(b, name, "decode_stream", &**k));
        }
        CostNode::Sum(leaves)
    }

    /// Fills the leaves in [`Self::compile`] order; a leaf with no rows is zero.
    pub(crate) fn eval_write(&self, input: &CompressedBlockIndexerOpInput, ev: &mut Evaluator) {
        self.eval_write_split(input, input, ev);
    }

    /// The write leaves when the caller splits query rows across ranks: the
    /// index q is quantized for this rank's `query` rows only, while the
    /// compressor and the index-cache store run over every new token of
    /// `keys` (each rank keeps the whole compressed index cache).
    pub(crate) fn eval_write_split(
        &self,
        query: &CompressedBlockIndexerOpInput,
        keys: &CompressedBlockIndexerOpInput,
        ev: &mut Evaluator,
    ) {
        let r = &self.resolved;
        let rows = |input: &CompressedBlockIndexerOpInput| {
            let prefill: u32 = input.prefill_query_context_pairs.iter().map(|&(q, _)| q).sum();
            (prefill, decode_work(input, r).map_or(0, |w| w.rows))
        };
        let (query_prefill, query_decode) = rows(query);
        let (key_prefill, key_decode) = rows(keys);
        let tokens = |num_tokens| FusedNormRopeCastKernelInput { num_tokens };
        push_or_zero(ev, &*self.q_quant, tokens(query_prefill + query_decode));
        push_or_zero(
            ev,
            &*self.k_compress,
            CompressStatePrefillKernelInput {
                num_tokens: key_prefill,
            },
        );
        push_or_zero(
            ev,
            &*self.k_compress_decode,
            ElementwiseKernelInput {
                num_tokens: key_decode,
            },
        );
        push_or_zero(
            ev,
            &*self.k_store,
            tokens(stored_keys(keys, r.compress_ratio)),
        );
    }

    pub(crate) fn eval_prefill_search(&self, input: &CompressedBlockIndexerOpInput, ev: &mut Evaluator) {
        let r = &self.resolved;
        let pairs = &input.prefill_query_context_pairs;
        // The incumbent packs a whole chunk. The persistent prefill invocation
        // shares its keys within one request, so price one call per request piece.
        let mut totals = [LeafMetrics::ZERO; 4];
        let empty = ChunkWork {
            rows: 0,
            context: 0,
            row_len: 0,
        };
        let mut logged = [empty; 4];
        for pieces in chunk_plan(pairs, r.chunk_rows) {
            let c = ChunkWork::new(&pieces, r.compress_ratio, 0);
            let chain = [
                self.logits.eval(&MqaLogitsPrefillChunkKernelInput {
                    num_queries: c.rows,
                    context_len: c.context,
                }),
                self.block_max.eval(&CandidateBlockMaxKernelInput {
                    num_queries: c.rows,
                    context_len: c.context,
                }),
                self.block_topk.eval(&DeepSelectTopkKernelInput {
                    num_rows: c.rows,
                    row_len: c.row_len.div_ceil(r.keys_per_block).max(1),
                }),
            ];
            if let Some(k) = &self.prefill_fused {
                let mut fused = LeafMetrics::ZERO;
                for &(rows, context) in &pieces {
                    fused.add_fanin(k.eval(&FusedBlockIndexerPrefillKernelInput {
                        num_queries: rows,
                        context_len: context,
                    }));
                }
                if faster(fused, &chain) {
                    totals[3].add_fanin(fused);
                    if logged[3].rows == 0 {
                        logged[3] = ChunkWork {
                            rows: pieces[0].0,
                            context: pieces[0].1,
                            row_len: 0,
                        };
                    }
                    continue;
                }
            }
            for (i, m) in chain.into_iter().enumerate() {
                totals[i].add_fanin(m);
                if logged[i].rows == 0 {
                    logged[i] = c;
                }
            }
        }
        ev.push(totals[0], || {
            MqaLogitsPrefillChunkKernelInput {
                num_queries: logged[0].rows,
                context_len: logged[0].context,
            }
            .into()
        });
        ev.push(totals[1], || {
            CandidateBlockMaxKernelInput {
                num_queries: logged[1].rows,
                context_len: logged[1].context,
            }
            .into()
        });
        ev.push(totals[2], || {
            DeepSelectTopkKernelInput {
                num_rows: logged[2].rows,
                row_len: logged[2].row_len.div_ceil(r.keys_per_block).max(1),
            }
            .into()
        });
        if self.prefill_fused.is_some() {
            ev.push(totals[3], || {
                FusedBlockIndexerPrefillKernelInput {
                    num_queries: logged[3].rows,
                    context_len: logged[3].context,
                }
                .into()
            });
        }
    }

    /// The step's decode work and the chosen path: the unfused chain's three
    /// leaves, the fused/stream leaves, and whether the chain (with its
    /// paged-logits schedule) runs.
    fn decode_choice(&self, input: &CompressedBlockIndexerOpInput) -> DecodeChoice {
        let decode = decode_work(input, &self.resolved);
        let w = decode.unwrap_or(DecodeWork::EMPTY);
        let live = decode.is_some();
        let logits = DsaPagedMqaLogitsDecodeKernelInput {
            batch_size: w.requests,
            context_len: w.keys,
        };
        let block_max = CandidateBlockMaxKernelInput {
            num_queries: w.rows,
            context_len: w.context,
        };
        let topk = DeepSelectTopkKernelInput {
            num_rows: w.rows,
            row_len: w.blocks,
        };
        let fused_input = FusedBlockIndexerDecodeKernelInput {
            batch_size: w.requests,
            context_len: w.final_context,
        };
        let mut chain = if live {
            [
                self.decode_logits.eval(&logits),
                self.decode_block_max.eval(&block_max),
                self.decode_topk.eval(&topk),
            ]
        } else {
            [LeafMetrics::ZERO; 3]
        };
        let mut selected = [LeafMetrics::ZERO; 2];
        let mut use_chain = live;
        if live {
            let mut best = None;
            for (i, kernel) in [&self.decode_fused, &self.decode_stream]
                .into_iter()
                .enumerate()
            {
                if let Some(k) = kernel {
                    let time = k.eval(&fused_input);
                    if faster(time, &chain)
                        && best.is_none_or(|(_, prior): (_, LeafMetrics)| {
                            time.m.time_ms < prior.m.time_ms
                        })
                    {
                        best = Some((i, time));
                    }
                }
            }
            if let Some((which, value)) = best {
                selected[which] = value;
                chain = [LeafMetrics::ZERO; 3];
                use_chain = false;
            }
        }
        DecodeChoice {
            w,
            logits,
            block_max,
            topk,
            fused_input,
            chain,
            selected,
            use_chain,
        }
    }

    /// The once-per-step paged-logits schedule (`decode_metadata`) alone, for a
    /// layer that builds the step's schedule while its other indexer leaves are
    /// priced under another layer's locations (a later PP stage's first layer).
    /// `None` when this indexer does not build the schedule.
    pub fn compile_decode_metadata(&self, b: &mut CostTreeBuilder) -> Option<CostNode> {
        self.decode_metadata
            .as_ref()
            .map(|k| leaf(b, &self.name, "decode_metadata", &**k))
    }

    /// Fills [`Self::compile_decode_metadata`]'s leaf exactly as [`Self::eval`]
    /// prices it: only when the step's decode rows take the unfused chain.
    pub fn eval_decode_metadata(&self, input: &CompressedBlockIndexerOpInput, ev: &mut Evaluator) {
        let c = self.decode_choice(input);
        self.push_decode_metadata(c.w, c.use_chain, ev);
    }

    fn push_decode_metadata(&self, w: DecodeWork, use_chain: bool, ev: &mut Evaluator) {
        if let Some(k) = &self.decode_metadata {
            push_if(
                ev,
                &**k,
                PagedMqaLogitsMetadataKernelInput {
                    batch_size: w.requests,
                },
                use_chain,
            );
        }
    }

    pub fn eval(&self, input: &CompressedBlockIndexerOpInput, ev: &mut Evaluator) {
        self.eval_split(input, input, ev);
    }

    /// [`Self::eval`] when the caller splits query rows across ranks: `query`
    /// is this rank's rows (q quant, scoring, top-k), `keys` every new token
    /// (compressor and index-cache store stay full on each rank).
    pub fn eval_split(
        &self,
        query: &CompressedBlockIndexerOpInput,
        keys: &CompressedBlockIndexerOpInput,
        ev: &mut Evaluator,
    ) {
        let input = query;
        self.eval_write_split(query, keys, ev);
        self.eval_prefill_search(input, ev);
        let DecodeChoice {
            w,
            logits,
            block_max,
            topk,
            fused_input,
            chain,
            selected,
            use_chain,
        } = self.decode_choice(input);
        self.push_decode_metadata(w, use_chain, ev);
        ev.push(chain[0], || logits.into());
        ev.push(chain[1], || block_max.into());
        ev.push(chain[2], || topk.into());
        if self.decode_fused.is_some() {
            ev.push(selected[0], || fused_input.clone().into());
        }
        if self.decode_stream.is_some() {
            ev.push(selected[1], || fused_input.into());
        }
    }
}

/// The step's shared-K/V main-branch glue (one launch before the sparse
/// attention): per-head RMSNorm of the rank's query heads and the shared KV
/// vector, RoPE on the leading `rope_dim` elements, FP8 query, FP8 write of
/// the vector into the `page_size`-token paged cache. An atomic
/// `Op<QkNormRopeFp8KvWriteKernel>` at the arch's build site takes this
/// config; its input is the step's rows (`QkNormRopeFp8KvWriteKernelInput`).
pub fn shared_kv_norm_rope_write_config(
    gpu_name: &str,
    backends: Vec<&'static str>,
    q_heads_per_rank: u32,
    head_dim: u32,
    rope_dim: u32,
    page_size: u32,
) -> QkNormRopeFp8KvWriteKernelConfig {
    QkNormRopeFp8KvWriteKernelConfig {
        backends,
        gpu_name: gpu_name.to_string(),
        num_qo_heads: q_heads_per_rank.into(),
        num_kv_heads: 1.into(),
        head_dim: head_dim.into(),
        page_size,
        input_dtype: DType::Bf16,
        kv_dtype: DType::Fp8E4m3,
        rope_dim: Some(rope_dim),
        shared_kv: Some(true),
    }
}

/// Compressed keys the step completes: each prefill request's new tokens close
/// `ctx / r - (ctx - q) / r` windows; a decode row closes one when its position
/// ends a window. (A decode request's verify rows beyond the accepted ones are
/// rolled back with the state, so the live rows are counted.)
fn stored_keys(input: &CompressedBlockIndexerOpInput, ratio: u32) -> u32 {
    let prefill: u32 = input
        .prefill_query_context_pairs
        .iter()
        .map(|&(q, ctx)| ctx / ratio - (ctx - q) / ratio)
        .sum();
    let decode = input
        .decode_kv_lens
        .iter()
        .filter(|&&kv| (kv + 1) % ratio == 0)
        .count() as u32;
    prefill + decode
}

/// One step's decode path (see `CompressedBlockIndexerOp::decode_choice`).
struct DecodeChoice {
    w: DecodeWork,
    logits: DsaPagedMqaLogitsDecodeKernelInput,
    block_max: CandidateBlockMaxKernelInput,
    topk: DeepSelectTopkKernelInput,
    fused_input: FusedBlockIndexerDecodeKernelInput,
    chain: [LeafMetrics; 3],
    selected: [LeafMetrics; 2],
    use_chain: bool,
}

/// One step's decode coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodeWork {
    /// Rows the launches cover.
    rows: u32,
    /// `ceil(rows / next_n)`: the requests the paged logits take.
    requests: u32,
    /// Mean context (tokens, own row included) over the live rows.
    context: u32,
    /// Mean final row context over live verify requests, for the fused launch.
    final_context: u32,
    /// Compressed keys of that context: `max(1, floor(context / ratio))`.
    keys: u32,
    /// Candidate blocks: `ceil(keys / keys_per_block)`.
    blocks: u32,
}

impl DecodeWork {
    const EMPTY: Self = Self {
        rows: 0,
        requests: 0,
        context: 0,
        final_context: 0,
        keys: 0,
        blocks: 0,
    };
}

fn decode_work(
    input: &CompressedBlockIndexerOpInput,
    r: &CompressedBlockIndexerOpResolved,
) -> Option<DecodeWork> {
    let live = input.decode_kv_lens.len() as u64;
    if live == 0 {
        return None;
    }
    let rows = input.decode_rows.max(live as u32);
    let context = input
        .decode_kv_lens
        .iter()
        .map(|&kv| u64::from(kv) + 1)
        .sum::<u64>()
        .div_ceil(live);
    let context = u32::try_from(context).expect("mean decode context fits u32");
    let groups = input.decode_kv_lens.chunks(r.decode_next_n as usize);
    let requests = groups.len() as u64;
    let final_context = groups
        .map(|rows| u64::from(rows[rows.len() - 1]) + 1)
        .sum::<u64>()
        .div_ceil(requests);
    let keys = (context / r.compress_ratio).max(1);
    Some(DecodeWork {
        rows,
        requests: rows.div_ceil(r.decode_next_n),
        context,
        final_context: u32::try_from(final_context).expect("mean final context fits u32"),
        keys,
        blocks: keys.div_ceil(r.keys_per_block),
    })
}

fn leaf<K: Probe>(b: &mut CostTreeBuilder, name: &str, suffix: &str, kernel: &K) -> CostNode {
    b.leaf(
        format!("{name}.{suffix}"),
        kernel.kind(),
        kernel.describe_config(),
    )
}

/// One leaf over a token count; zero (no lookup) without tokens.
fn push_or_zero<K>(ev: &mut Evaluator, kernel: &K, input: K::Input)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput> + TokenCount,
{
    let live = input.tokens() > 0;
    push_if(ev, kernel, input, live);
}

fn push_if<K>(ev: &mut Evaluator, kernel: &K, input: K::Input, live: bool)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = if live {
        kernel.eval(&input)
    } else {
        LeafMetrics::ZERO
    };
    ev.push(metrics, || input.into());
}

/// The row count of a one-axis token input.
trait TokenCount {
    fn tokens(&self) -> u32;
}

impl TokenCount for FusedNormRopeCastKernelInput {
    fn tokens(&self) -> u32 {
        self.num_tokens
    }
}

impl TokenCount for CompressStatePrefillKernelInput {
    fn tokens(&self) -> u32 {
        self.num_tokens
    }
}

impl TokenCount for ElementwiseKernelInput {
    fn tokens(&self) -> u32 {
        self.num_tokens
    }
}

/// A database shipped before any optional backend can still price the incumbent.
fn optional_profile<K>(built: Option<Result<K, BuildError>>) -> Result<Option<Arc<K>>, BuildError> {
    match built.transpose() {
        Ok(kernel) => Ok(kernel.map(Arc::new)),
        Err(BuildError::MissingEntry { .. }) => Ok(None),
        Err(err) => Err(err),
    }
}

fn faster(candidate: LeafMetrics, chain: &[LeafMetrics]) -> bool {
    let missing = |m: &LeafMetrics| m.coverage.contains(CoverageFlags::NO_COVERAGE);
    !missing(&candidate)
        && (chain.iter().any(missing)
            || candidate.m.time_ms < chain.iter().map(|m| m.m.time_ms).sum::<f32>())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> CompressedBlockIndexerOpConfig {
        CompressedBlockIndexerOpConfig {
            gpu_name: "NVIDIA B200".to_string(),
            num_heads: 16,
            head_dim: 128,
            rope_dim: 64,
            compress_ratio: 4,
            select_block_size: 16,
            select_topk_blocks: 128,
            index_page_keys: 64,
            decode_next_n: 9,
            paged_metadata: true,
            max_model_len: 1 << 20,
            max_tokens_per_rank: 16384,
            kv_backends: vec!["tilelang"],
            logits_backends: vec!["deepgemm_sm100"],
            decode_logits_backends: vec!["deepgemm_fp4"],
            block_max_backends: vec!["tilelang"],
            topk_backends: vec!["deep_select"],
            elementwise_backends: vec!["triton"],
        }
    }

    /// Catches a key/block geometry that drifts from the report (1M context:
    /// 65,536 candidate blocks, 4 compressed keys per 16-token block, top-128).
    #[test]
    fn resolve_follows_the_report_geometry() {
        let r = CompressedBlockIndexerOp::resolve(&config());
        assert_eq!(r.keys_per_block, 4);
        let fused = r.decode_fused.as_ref().expect("MXFP4 decode available");
        assert_eq!(
            (fused.num_heads, fused.head_dim, fused.next_n),
            (16, 128, 9)
        );
        assert_eq!(r.block_max.block_size, 4);
        assert_eq!(r.block_topk.top_k, 128);
        assert_eq!(r.block_topk.max_row_len, 65_536);
        assert_eq!(r.decode_logits.max_model_len, 262_144);
        assert_eq!(r.decode_logits.num_heads, 16);
        assert_eq!(r.logits.compress_ratio, 4);
        assert_eq!(r.k_store.num_heads, 1);
        assert_eq!(r.k_store.block_size, 64);
        assert_eq!(r.q_quant.output, "quantized");
        assert!(r.q_quant.norm);
        assert_eq!(r.k_compress.state_size, 12);
        assert_eq!(r.k_compress.compress_ratio, 2);
        // 262144-key bf16 rows: the chunk caps at 8192 rows.
        assert_eq!(r.chunk_rows, 8192);
    }

    #[test]
    fn fused_selection_requires_supported_geometry() {
        let mut cfg = config();
        cfg.decode_next_n = 5;
        assert!(CompressedBlockIndexerOp::resolve(&cfg)
            .decode_fused
            .is_some());
        cfg.select_topk_blocks = 64;
        let unsupported = CompressedBlockIndexerOp::resolve(&cfg);
        assert!(unsupported.decode_fused.is_none());
        assert!(unsupported.prefill_fused.is_none());
    }

    #[test]
    #[should_panic(expected = "index_page_keys")]
    fn a_page_the_paged_kernel_cannot_take_is_refused() {
        let mut cfg = config();
        cfg.index_page_keys = 16;
        CompressedBlockIndexerOp::resolve(&cfg);
    }

    /// Catches a decode collapse that counts blocks from tokens instead of
    /// compressed keys, or loses the verify rows' request grouping.
    #[test]
    fn decode_work_counts_keys_and_blocks() {
        let r = CompressedBlockIndexerOp::resolve(&config());
        let input = CompressedBlockIndexerOpInput {
            prefill_query_context_pairs: vec![],
            decode_kv_lens: vec![65_535; 18],
            decode_rows: 18,
        };
        let w = decode_work(&input, &r).expect("decode rows");
        assert_eq!(w.requests, 2);
        assert_eq!(w.context, 65_536);
        assert_eq!(w.keys, 16_384);
        assert_eq!(w.blocks, 4096);
        // The last row crosses the all-blocks-fit boundary, although the
        // mean query row still sees fewer than 2049 original tokens.
        let verify = CompressedBlockIndexerOpInput {
            decode_kv_lens: (2040..2049).collect(),
            ..Default::default()
        };
        let w = decode_work(&verify, &r).unwrap();
        assert_eq!((w.context, w.final_context), (2045, 2049));
        assert!(decode_work(&CompressedBlockIndexerOpInput::default(), &r).is_none());
    }

    #[test]
    fn stored_keys_count_closed_windows() {
        let input = CompressedBlockIndexerOpInput {
            // 10 new tokens ending at 13: windows ending at 4, 8, 12 close.
            prefill_query_context_pairs: vec![(10, 13)],
            // Rows at positions 4 and 6 (kv 3, 5): only position 4 closes one.
            decode_kv_lens: vec![3, 5],
            decode_rows: 2,
        };
        assert_eq!(stored_keys(&input, 4), 3 + 1);
    }

    #[test]
    fn glue_config_is_the_shared_kv_variant() {
        let c = shared_kv_norm_rope_write_config(
            "NVIDIA B300",
            vec!["triton_shared_kv"],
            16,
            256,
            64,
            16,
        );
        assert_eq!(c.num_kv_heads, 1);
        assert_eq!(c.rope_dim, Some(64));
        assert_eq!(c.shared_kv, Some(true));
        assert_eq!(c.kv_dtype, DType::Fp8E4m3);
    }

    /// Builds the op against the real profile DB (B200 rows) and prints each
    /// leaf for one decode step (64 requests x 9 verify rows at 128K context)
    /// and one prefill chunk (8192 rows ending a 128K context). Catches a leaf
    /// whose config has no rows (build fails) and leaf order drift (eval panics).
    /// `cargo test -p simulator --lib compressed_block_indexer -- --ignored --nocapture`
    #[test]
    #[ignore = "needs the profile DB through the PyO3 bridge"]
    fn per_leaf_times_from_the_profile_db() {
        let bridge = PerfApiBridge::new().expect("bridge");
        let mut cfg = config();
        cfg.max_tokens_per_rank = 32768;
        let op = CompressedBlockIndexerOp::build(
            "indexer".to_string(),
            CompressedBlockIndexerOp::resolve(&cfg),
            &bridge,
        )
        .expect("every leaf has rows");
        let mut b = CostTreeBuilder::new();
        let root = op.compile(&mut b);
        let tree = b.finish(root);
        let decode = |requests: usize, context: u32| CompressedBlockIndexerOpInput {
            prefill_query_context_pairs: vec![],
            decode_kv_lens: vec![context - 1; requests * 9],
            decode_rows: (requests * 9) as u32,
        };
        let prefill = |pairs: Vec<(u32, u32)>| CompressedBlockIndexerOpInput {
            prefill_query_context_pairs: pairs,
            decode_kv_lens: vec![],
            decode_rows: 0,
        };
        let scenarios = [
            ("decode 1x9 @50K", decode(1, 50_000)),
            ("decode 2x9 @168K", decode(2, 168_000)),
            ("decode 5x9 @163K", decode(5, 163_000)),
            ("decode 10x9 @154K", decode(10, 154_000)),
            ("decode 64x9 @128K", decode(64, 131_072)),
            ("decode 128x9 @128K", decode(128, 131_072)),
            ("decode 270x9 @160K", decode(270, 160_000)),
            ("decode 2000x9 @128K", decode(2000, 131_072)),
            ("prefill 8192 @128K", prefill(vec![(8192, 131_072)])),
            (
                "prefill two chunks",
                prefill(vec![(8200, 94_000), (12, 65_536)]),
            ),
            ("prefill many requests", prefill(vec![(4, 8192); 128])),
        ];
        for (label, input) in scenarios {
            let mut buf = vec![LeafMetrics::ZERO; tree.n_slots()];
            let mut ev = Evaluator::new(&mut buf);
            op.eval(&input, &mut ev);
            assert_eq!(ev.filled(), tree.n_slots());
            if let (Some(k), Some(w)) = (&op.decode_fused, decode_work(&input, &op.resolved)) {
                let fused = k
                    .eval(&FusedBlockIndexerDecodeKernelInput {
                        batch_size: w.requests,
                        context_len: w.final_context,
                    })
                    .m
                    .time_ms;
                let logits = op
                    .decode_logits
                    .eval(&DsaPagedMqaLogitsDecodeKernelInput {
                        batch_size: w.requests,
                        context_len: w.keys,
                    })
                    .m
                    .time_ms;
                let block = op
                    .decode_block_max
                    .eval(&CandidateBlockMaxKernelInput {
                        num_queries: w.rows,
                        context_len: w.context,
                    })
                    .m
                    .time_ms;
                let select = op
                    .decode_topk
                    .eval(&DeepSelectTopkKernelInput {
                        num_rows: w.rows,
                        row_len: w.blocks,
                    })
                    .m
                    .time_ms;
                let chain = logits + block + select;
                let slot = |suffix: &str| {
                    tree.slots
                        .iter()
                        .zip(&buf)
                        .find(|(slot, _)| slot.name.ends_with(suffix))
                        .expect("compiled selection slot")
                        .1
                        .m
                        .time_ms
                };
                let active_chain =
                    slot("decode_logits") + slot("decode_block_max") + slot("decode_topk");
                let stream = op.decode_stream.as_ref().map_or(f32::INFINITY, |k| {
                    k.eval(&FusedBlockIndexerDecodeKernelInput {
                        batch_size: w.requests,
                        context_len: w.final_context,
                    })
                    .m
                    .time_ms
                });
                let active_stream = op
                    .decode_stream
                    .as_ref()
                    .map_or(0.0, |_| slot("decode_stream"));
                assert!(
                    (active_chain + slot("decode_fused") + active_stream
                        - chain.min(fused).min(stream))
                    .abs()
                        < 1e-6
                );
                assert_eq!(slot("decode_metadata") > 0.0, chain <= fused.min(stream));
                println!(
                    "{label} selection: legacy_fused={:.3}us persistent={:.3}us chain={:.3}us",
                    1000. * fused,
                    1000. * stream,
                    1000. * chain
                );
            }
            if let Some(fused) = &op.prefill_fused {
                let mut expected = 0.0;
                for pieces in chunk_plan(&input.prefill_query_context_pairs, op.resolved.chunk_rows)
                {
                    let c = ChunkWork::new(&pieces, op.resolved.compress_ratio, 0);
                    let stream: f32 = pieces
                        .iter()
                        .map(|&(rows, context)| {
                            fused
                                .eval(&FusedBlockIndexerPrefillKernelInput {
                                    num_queries: rows,
                                    context_len: context,
                                })
                                .m
                                .time_ms
                        })
                        .sum();
                    let logits = op.logits.eval(&MqaLogitsPrefillChunkKernelInput {
                        num_queries: c.rows,
                        context_len: c.context,
                    });
                    let block = op.block_max.eval(&CandidateBlockMaxKernelInput {
                        num_queries: c.rows,
                        context_len: c.context,
                    });
                    let select = op.block_topk.eval(&DeepSelectTopkKernelInput {
                        num_rows: c.rows,
                        row_len: c.row_len.div_ceil(op.resolved.keys_per_block).max(1),
                    });
                    expected += stream.min(logits.m.time_ms + block.m.time_ms + select.m.time_ms);
                }
                let active: f32 = tree
                    .slots
                    .iter()
                    .zip(&buf)
                    .filter(|(slot, _)| {
                        [
                            "indexer.logits",
                            "indexer.block_max",
                            "indexer.block_topk",
                            "indexer.prefill_fused",
                        ]
                        .contains(&slot.name.as_str())
                    })
                    .map(|(_, m)| m.m.time_ms)
                    .sum();
                assert!(
                    (expected - active).abs() < 1e-5,
                    "{label}: expected {expected}, got {active}"
                );
            }
            let total: f32 = tree
                .slots
                .iter()
                .zip(&buf)
                .map(|(slot, m)| {
                    let scale = if slot.name.ends_with("k_compress_decode") {
                        2.0
                    } else {
                        1.0
                    };
                    println!(
                        "{label:20} {:34} {:9.2} us",
                        slot.name,
                        1e3 * scale * m.m.time_ms
                    );
                    scale * m.m.time_ms
                })
                .sum();
            println!("{label:20} {:34} {:9.2} us", "total", 1e3 * total);
            assert!(total > 0.0);
        }
    }
}
