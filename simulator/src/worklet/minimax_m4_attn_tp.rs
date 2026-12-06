//! MiniMax-M4 MSA2 attention sublayer under TP + sequence-parallel residual
//! (`MinimaxM4AttnTpWorklet`); `tp_size == 1` is the DP-attention rank.
//!
//! MSA2 (report §2.1, §4.2): an MQA main branch (128 q heads, ONE shared
//! 256-d cached vector per token: K = the vector with RoPE on its first 64
//! dims, V = its 192 nope dims) that attends only to the top-128 16-token
//! blocks a lightweight indexer selects (16 index heads x 128, keys compressed
//! 4:1, block score = max over heads and the block's 4 compressed keys).
//!
//! ```text
//! in_norm            residual add + RMSNorm on T_shard              (residual_rms_norm)
//! ag                 [tp>1] all-gather T_shard -> T, BF16          (row_all_gather)
//! qkv_index_proj     FP8 GEMM  T x (heads/tp*256 + 256 + 16*128 + 128) x 7168
//!                    (q of this rank, the shared KV vector, W_IQ, W_IK)  (single_gemm, deepgemm)
//! fused_ag           [tp>1] the same projection as one BF16 fused
//!                    all-gather + GEMM when T_pad >= fused_ag_min_rows (fused_ag_gemm)
//! qk_norm_rope_kv_write  per-head QK RMSNorm, partial RoPE (64 of 256), FP8 q,
//!                    FP8 write of the shared vector (page 16)   (qk_norm_rope_fp8_kv_write,
//!                                                                 triton_shared_kv)
//! indexer            index q/k norm+rope+FP4, 4:1 key compression, logits, block
//!                    max, top-128 blocks                         (CompressedBlockIndexerOp)
//! indexer_select_ag  [tp>1, indexer_split = rows] all-gather of every row's
//!                    top-128 block ids (int32), 512 B per row, the busiest
//!                    rank's rows per peer                         (fixed_collective, nccl)
//! attn_decode        MQA over the 128 selected blocks, decode/verify rows (fastest registered decode backend per shape)
//!                    (`decode_q_len` rows per request)           (sparse_shared_kv_mqa_attention)
//! attn_prefill       the same kind per prefill chunk (fastest registered prefill backend per shape)
//! o_proj             FP8 GEMM  T x 7168 x heads/tp*192             (single_gemm, deepgemm)
//! rs                 [tp>1] reduce-scatter T -> T_shard, BF16      (moe_ep_reduce_scatter)
//! fused_rs           [tp>1] o_proj as one BF16 GEMM + reduce-scatter when
//!                    T_pad >= fused_rs_min_rows                     (cute_gemm_rs)
//! post_norm          residual add + RMSNorm on T_shard (pre-FFN)   (residual_rms_norm)
//! ```
//!
//! The KV vector has one head, so under TP every rank projects and caches it
//! whole (the arch replicates the KV part), and so is the compressed index
//! cache. The indexer's block score is a max over all 16 index heads, so it is
//! never split by heads (that would need a cross-rank max of every score row).
//! `indexer_split` chooses how its work lands on the TP ranks:
//!
//! - `replicated`: every rank runs the whole indexer on every row (q quant,
//!   key compression and store, scoring and top-k).
//! - `rows`: each rank scores and selects only a contiguous 1/tp slice of
//!   each request piece's query rows, then the ranks all-gather the selected
//!   block ids (every rank's attention heads need every row's selection).
//!   The slices are cut from the end, so the last rank holds
//!   `ceil(rows / tp)` rows at the piece's full context: the heaviest slice,
//!   and the one priced (decode requests go round-robin by descending
//!   context, the longest to that same rank). Key compression and the
//!   index-cache store stay on every row of every rank: each rank's rows
//!   attend the request's whole history, so every rank needs every new key,
//!   and recomputing them locally (memory-bound, ~3% of the indexer) avoids a
//!   second collective serialized before scoring.
//!
//! The index projections (W_IQ, W_IK) stay in the replicated `qkv_index_proj`
//! GEMM under both modes.
//!
//! Under TP each projection has two paths, both built, one charged per step
//! (as Ergo's B300 path): the unfused FP8 path (gather, then FP8 GEMM; FP8
//! GEMM, then reduce-scatter) and the fused BF16 path (`fused_ag_gemm` /
//! `cute_gemm_rs`, which only run BF16), switched at a row threshold.
//!
//! The QK glue is a standalone launch; the report fuses it into the QK GEMM
//! epilogue (§3.3.1), so this leaf is an upper bound (fusion not modeled).
//! The indexer's proxies (DSA head reduction, ratio-2 compressor, ...) are
//! listed in `op/attention/compressed_block_indexer.rs`.
//!
//! The decode attention launch covers every decode request of the group: one
//! call at the group's total rows and mean context (the kernel's input is one
//! context). The prefill leaf sums one call per chunk.
//!
//! FP8 activation quantization before each FP8 GEMM is taken as fused into the
//! producing kernel (norm / attention epilogue), as a well-configured engine
//! does; it is not a separate leaf. The lookahead-2 indexer input (layer n-2's
//! residual) is priced as the gathered input of this layer, so the q/KV and
//! index projections share one GEMM: same kernels at another position
//! (design.md "modeled serial").

use std::sync::Arc;

use crate::common::Fabric;
use crate::op::attention::compressed_block_indexer::{
    shared_kv_norm_rope_write_config, CompressedBlockIndexerOp, CompressedBlockIndexerOpConfig,
    CompressedBlockIndexerOpInput,
};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    FixedCollectiveKernel, FixedCollectiveKernelConfig, FixedCollectiveKernelInput,
    FixedCollectiveOp,
};
use crate::worklet::minimax_m4_attn_cp_tp::collective;
use crate::timing::kernels::{
    CuteGemmRsKernel, CuteGemmRsKernelConfig, CuteGemmRsKernelInput, FusedAgGemmKernel,
    FusedAgGemmKernelConfig, FusedAgGemmKernelInput, MoeEpReduceScatterKernel,
    MoeEpReduceScatterKernelConfig, ResidualRmsNormKernel, ResidualRmsNormKernelConfig,
    QkNormRopeFp8KvWriteKernel, QkNormRopeFp8KvWriteKernelConfig, QkNormRopeFp8KvWriteKernelInput,
    ResidualRmsNormKernelInput, RowAllGatherKernel, RowAllGatherKernelConfig, SingleGemmKernel,
    SingleGemmKernelConfig, SingleGemmKernelInput, SparseSharedKvMqaAttentionKernel,
    SparseSharedKvMqaAttentionKernelConfig, SparseSharedKvMqaAttentionKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};

/// How the block indexer's work is placed on the TP ranks (module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IndexerSplit {
    /// Every rank runs the whole indexer on every row.
    #[default]
    Replicated,
    /// Each rank scores a 1/tp slice of the query rows; block ids all-gathered.
    Rows,
}

impl IndexerSplit {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s {
            "replicated" => Ok(Self::Replicated),
            "rows" => Ok(Self::Rows),
            other => anyhow::bail!("indexer_split must be replicated or rows, got {other:?}"),
        }
    }
}

/// Bytes of one row's selection as the attention reads it: `top_k` int32 block ids.
const SELECTED_BLOCK_ID_BYTES: u32 = 4;

#[derive(Clone, Debug)]
pub struct MinimaxM4AttnTpWorkletConfig {
    pub gpu_name: String,
    pub tp_size: u32,
    pub hidden_size: u32,
    pub num_q_heads: u32,
    /// Width of the shared cached vector (= q/k head dim).
    pub head_dim: u32,
    /// Leading RoPE dims of the cached vector.
    pub rope_dim: u32,
    /// The V slice of the cached vector (its nope dims).
    pub v_head_dim: u32,
    pub index_heads: u32,
    pub index_head_dim: u32,
    pub index_rope_dim: u32,
    /// Index keys pooled into one compressed key.
    pub index_compress_ratio: u32,
    /// Compressed keys per index-cache page (DeepGEMM paged logits: 32/64/128).
    pub index_page_keys: u32,
    /// This layer builds the step's paged-logits schedule (one layer per step).
    pub paged_metadata: bool,
    pub max_model_len: u32,
    /// Tokens per selection block.
    pub select_block: u32,
    /// Blocks every query row attends to.
    pub select_top_k: u32,
    /// Query rows per decode request (1 + draft tokens on a verify pass).
    pub decode_q_len: u32,
    pub max_total_tokens: u32,
    /// Padded rows from which the fused BF16 all-gather + GEMM replaces the
    /// gather + FP8 GEMM (`u32::MAX`: never).
    pub fused_ag_min_rows: u32,
    /// Padded rows from which the fused BF16 GEMM + reduce-scatter replaces
    /// the FP8 GEMM + reduce-scatter (`u32::MAX`: never).
    pub fused_rs_min_rows: u32,
    pub gemm_backends: Vec<&'static str>,
    pub fused_ag_backends: Vec<&'static str>,
    pub fused_rs_backends: Vec<&'static str>,
    pub norm_backends: Vec<&'static str>,
    pub sp_collective_backends: Vec<&'static str>,
    /// QK glue (`qk_norm_rope_fp8_kv_write`).
    pub glue_backends: Vec<&'static str>,
    /// Indexer backends: kv (norm/rope/quant, compressor), logits (prefill +
    /// paged metadata), decode logits, block max, top-k, decode compressor.
    pub indexer_kv_backends: Vec<&'static str>,
    pub indexer_logits_backends: Vec<&'static str>,
    pub indexer_decode_logits_backends: Vec<&'static str>,
    pub indexer_block_max_backends: Vec<&'static str>,
    pub indexer_topk_backends: Vec<&'static str>,
    pub indexer_elementwise_backends: Vec<&'static str>,
    /// Backend of the decode/verify launch (`rows_per_request` = decode_q_len).
    pub attn_decode_backends: Vec<&'static str>,
    /// Backend of the per-chunk prefill launch (`rows_per_request` = 0).
    pub attn_prefill_backends: Vec<&'static str>,
    /// Placement of the indexer's work on the TP ranks.
    pub indexer_split: IndexerSplit,
}

#[derive(Clone, Debug)]
pub struct MinimaxM4AttnTpWorkletResolved {
    pub raw_cfg: MinimaxM4AttnTpWorkletConfig,
    pub heads_per_rank: u32,
    /// Tokens one query row attends to at most (`select_block * select_top_k`).
    pub selected_tokens: u32,
    pub in_norm: ResidualRmsNormKernelConfig,
    pub ag: Option<RowAllGatherKernelConfig>,
    pub qkv_index_proj: SingleGemmKernelConfig,
    pub fused_ag: Option<FusedAgGemmKernelConfig>,
    pub qk_glue: QkNormRopeFp8KvWriteKernelConfig,
    pub indexer: CompressedBlockIndexerOpConfig,
    /// Present when the indexer is split by rows across `tp > 1` ranks: the
    /// all-gather of the selected block ids.
    pub indexer_select_ag: Option<FixedCollectiveKernelConfig>,
    pub attn_decode: SparseSharedKvMqaAttentionKernelConfig,
    pub attn_prefill: SparseSharedKvMqaAttentionKernelConfig,
    pub o_proj: SingleGemmKernelConfig,
    pub rs: Option<MoeEpReduceScatterKernelConfig>,
    pub fused_rs: Option<CuteGemmRsKernelConfig>,
    pub post_norm: ResidualRmsNormKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct MinimaxM4AttnTpWorkletInput {
    /// Rows of the DP group (graph-padded), all gathered on every TP rank.
    pub num_tokens: u32,
    /// This rank's residual shard `cdiv(num_tokens, tp)`.
    pub shard_tokens: u32,
    /// Context (KV length, the step's rows included) of each decode request.
    pub decode_kv_lens: Vec<u32>,
    /// `(prefix, append)` of each prefill chunk.
    pub prefill_chunks: Vec<(u32, u32)>,
}

pub struct MinimaxM4AttnTpWorklet {
    pub name: String,
    r: MinimaxM4AttnTpWorkletResolved,
    in_norm: Op<ResidualRmsNormKernel>,
    ag: Option<Op<RowAllGatherKernel>>,
    qkv_index_proj: Op<SingleGemmKernel>,
    fused_ag: Option<Op<FusedAgGemmKernel>>,
    qk_glue: Op<QkNormRopeFp8KvWriteKernel>,
    indexer: CompressedBlockIndexerOp,
    indexer_select_ag: Option<Op<FixedCollectiveKernel>>,
    attn_decode: Op<SparseSharedKvMqaAttentionKernel>,
    attn_prefill: Op<SparseSharedKvMqaAttentionKernel>,
    o_proj: Op<SingleGemmKernel>,
    rs: Option<Op<MoeEpReduceScatterKernel>>,
    fused_rs: Option<Op<CuteGemmRsKernel>>,
    post_norm: Op<ResidualRmsNormKernel>,
}

/// Bytes of one compressed index key in the cache: FP4 values plus one UE8M0
/// scale per 32 values (block-scaled FP4, ASSUMED MX layout).
pub fn index_key_bytes(index_head_dim: u32) -> u32 {
    index_head_dim / 2 + index_head_dim.div_ceil(32)
}

impl MinimaxM4AttnTpWorklet {
    pub fn resolve_config(cfg: &MinimaxM4AttnTpWorkletConfig) -> MinimaxM4AttnTpWorkletResolved {
        assert!(cfg.tp_size >= 1, "tp_size must be >= 1");
        assert!(
            cfg.num_q_heads % cfg.tp_size == 0,
            "num_q_heads {} must divide by tp_size {}",
            cfg.num_q_heads,
            cfg.tp_size
        );
        assert!(
            cfg.v_head_dim <= cfg.head_dim,
            "V is a slice of the cached vector"
        );
        let heads = cfg.num_q_heads / cfg.tp_size;
        let has_tp = cfg.tp_size > 1;
        let row_gather = |hidden: u32| RowAllGatherKernelConfig {
            backends: cfg.sp_collective_backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            num_gpus: cfg.tp_size,
            hidden_size: hidden.into(),
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink.as_str().to_string(),
            max_total_tokens: cfg.max_total_tokens,
            extra_total_tokens: Vec::new(),
        };
        let gpu = cfg.gpu_name.clone();
        let fp8_gemm = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.gemm_backends.clone(),
            gpu_name: gpu.clone(),
            n: n.into(),
            k: k.into(),
            dtype: DType::Fp8E4m3,
        };
        let res_norm = || ResidualRmsNormKernelConfig {
            backends: cfg.norm_backends.clone(),
            gpu_name: gpu.clone(),
            hidden: cfg.hidden_size.into(),
            dtype: DType::Bf16,
        };
        let hd = cfg.head_dim;
        let proj_n = heads * hd + hd + cfg.index_heads * cfg.index_head_dim + cfg.index_head_dim;
        let o_k = heads * cfg.v_head_dim;
        let attn = |rows_per_request: u32, backends: &Vec<&'static str>| SparseSharedKvMqaAttentionKernelConfig {
            backends: backends.clone(),
            gpu_name: gpu.clone(),
            num_q_heads: heads.into(),
            qk_dim: hd.into(),
            rope_dim: cfg.rope_dim.into(),
            v_dim: cfg.v_head_dim.into(),
            block_size: cfg.select_block,
            top_k_blocks: cfg.select_top_k,
            rows_per_request,
            q_dtype: DType::Fp8E4m3,
            kv_dtype: DType::Fp8E4m3,
        };
        MinimaxM4AttnTpWorkletResolved {
            heads_per_rank: heads,
            selected_tokens: cfg.select_block * cfg.select_top_k,
            in_norm: res_norm(),
            ag: has_tp.then(|| row_gather(cfg.hidden_size)),
            // q heads of this rank, the one shared KV vector and the indexer's
            // W_IQ (16 x 128) + W_IK (128), the last three replicated.
            qkv_index_proj: fp8_gemm(proj_n, cfg.hidden_size),
            fused_ag: has_tp.then(|| FusedAgGemmKernelConfig {
                backends: cfg.fused_ag_backends.clone(),
                gpu_name: gpu.clone(),
                num_gpus: cfg.tp_size,
                n: proj_n.into(),
                k: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink,
                full_chunk_rows: (cfg.max_total_tokens > 16384).then(|| cfg.max_total_tokens.next_multiple_of(128)),
            }),
            qk_glue: shared_kv_norm_rope_write_config(
                &gpu,
                cfg.glue_backends.clone(),
                heads,
                hd,
                cfg.rope_dim,
                cfg.select_block,
            ),
            // All 16 index heads on every rank; `indexer_split` picks the rows.
            indexer: CompressedBlockIndexerOpConfig {
                gpu_name: gpu.clone(),
                num_heads: cfg.index_heads,
                head_dim: cfg.index_head_dim,
                rope_dim: cfg.index_rope_dim,
                compress_ratio: cfg.index_compress_ratio,
                select_block_size: cfg.select_block,
                select_topk_blocks: cfg.select_top_k,
                index_page_keys: cfg.index_page_keys,
                decode_next_n: cfg.decode_q_len,
                paged_metadata: cfg.paged_metadata,
                max_model_len: cfg.max_model_len,
                max_tokens_per_rank: cfg.max_total_tokens,
                kv_backends: cfg.indexer_kv_backends.clone(),
                logits_backends: cfg.indexer_logits_backends.clone(),
                decode_logits_backends: cfg.indexer_decode_logits_backends.clone(),
                block_max_backends: cfg.indexer_block_max_backends.clone(),
                topk_backends: cfg.indexer_topk_backends.clone(),
                elementwise_backends: cfg.indexer_elementwise_backends.clone(),
            },
            indexer_select_ag: (has_tp && cfg.indexer_split == IndexerSplit::Rows)
                .then(|| collective(&gpu, cfg.tp_size as usize, FixedCollectiveOp::AllGather)),
            attn_decode: attn(cfg.decode_q_len, &cfg.attn_decode_backends),
            attn_prefill: attn(0, &cfg.attn_prefill_backends),
            o_proj: fp8_gemm(cfg.hidden_size, o_k),
            rs: has_tp.then(|| MoeEpReduceScatterKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: gpu.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
                extra_total_tokens: Vec::new(),
            }),
            fused_rs: has_tp.then(|| CuteGemmRsKernelConfig {
                backends: cfg.fused_rs_backends.clone(),
                gpu_name: gpu.clone(),
                num_gpus: cfg.tp_size,
                n: cfg.hidden_size.into(),
                k: o_k.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink,
                full_chunk_rows: (cfg.max_total_tokens > 16384).then(|| cfg.max_total_tokens.next_multiple_of(128)),
            }),
            post_norm: res_norm(),
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4AttnTpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        let ag = match &r.ag {
            Some(cfg) => Some(Op::new(
                mk("ag"),
                Arc::new(RowAllGatherKernel::build(mk("ag"), cfg.clone(), bridge)?),
            )),
            None => None,
        };
        let rs = match &r.rs {
            Some(cfg) => Some(Op::new(
                mk("rs"),
                Arc::new(MoeEpReduceScatterKernel::build(mk("rs"), cfg.clone(), bridge)?),
            )),
            None => None,
        };
        let indexer_select_ag = match &r.indexer_select_ag {
            Some(cfg) => Some(Op::new(
                mk("indexer_select_ag"),
                Arc::new(FixedCollectiveKernel::build(mk("indexer_select_ag"), cfg.clone(), bridge)?),
            )),
            None => None,
        };
        let fused_ag = match &r.fused_ag {
            Some(cfg) => Some(Op::new(
                mk("fused_ag"),
                Arc::new(FusedAgGemmKernel::build(mk("fused_ag"), cfg.clone(), bridge)?),
            )),
            None => None,
        };
        let fused_rs = match &r.fused_rs {
            Some(cfg) => Some(Op::new(
                mk("fused_rs"),
                Arc::new(CuteGemmRsKernel::build(mk("fused_rs"), cfg.clone(), bridge)?),
            )),
            None => None,
        };
        let gemm = |slot: &str, cfg: &SingleGemmKernelConfig| -> Result<_, BuildError> {
            Ok(Op::new(
                mk(slot),
                Arc::new(SingleGemmKernel::build(mk(slot), cfg.clone(), bridge)?),
            ))
        };
        let attn = |slot: &str, cfg: &SparseSharedKvMqaAttentionKernelConfig| -> Result<_, BuildError> {
            Ok(Op::new(
                mk(slot),
                Arc::new(SparseSharedKvMqaAttentionKernel::build(mk(slot), cfg.clone(), bridge)?),
            ))
        };
        let norm = |slot: &str, cfg: &ResidualRmsNormKernelConfig| -> Result<_, BuildError> {
            Ok(Op::new(
                mk(slot),
                Arc::new(ResidualRmsNormKernel::build(mk(slot), cfg.clone(), bridge)?),
            ))
        };
        Ok(Self {
            in_norm: norm("in_norm", &r.in_norm)?,
            ag,
            qkv_index_proj: gemm("qkv_index_proj", &r.qkv_index_proj)?,
            fused_ag,
            qk_glue: Op::new(
                mk("qk_norm_rope_kv_write"),
                Arc::new(QkNormRopeFp8KvWriteKernel::build(
                    mk("qk_norm_rope_kv_write"),
                    r.qk_glue.clone(),
                    bridge,
                )?),
            ),
            indexer: CompressedBlockIndexerOp::build(
                mk("indexer"),
                CompressedBlockIndexerOp::resolve(&r.indexer),
                bridge,
            )?,
            indexer_select_ag,
            attn_decode: attn("attn_decode", &r.attn_decode)?,
            attn_prefill: attn("attn_prefill", &r.attn_prefill)?,
            o_proj: gemm("o_proj", &r.o_proj)?,
            rs,
            fused_rs,
            post_norm: norm("post_norm", &r.post_norm)?,
            name,
            r,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut ch = vec![self.in_norm.compile(b)];
        if let Some(op) = &self.ag {
            ch.push(op.compile(b));
        }
        ch.push(self.qkv_index_proj.compile(b));
        if let Some(op) = &self.fused_ag {
            ch.push(op.compile(b));
        }
        ch.extend([self.qk_glue.compile(b), self.indexer.compile(b)]);
        if let Some(op) = &self.indexer_select_ag {
            ch.push(op.compile(b));
        }
        ch.extend([
            self.attn_decode.compile(b),
            self.attn_prefill.compile(b),
            self.o_proj.compile(b),
        ]);
        if let Some(op) = &self.rs {
            ch.push(op.compile(b));
        }
        if let Some(op) = &self.fused_rs {
            ch.push(op.compile(b));
        }
        ch.push(self.post_norm.compile(b));
        let c = &self.r.raw_cfg;
        CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4AttnTpWorklet) [tp={}; MSA2 {} q heads/rank, 1 shared {}-d FP8 KV, \
                 top-{} x {}-token blocks, indexer {}x{} c{}{}]",
                self.name,
                c.tp_size,
                self.r.heads_per_rank,
                c.head_dim,
                c.select_top_k,
                c.select_block,
                c.index_heads,
                c.index_head_dim,
                c.index_compress_ratio,
                if self.indexer_select_ag.is_some() { ", rows split over tp" } else { "" }
            ),
            child: Box::new(CostNode::Sum(ch)),
        }
    }

    /// The indexer's view of the step ([`sparse_indexer_input`]).
    pub fn indexer_input(&self, input: &MinimaxM4AttnTpWorkletInput) -> CompressedBlockIndexerOpInput {
        sparse_indexer_input(self.r.raw_cfg.decode_q_len, &input.decode_kv_lens, &input.prefill_chunks)
    }

    /// Whether the indexer builds the step's paged-logits schedule.
    pub fn builds_decode_metadata(&self) -> bool {
        self.indexer.decode_metadata.is_some()
    }

    /// The indexer's once-per-step paged-logits schedule alone (see
    /// [`CompressedBlockIndexerOp::compile_decode_metadata`]).
    pub fn compile_decode_metadata(&self, b: &mut CostTreeBuilder) -> Option<CostNode> {
        self.indexer.compile_decode_metadata(b)
    }

    pub fn eval_decode_metadata(&self, input: &MinimaxM4AttnTpWorkletInput, ev: &mut Evaluator) {
        self.indexer.eval_decode_metadata(&self.indexer_input(input), ev);
    }

    fn eval_attention(&self, input: &MinimaxM4AttnTpWorkletInput, ev: &mut Evaluator) {
        eval_sparse_attention(
            &self.attn_decode,
            &self.attn_prefill,
            self.r.raw_cfg.decode_q_len,
            &input.decode_kv_lens,
            &input.prefill_chunks,
            ev,
        );
    }

    pub fn eval(&self, input: &MinimaxM4AttnTpWorkletInput, ev: &mut Evaluator) {
        let t = input.num_tokens;
        let zero = t == 0;
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![input.shard_tokens; self.r.raw_cfg.tp_size as usize],
        };
        let shard = ResidualRmsNormKernelInput {
            m: input.shard_tokens,
        };
        push(&self.in_norm, shard.clone(), input.shard_tokens == 0, ev);
        let c = &self.r.raw_cfg;
        let t_pad = input.shard_tokens * c.tp_size;
        // The fused BF16 path is a candidate from `fused_*_min_rows` rows; the
        // faster of the two paths at this step's shape is charged (per-shape
        // best kernel, as for multi-backend leaves).
        let unfused_ag = if zero {
            0.0
        } else {
            self.ag.as_ref().map_or(0.0, |op| op.kernel.eval(&coll).m.time_ms)
                + self.qkv_index_proj.kernel.eval(&SingleGemmKernelInput { m: t }).m.time_ms
        };
        let unfused_rs = if zero {
            0.0
        } else {
            self.rs.as_ref().map_or(0.0, |op| op.kernel.eval(&coll).m.time_ms)
                + self.o_proj.kernel.eval(&SingleGemmKernelInput { m: t }).m.time_ms
        };
        let use_ag = !zero
            && t_pad >= c.fused_ag_min_rows
            && self.fused_ag.as_ref().is_some_and(|op| {
                op.kernel.eval(&FusedAgGemmKernelInput { m: t_pad }).m.time_ms < unfused_ag
            });
        let use_rs = !zero
            && t_pad >= c.fused_rs_min_rows
            && self.fused_rs.as_ref().is_some_and(|op| {
                op.kernel.eval(&CuteGemmRsKernelInput { m: t_pad }).m.time_ms < unfused_rs
            });
        if let Some(op) = &self.ag {
            push(op, coll.clone(), zero || use_ag, ev);
        }
        push(&self.qkv_index_proj, SingleGemmKernelInput { m: t }, zero || use_ag, ev);
        if let Some(op) = &self.fused_ag {
            push(op, FusedAgGemmKernelInput { m: t_pad }, !use_ag, ev);
        }
        push(
            &self.qk_glue,
            QkNormRopeFp8KvWriteKernelInput { num_tokens: t },
            zero,
            ev,
        );
        let all_rows = self.indexer_input(input);
        if let Some(op) = &self.indexer_select_ag {
            let split = split_indexer_rows(c.tp_size, c.decode_q_len, &input.decode_kv_lens, &input.prefill_chunks);
            self.indexer.eval_split(&split.heaviest, &all_rows, ev);
            // Every rank contributes a block padded to the busiest rank's rows.
            let rows = split.rank_rows.iter().copied().max().unwrap_or(0);
            let gathered = FixedCollectiveKernelInput {
                bytes_per_peer: u64::from(rows)
                    * u64::from(c.select_top_k * SELECTED_BLOCK_ID_BYTES),
            };
            push(op, gathered, rows == 0, ev);
        } else {
            self.indexer.eval(&all_rows, ev);
        }
        self.eval_attention(input, ev);
        push(&self.o_proj, SingleGemmKernelInput { m: t }, zero || use_rs, ev);
        if let Some(op) = &self.rs {
            push(op, coll, zero || use_rs, ev);
        }
        if let Some(op) = &self.fused_rs {
            push(op, CuteGemmRsKernelInput { m: t_pad }, !use_rs, ev);
        }
        push(&self.post_norm, shard, input.shard_tokens == 0, ev);
    }
}

/// One step's indexer rows under `indexer_split = rows`.
#[derive(Clone, Debug)]
pub(crate) struct IndexerRowSplit {
    /// The last rank's indexer input: of each prefill piece the final
    /// `ceil(append / tp)` query rows at its full context, and every tp-th
    /// decode request by descending context starting with the longest.
    pub heaviest: CompressedBlockIndexerOpInput,
    /// Query rows (prefill + decode) each rank selects for.
    pub rank_rows: Vec<u32>,
}

/// Splits each prefill piece's query rows into `tp` contiguous slices cut
/// from the end (the last rank takes the final `ceil(append / tp)` rows, so
/// it holds the most rows at the longest context) and deals decode requests
/// round-robin by descending context from the last rank.
pub(crate) fn split_indexer_rows(
    tp: u32,
    q_len: u32,
    decode_kv_lens: &[u32],
    prefill_chunks: &[(u32, u32)],
) -> IndexerRowSplit {
    let tp = tp.max(1);
    let last = tp as usize - 1;
    let mut rank_rows = vec![0u32; tp as usize];
    let mut heaviest_chunks = Vec::with_capacity(prefill_chunks.len());
    for &(prefix, append) in prefill_chunks {
        let slice = append.div_ceil(tp);
        let mut left = append;
        for rows in rank_rows.iter_mut().rev() {
            let take = slice.min(left);
            *rows += take;
            left -= take;
        }
        if slice > 0 {
            heaviest_chunks.push((prefix + append - slice, slice));
        }
    }
    let mut decode: Vec<u32> = decode_kv_lens.to_vec();
    decode.sort_unstable_by(|a, b| b.cmp(a));
    let mut heaviest_decode = Vec::new();
    for (i, &kv) in decode.iter().enumerate() {
        let rank = last - i % tp as usize;
        rank_rows[rank] += q_len;
        if rank == last {
            heaviest_decode.push(kv);
        }
    }
    IndexerRowSplit {
        heaviest: sparse_indexer_input(q_len, &heaviest_decode, &heaviest_chunks),
        rank_rows,
    }
}

/// The indexer's view of one rank's step: each prefill chunk as `(rows,
/// context)`; each decode request's `q_len` rows with the KV resident before
/// each row (`kv_len` is the context the request's last row sees).
pub(crate) fn sparse_indexer_input(
    q_len: u32,
    decode_kv_lens: &[u32],
    prefill_chunks: &[(u32, u32)],
) -> CompressedBlockIndexerOpInput {
    let q = q_len;
    let mut kv_lens = Vec::with_capacity(decode_kv_lens.len() * q as usize);
    for &kv in decode_kv_lens {
        let first = kv.saturating_sub(q);
        kv_lens.extend((0..q).map(|i| first + i));
    }
    CompressedBlockIndexerOpInput {
        prefill_query_context_pairs: prefill_chunks
            .iter()
            .map(|&(prefix, append)| (append, prefix + append))
            .collect(),
        decode_rows: kv_lens.len() as u32,
        decode_kv_lens: kv_lens,
    }
}

/// MSA2 attention of one rank's step: one decode/verify launch over every
/// decode request at their mean context (the kernel takes one context), and
/// one launch per prefill chunk summed into the prefill leaf (its slot input
/// records the chunks' total rows at the longest context).
pub(crate) fn eval_sparse_attention(
    attn_decode: &Op<SparseSharedKvMqaAttentionKernel>,
    attn_prefill: &Op<SparseSharedKvMqaAttentionKernel>,
    q_len: u32,
    decode_kv_lens: &[u32],
    prefill_chunks: &[(u32, u32)],
    ev: &mut Evaluator,
) {
    let n = decode_kv_lens.len() as u64;
    if n == 0 {
        push(
            attn_decode,
            SparseSharedKvMqaAttentionKernelInput {
                num_rows: 0,
                context_len: 0,
            },
            true,
            ev,
        );
    } else {
        let sum: u64 = decode_kv_lens.iter().map(|&kv| u64::from(kv)).sum();
        let i = SparseSharedKvMqaAttentionKernelInput {
            num_rows: u32::try_from(n * u64::from(q_len)).unwrap_or(u32::MAX),
            context_len: u32::try_from(sum.div_ceil(n)).unwrap_or(u32::MAX),
        };
        push(attn_decode, i, false, ev);
    }
    eval_sparse_prefill(attn_prefill, prefill_chunks, ev);
}

pub(crate) fn eval_sparse_prefill(
    attn_prefill: &Op<SparseSharedKvMqaAttentionKernel>,
    prefill_chunks: &[(u32, u32)],
    ev: &mut Evaluator,
) {
    let mut acc = LeafMetrics::ZERO;
    let (mut rows, mut ctx) = (0u32, 0u32);
    for &(prefix, append) in prefill_chunks {
        let i = SparseSharedKvMqaAttentionKernelInput {
            num_rows: append,
            context_len: prefix + append,
        };
        acc.add_fanin(attn_prefill.kernel.eval(&i));
        rows += append;
        ctx = ctx.max(prefix + append);
    }
    let summary = SparseSharedKvMqaAttentionKernelInput {
        num_rows: rows,
        context_len: ctx,
    };
    ev.push(acc, || summary.clone().into());
}

fn push<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = if zero {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input)
    };
    ev.push(metrics, || input.clone().into());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(tp: u32) -> MinimaxM4AttnTpWorkletConfig {
        MinimaxM4AttnTpWorkletConfig {
            gpu_name: "NVIDIA B300".into(),
            tp_size: tp,
            hidden_size: 7168,
            num_q_heads: 128,
            head_dim: 256,
            rope_dim: 64,
            v_head_dim: 192,
            index_heads: 16,
            index_head_dim: 128,
            index_rope_dim: 64,
            index_compress_ratio: 4,
            index_page_keys: 64,
            paged_metadata: false,
            max_model_len: 262_144,
            select_block: 16,
            select_top_k: 128,
            decode_q_len: 9,
            max_total_tokens: 8192,
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            gemm_backends: vec!["deepgemm"],
            fused_ag_backends: vec!["vllm_symm_mem"],
            fused_rs_backends: vec!["vllm_cutedsl"],
            norm_backends: vec!["vllm_cuda"],
            sp_collective_backends: vec!["mnnvl_lamport"],
            glue_backends: vec!["triton_shared_kv"],
            indexer_kv_backends: vec!["tilelang"],
            indexer_logits_backends: vec!["deepgemm_sm100"],
            indexer_decode_logits_backends: vec!["deepgemm_fp4"],
            indexer_block_max_backends: vec!["tilelang"],
            indexer_topk_backends: vec!["deep_select"],
            indexer_elementwise_backends: vec!["triton"],
            attn_decode_backends: vec!["split_decode"],
            attn_prefill_backends: vec!["trtllm_selected_pages"],
            indexer_split: IndexerSplit::Replicated,
        }
    }

    #[test]
    fn tp8_shards_q_heads_and_keeps_the_shared_kv_and_indexer_whole() {
        let r = MinimaxM4AttnTpWorklet::resolve_config(&cfg(8));
        assert_eq!(r.heads_per_rank, 16);
        assert_eq!(r.qkv_index_proj.n, 16 * 256 + 256 + 16 * 128 + 128);
        assert_eq!(r.o_proj.k, 16 * 192);
        assert!(r.ag.is_some() && r.rs.is_some());
        assert!(r.fused_ag.is_some() && r.fused_rs.is_some());
        assert_eq!(r.fused_ag.as_ref().unwrap().n, r.qkv_index_proj.n);
        assert_eq!(r.selected_tokens, 2048);
        assert_eq!(r.attn_decode.num_q_heads, 16);
        assert_eq!((r.attn_decode.rows_per_request, r.attn_prefill.rows_per_request), (9, 0));
    }

    #[test]
    fn tp1_is_the_dp_rank_without_collectives() {
        let r = MinimaxM4AttnTpWorklet::resolve_config(&cfg(1));
        assert_eq!(r.qkv_index_proj.n, 128 * 256 + 256 + 16 * 128 + 128);
        assert_eq!(r.o_proj.k, 128 * 192);
        assert!(r.ag.is_none() && r.rs.is_none() && r.fused_ag.is_none() && r.fused_rs.is_none());
    }

    #[test]
    #[should_panic(expected = "must divide")]
    fn heads_must_divide_by_tp() {
        MinimaxM4AttnTpWorklet::resolve_config(&cfg(3));
    }

    #[test]
    fn rows_split_adds_the_block_id_gather_only_under_tp() {
        let replicated = MinimaxM4AttnTpWorklet::resolve_config(&cfg(8));
        assert!(replicated.indexer_select_ag.is_none());
        let rows = |tp| MinimaxM4AttnTpWorkletConfig {
            indexer_split: IndexerSplit::Rows,
            ..cfg(tp)
        };
        let r = MinimaxM4AttnTpWorklet::resolve_config(&rows(8));
        let ag = r.indexer_select_ag.expect("rows under tp 8 gathers block ids");
        assert_eq!((ag.num_gpus, ag.operation), (8, FixedCollectiveOp::AllGather));
        assert!(MinimaxM4AttnTpWorklet::resolve_config(&rows(1)).indexer_select_ag.is_none());
    }

    #[test]
    fn rows_split_prices_the_last_slice_at_full_context() {
        // 100 rows over 8 ranks: slices of 13 cut from the end, 9 left for rank 0.
        let s = split_indexer_rows(8, 9, &[], &[(1000, 100), (0, 5)]);
        assert_eq!(s.rank_rows, vec![9, 13, 13, 14, 14, 14, 14, 14]);
        assert_eq!(s.heaviest.prefill_query_context_pairs, vec![(13, 1100), (1, 5)]);
        assert_eq!(s.rank_rows.iter().sum::<u32>(), 105);
        // Decode requests: descending context, round-robin from the last rank.
        let d = split_indexer_rows(4, 2, &[10, 50, 30, 20, 40], &[]);
        assert_eq!(d.rank_rows, vec![2, 2, 2, 4]);
        assert_eq!(d.heaviest.decode_kv_lens, vec![48, 49, 8, 9]);
        // One rank: the whole step.
        let one = split_indexer_rows(1, 9, &[], &[(7, 64)]);
        assert_eq!(one.heaviest.prefill_query_context_pairs, vec![(64, 71)]);
        assert_eq!(one.rank_rows, vec![64]);
    }

    #[test]
    fn index_key_is_fp4_values_plus_mx_scales() {
        assert_eq!(index_key_bytes(128), 68);
    }
}
