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
//! in_norm            residual add + RMSNorm on T_shard              (residual_rms_norm;
//!                    tp 1 + MXFP8 GEMM: the same launch also casts the operand, rms_norm_mxfp8)
//! ag                 [tp>1] all-gather T_shard -> T, BF16          (row_all_gather)
//! qkv_index_proj     MXFP8 GEMM T x (heads/tp*256 + 256 + 16*128 + 128) x 7168
//!                    (q of this rank, the shared KV vector, W_IQ, W_IK)  (single_gemm)
//! fused_ag           [tp>1] the same projection as one BF16 fused
//!                    all-gather + GEMM, charged when faster          (fused_ag_gemm)
//! prologue           q/k norm + partial RoPE + FP8 q / KV write, and (fused) the
//!                    pooled NVFP4 index keys                         (AttentionPrologueOp)
//! indexer            block selection over the official index cache (CompressedBlockIndexerOp)
//! indexer_select_ag  [tp>1, indexer_split = rows] all-gather of every row's
//!                    top-128 block ids (int32), 512 B per row, the busiest
//!                    rank's rows per peer                         (fixed_collective, nccl)
//! attn_decode        MQA over the 128 selected blocks, decode/verify rows
//!                    (`decode_q_len` rows per request)           (sparse_shared_kv_mqa_attention)
//! attn_prefill       the same kind per prefill chunk
//! o_proj             MXFP8 GEMM T x 7168 x heads/tp*192            (single_gemm)
//! rs                 [tp>1] reduce-scatter T -> T_shard, BF16      (moe_ep_reduce_scatter)
//! fused_rs           [tp>1] o_proj as one BF16 GEMM + reduce-scatter, charged
//!                    when faster                                    (cute_gemm_rs)
//! post_norm          residual add + RMSNorm on T_shard (pre-FFN)   (residual_rms_norm;
//!                    none with `post_norm_in_moe`: NVFP4 MegaMoE prices it)
//! ```
//!
//! The KV vector has one head, so under TP every rank projects and caches it
//! whole (the arch replicates the KV part), and so is the compressed index
//! cache. The indexer's block score is a max over all 16 index heads, so it is
//! never split by heads (that would need a cross-rank max of every score row).
//! `indexer_split` chooses how its work lands on the TP ranks:
//!
//! - `replicated`: every rank runs the whole indexer on every row.
//! - `rows`: each rank scores and selects only a contiguous 1/tp slice of
//!   each request piece's query rows, then the ranks all-gather the selected
//!   block ids (every rank's attention heads need every row's selection).
//!   The slices are cut from the end, so the last rank holds
//!   `ceil(rows / tp)` rows at the piece's full context: the heaviest slice,
//!   and the one priced (decode requests go round-robin by descending
//!   context, the longest to that same rank). The index keys are written on
//!   every row of every rank: each rank's rows attend the request's whole
//!   history, so every rank needs every new key.
//!
//! The index projections (W_IQ, W_IK) stay in the replicated `qkv_index_proj`
//! GEMM under both modes.
//!
//! Under TP each projection has two paths, both built, one charged per step
//! (as Ergo's B300 path): gather then MXFP8 GEMM (MXFP8 GEMM then
//! reduce-scatter), or the fused BF16 path (`fused_ag_gemm` / `cute_gemm_rs`,
//! which only run BF16); the faster at the step's shape is charged from a row
//! threshold on.
//!
//! The decode attention launch covers every decode request of the group: one
//! call at the group's total rows and mean context (the kernel's input is one
//! context). The prefill leaf sums one call per chunk.
//!
//! FP8 activation quantization before each projection GEMM is taken as fused
//! into the producing kernel (norm / attention epilogue), as a well-configured
//! engine does; it is not a separate leaf. The lookahead-2 indexer input
//! (layer n-2's residual) is priced as the gathered input of this layer, so
//! the q/KV and index projections share one GEMM: same kernels at another
//! position (design.md "modeled serial").

use std::sync::Arc;

use crate::common::Fabric;
use crate::op::attention::attention_prologue::{
    pooled_index_prologue_config, shared_kv_norm_rope_write_config, AttentionPrologueConfig,
    AttentionPrologueOp, PooledIndexKeys,
};
use crate::op::attention::compressed_block_indexer::{
    CompressedBlockIndexerOp, CompressedBlockIndexerOpConfig, CompressedBlockIndexerOpInput,
    OFFICIAL_INDEX_PAGE_TOKENS,
};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    CuteGemmRsKernel, CuteGemmRsKernelConfig, CuteGemmRsKernelInput, FixedCollectiveKernel,
    FixedCollectiveKernelConfig, FixedCollectiveKernelInput, FixedCollectiveOp, FusedAgGemmKernel,
    FusedAgGemmKernelConfig, FusedAgGemmKernelInput, MoeEpReduceScatterKernel,
    MoeEpReduceScatterKernelConfig, ResidualRmsNormKernel, ResidualRmsNormKernelConfig,
    ResidualRmsNormKernelInput, RmsNormMxfp8Kernel, RmsNormMxfp8KernelConfig,
    RmsNormMxfp8KernelInput, RowAllGatherKernel, RowAllGatherKernelConfig, SingleGemmKernel,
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

/// Bytes of one compressed index key (centroid row) in the cache: NVFP4, E2M1
/// codes plus one E4M3 scale per 16 values (MSA nv_dev E2E_DEFINITIONS.md
/// section 1.1 "Index-K compression"; `idx_cache` [blocks, 4, 64] +
/// `idx_cache_scales` [blocks, 4, 8]).
pub fn index_key_bytes(index_head_dim: u32) -> u32 {
    index_head_dim / 2 + index_head_dim.div_ceil(16)
}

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
    pub max_model_len: u32,
    /// Tokens per selection block.
    pub select_block: u32,
    /// Blocks every query row attends to.
    pub select_top_k: u32,
    /// Query rows per decode request (1 + draft tokens on a verify pass).
    pub decode_q_len: u32,
    pub max_total_tokens: u32,
    /// Padded rows from which the fused BF16 all-gather + GEMM competes with
    /// the gather + GEMM (`u32::MAX`: never).
    pub fused_ag_min_rows: u32,
    /// Padded rows from which the fused BF16 GEMM + reduce-scatter competes
    /// with the GEMM + reduce-scatter (`u32::MAX`: never).
    pub fused_rs_min_rows: u32,
    pub gemm_backends: Vec<&'static str>,
    /// Element format of the projection GEMMs (MXFP8 for the released M4);
    /// `gemm_backends` must take it.
    pub gemm_dtype: DType,
    pub fused_ag_backends: Vec<&'static str>,
    pub fused_rs_backends: Vec<&'static str>,
    pub norm_backends: Vec<&'static str>,
    /// Backends of the input norm with the fused residual add and MXFP8 cast
    /// (`rms_norm_mxfp8`, residual). Used when the norm feeds the MXFP8
    /// projection GEMM on the same rank (`tp_size == 1`, `gemm_dtype` MXFP8).
    pub norm_mxfp8_backends: Vec<&'static str>,
    /// The post-attention norm is priced by the MoE worklet instead (NVFP4
    /// MegaMoE: one `rms_norm_mxfp8` launch that also writes the routed NVFP4
    /// operand); this sublayer then has no `post_norm` leaf.
    pub post_norm_in_moe: bool,
    pub sp_collective_backends: Vec<&'static str>,
    /// `Some`: the one-launch prologue (`qk_norm_rope_fp8_kv_write_pooled_index`,
    /// these backends) writes the q/k glue's outputs and the index keys.
    /// `None`: the shared-K/V glue (`glue_backends`) and the indexer's own
    /// key leaves.
    pub fused_prologue_backends: Option<Vec<&'static str>>,
    /// QK glue (`qk_norm_rope_fp8_kv_write`) of the separate prologue.
    pub glue_backends: Vec<&'static str>,
    /// Indexer key-path backends (separate prologue only): the compressor and
    /// cache store (`tilelang`), the decode compressor placeholder.
    pub indexer_kv_backends: Vec<&'static str>,
    pub indexer_elementwise_backends: Vec<&'static str>,
    /// Backends of the decode/verify launch (`rows_per_request` = decode_q_len).
    pub attn_decode_backends: Vec<&'static str>,
    /// Backends of the per-chunk prefill launch (`rows_per_request` = 0).
    pub attn_prefill_backends: Vec<&'static str>,
    /// Placement of the indexer's work on the TP ranks.
    pub indexer_split: IndexerSplit,
}

#[derive(Clone, Debug)]
pub struct MinimaxM4AttnTpWorkletResolved {
    pub raw_cfg: MinimaxM4AttnTpWorkletConfig,
    pub heads_per_rank: u32,
    pub in_norm: ResidualNormConfig,
    pub ag: Option<RowAllGatherKernelConfig>,
    pub qkv_index_proj: SingleGemmKernelConfig,
    pub fused_ag: Option<FusedAgGemmKernelConfig>,
    pub prologue: AttentionPrologueConfig,
    pub indexer: CompressedBlockIndexerOpConfig,
    /// Present when the indexer is split by rows across `tp > 1` ranks: the
    /// all-gather of the selected block ids.
    pub indexer_select_ag: Option<FixedCollectiveKernelConfig>,
    pub attn_decode: SparseSharedKvMqaAttentionKernelConfig,
    pub attn_prefill: SparseSharedKvMqaAttentionKernelConfig,
    pub o_proj: SingleGemmKernelConfig,
    pub rs: Option<MoeEpReduceScatterKernelConfig>,
    pub fused_rs: Option<CuteGemmRsKernelConfig>,
    /// `None` when the MoE worklet prices it (`post_norm_in_moe`).
    pub post_norm: Option<ResidualNormConfig>,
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

/// A residual add + RMSNorm of the attention sublayer (in_norm, post_norm):
/// BF16 out (`residual_rms_norm`), or the same launch also casting to MXFP8
/// for the consumer (`rms_norm_mxfp8`, residual): the tp-1 in_norm feeding
/// the MXFP8 projection.
#[derive(Clone, Debug)]
pub enum ResidualNormConfig {
    Bf16(ResidualRmsNormKernelConfig),
    Mxfp8(RmsNormMxfp8KernelConfig),
}

pub(crate) enum ResidualNormOp {
    Bf16(Op<ResidualRmsNormKernel>),
    Mxfp8(Op<RmsNormMxfp8Kernel>),
}

impl ResidualNormOp {
    pub(crate) fn build(
        name: String,
        cfg: &ResidualNormConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Ok(match cfg {
            ResidualNormConfig::Bf16(c) => Self::Bf16(Op::new(
                name.clone(),
                Arc::new(ResidualRmsNormKernel::build(name, c.clone(), bridge)?),
            )),
            ResidualNormConfig::Mxfp8(c) => Self::Mxfp8(Op::new(
                name.clone(),
                Arc::new(RmsNormMxfp8Kernel::build(name, c.clone(), bridge)?),
            )),
        })
    }

    pub(crate) fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Bf16(op) => op.compile(b),
            Self::Mxfp8(op) => op.compile(b),
        }
    }

    /// Charges `rows` rows, or nothing when `zero`.
    pub(crate) fn push(&self, rows: u32, zero: bool, ev: &mut Evaluator) {
        match self {
            Self::Bf16(op) => push(op, ResidualRmsNormKernelInput { m: rows }, zero, ev),
            Self::Mxfp8(op) => push(op, RmsNormMxfp8KernelInput { num_tokens: rows }, zero, ev),
        }
    }
}

pub struct MinimaxM4AttnTpWorklet {
    pub name: String,
    r: MinimaxM4AttnTpWorkletResolved,
    in_norm: ResidualNormOp,
    ag: Option<Op<RowAllGatherKernel>>,
    qkv_index_proj: Op<SingleGemmKernel>,
    fused_ag: Option<Op<FusedAgGemmKernel>>,
    prologue: AttentionPrologueOp,
    indexer: CompressedBlockIndexerOp,
    indexer_select_ag: Option<Op<FixedCollectiveKernel>>,
    attn_decode: Op<SparseSharedKvMqaAttentionKernel>,
    attn_prefill: Op<SparseSharedKvMqaAttentionKernel>,
    o_proj: Op<SingleGemmKernel>,
    rs: Option<Op<MoeEpReduceScatterKernel>>,
    fused_rs: Option<Op<CuteGemmRsKernel>>,
    post_norm: Option<ResidualNormOp>,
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
        let gpu = cfg.gpu_name.clone();
        let gemm = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.gemm_backends.clone(),
            gpu_name: gpu.clone(),
            n: n.into(),
            k: k.into(),
            dtype: cfg.gemm_dtype,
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
        let prologue = prologue_config(cfg, heads);
        MinimaxM4AttnTpWorkletResolved {
            heads_per_rank: heads,
            in_norm: if !has_tp
                && cfg.gemm_dtype == DType::Mxfp8E4m3
                && !cfg.norm_mxfp8_backends.is_empty()
            {
                ResidualNormConfig::Mxfp8(RmsNormMxfp8KernelConfig {
                    backends: cfg.norm_mxfp8_backends.clone(),
                    gpu_name: gpu.clone(),
                    hidden: cfg.hidden_size,
                    return_bf16: false,
                    residual: true,
                    extra_sf_layout: None,
                    nvfp4_out: false,
                    dtype: DType::Bf16,
                    max_tokens_per_rank: cfg.max_total_tokens,
                })
            } else {
                ResidualNormConfig::Bf16(res_norm())
            },
            ag: has_tp.then(|| RowAllGatherKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: gpu.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
                extra_total_tokens: Vec::new(),
            }),
            // q heads of this rank, the one shared KV vector and the indexer's
            // W_IQ (16 x 128) + W_IK (128), the last three replicated.
            qkv_index_proj: gemm(proj_n, cfg.hidden_size),
            fused_ag: has_tp.then(|| FusedAgGemmKernelConfig {
                backends: cfg.fused_ag_backends.clone(),
                gpu_name: gpu.clone(),
                num_gpus: cfg.tp_size,
                n: proj_n.into(),
                k: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink,
            }),
            // All 16 index heads on every rank; `indexer_split` picks the rows.
            indexer: indexer_config(cfg, prologue.writes_index_keys()),
            prologue,
            indexer_select_ag: (has_tp && cfg.indexer_split == IndexerSplit::Rows).then(|| {
                nccl_collective(&gpu, cfg.tp_size, FixedCollectiveOp::AllGather)
            }),
            attn_decode: sparse_attention_config(
                cfg,
                heads,
                cfg.decode_q_len,
                &cfg.attn_decode_backends,
            ),
            attn_prefill: sparse_attention_config(cfg, heads, 0, &cfg.attn_prefill_backends),
            o_proj: gemm(cfg.hidden_size, o_k),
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
            }),
            post_norm: (!cfg.post_norm_in_moe).then(|| ResidualNormConfig::Bf16(res_norm())),
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4AttnTpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        fn op<K: Probe, C: Clone>(
            name: String,
            cfg: &C,
            bridge: &PerfApiBridge,
            build: impl FnOnce(String, C, &PerfApiBridge) -> Result<K, BuildError>,
        ) -> Result<Op<K>, BuildError> {
            Ok(Op::new(
                name.clone(),
                Arc::new(build(name, cfg.clone(), bridge)?),
            ))
        }
        Ok(Self {
            in_norm: ResidualNormOp::build(mk("in_norm"), &r.in_norm, bridge)?,
            ag: r
                .ag
                .as_ref()
                .map(|c| op(mk("ag"), c, bridge, RowAllGatherKernel::build))
                .transpose()?,
            qkv_index_proj: op(
                mk("qkv_index_proj"),
                &r.qkv_index_proj,
                bridge,
                SingleGemmKernel::build,
            )?,
            fused_ag: r
                .fused_ag
                .as_ref()
                .map(|c| op(mk("fused_ag"), c, bridge, FusedAgGemmKernel::build))
                .transpose()?,
            prologue: AttentionPrologueOp::build(&name, &r.prologue, bridge)?,
            indexer: CompressedBlockIndexerOp::build(
                mk("indexer"),
                CompressedBlockIndexerOp::resolve(&r.indexer),
                bridge,
            )?,
            indexer_select_ag: r
                .indexer_select_ag
                .as_ref()
                .map(|c| {
                    op(
                        mk("indexer_select_ag"),
                        c,
                        bridge,
                        FixedCollectiveKernel::build,
                    )
                })
                .transpose()?,
            attn_decode: op(
                mk("attn_decode"),
                &r.attn_decode,
                bridge,
                SparseSharedKvMqaAttentionKernel::build,
            )?,
            attn_prefill: op(
                mk("attn_prefill"),
                &r.attn_prefill,
                bridge,
                SparseSharedKvMqaAttentionKernel::build,
            )?,
            o_proj: op(mk("o_proj"), &r.o_proj, bridge, SingleGemmKernel::build)?,
            rs: r
                .rs
                .as_ref()
                .map(|c| op(mk("rs"), c, bridge, MoeEpReduceScatterKernel::build))
                .transpose()?,
            fused_rs: r
                .fused_rs
                .as_ref()
                .map(|c| op(mk("fused_rs"), c, bridge, CuteGemmRsKernel::build))
                .transpose()?,
            post_norm: r
                .post_norm
                .as_ref()
                .map(|c| ResidualNormOp::build(mk("post_norm"), c, bridge))
                .transpose()?,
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
        ch.extend([self.prologue.compile(b), self.indexer.compile(b)]);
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
        if let Some(op) = &self.post_norm {
            ch.push(op.compile(b));
        }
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
                if self.indexer_select_ag.is_some() {
                    ", rows split over tp"
                } else {
                    ""
                }
            ),
            child: Box::new(CostNode::Sum(ch)),
        }
    }

    pub fn eval(&self, input: &MinimaxM4AttnTpWorkletInput, ev: &mut Evaluator) {
        let c = &self.r.raw_cfg;
        let t = input.num_tokens;
        let zero = t == 0;
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![input.shard_tokens; c.tp_size as usize],
        };
        self.in_norm
            .push(input.shard_tokens, input.shard_tokens == 0, ev);
        let t_pad = input.shard_tokens * c.tp_size;
        // The fused BF16 path is a candidate from `fused_*_min_rows` rows; the
        // faster of the two paths at this step's shape is charged.
        let time = |m: LeafMetrics| m.m.time_ms;
        let unfused_ag = if zero {
            0.0
        } else {
            self.ag
                .as_ref()
                .map_or(0.0, |op| time(op.kernel.eval(&coll)))
                + time(
                    self.qkv_index_proj
                        .kernel
                        .eval(&SingleGemmKernelInput { m: t }),
                )
        };
        let unfused_rs = if zero {
            0.0
        } else {
            self.rs
                .as_ref()
                .map_or(0.0, |op| time(op.kernel.eval(&coll)))
                + time(self.o_proj.kernel.eval(&SingleGemmKernelInput { m: t }))
        };
        let use_ag = !zero
            && t_pad >= c.fused_ag_min_rows
            && self.fused_ag.as_ref().is_some_and(|op| {
                time(op.kernel.eval(&FusedAgGemmKernelInput { m: t_pad })) < unfused_ag
            });
        let use_rs = !zero
            && t_pad >= c.fused_rs_min_rows
            && self.fused_rs.as_ref().is_some_and(|op| {
                time(op.kernel.eval(&CuteGemmRsKernelInput { m: t_pad })) < unfused_rs
            });
        if let Some(op) = &self.ag {
            push(op, coll.clone(), zero || use_ag, ev);
        }
        push(
            &self.qkv_index_proj,
            SingleGemmKernelInput { m: t },
            zero || use_ag,
            ev,
        );
        if let Some(op) = &self.fused_ag {
            push(op, FusedAgGemmKernelInput { m: t_pad }, !use_ag, ev);
        }
        let requests = (input.decode_kv_lens.len() + input.prefill_chunks.len()) as u32;
        self.prologue.eval(t, requests, ev);
        let all_rows =
            sparse_indexer_input(c.decode_q_len, &input.decode_kv_lens, &input.prefill_chunks);
        if let Some(op) = &self.indexer_select_ag {
            let split = split_indexer_rows(
                c.tp_size,
                c.decode_q_len,
                &input.decode_kv_lens,
                &input.prefill_chunks,
            );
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
        eval_sparse_attention(
            &self.attn_decode,
            &self.attn_prefill,
            c.decode_q_len,
            &input.decode_kv_lens,
            &input.prefill_chunks,
            ev,
        );
        push(
            &self.o_proj,
            SingleGemmKernelInput { m: t },
            zero || use_rs,
            ev,
        );
        if let Some(op) = &self.rs {
            push(op, coll, zero || use_rs, ev);
        }
        if let Some(op) = &self.fused_rs {
            push(op, CuteGemmRsKernelInput { m: t_pad }, !use_rs, ev);
        }
        if let Some(op) = &self.post_norm {
            op.push(input.shard_tokens, input.shard_tokens == 0, ev);
        }
    }
}

/// An equal-count NCCL byte collective over `ranks` NVLink peers
/// (`fixed_collective`).
pub(crate) fn nccl_collective(
    gpu_name: &str,
    ranks: u32,
    operation: FixedCollectiveOp,
) -> FixedCollectiveKernelConfig {
    FixedCollectiveKernelConfig {
        backends: vec!["nccl"],
        gpu_name: gpu_name.to_string(),
        num_gpus: ranks,
        operation,
        fabric: Fabric::Nvlink,
        extra_bytes_per_peer: Vec::new(),
    }
}

/// The attention prologue over `q_heads` query heads: the one-launch pooled
/// index write (`fused_prologue_backends`) or the shared-K/V glue alone.
pub(crate) fn prologue_config(
    cfg: &MinimaxM4AttnTpWorkletConfig,
    q_heads: u32,
) -> AttentionPrologueConfig {
    let glue = shared_kv_norm_rope_write_config(
        &cfg.gpu_name,
        cfg.glue_backends.clone(),
        q_heads,
        cfg.head_dim,
        cfg.rope_dim,
        cfg.select_block,
    );
    match &cfg.fused_prologue_backends {
        Some(backends) => AttentionPrologueConfig::Fused(pooled_index_prologue_config(
            &glue,
            backends.clone(),
            PooledIndexKeys {
                head_dim: cfg.index_head_dim,
                rope_dim: cfg.index_rope_dim,
                pool_tokens: cfg.index_compress_ratio,
                block_tokens: cfg.select_block,
                page_tokens: OFFICIAL_INDEX_PAGE_TOKENS,
            },
        )),
        None => AttentionPrologueConfig::Separate(glue),
    }
}

/// The block indexer of one rank: all index heads, at most
/// `max_total_tokens` rows.
pub(crate) fn indexer_config(
    cfg: &MinimaxM4AttnTpWorkletConfig,
    keys_written_in_prologue: bool,
) -> CompressedBlockIndexerOpConfig {
    CompressedBlockIndexerOpConfig {
        gpu_name: cfg.gpu_name.clone(),
        num_heads: cfg.index_heads,
        head_dim: cfg.index_head_dim,
        rope_dim: cfg.index_rope_dim,
        compress_ratio: cfg.index_compress_ratio,
        select_block_size: cfg.select_block,
        select_topk_blocks: cfg.select_top_k,
        keys_written_in_prologue,
        decode_next_n: cfg.decode_q_len,
        max_model_len: cfg.max_model_len,
        max_tokens_per_rank: cfg.max_total_tokens,
        kv_backends: cfg.indexer_kv_backends.clone(),
        elementwise_backends: cfg.indexer_elementwise_backends.clone(),
    }
}

/// The MSA2 sparse attention launch over `q_heads` heads
/// (`rows_per_request` 0: one prefill chunk per call).
pub(crate) fn sparse_attention_config(
    cfg: &MinimaxM4AttnTpWorkletConfig,
    q_heads: u32,
    rows_per_request: u32,
    backends: &[&'static str],
) -> SparseSharedKvMqaAttentionKernelConfig {
    SparseSharedKvMqaAttentionKernelConfig {
        backends: backends.to_vec(),
        gpu_name: cfg.gpu_name.clone(),
        num_q_heads: q_heads.into(),
        qk_dim: cfg.head_dim.into(),
        rope_dim: cfg.rope_dim.into(),
        v_dim: cfg.v_head_dim.into(),
        block_size: cfg.select_block,
        top_k_blocks: cfg.select_top_k,
        rows_per_request,
        q_dtype: DType::Fp8E4m3,
        kv_dtype: DType::Fp8E4m3,
    }
}

/// One step's indexer rows under `indexer_split = rows`.
#[derive(Clone, Debug)]
struct IndexerRowSplit {
    /// The last rank's indexer input: of each prefill piece the final
    /// `ceil(append / tp)` query rows at its full context, and every tp-th
    /// decode request by descending context starting with the longest.
    heaviest: CompressedBlockIndexerOpInput,
    /// Query rows (prefill + decode) each rank selects for.
    rank_rows: Vec<u32>,
}

/// Splits each prefill piece's query rows into `tp` contiguous slices cut
/// from the end (the last rank takes the final `ceil(append / tp)` rows, so
/// it holds the most rows at the longest context) and deals decode requests
/// round-robin by descending context from the last rank.
fn split_indexer_rows(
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
    let mut kv_lens = Vec::with_capacity(decode_kv_lens.len() * q_len as usize);
    for &kv in decode_kv_lens {
        let first = kv.saturating_sub(q_len);
        kv_lens.extend((0..q_len).map(|i| first + i));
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
    let decode = if n == 0 {
        SparseSharedKvMqaAttentionKernelInput {
            num_rows: 0,
            context_len: 0,
        }
    } else {
        let sum: u64 = decode_kv_lens.iter().map(|&kv| u64::from(kv)).sum();
        SparseSharedKvMqaAttentionKernelInput {
            num_rows: u32::try_from(n * u64::from(q_len)).unwrap_or(u32::MAX),
            context_len: u32::try_from(sum.div_ceil(n)).unwrap_or(u32::MAX),
        }
    };
    push(attn_decode, decode, n == 0, ev);
    eval_sparse_prefill(attn_prefill, prefill_chunks, ev);
}

/// The prefill leaf: one launch per chunk, summed (its slot input records the
/// chunks' total rows at the longest context).
pub(crate) fn eval_sparse_prefill(
    attn_prefill: &Op<SparseSharedKvMqaAttentionKernel>,
    prefill_chunks: &[(u32, u32)],
    ev: &mut Evaluator,
) {
    let mut acc = LeafMetrics::ZERO;
    let (mut rows, mut ctx) = (0u32, 0u32);
    for &(prefix, append) in prefill_chunks {
        acc.add_fanin(
            attn_prefill
                .kernel
                .eval(&SparseSharedKvMqaAttentionKernelInput {
                    num_rows: append,
                    context_len: prefix + append,
                }),
        );
        rows += append;
        ctx = ctx.max(prefix + append);
    }
    let summary = SparseSharedKvMqaAttentionKernelInput {
        num_rows: rows,
        context_len: ctx,
    };
    ev.push(acc, || summary.into());
}

pub(crate) fn push<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = if zero {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input)
    };
    ev.push(metrics, || input.into());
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
            max_model_len: 262_144,
            select_block: 16,
            select_top_k: 128,
            decode_q_len: 8,
            max_total_tokens: 8192,
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            gemm_backends: vec!["deepgemm_mxfp8"],
            gemm_dtype: DType::Mxfp8E4m3,
            fused_ag_backends: vec!["vllm_symm_mem"],
            fused_rs_backends: vec!["vllm_cutedsl"],
            norm_backends: vec!["vllm_cuda"],
            norm_mxfp8_backends: vec!["tilelang"],
            post_norm_in_moe: false,
            sp_collective_backends: vec!["mnnvl_lamport"],
            fused_prologue_backends: Some(vec!["cuda_one_launch"]),
            glue_backends: vec!["triton_shared_kv"],
            indexer_kv_backends: vec!["tilelang"],
            indexer_elementwise_backends: vec!["triton"],
            attn_decode_backends: vec!["split_decode"],
            attn_prefill_backends: vec!["fa4_paged_prefill"],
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
        assert_eq!(r.attn_decode.num_q_heads, 16);
        assert_eq!(
            (
                r.attn_decode.rows_per_request,
                r.attn_prefill.rows_per_request
            ),
            (8, 0)
        );
    }

    #[test]
    fn tp1_is_the_dp_rank_without_collectives() {
        let r = MinimaxM4AttnTpWorklet::resolve_config(&cfg(1));
        assert_eq!(r.qkv_index_proj.n, 128 * 256 + 256 + 16 * 128 + 128);
        assert_eq!(r.o_proj.k, 128 * 192);
        assert!(r.ag.is_none() && r.rs.is_none() && r.fused_ag.is_none() && r.fused_rs.is_none());
    }

    /// Catches the fused cast charged where the norm output is gathered in
    /// BF16 first (tp > 1).
    #[test]
    fn mxfp8_in_norm_only_where_it_feeds_the_local_gemm() {
        match MinimaxM4AttnTpWorklet::resolve_config(&cfg(1)).in_norm {
            ResidualNormConfig::Mxfp8(c) => {
                assert!(c.residual && !c.return_bf16 && c.max_tokens_per_rank == 8192)
            }
            other => panic!("tp 1 MXFP8 should fuse the cast, got {other:?}"),
        }
        assert!(matches!(
            MinimaxM4AttnTpWorklet::resolve_config(&cfg(8)).in_norm,
            ResidualNormConfig::Bf16(_)
        ));
    }

    /// The fused prologue writes the index keys (the indexer drops its key
    /// leaves); without it the glue runs and the indexer writes them.
    #[test]
    fn the_fused_prologue_takes_over_the_index_key_writes() {
        let fused = MinimaxM4AttnTpWorklet::resolve_config(&cfg(1));
        match &fused.prologue {
            AttentionPrologueConfig::Fused(p) => {
                assert_eq!(
                    (
                        p.num_qo_heads.get(),
                        p.index_page_tokens,
                        p.index_pool_tokens
                    ),
                    (128, 128, 4)
                )
            }
            other => panic!("expected the fused prologue, got {other:?}"),
        }
        assert!(fused.indexer.keys_written_in_prologue);
        let separate = MinimaxM4AttnTpWorklet::resolve_config(&MinimaxM4AttnTpWorkletConfig {
            fused_prologue_backends: None,
            ..cfg(8)
        });
        assert!(matches!(
            separate.prologue,
            AttentionPrologueConfig::Separate(_)
        ));
        assert!(!separate.indexer.keys_written_in_prologue);
    }

    #[test]
    fn post_norm_moves_to_the_moe_worklet_on_request() {
        assert!(MinimaxM4AttnTpWorklet::resolve_config(&cfg(1))
            .post_norm
            .is_some());
        let moe = MinimaxM4AttnTpWorkletConfig {
            post_norm_in_moe: true,
            ..cfg(1)
        };
        assert!(MinimaxM4AttnTpWorklet::resolve_config(&moe)
            .post_norm
            .is_none());
    }

    #[test]
    #[should_panic(expected = "must divide")]
    fn heads_must_divide_by_tp() {
        MinimaxM4AttnTpWorklet::resolve_config(&cfg(3));
    }

    #[test]
    fn rows_split_adds_the_block_id_gather_only_under_tp() {
        assert!(MinimaxM4AttnTpWorklet::resolve_config(&cfg(8))
            .indexer_select_ag
            .is_none());
        let rows = |tp| MinimaxM4AttnTpWorkletConfig {
            indexer_split: IndexerSplit::Rows,
            ..cfg(tp)
        };
        let ag = MinimaxM4AttnTpWorklet::resolve_config(&rows(8))
            .indexer_select_ag
            .expect("rows under tp 8 gathers block ids");
        assert_eq!(
            (ag.num_gpus, ag.operation),
            (8, FixedCollectiveOp::AllGather)
        );
        assert!(MinimaxM4AttnTpWorklet::resolve_config(&rows(1))
            .indexer_select_ag
            .is_none());
    }

    #[test]
    fn rows_split_prices_the_last_slice_at_full_context() {
        // 100 rows over 8 ranks: slices of 13 cut from the end, 9 left for rank 0.
        let s = split_indexer_rows(8, 9, &[], &[(1000, 100), (0, 5)]);
        assert_eq!(s.rank_rows, vec![9, 13, 13, 14, 14, 14, 14, 14]);
        assert_eq!(
            s.heaviest.prefill_query_context_pairs,
            vec![(13, 1100), (1, 5)]
        );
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
    fn index_key_is_fp4_values_plus_e4m3_scales() {
        assert_eq!(index_key_bytes(128), 72);
    }
}
