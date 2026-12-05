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
//! qk_norm_rope_kv_write  per-head QK RMSNorm, partial RoPE, FP8 q,  PLACEHOLDER
//!                    FP8 KV write (page 16)                         (indexer lane's glue kind)
//! indexer_select     index q/k norm+rope+FP4, 4:1 key compression,  PLACEHOLDER
//!                    logits, block max, top-128 blocks              (indexer lane's op)
//! attn_decode        MQA over the 128 selected blocks, decode/verify rows (split_decode | triton, per-point min)
//!                    (`decode_q_len` rows per request)           (sparse_shared_kv_mqa_attention)
//! attn_prefill       the same kind per prefill chunk (trtllm_selected_pages)
//! o_proj             FP8 GEMM  T x 7168 x heads/tp*192             (single_gemm, deepgemm)
//! rs                 [tp>1] reduce-scatter T -> T_shard, BF16      (moe_ep_reduce_scatter)
//! fused_rs           [tp>1] o_proj as one BF16 GEMM + reduce-scatter when
//!                    T_pad >= fused_rs_min_rows                     (cute_gemm_rs)
//! post_norm          residual add + RMSNorm on T_shard (pre-FFN)   (residual_rms_norm)
//! ```
//!
//! The KV vector has one head, so under TP every rank projects and caches it
//! whole (the arch replicates the KV part); the indexer is replicated too
//! (design.md: no cross-rank max), so the index projections, the glue's KV
//! write and `indexer_select` run every row on every rank.
//!
//! Under TP each projection has two paths, both built, one charged per step
//! (as Ergo's B300 path): the unfused FP8 path (gather, then FP8 GEMM; FP8
//! GEMM, then reduce-scatter) and the fused BF16 path (`fused_ag_gemm` /
//! `cute_gemm_rs`, which only run BF16), switched at a row threshold.
//!
//! Placeholders: until the indexer lane lands its kinds, the two indexer-side
//! leaves are `elementwise` byte floors with the bytes each op must move
//! (named `*_placeholder`). They price memory traffic only, so they
//! understate the compute-bound prefill logits. Swapping in the real ops
//! changes only these two slots.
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
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    CuteGemmRsKernel, CuteGemmRsKernelConfig, CuteGemmRsKernelInput, FusedAgGemmKernel,
    FusedAgGemmKernelConfig, FusedAgGemmKernelInput, ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, MoeEpReduceScatterKernel,
    MoeEpReduceScatterKernelConfig, ResidualRmsNormKernel, ResidualRmsNormKernelConfig,
    ResidualRmsNormKernelInput, RowAllGatherKernel, RowAllGatherKernelConfig, SingleGemmKernel,
    SingleGemmKernelConfig, SingleGemmKernelInput, SparseSharedKvMqaAttentionKernel,
    SparseSharedKvMqaAttentionKernelConfig, SparseSharedKvMqaAttentionKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};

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
    /// Index keys pooled into one compressed key.
    pub index_compress_ratio: u32,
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
    pub elementwise_backends: Vec<&'static str>,
    pub sp_collective_backends: Vec<&'static str>,
    /// Backend of the decode/verify launch (`rows_per_request` = decode_q_len).
    pub attn_decode_backends: Vec<&'static str>,
    /// Backend of the per-chunk prefill launch (`rows_per_request` = 0).
    pub attn_prefill_backends: Vec<&'static str>,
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
    pub qk_glue_placeholder: ElementwiseKernelConfig,
    pub indexer_placeholder: ElementwiseKernelConfig,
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
    qk_glue_placeholder: Op<ElementwiseKernel>,
    indexer_placeholder: Op<ElementwiseKernel>,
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
        let gpu = cfg.gpu_name.clone();
        let fp8_gemm = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.gemm_backends.clone(),
            gpu_name: gpu.clone(),
            n: n.into(),
            k: k.into(),
            dtype: DType::Fp8E4m3,
        };
        let ew = |input: u32, output: u32| ElementwiseKernelConfig {
            backends: cfg.elementwise_backends.clone(),
            gpu_name: gpu.clone(),
            input_bytes_per_token: input.into(),
            output_bytes_per_token: output.into(),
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
            ag: has_tp.then(|| RowAllGatherKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: gpu.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
            }),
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
            }),
            // BF16 q + k in; FP8 q + one FP8 KV vector out (cache write).
            qk_glue_placeholder: ew(2 * (heads + 1) * hd, heads * hd + hd),
            // One compressed index key read per key (FP4 + scales), FP16 score out.
            indexer_placeholder: ew(index_key_bytes(cfg.index_head_dim), 2),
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
        let ew = |slot: &str, cfg: &ElementwiseKernelConfig| -> Result<_, BuildError> {
            Ok(Op::new(
                mk(slot),
                Arc::new(ElementwiseKernel::build(mk(slot), cfg.clone(), bridge)?),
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
            qk_glue_placeholder: ew("qk_norm_rope_kv_write_placeholder", &r.qk_glue_placeholder)?,
            indexer_placeholder: ew("indexer_select_placeholder", &r.indexer_placeholder)?,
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
        ch.extend([
            self.qk_glue_placeholder.compile(b),
            self.indexer_placeholder.compile(b),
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
                 top-{} x {}-token blocks, indexer {}x{} c{}]",
                self.name,
                c.tp_size,
                self.r.heads_per_rank,
                c.head_dim,
                c.select_top_k,
                c.select_block,
                c.index_heads,
                c.index_head_dim,
                c.index_compress_ratio
            ),
            child: Box::new(CostNode::Sum(ch)),
        }
    }

    /// Compressed index keys the step's logits read (each request's keys once).
    pub fn index_keys_read(&self, input: &MinimaxM4AttnTpWorkletInput) -> u64 {
        let ratio = self.r.raw_cfg.index_compress_ratio;
        let decode: u64 = input
            .decode_kv_lens
            .iter()
            .map(|&kv| u64::from(kv.div_ceil(ratio)))
            .sum();
        let prefill: u64 = input
            .prefill_chunks
            .iter()
            .map(|&(p, a)| u64::from((p + a).div_ceil(ratio)))
            .sum();
        decode + prefill
    }

    fn eval_attention(&self, input: &MinimaxM4AttnTpWorkletInput, ev: &mut Evaluator) {
        let q_len = self.r.raw_cfg.decode_q_len;
        let n = input.decode_kv_lens.len() as u64;
        let decode = if n == 0 {
            None
        } else {
            let sum: u64 = input.decode_kv_lens.iter().map(|&kv| u64::from(kv)).sum();
            Some(SparseSharedKvMqaAttentionKernelInput {
                num_rows: u32::try_from(n * u64::from(q_len)).unwrap_or(u32::MAX),
                context_len: u32::try_from(sum.div_ceil(n)).unwrap_or(u32::MAX),
            })
        };
        match decode {
            Some(i) => push(&self.attn_decode, i, false, ev),
            None => push(
                &self.attn_decode,
                SparseSharedKvMqaAttentionKernelInput {
                    num_rows: 0,
                    context_len: 0,
                },
                true,
                ev,
            ),
        }
        // One launch per prefill chunk, summed into the one leaf; the slot
        // input records the chunks' total rows at the longest context.
        let mut acc = LeafMetrics::ZERO;
        let (mut rows, mut ctx) = (0u32, 0u32);
        for &(prefix, append) in &input.prefill_chunks {
            let i = SparseSharedKvMqaAttentionKernelInput {
                num_rows: append,
                context_len: prefix + append,
            };
            acc.add(self.attn_prefill.kernel.eval(&i));
            rows += append;
            ctx = ctx.max(prefix + append);
        }
        let summary = SparseSharedKvMqaAttentionKernelInput {
            num_rows: rows,
            context_len: ctx,
        };
        ev.push(acc, || summary.clone().into());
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
        let use_ag = self.fused_ag.is_some() && !zero && t_pad >= c.fused_ag_min_rows;
        let use_rs = self.fused_rs.is_some() && !zero && t_pad >= c.fused_rs_min_rows;
        if let Some(op) = &self.ag {
            push(op, coll.clone(), zero || use_ag, ev);
        }
        push(&self.qkv_index_proj, SingleGemmKernelInput { m: t }, zero || use_ag, ev);
        if let Some(op) = &self.fused_ag {
            push(op, FusedAgGemmKernelInput { m: t_pad }, !use_ag, ev);
        }
        push(
            &self.qk_glue_placeholder,
            ElementwiseKernelInput { num_tokens: t },
            zero,
            ev,
        );
        let keys = u32::try_from(self.index_keys_read(input)).unwrap_or(u32::MAX);
        push(
            &self.indexer_placeholder,
            ElementwiseKernelInput { num_tokens: keys },
            keys == 0,
            ev,
        );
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
            index_compress_ratio: 4,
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
            elementwise_backends: vec!["triton_vllm"],
            sp_collective_backends: vec!["mnnvl_lamport"],
            attn_decode_backends: vec!["split_decode"],
            attn_prefill_backends: vec!["trtllm_selected_pages"],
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
    fn index_key_is_fp4_values_plus_mx_scales() {
        assert_eq!(index_key_bytes(128), 68);
    }
}
