//! MiniMax-M4 MSA2 attention sublayer with request-owned attention and
//! TP-sharded projections (`MinimaxM4AttnOwnerTpWorklet`), the deployment of
//! the M4 tech report §3.3.1 ("we shard the QK GEMM along its output
//! dimension and the O GEMM along its input dimension ... each device
//! initially belongs to a different data-parallel group").
//!
//! Every rank of a projection group of `tp_size` ranks owns its own requests:
//! their shared KV vector, index cache, indexer and all-head attention live
//! on that rank only (no KV or indexer replication). Only the large
//! projections (W_q, W_o) are sharded by heads over the group; the small
//! owner-side projections (the shared KV vector, W_IQ, W_IK) are replicated
//! and run on the owner's rows.
//!
//! ```text
//! in_norm        residual add + RMSNorm on the owner's rows          (residual_rms_norm)
//! ag             all-gather the group's rows, BF16 (ragged: rows per owner) (row_all_gather)
//! q_proj         MXFP8 GEMM T x (heads/tp * 256) x 7168, all group rows (single_gemm)
//! q_to_owner     each rank sends every owner its rows of this rank's q heads:
//!                the reduce-scatter traffic pattern at hidden heads/tp*128
//!                (bf16-equivalent bytes of FP8 q), priced as that measured kind
//!                (moe_ep_reduce_scatter; its in-kernel sum is extra work: upper bound)
//! owner core     max over the group's owners of:                    (CostNode::Max)
//!   owner_proj     MXFP8 GEMM rows x (256 + 16*128 + 128) x 7168    (single_gemm)
//!   prologue       all heads: q/k norm + RoPE + FP8 q / KV write (+ pooled index keys)
//!   indexer        block selection on the owner's requests (CompressedBlockIndexerOp)
//!   attn_decode / attn_prefill  sparse_shared_kv_mqa_attention, all heads
//! o_to_heads     each owner sends every rank its rows of that rank's heads
//!                (FP8 o, the O GEMM input): the all-gather traffic pattern
//!                at hidden heads/tp*96 (bf16-equivalent bytes)    (row_all_gather)
//! o_proj         MXFP8 GEMM T x 7168 x heads/tp*192                (single_gemm)
//! rs             reduce-scatter the partial sums back to the owners, BF16 (moe_ep_reduce_scatter)
//! post_norm      residual add + RMSNorm on the owner's rows          (residual_rms_norm;
//!                none with `post_norm_in_moe`)
//! ```
//!
//! The two exchange legs are standalone launches here; the report fuses the
//! q scatter into the QK GEMM epilogue and the reduce-scatter into the O GEMM,
//! so these leaves are upper bounds. The row-wise leaves outside the owner
//! core (norms) are priced at the busiest owner's rows; the collectives take
//! the ragged per-owner rows; the core is maxed over owners because each
//! owner runs its own requests concurrently.

use std::sync::Arc;

use crate::common::Fabric;
use crate::op::attention::attention_prologue::{AttentionPrologueConfig, AttentionPrologueOp};
use crate::op::attention::compressed_block_indexer::{
    CompressedBlockIndexerOp, CompressedBlockIndexerOpConfig,
};
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig, ResidualRmsNormKernel,
    ResidualRmsNormKernelConfig, ResidualRmsNormKernelInput, RowAllGatherKernel,
    RowAllGatherKernelConfig, SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
    SparseSharedKvMqaAttentionKernel, SparseSharedKvMqaAttentionKernelConfig,
};
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Evaluator, PerfApiBridge};
use crate::unison::op::compound::Op;
use crate::worklet::minimax_m4_attn_tp::{
    eval_sparse_attention, indexer_config, prologue_config, push, sparse_attention_config,
    sparse_indexer_input, MinimaxM4AttnTpWorkletConfig, ResidualNormConfig, ResidualNormOp,
};

/// The same geometry and backends as the TP worklet; `tp_size` is the
/// projection group width (every member owns its own requests).
pub type MinimaxM4AttnOwnerTpWorkletConfig = MinimaxM4AttnTpWorkletConfig;

#[derive(Clone, Debug)]
pub struct MinimaxM4AttnOwnerTpWorkletResolved {
    pub raw_cfg: MinimaxM4AttnOwnerTpWorkletConfig,
    /// q / o heads one rank projects.
    pub heads_per_rank: u32,
    pub norm: ResidualRmsNormKernelConfig,
    /// `None` when the MoE worklet prices it (`post_norm_in_moe`).
    pub post_norm: Option<ResidualNormConfig>,
    pub ag: RowAllGatherKernelConfig,
    pub q_proj: SingleGemmKernelConfig,
    pub q_to_owner: MoeEpReduceScatterKernelConfig,
    /// The shared KV vector + W_IQ + W_IK on the owner's rows.
    pub owner_proj: SingleGemmKernelConfig,
    /// All heads: the owner attends every head of its requests.
    pub prologue: AttentionPrologueConfig,
    pub indexer: CompressedBlockIndexerOpConfig,
    pub attn_decode: SparseSharedKvMqaAttentionKernelConfig,
    pub attn_prefill: SparseSharedKvMqaAttentionKernelConfig,
    pub o_to_heads: RowAllGatherKernelConfig,
    pub o_proj: SingleGemmKernelConfig,
    pub rs: MoeEpReduceScatterKernelConfig,
}

/// One owner's share of the step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnerAttnInput {
    /// The owner's rows (graph-padded).
    pub rows: u32,
    /// Context (KV length, the step's rows included) of each decode request.
    pub decode_kv_lens: Vec<u32>,
    /// `(prefix, append)` of each prefill chunk.
    pub prefill_chunks: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct MinimaxM4AttnOwnerTpWorkletInput {
    /// One entry per group member, in rank order (`tp_size` entries).
    pub owners: Vec<OwnerAttnInput>,
}

pub struct MinimaxM4AttnOwnerTpWorklet {
    pub name: String,
    r: MinimaxM4AttnOwnerTpWorkletResolved,
    in_norm: Op<ResidualRmsNormKernel>,
    ag: Op<RowAllGatherKernel>,
    q_proj: Op<SingleGemmKernel>,
    q_to_owner: Op<MoeEpReduceScatterKernel>,
    owner_proj: Op<SingleGemmKernel>,
    prologue: AttentionPrologueOp,
    indexer: CompressedBlockIndexerOp,
    attn_decode: Op<SparseSharedKvMqaAttentionKernel>,
    attn_prefill: Op<SparseSharedKvMqaAttentionKernel>,
    o_to_heads: Op<RowAllGatherKernel>,
    o_proj: Op<SingleGemmKernel>,
    rs: Op<MoeEpReduceScatterKernel>,
    post_norm: Option<ResidualNormOp>,
}

impl MinimaxM4AttnOwnerTpWorklet {
    pub fn resolve_config(
        cfg: &MinimaxM4AttnOwnerTpWorkletConfig,
    ) -> MinimaxM4AttnOwnerTpWorkletResolved {
        assert!(
            cfg.tp_size >= 2,
            "owner attention needs a projection group of >= 2 ranks"
        );
        Self::resolve_projections(cfg)
    }

    /// The owner-side geometry at any projection width: the decode and
    /// prefill context-parallel worklets shard their projections the same way.
    pub(crate) fn resolve_projections(
        cfg: &MinimaxM4AttnOwnerTpWorkletConfig,
    ) -> MinimaxM4AttnOwnerTpWorkletResolved {
        assert!(
            cfg.num_q_heads % cfg.tp_size == 0,
            "num_q_heads {} must divide by tp_size {}",
            cfg.num_q_heads,
            cfg.tp_size
        );
        // The exchanged q / o rows are FP8; the collectives are BF16 kinds,
        // so the hidden is the bf16-equivalent width (half the byte count).
        assert!(
            cfg.head_dim % 2 == 0 && cfg.v_head_dim % 2 == 0,
            "FP8 rows map to whole bf16 elements"
        );
        let heads = cfg.num_q_heads / cfg.tp_size;
        let gpu = cfg.gpu_name.clone();
        let hd = cfg.head_dim;
        let gemm = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.gemm_backends.clone(),
            gpu_name: gpu.clone(),
            n: n.into(),
            k: k.into(),
            dtype: cfg.gemm_dtype,
        };
        let ag = |hidden: u32| RowAllGatherKernelConfig {
            backends: cfg.sp_collective_backends.clone(),
            gpu_name: gpu.clone(),
            num_gpus: cfg.tp_size,
            hidden_size: hidden.into(),
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink.as_str().to_string(),
            max_total_tokens: cfg.max_total_tokens,
            extra_total_tokens: Vec::new(),
        };
        let rs = |hidden: u32| MoeEpReduceScatterKernelConfig {
            backends: cfg.sp_collective_backends.clone(),
            gpu_name: gpu.clone(),
            num_gpus: cfg.tp_size,
            hidden_size: hidden.into(),
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink.as_str().to_string(),
            max_total_tokens: cfg.max_total_tokens,
            extra_total_tokens: Vec::new(),
        };
        let norm = ResidualRmsNormKernelConfig {
            backends: cfg.norm_backends.clone(),
            gpu_name: gpu.clone(),
            hidden: cfg.hidden_size.into(),
            dtype: DType::Bf16,
        };
        let prologue = prologue_config(cfg, cfg.num_q_heads);
        MinimaxM4AttnOwnerTpWorkletResolved {
            heads_per_rank: heads,
            post_norm: (!cfg.post_norm_in_moe).then(|| ResidualNormConfig::Bf16(norm.clone())),
            norm,
            ag: ag(cfg.hidden_size),
            q_proj: gemm(heads * hd, cfg.hidden_size),
            q_to_owner: rs(heads * hd / 2),
            owner_proj: gemm(
                hd + cfg.index_heads * cfg.index_head_dim + cfg.index_head_dim,
                cfg.hidden_size,
            ),
            indexer: indexer_config(cfg, prologue.writes_index_keys()),
            prologue,
            attn_decode: sparse_attention_config(
                cfg,
                cfg.num_q_heads,
                cfg.decode_q_len,
                &cfg.attn_decode_backends,
            ),
            attn_prefill: sparse_attention_config(
                cfg,
                cfg.num_q_heads,
                0,
                &cfg.attn_prefill_backends,
            ),
            o_to_heads: ag(heads * cfg.v_head_dim / 2),
            o_proj: gemm(cfg.hidden_size, heads * cfg.v_head_dim),
            rs: rs(cfg.hidden_size),
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4AttnOwnerTpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        fn op<K: crate::timing::result::Probe, C: Clone>(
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
            in_norm: op(mk("in_norm"), &r.norm, bridge, ResidualRmsNormKernel::build)?,
            ag: op(mk("ag"), &r.ag, bridge, RowAllGatherKernel::build)?,
            q_proj: op(mk("q_proj"), &r.q_proj, bridge, SingleGemmKernel::build)?,
            q_to_owner: op(
                mk("q_to_owner"),
                &r.q_to_owner,
                bridge,
                MoeEpReduceScatterKernel::build,
            )?,
            owner_proj: op(
                mk("owner_proj"),
                &r.owner_proj,
                bridge,
                SingleGemmKernel::build,
            )?,
            prologue: AttentionPrologueOp::build(&name, &r.prologue, bridge)?,
            indexer: CompressedBlockIndexerOp::build(
                mk("indexer"),
                CompressedBlockIndexerOp::resolve(&r.indexer),
                bridge,
            )?,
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
            o_to_heads: op(
                mk("o_to_heads"),
                &r.o_to_heads,
                bridge,
                RowAllGatherKernel::build,
            )?,
            o_proj: op(mk("o_proj"), &r.o_proj, bridge, SingleGemmKernel::build)?,
            rs: op(mk("rs"), &r.rs, bridge, MoeEpReduceScatterKernel::build)?,
            post_norm: r
                .post_norm
                .as_ref()
                .map(|c| ResidualNormOp::build(mk("post_norm"), c, bridge))
                .transpose()?,
            name,
            r,
        })
    }

    fn compile_owner(&self, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            self.owner_proj.compile(b),
            self.prologue.compile(b),
            self.indexer.compile(b),
            self.attn_decode.compile(b),
            self.attn_prefill.compile(b),
        ])
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        // Slots are numbered in compile order and filled in eval order: the
        // pre-core leaves, the owners in rank order, the rest.
        let mut ch = vec![
            self.in_norm.compile(b),
            self.ag.compile(b),
            self.q_proj.compile(b),
            self.q_to_owner.compile(b),
        ];
        let owners = (0..self.r.raw_cfg.tp_size)
            .map(|_| self.compile_owner(b))
            .collect();
        ch.push(CostNode::Labeled {
            label: "owner attention (max over the group's owners)".to_string(),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: owners,
            }),
        });
        ch.extend([
            self.o_to_heads.compile(b),
            self.o_proj.compile(b),
            self.rs.compile(b),
        ]);
        if let Some(op) = &self.post_norm {
            ch.push(op.compile(b));
        }
        let c = &self.r.raw_cfg;
        CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4AttnOwnerTpWorklet) [owner attention, projections tp={} \
                 ({} q heads/rank); MSA2 {} heads on the owner, top-{} x {}-token blocks]",
                self.name,
                c.tp_size,
                self.r.heads_per_rank,
                c.num_q_heads,
                c.select_top_k,
                c.select_block
            ),
            child: Box::new(CostNode::Sum(ch)),
        }
    }

    pub fn eval(&self, input: &MinimaxM4AttnOwnerTpWorkletInput, ev: &mut Evaluator) {
        let tp = self.r.raw_cfg.tp_size as usize;
        assert_eq!(input.owners.len(), tp, "one owner entry per group member");
        let total: u32 = input.owners.iter().map(|o| o.rows).sum();
        let max_rows = input.owners.iter().map(|o| o.rows).max().unwrap_or(0);
        let zero = total == 0;
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: input.owners.iter().map(|o| o.rows).collect(),
        };
        push(
            &self.in_norm,
            ResidualRmsNormKernelInput { m: max_rows },
            zero,
            ev,
        );
        push(&self.ag, coll.clone(), zero, ev);
        push(&self.q_proj, SingleGemmKernelInput { m: total }, zero, ev);
        push(&self.q_to_owner, coll.clone(), zero, ev);
        let q_len = self.r.raw_cfg.decode_q_len;
        for o in &input.owners {
            push(
                &self.owner_proj,
                SingleGemmKernelInput { m: o.rows },
                o.rows == 0,
                ev,
            );
            let requests = (o.decode_kv_lens.len() + o.prefill_chunks.len()) as u32;
            self.prologue.eval(o.rows, requests, ev);
            self.indexer.eval(
                &sparse_indexer_input(q_len, &o.decode_kv_lens, &o.prefill_chunks),
                ev,
            );
            eval_sparse_attention(
                &self.attn_decode,
                &self.attn_prefill,
                q_len,
                &o.decode_kv_lens,
                &o.prefill_chunks,
                ev,
            );
        }
        push(&self.o_to_heads, coll.clone(), zero, ev);
        push(&self.o_proj, SingleGemmKernelInput { m: total }, zero, ev);
        push(&self.rs, coll, zero, ev);
        if let Some(op) = &self.post_norm {
            op.push(max_rows, zero, ev);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::timing::{CostTree, LeafMetrics};
    use crate::unison::model::minimax_m4::attention::IndexerSplit;

    pub(crate) fn cfg(tp: u32) -> MinimaxM4AttnOwnerTpWorkletConfig {
        MinimaxM4AttnOwnerTpWorkletConfig {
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
            max_model_len: 1_048_576,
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
    fn shards_only_the_big_projections_and_keeps_attention_whole_on_the_owner() {
        let r = MinimaxM4AttnOwnerTpWorklet::resolve_config(&cfg(8));
        assert_eq!(r.heads_per_rank, 16);
        assert_eq!(r.q_proj.n.get(), 16 * 256);
        assert_eq!(r.owner_proj.n.get(), 256 + 16 * 128 + 128);
        assert_eq!(r.o_proj.k.get(), 16 * 192);
        assert_eq!(r.attn_decode.num_q_heads.get(), 128);
        match &r.prologue {
            AttentionPrologueConfig::Fused(p) => assert_eq!(p.num_qo_heads.get(), 128),
            other => panic!("expected the fused prologue, got {other:?}"),
        }
        assert!(r.indexer.keys_written_in_prologue);
        // FP8 q of 16 heads x 256 = 4096 B = 2048 bf16; FP8 o 16 x 192 = 3072 B = 1536 bf16.
        assert_eq!(r.q_to_owner.hidden_size.get(), 2048);
        assert_eq!(r.o_to_heads.hidden_size.get(), 1536);
        let r4 = MinimaxM4AttnOwnerTpWorklet::resolve_config(&cfg(4));
        assert_eq!(
            (
                r4.q_to_owner.hidden_size.get(),
                r4.o_to_heads.hidden_size.get()
            ),
            (4096, 3072)
        );
        assert_eq!(r4.ag.num_gpus, 4);
    }

    /// The owner core is a max over the group's owners: an idle owner adds
    /// nothing, the collectives take the ragged rows, the projections the
    /// group total, the norms the busiest owner.
    #[test]
    fn owners_run_concurrently_and_projections_see_the_group() {
        let w = MinimaxM4AttnOwnerTpWorklet::build(
            "attn".into(),
            MinimaxM4AttnOwnerTpWorklet::resolve_config(&cfg(4)),
            &PerfApiBridge::structure_only(),
        )
        .unwrap();
        let mut b = CostTreeBuilder::new();
        let root = w.compile(&mut b);
        let tree: CostTree = b.finish(root);
        let busy = OwnerAttnInput {
            rows: 24,
            decode_kv_lens: vec![4096; 3],
            prefill_chunks: vec![],
        };
        let input = MinimaxM4AttnOwnerTpWorkletInput {
            owners: vec![
                busy.clone(),
                OwnerAttnInput::default(),
                busy,
                OwnerAttnInput::default(),
            ],
        };
        let mut slots = vec![LeafMetrics::ZERO; tree.n_slots()];
        let mut inputs = Vec::new();
        let mut ev = crate::timing::Evaluator::with_inputs(&mut slots, &mut inputs);
        w.eval(&input, &mut ev);
        assert_eq!(ev.filled(), tree.n_slots());
        drop(ev);
        let by_name: std::collections::BTreeMap<_, _> = tree
            .slots
            .iter()
            .zip(&inputs)
            .map(|(s, i)| (s.name.clone(), serde_json::to_value(i).unwrap()))
            .collect();
        assert_eq!(by_name["attn.q_proj"]["m"], 48);
        assert_eq!(by_name["attn.in_norm"]["m"], 24);
        assert_eq!(
            by_name["attn.ag"]["per_rank_tokens"],
            serde_json::json!([24, 0, 24, 0])
        );
        // Four owners, each with its own core leaves.
        assert_eq!(
            tree.slots
                .iter()
                .filter(|s| s.name == "attn.owner_proj")
                .count(),
            4
        );
    }

    #[test]
    #[should_panic(expected = "projection group")]
    fn needs_a_group() {
        MinimaxM4AttnOwnerTpWorklet::resolve_config(&cfg(1));
    }
}
