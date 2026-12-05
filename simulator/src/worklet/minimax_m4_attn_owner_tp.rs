//! MiniMax-M4 MSA2 attention sublayer with request-owned attention and
//! TP-sharded projections (`MinimaxM4AttnOwnerTpWorklet`): the deployment of
//! the M4 tech report §3.3.1 ("we shard the QK GEMM along its output
//! dimension and the O GEMM along its input dimension ... each device
//! initially belongs to a different data-parallel group").
//!
//! Every rank of a projection group of `tp_size` ranks owns its own requests:
//! their shared KV vector, index cache, indexer and all-128-head attention
//! live on that rank only (no KV or indexer replication). Only the large
//! projections (W_q, W_o: 411 MB/layer FP8) are sharded by heads over the
//! group; the small owner-side projections (the shared KV vector, W_IQ,
//! W_IK: 2432 x 7168) are replicated and run on the owner's rows.
//!
//! ```text
//! in_norm        residual add + RMSNorm on the owner's rows          (residual_rms_norm)
//! ag             all-gather the group's rows, BF16 (ragged: rows per owner) (row_all_gather)
//! q_proj         FP8 GEMM  T x (heads/tp * 256) x 7168, all group rows (single_gemm)
//! q_to_owner     each rank sends every owner its rows of this rank's q heads:
//!                the reduce-scatter traffic pattern at hidden heads/tp*128
//!                (bf16-equivalent bytes of FP8 q), priced as that measured kind
//!                (moe_ep_reduce_scatter; its in-kernel sum is extra work: upper bound)
//! owner core     max over the group's owners of:                    (CostNode::Max)
//!   owner_proj     FP8 GEMM  rows x (256 + 16*128 + 128) x 7168      (single_gemm)
//!   qk_norm_rope_kv_write  all 128 heads, FP8 q + shared-vector KV write
//!   indexer        CompressedBlockIndexerOp on the owner's requests
//!   attn_decode / attn_prefill  sparse_shared_kv_mqa_attention, 128 heads
//! o_to_heads     each owner sends every rank its rows of that rank's heads
//!                (FP8 o, the O GEMM input): the all-gather traffic pattern
//!                at hidden heads/tp*96 (bf16-equivalent bytes)    (row_all_gather)
//! o_proj         FP8 GEMM  T x 7168 x heads/tp*192                  (single_gemm)
//! rs             reduce-scatter the partial sums back to the owners, BF16 (moe_ep_reduce_scatter)
//! post_norm      residual add + RMSNorm on the owner's rows          (residual_rms_norm)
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
use crate::op::attention::compressed_block_indexer::{
    shared_kv_norm_rope_write_config, CompressedBlockIndexerOp, CompressedBlockIndexerOpConfig,
};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig, QkNormRopeFp8KvWriteKernel,
    QkNormRopeFp8KvWriteKernelConfig, QkNormRopeFp8KvWriteKernelInput, ResidualRmsNormKernel,
    ResidualRmsNormKernelConfig, ResidualRmsNormKernelInput, RowAllGatherKernel,
    RowAllGatherKernelConfig, SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
    SparseSharedKvMqaAttentionKernel, SparseSharedKvMqaAttentionKernelConfig,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::worklet::minimax_m4_attn_tp::{
    eval_sparse_attention, sparse_indexer_input, MinimaxM4AttnTpWorkletConfig,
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
    pub ag: RowAllGatherKernelConfig,
    pub q_proj: SingleGemmKernelConfig,
    pub q_to_owner: MoeEpReduceScatterKernelConfig,
    pub owner_proj: SingleGemmKernelConfig,
    pub qk_glue: QkNormRopeFp8KvWriteKernelConfig,
    pub indexer: CompressedBlockIndexerOpConfig,
    pub attn_decode: SparseSharedKvMqaAttentionKernelConfig,
    pub attn_prefill: SparseSharedKvMqaAttentionKernelConfig,
    pub o_to_heads: RowAllGatherKernelConfig,
    pub o_proj: SingleGemmKernelConfig,
    pub rs: MoeEpReduceScatterKernelConfig,
}

/// One owner's share of the step.
#[derive(Clone, Debug, Default)]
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

impl MinimaxM4AttnOwnerTpWorkletInput {
    pub fn total_rows(&self) -> u32 {
        self.owners.iter().map(|o| o.rows).sum()
    }

    pub fn max_rows(&self) -> u32 {
        self.owners.iter().map(|o| o.rows).max().unwrap_or(0)
    }
}

pub struct MinimaxM4AttnOwnerTpWorklet {
    pub name: String,
    r: MinimaxM4AttnOwnerTpWorkletResolved,
    in_norm: Op<ResidualRmsNormKernel>,
    ag: Op<RowAllGatherKernel>,
    q_proj: Op<SingleGemmKernel>,
    q_to_owner: Op<MoeEpReduceScatterKernel>,
    owner_proj: Op<SingleGemmKernel>,
    qk_glue: Op<QkNormRopeFp8KvWriteKernel>,
    indexer: CompressedBlockIndexerOp,
    attn_decode: Op<SparseSharedKvMqaAttentionKernel>,
    attn_prefill: Op<SparseSharedKvMqaAttentionKernel>,
    o_to_heads: Op<RowAllGatherKernel>,
    o_proj: Op<SingleGemmKernel>,
    rs: Op<MoeEpReduceScatterKernel>,
    post_norm: Op<ResidualRmsNormKernel>,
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

    /// The CP worklet also uses the rank-local geometry at projection width one.
    pub(crate) fn resolve_projections(
        cfg: &MinimaxM4AttnOwnerTpWorkletConfig,
    ) -> MinimaxM4AttnOwnerTpWorkletResolved {
        assert!(
            cfg.num_q_heads % cfg.tp_size == 0,
            "num_q_heads {} must divide by tp_size {}",
            cfg.num_q_heads,
            cfg.tp_size
        );
        // The exchanged q / o rows are FP8; the collectives are bf16 kinds,
        // so the hidden is the bf16-equivalent width (half the byte count).
        assert!(
            cfg.head_dim % 2 == 0 && cfg.v_head_dim % 2 == 0,
            "FP8 rows map to whole bf16 elements"
        );
        let heads = cfg.num_q_heads / cfg.tp_size;
        let gpu = cfg.gpu_name.clone();
        let hd = cfg.head_dim;
        let fp8_gemm = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.gemm_backends.clone(),
            gpu_name: gpu.clone(),
            n: n.into(),
            k: k.into(),
            dtype: DType::Fp8E4m3,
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
        let attn = |rows_per_request: u32, backends: &Vec<&'static str>| {
            SparseSharedKvMqaAttentionKernelConfig {
                backends: backends.clone(),
                gpu_name: gpu.clone(),
                num_q_heads: cfg.num_q_heads.into(),
                qk_dim: hd.into(),
                rope_dim: cfg.rope_dim.into(),
                v_dim: cfg.v_head_dim.into(),
                block_size: cfg.select_block,
                top_k_blocks: cfg.select_top_k,
                rows_per_request,
                q_dtype: DType::Fp8E4m3,
                kv_dtype: DType::Fp8E4m3,
            }
        };
        // The owner holds at most every row of the step.
        let owner_rows = cfg.max_total_tokens;
        MinimaxM4AttnOwnerTpWorkletResolved {
            heads_per_rank: heads,
            norm: ResidualRmsNormKernelConfig {
                backends: cfg.norm_backends.clone(),
                gpu_name: gpu.clone(),
                hidden: cfg.hidden_size.into(),
                dtype: DType::Bf16,
            },
            ag: ag(cfg.hidden_size),
            q_proj: fp8_gemm(heads * hd, cfg.hidden_size),
            q_to_owner: rs(heads * hd / 2),
            // The shared KV vector + W_IQ (index heads x d_I) + W_IK (d_I).
            owner_proj: fp8_gemm(
                hd + cfg.index_heads * cfg.index_head_dim + cfg.index_head_dim,
                cfg.hidden_size,
            ),
            qk_glue: shared_kv_norm_rope_write_config(
                &gpu,
                cfg.glue_backends.clone(),
                cfg.num_q_heads,
                hd,
                cfg.rope_dim,
                cfg.select_block,
            ),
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
                max_tokens_per_rank: owner_rows,
                kv_backends: cfg.indexer_kv_backends.clone(),
                logits_backends: cfg.indexer_logits_backends.clone(),
                decode_logits_backends: cfg.indexer_decode_logits_backends.clone(),
                block_max_backends: cfg.indexer_block_max_backends.clone(),
                topk_backends: cfg.indexer_topk_backends.clone(),
                elementwise_backends: cfg.indexer_elementwise_backends.clone(),
            },
            attn_decode: attn(cfg.decode_q_len, &cfg.attn_decode_backends),
            attn_prefill: attn(0, &cfg.attn_prefill_backends),
            o_to_heads: ag(heads * cfg.v_head_dim / 2),
            o_proj: fp8_gemm(cfg.hidden_size, heads * cfg.v_head_dim),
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
        let gemm = |slot: &str, cfg: &SingleGemmKernelConfig| -> Result<_, BuildError> {
            Ok(Op::new(
                mk(slot),
                Arc::new(SingleGemmKernel::build(mk(slot), cfg.clone(), bridge)?),
            ))
        };
        let gather = |slot: &str, cfg: &RowAllGatherKernelConfig| -> Result<_, BuildError> {
            Ok(Op::new(
                mk(slot),
                Arc::new(RowAllGatherKernel::build(mk(slot), cfg.clone(), bridge)?),
            ))
        };
        let scatter = |slot: &str, cfg: &MoeEpReduceScatterKernelConfig| -> Result<_, BuildError> {
            Ok(Op::new(
                mk(slot),
                Arc::new(MoeEpReduceScatterKernel::build(
                    mk(slot),
                    cfg.clone(),
                    bridge,
                )?),
            ))
        };
        let attn =
            |slot: &str, cfg: &SparseSharedKvMqaAttentionKernelConfig| -> Result<_, BuildError> {
                Ok(Op::new(
                    mk(slot),
                    Arc::new(SparseSharedKvMqaAttentionKernel::build(
                        mk(slot),
                        cfg.clone(),
                        bridge,
                    )?),
                ))
            };
        let norm = |slot: &str| -> Result<_, BuildError> {
            Ok(Op::new(
                mk(slot),
                Arc::new(ResidualRmsNormKernel::build(
                    mk(slot),
                    r.norm.clone(),
                    bridge,
                )?),
            ))
        };
        Ok(Self {
            in_norm: norm("in_norm")?,
            ag: gather("ag", &r.ag)?,
            q_proj: gemm("q_proj", &r.q_proj)?,
            q_to_owner: scatter("q_to_owner", &r.q_to_owner)?,
            owner_proj: gemm("owner_proj", &r.owner_proj)?,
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
            attn_decode: attn("attn_decode", &r.attn_decode)?,
            attn_prefill: attn("attn_prefill", &r.attn_prefill)?,
            o_to_heads: gather("o_to_heads", &r.o_to_heads)?,
            o_proj: gemm("o_proj", &r.o_proj)?,
            rs: scatter("rs", &r.rs)?,
            post_norm: norm("post_norm")?,
            name,
            r,
        })
    }

    fn compile_owner(&self, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            self.owner_proj.compile(b),
            self.qk_glue.compile(b),
            self.indexer.compile(b),
            self.attn_decode.compile(b),
            self.attn_prefill.compile(b),
        ])
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        // Slots are numbered in compile order and filled in eval order: keep
        // the two identical (pre-core leaves, the owners in rank order, the rest).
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
            self.post_norm.compile(b),
        ]);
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
        let total = input.total_rows();
        let max_rows = input.max_rows();
        let zero = total == 0;
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: input.owners.iter().map(|o| o.rows).collect(),
        };
        let norm = ResidualRmsNormKernelInput { m: max_rows };
        push(&self.in_norm, norm.clone(), zero, ev);
        push(&self.ag, coll.clone(), zero, ev);
        push(&self.q_proj, SingleGemmKernelInput { m: total }, zero, ev);
        push(&self.q_to_owner, coll.clone(), zero, ev);
        let q_len = self.r.raw_cfg.decode_q_len;
        for o in &input.owners {
            let idle = o.rows == 0;
            push(
                &self.owner_proj,
                SingleGemmKernelInput { m: o.rows },
                idle,
                ev,
            );
            push(
                &self.qk_glue,
                QkNormRopeFp8KvWriteKernelInput { num_tokens: o.rows },
                idle,
                ev,
            );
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
        push(&self.post_norm, norm, zero, ev);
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
            index_page_keys: 64,
            paged_metadata: false,
            max_model_len: 1_048_576,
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
            attn_decode_backends: vec!["split_decode", "triton"],
            attn_prefill_backends: vec!["trtllm_selected_pages"],
            indexer_split: Default::default(),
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
        assert_eq!(r.qk_glue.num_qo_heads.get(), 128);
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

    /// Builds the worklet against the real profile DB (B200 rows) and prints
    /// each leaf for decode steps of N requests x 9 verify rows split evenly
    /// over the 8 owners. Catches a leaf whose config has no rows (build fails).
    /// `cargo test -p simulator --lib minimax_m4_attn_owner_tp -- --ignored --nocapture`
    #[test]
    #[ignore = "needs the profile DB through the PyO3 bridge"]
    fn per_leaf_times_from_the_profile_db() {
        let bridge = crate::timing::PerfApiBridge::new().expect("bridge");
        for g in [8u32, 4] {
            let mut c = cfg(g);
            c.gpu_name = "NVIDIA B200".into();
            c.max_total_tokens = 4096;
            let w = MinimaxM4AttnOwnerTpWorklet::build(
                "attn".into(),
                MinimaxM4AttnOwnerTpWorklet::resolve_config(&c),
                &bridge,
            )
            .expect("every leaf has rows");
            let mut b = CostTreeBuilder::new();
            let root = w.compile(&mut b);
            let tree = b.finish(root);
            for (n, ctx) in [
                (24u32, 131_072u32),
                (64, 131_072),
                (128, 131_072),
                (200, 131_072),
                (128, 262_144),
            ] {
                // n requests over 8 owners; this group holds g of them.
                let per_owner = n / 8;
                let input = MinimaxM4AttnOwnerTpWorkletInput {
                    owners: (0..g)
                        .map(|_| OwnerAttnInput {
                            rows: per_owner * 9,
                            decode_kv_lens: vec![ctx; per_owner as usize],
                            prefill_chunks: vec![],
                        })
                        .collect(),
                };
                let mut buf = vec![LeafMetrics::ZERO; tree.n_slots()];
                let mut ev = Evaluator::new(&mut buf);
                w.eval(&input, &mut ev);
                assert_eq!(ev.filled(), tree.n_slots());
                drop(ev);
                let mut scratch = Vec::new();
                let total = crate::timing::CostTree::aggregate(&tree.flatten(), &buf, &mut scratch);
                println!(
                    "OWNER g{g} dec{n}x9@{}K total {:.1} us",
                    ctx / 1024,
                    1e3 * total.m.time_ms
                );
                for (slot, m) in tree.slots.iter().zip(&buf).take(4) {
                    println!(
                        "OWNER g{g} dec{n}x9@{}K {} {:.1}",
                        ctx / 1024,
                        slot.name,
                        1e3 * m.m.time_ms
                    );
                }
                for (slot, m) in tree.slots.iter().zip(&buf).rev().take(4) {
                    println!(
                        "OWNER g{g} dec{n}x9@{}K {} {:.1}",
                        ctx / 1024,
                        slot.name,
                        1e3 * m.m.time_ms
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "projection group")]
    fn needs_a_group() {
        MinimaxM4AttnOwnerTpWorklet::resolve_config(&cfg(1));
    }
}
