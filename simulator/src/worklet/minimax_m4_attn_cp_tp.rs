//! MiniMax-M4 MSA2 attention sublayer under context-parallel prefill
//! (`MinimaxM4AttnCpTpWorklet`): one request's new rows are split over all
//! `ranks` GPUs, each attending its own contiguous query segment with every
//! head against the whole KV and index cache, which all ranks hold.
//!
//! `tp_size` is the projection group width: at 1 every rank projects its own
//! rows with the whole W_q / W_o; above 1 the big projections (and the dense
//! FFN) are sharded by heads over groups of `tp_size` neighbouring ranks and
//! the rows are exchanged around them.
//!
//! ```text
//! prepare        max over the ranks / tp_size projection groups of:
//!   in_norm        residual add + RMSNorm on the busiest rank's rows   (residual_rms_norm)
//!   ag             [tp>1] all-gather the group's rows, BF16            (row_all_gather)
//!   q_proj         [tp>1] MXFP8 GEMM, the rank's q heads on the group's rows (single_gemm)
//!   qkv_index_proj [tp=1] the same GEMM with the shared KV vector, W_IQ and W_IK
//!   q_to_rows      [tp>1] all-to-all: every rank gets all heads of its rows (fixed_collective)
//!   max over the group's ranks of:
//!     kv_index_proj  [tp>1] the shared KV vector + W_IQ + W_IK on own rows (single_gemm)
//!     prologue       all heads: q/k norm + RoPE + FP8 q / KV write (+ pooled index keys)
//!     indexer        [separate prologue] compression and store of the new index keys
//! new_kv_all_gather  all ranks: the step's new KV vectors and index keys (fixed_collective)
//! attend         max over the projection groups of:
//!   max over the group's ranks of:
//!     indexer        block selection for the rank's rows
//!     attn_prefill   sparse_shared_kv_mqa_attention, all heads
//!   o_to_heads     [tp>1] all-to-all: every rank gets its heads of the group's rows
//!   o_proj         MXFP8 GEMM                                          (single_gemm)
//!   rs             [tp>1] reduce-scatter back to the row owners, BF16  (moe_ep_reduce_scatter)
//!   post_norm      residual add + RMSNorm (none with `post_norm_in_moe`)
//! ```
//!
//! The KV gather is a barrier: a rank's rows may select any block of the
//! chunk before them, so no rank searches until all new keys have arrived.
//! The equal-count collectives pad every rank's block to the busiest rank's.

use std::sync::Arc;

use crate::op::attention::attention_prologue::AttentionPrologueOp;
use crate::op::attention::compressed_block_indexer::CompressedBlockIndexerOp;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    FixedCollectiveKernel, FixedCollectiveKernelConfig, FixedCollectiveKernelInput,
    FixedCollectiveOp, MoeEpReduceScatterKernel, ResidualRmsNormKernel, ResidualRmsNormKernelInput,
    RowAllGatherKernel, SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
    SparseSharedKvMqaAttentionKernel,
};
use crate::timing::result::Probe;
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Evaluator, PerfApiBridge};
use crate::unison::model::minimax_m4::attention::index_key_bytes;
use crate::unison::op::compound::Op;
use crate::worklet::minimax_m4_attn_owner_tp::{
    MinimaxM4AttnOwnerTpWorklet, MinimaxM4AttnOwnerTpWorkletResolved,
};
use crate::worklet::minimax_m4_attn_tp::{
    eval_sparse_prefill, nccl_collective, push, sparse_indexer_input, MinimaxM4AttnTpWorklet,
    MinimaxM4AttnTpWorkletConfig, ResidualNormOp,
};

/// Smallest per-rank row count (`2^6`) whose KV gather size is priced at its
/// exact bytes, see [`MinimaxM4AttnCpTpWorkletResolved::new_kv_all_gather`].
const KV_GATHER_MIN_ROWS_LOG2: u32 = 6;

#[derive(Clone, Debug)]
pub struct MinimaxM4AttnCpTpWorkletConfig {
    /// Geometry and backends as the TP worklet; `tp_size` is the projection
    /// group width, `max_total_tokens` one projection group's rows.
    pub attn: MinimaxM4AttnTpWorkletConfig,
    /// Ranks the rows are split over (a multiple of `tp_size`).
    pub ranks: u32,
}

#[derive(Clone, Debug)]
pub struct MinimaxM4AttnCpTpWorkletResolved {
    pub raw_cfg: MinimaxM4AttnCpTpWorkletConfig,
    /// The row owner's geometry (all heads; projections at `tp_size`).
    pub rows: MinimaxM4AttnOwnerTpWorkletResolved,
    /// Q, shared KV and index projections of one rank in one GEMM
    /// (`tp_size` 1 only).
    pub qkv_index_proj: SingleGemmKernelConfig,
    /// q rows to their owner / o rows to their heads (`tp_size` > 1 only).
    pub all_to_all: FixedCollectiveKernelConfig,
    /// The step's new KV vectors and index keys, packed in one buffer. A
    /// power-of-two row count is not a power-of-two byte count, so the sizes
    /// full chunks reach are measured directly (`extra_bytes_per_peer`).
    pub new_kv_all_gather: FixedCollectiveKernelConfig,
}

/// One rank's contiguous query segments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpRankInput {
    pub rows: u32,
    /// `(prefix, append)` of each request's segment on this rank; the prefix
    /// counts the segments of the same chunk before it.
    pub prefill_chunks: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct MinimaxM4AttnCpTpWorkletInput {
    /// One entry per rank, in rank order (`ranks` entries).
    pub ranks: Vec<CpRankInput>,
}

/// The leaves a sharded projection adds (`tp_size` > 1).
struct ProjectionExchange {
    ag: Op<RowAllGatherKernel>,
    q_to_rows: Op<FixedCollectiveKernel>,
    kv_index_proj: Op<SingleGemmKernel>,
    o_to_heads: Op<FixedCollectiveKernel>,
    rs: Op<MoeEpReduceScatterKernel>,
}

pub struct MinimaxM4AttnCpTpWorklet {
    pub name: String,
    r: MinimaxM4AttnCpTpWorkletResolved,
    in_norm: Op<ResidualRmsNormKernel>,
    /// `q_proj`, or `qkv_index_proj` at `tp_size` 1.
    in_proj: Op<SingleGemmKernel>,
    exchange: Option<ProjectionExchange>,
    prologue: AttentionPrologueOp,
    indexer: CompressedBlockIndexerOp,
    new_kv_all_gather: Op<FixedCollectiveKernel>,
    attn_prefill: Op<SparseSharedKvMqaAttentionKernel>,
    o_proj: Op<SingleGemmKernel>,
    post_norm: Option<ResidualNormOp>,
}

/// `count` ranks or projection groups running at once.
fn concurrent(count: u32, mut child: impl FnMut() -> CostNode) -> CostNode {
    if count == 1 {
        return child();
    }
    CostNode::Max {
        overlap: 1.0,
        children: (0..count).map(|_| child()).collect(),
    }
}

/// Bytes one rank adds to the KV gather: a shared vector per row and the
/// index keys its segments complete.
fn new_kv_bytes(cfg: &MinimaxM4AttnTpWorkletConfig, rows: u32, keys: u32) -> u64 {
    u64::from(rows) * u64::from(cfg.head_dim)
        + u64::from(keys) * u64::from(index_key_bytes(cfg.index_head_dim))
}

impl MinimaxM4AttnCpTpWorklet {
    pub fn resolve_config(
        cfg: &MinimaxM4AttnCpTpWorkletConfig,
    ) -> MinimaxM4AttnCpTpWorkletResolved {
        let c = &cfg.attn;
        assert!(
            c.tp_size >= 1 && cfg.ranks % c.tp_size == 0,
            "{} context-parallel ranks must split into projection groups of {}",
            cfg.ranks,
            c.tp_size
        );
        let mut rows = MinimaxM4AttnOwnerTpWorklet::resolve_projections(c);
        // A full chunk exchanges a balanced group total, which can fall
        // between the collectives' standard sweep points.
        rows.ag.extra_total_tokens = vec![c.max_total_tokens];
        rows.rs.extra_total_tokens = vec![c.max_total_tokens];
        let rank_budget = c.max_total_tokens.div_ceil(c.tp_size);
        let mut new_kv_all_gather =
            nccl_collective(&c.gpu_name, cfg.ranks, FixedCollectiveOp::AllGather);
        new_kv_all_gather.extra_bytes_per_peer = (KV_GATHER_MIN_ROWS_LOG2..u32::BITS)
            .map(|power| 1u32 << power)
            .take_while(|&n| n <= rank_budget)
            .map(|n| new_kv_bytes(c, n, n / c.index_compress_ratio))
            .collect();
        MinimaxM4AttnCpTpWorkletResolved {
            qkv_index_proj: MinimaxM4AttnTpWorklet::resolve_config(c).qkv_index_proj,
            all_to_all: nccl_collective(&c.gpu_name, c.tp_size, FixedCollectiveOp::AllToAll),
            new_kv_all_gather,
            rows,
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4AttnCpTpWorkletResolved,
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
        let gemm = |slot: &str, cfg: &SingleGemmKernelConfig| {
            op(mk(slot), cfg, bridge, SingleGemmKernel::build)
        };
        let collective = |slot: &str, cfg: &FixedCollectiveKernelConfig| {
            op(mk(slot), cfg, bridge, FixedCollectiveKernel::build)
        };
        let rows = &r.rows;
        let sharded = r.raw_cfg.attn.tp_size > 1;
        Ok(Self {
            in_norm: op(
                mk("in_norm"),
                &rows.norm,
                bridge,
                ResidualRmsNormKernel::build,
            )?,
            in_proj: if sharded {
                gemm("q_proj", &rows.q_proj)?
            } else {
                gemm("qkv_index_proj", &r.qkv_index_proj)?
            },
            exchange: sharded
                .then(|| -> Result<_, BuildError> {
                    Ok(ProjectionExchange {
                        ag: op(mk("ag"), &rows.ag, bridge, RowAllGatherKernel::build)?,
                        q_to_rows: collective("q_to_rows", &r.all_to_all)?,
                        kv_index_proj: gemm("kv_index_proj", &rows.owner_proj)?,
                        o_to_heads: collective("o_to_heads", &r.all_to_all)?,
                        rs: op(mk("rs"), &rows.rs, bridge, MoeEpReduceScatterKernel::build)?,
                    })
                })
                .transpose()?,
            prologue: AttentionPrologueOp::build(&name, &rows.prologue, bridge)?,
            indexer: CompressedBlockIndexerOp::build(
                mk("indexer"),
                CompressedBlockIndexerOp::resolve(&rows.indexer),
                bridge,
            )?,
            new_kv_all_gather: collective("new_kv_all_gather", &r.new_kv_all_gather)?,
            attn_prefill: op(
                mk("attn_prefill"),
                &rows.attn_prefill,
                bridge,
                SparseSharedKvMqaAttentionKernel::build,
            )?,
            o_proj: gemm("o_proj", &rows.o_proj)?,
            post_norm: rows
                .post_norm
                .as_ref()
                .map(|c| ResidualNormOp::build(mk("post_norm"), c, bridge))
                .transpose()?,
            name,
            r,
        })
    }

    /// The projection group's leaves up to its ranks' new KV and index keys.
    fn compile_prepare(&self, b: &mut CostTreeBuilder) -> CostNode {
        let x = self.exchange.as_ref();
        let mut ch = vec![self.in_norm.compile(b)];
        ch.extend(x.map(|x| x.ag.compile(b)));
        ch.push(self.in_proj.compile(b));
        ch.extend(x.map(|x| x.q_to_rows.compile(b)));
        ch.push(concurrent(self.r.raw_cfg.attn.tp_size, || {
            let mut rank = Vec::new();
            rank.extend(x.map(|x| x.kv_index_proj.compile(b)));
            rank.push(self.prologue.compile(b));
            rank.extend(self.indexer.compile_write(b));
            CostNode::Sum(rank)
        }));
        CostNode::Sum(ch)
    }

    /// The projection group's leaves once every rank holds the new keys.
    fn compile_attend(&self, b: &mut CostTreeBuilder) -> CostNode {
        let x = self.exchange.as_ref();
        let mut ch = vec![concurrent(self.r.raw_cfg.attn.tp_size, || {
            CostNode::Sum(vec![
                self.indexer.compile_prefill(b),
                self.attn_prefill.compile(b),
            ])
        })];
        ch.extend(x.map(|x| x.o_to_heads.compile(b)));
        ch.push(self.o_proj.compile(b));
        ch.extend(x.map(|x| x.rs.compile(b)));
        ch.extend(self.post_norm.as_ref().map(|op| op.compile(b)));
        CostNode::Sum(ch)
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let cfg = &self.r.raw_cfg;
        let c = &cfg.attn;
        let groups = cfg.ranks / c.tp_size;
        let prepare = concurrent(groups, || self.compile_prepare(b));
        let gather = self.new_kv_all_gather.compile(b);
        let attend = concurrent(groups, || self.compile_attend(b));
        CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4AttnCpTpWorklet) [prefill rows split over {} ranks, projections \
                 tp={} ({} q heads/rank); MSA2 {} heads, top-{} x {}-token blocks]",
                self.name,
                cfg.ranks,
                c.tp_size,
                self.r.rows.heads_per_rank,
                c.num_q_heads,
                c.select_top_k,
                c.select_block
            ),
            child: Box::new(CostNode::Sum(vec![prepare, gather, attend])),
        }
    }

    pub fn eval(&self, input: &MinimaxM4AttnCpTpWorkletInput, ev: &mut Evaluator) {
        let c = &self.r.raw_cfg.attn;
        assert_eq!(
            input.ranks.len(),
            self.r.raw_cfg.ranks as usize,
            "one entry per context-parallel rank"
        );
        let groups = || input.ranks.chunks_exact(c.tp_size as usize);
        // An exchange block: one rank's heads of the busiest rank's rows (FP8).
        let block = |rows: u32, head_bytes: u32| FixedCollectiveKernelInput {
            bytes_per_peer: u64::from(rows) * u64::from(self.r.rows.heads_per_rank * head_bytes),
        };
        let mut gathered = 0;
        for group in groups() {
            let g = GroupRows::of(group);
            let zero = g.total == 0;
            push(
                &self.in_norm,
                ResidualRmsNormKernelInput { m: g.busiest },
                zero,
                ev,
            );
            if let Some(x) = &self.exchange {
                push(&x.ag, g.collective.clone(), zero, ev);
            }
            push(
                &self.in_proj,
                SingleGemmKernelInput { m: g.total },
                zero,
                ev,
            );
            if let Some(x) = &self.exchange {
                push(&x.q_to_rows, block(g.busiest, c.head_dim), zero, ev);
            }
            for rank in group {
                if let Some(x) = &self.exchange {
                    push(
                        &x.kv_index_proj,
                        SingleGemmKernelInput { m: rank.rows },
                        rank.rows == 0,
                        ev,
                    );
                }
                self.prologue
                    .eval(rank.rows, rank.prefill_chunks.len() as u32, ev);
                self.indexer
                    .eval_write(&sparse_indexer_input(1, &[], &rank.prefill_chunks), ev);
                let ratio = c.index_compress_ratio;
                let keys = rank
                    .prefill_chunks
                    .iter()
                    .map(|&(prefix, append)| (prefix + append) / ratio - prefix / ratio)
                    .sum();
                gathered = gathered.max(new_kv_bytes(c, rank.rows, keys));
            }
        }
        push(
            &self.new_kv_all_gather,
            FixedCollectiveKernelInput {
                bytes_per_peer: gathered,
            },
            gathered == 0,
            ev,
        );
        for group in groups() {
            let g = GroupRows::of(group);
            let zero = g.total == 0;
            for rank in group {
                self.indexer
                    .eval_prefill(&sparse_indexer_input(1, &[], &rank.prefill_chunks), ev);
                eval_sparse_prefill(&self.attn_prefill, &rank.prefill_chunks, ev);
            }
            if let Some(x) = &self.exchange {
                push(&x.o_to_heads, block(g.busiest, c.v_head_dim), zero, ev);
            }
            push(&self.o_proj, SingleGemmKernelInput { m: g.total }, zero, ev);
            if let Some(x) = &self.exchange {
                push(&x.rs, g.collective, zero, ev);
            }
            if let Some(op) = &self.post_norm {
                op.push(g.busiest, zero, ev);
            }
        }
    }
}

/// One projection group's rows.
struct GroupRows {
    total: u32,
    busiest: u32,
    collective: MoeEpCollectiveKernelInput,
}

impl GroupRows {
    fn of(group: &[CpRankInput]) -> Self {
        let per_rank_tokens: Vec<u32> = group.iter().map(|r| r.rows).collect();
        Self {
            total: per_rank_tokens.iter().sum(),
            busiest: per_rank_tokens.iter().copied().max().unwrap_or(0),
            collective: MoeEpCollectiveKernelInput { per_rank_tokens },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::{CostTree, LeafMetrics};
    use crate::worklet::minimax_m4_attn_owner_tp::tests::cfg as attn_cfg;

    fn cfg(tp: u32) -> MinimaxM4AttnCpTpWorkletConfig {
        MinimaxM4AttnCpTpWorkletConfig {
            attn: MinimaxM4AttnTpWorkletConfig {
                max_total_tokens: 1024 * tp,
                ..attn_cfg(tp)
            },
            ranks: 8,
        }
    }

    fn slot_inputs(
        cfg: &MinimaxM4AttnCpTpWorkletConfig,
        ranks: Vec<CpRankInput>,
    ) -> Vec<(String, serde_json::Value)> {
        let w = MinimaxM4AttnCpTpWorklet::build(
            "attn".into(),
            MinimaxM4AttnCpTpWorklet::resolve_config(cfg),
            &PerfApiBridge::structure_only(),
        )
        .unwrap();
        let mut b = CostTreeBuilder::new();
        let root = w.compile(&mut b);
        let tree: CostTree = b.finish(root);
        let mut slots = vec![LeafMetrics::ZERO; tree.n_slots()];
        let mut inputs = Vec::new();
        let mut ev = Evaluator::with_inputs(&mut slots, &mut inputs);
        w.eval(&MinimaxM4AttnCpTpWorkletInput { ranks }, &mut ev);
        assert_eq!(ev.filled(), tree.n_slots());
        drop(ev);
        tree.slots
            .iter()
            .zip(&inputs)
            .map(|(s, i)| (s.name.clone(), serde_json::to_value(i).unwrap()))
            .collect()
    }

    /// The full-chunk KV gather is measured at its exact size, up to one
    /// rank's rows: 1024 rows x 256 B and 256 keys x 72 B.
    #[test]
    fn full_chunks_exchange_measured_sizes() {
        for tp in [1, 2, 4, 8] {
            let r = MinimaxM4AttnCpTpWorklet::resolve_config(&cfg(tp));
            assert_eq!(r.new_kv_all_gather.num_gpus, 8);
            assert_eq!(
                r.new_kv_all_gather.extra_bytes_per_peer,
                [64, 128, 256, 512, 1024].map(|rows| rows * 274)
            );
            assert_eq!(r.all_to_all.num_gpus, tp);
            assert_eq!(r.rows.ag.extra_total_tokens, [1024 * tp]);
            assert_eq!(r.rows.rs.extra_total_tokens, [1024 * tp]);
        }
    }

    /// Leaves pair with their inputs at every width, a rank without rows
    /// included: projections see the group, norms its busiest rank, the KV
    /// gather the busiest rank of all.
    #[test]
    fn projections_see_the_group_and_the_kv_gather_all_ranks() {
        let mut ranks = vec![CpRankInput::default(); 8];
        ranks[0] = CpRankInput {
            rows: 10,
            // Closes windows at 8, 12, 16: three keys.
            prefill_chunks: vec![(6, 10)],
        };
        ranks[1] = CpRankInput {
            rows: 24,
            prefill_chunks: vec![(16, 16), (100, 8)],
        };
        for tp in [1u32, 2, 4, 8] {
            let inputs = slot_inputs(&cfg(tp), ranks.clone());
            let of = |slot: &str, key: &str| -> Vec<u64> {
                inputs
                    .iter()
                    .filter(|(name, _)| name == &format!("attn.{slot}"))
                    .map(|(_, v)| v[key].as_u64().unwrap())
                    .collect()
            };
            assert_eq!(
                of("new_kv_all_gather", "bytes_per_peer"),
                [24 * 256 + 6 * 72]
            );
            assert_eq!(of("attn_prefill", "num_rows")[..2], [10, 24]);
            assert_eq!(of("attn_prefill", "num_rows").len(), 8);
            if tp == 1 {
                assert_eq!(of("qkv_index_proj", "m")[..3], [10, 24, 0]);
                assert!(of("q_to_rows", "bytes_per_peer").is_empty());
            } else {
                let heads = u64::from(128 / tp);
                assert_eq!(of("q_proj", "m")[0], 34);
                assert_eq!(of("in_norm", "m")[0], 24);
                assert_eq!(of("kv_index_proj", "m")[..3], [10, 24, 0]);
                assert_eq!(of("q_to_rows", "bytes_per_peer")[0], 24 * heads * 256);
                assert_eq!(of("o_to_heads", "bytes_per_peer")[0], 24 * heads * 192);
            }
        }
    }

    #[test]
    #[should_panic(expected = "projection groups of 3")]
    fn projection_groups_tile_the_ranks() {
        let mut c = cfg(1);
        c.attn.tp_size = 3;
        MinimaxM4AttnCpTpWorklet::resolve_config(&c);
    }
}
