//! Row-parallel MSA2 prefill. Each of eight ranks owns a contiguous query
//! segment per request. Projection groups exchange head slices. All eight
//! ranks must see the new main and compressed index keys before searching.
use std::sync::Arc;

use super::minimax_m4_attn_owner_tp::{MinimaxM4AttnOwnerTpWorklet, OwnerAttnInput};
use super::minimax_m4_attn_tp::{
    eval_sparse_prefill, index_key_bytes, sparse_indexer_input, MinimaxM4AttnTpWorklet,
    MinimaxM4AttnTpWorkletConfig,
};
use crate::common::Fabric;
use crate::op::attention::compressed_block_indexer::CompressedBlockIndexerOp;
use crate::op::Op;
use crate::timing::kernels::engine::{Kernel, KernelSpec};
use crate::timing::kernels::{
    FixedCollectiveKernel, FixedCollectiveKernelConfig, FixedCollectiveKernelInput, FixedCollectiveOp,
    MoeEpCollectiveKernelInput, MoeEpReduceScatterKernel, QkNormRopeFp8KvWriteKernel,
    QkNormRopeFp8KvWriteKernelInput, ResidualRmsNormKernel, ResidualRmsNormKernelInput,
    RowAllGatherKernel, SingleGemmKernel, SingleGemmKernelInput, SparseSharedKvMqaAttentionKernel,
};
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe, SlotInput,
};

pub(crate) const CP_RANKS: usize = 8;

pub(crate) fn collective(
    gpu: &str,
    ranks: usize,
    operation: FixedCollectiveOp,
) -> FixedCollectiveKernelConfig {
    FixedCollectiveKernelConfig {
        backends: vec!["nccl"],
        gpu_name: gpu.to_owned(),
        num_gpus: ranks as u32,
        operation,
        fabric: Fabric::Nvlink,
        extra_bytes_per_peer: Vec::new(),
    }
}

struct ProjectionExchange {
    ag: Op<RowAllGatherKernel>,
    q_to_rows: Op<FixedCollectiveKernel>,
    kv_index_proj: Op<SingleGemmKernel>,
    o_to_heads: Op<FixedCollectiveKernel>,
    rs: Op<MoeEpReduceScatterKernel>,
}

pub(crate) struct MinimaxM4AttnCpTpWorklet {
    width: usize,
    q_slice_bytes: u32,
    o_slice_bytes: u32,
    kv_bytes: u32,
    index_bytes: u32,
    ratio: u32,
    norm: Op<ResidualRmsNormKernel>,
    q_proj: Op<SingleGemmKernel>,
    exchange: Option<ProjectionExchange>,
    glue: Op<QkNormRopeFp8KvWriteKernel>,
    indexer: CompressedBlockIndexerOp,
    kv_gather: Op<FixedCollectiveKernel>,
    attention: Op<SparseSharedKvMqaAttentionKernel>,
    o_proj: Op<SingleGemmKernel>,
    post_norm: Op<ResidualRmsNormKernel>,
}

fn atomic<S: KernelSpec>(
    name: String,
    config: S::Config,
    bridge: &PerfApiBridge,
) -> Result<Op<Kernel<S>>, BuildError> {
    Ok(Op::new(
        name.clone(),
        Arc::new(Kernel::build(name, config, bridge)?),
    ))
}

// Every child is one concurrently executing rank or projection group.
fn concurrent(count: usize, mut child: impl FnMut() -> CostNode) -> CostNode {
    if count == 1 {
        return child();
    }
    CostNode::Max {
        overlap: 1.0,
        children: (0..count).map(|_| child()).collect(),
    }
}

impl MinimaxM4AttnCpTpWorklet {
    pub(crate) fn build(
        name: String,
        cfg: &MinimaxM4AttnTpWorkletConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let width = cfg.tp_size as usize;
        let mut r = MinimaxM4AttnOwnerTpWorklet::resolve_projections(cfg);
        r.ag.extra_total_tokens.push(cfg.max_total_tokens);
        r.rs.extra_total_tokens.push(cfg.max_total_tokens);
        let slot = |s: &str| format!("{name}.{s}");
        let all_to_all = collective(&cfg.gpu_name, width, FixedCollectiveOp::AllToAll);
        let (q_proj, exchange) = if width > 1 {
            (
                atomic(slot("q_proj"), r.q_proj, bridge)?,
                Some(ProjectionExchange {
                    ag: atomic(slot("ag"), r.ag, bridge)?,
                    q_to_rows: atomic(slot("q_to_rows"), all_to_all.clone(), bridge)?,
                    kv_index_proj: atomic(slot("kv_index_proj"), r.owner_proj, bridge)?,
                    o_to_heads: atomic(slot("o_to_heads"), all_to_all, bridge)?,
                    rs: atomic(slot("rs"), r.rs, bridge)?,
                }),
            )
        } else {
            // Replicated weights allow Q, shared KV and index projections in one GEMM.
            let local = MinimaxM4AttnTpWorklet::resolve_config(cfg);
            (
                atomic(slot("qkv_index_proj"), local.qkv_index_proj, bridge)?,
                None,
            )
        };
        // Sparse-attention and index keys share this packed buffer. Even a
        // power-of-two row count therefore sits between the usual byte-grid
        // points. Measure the full chunks directly on each rank.
        let index_bytes = index_key_bytes(cfg.index_head_dim);
        let mut kv_gather = collective(&cfg.gpu_name, CP_RANKS, FixedCollectiveOp::AllGather);
        let rank_budget = cfg.max_total_tokens.div_ceil(cfg.tp_size);
        kv_gather.extra_bytes_per_peer = (6..u32::BITS)
            .map(|power| 1u32 << power)
            .take_while(|&rows| rows <= rank_budget)
            .map(|rows| u64::from(rows) * u64::from(cfg.head_dim)
                + u64::from(rows / cfg.index_compress_ratio) * u64::from(index_bytes))
            .collect();
        Ok(Self {
            width,
            q_slice_bytes: r.heads_per_rank * cfg.head_dim,
            o_slice_bytes: r.heads_per_rank * cfg.v_head_dim,
            kv_bytes: cfg.head_dim,
            index_bytes,
            ratio: cfg.index_compress_ratio,
            norm: atomic(slot("in_norm"), r.norm.clone(), bridge)?,
            exchange,
            q_proj,
            glue: atomic(slot("qk_norm_rope_kv_write"), r.qk_glue, bridge)?,
            indexer: CompressedBlockIndexerOp::build(
                slot("indexer"),
                CompressedBlockIndexerOp::resolve(&r.indexer),
                bridge,
            )?,
            kv_gather: atomic(
                slot("new_kv_all_gather"),
                kv_gather,
                bridge,
            )?,
            attention: atomic(slot("attn_prefill"), r.attn_prefill, bridge)?,
            o_proj: atomic(slot("o_proj"), r.o_proj, bridge)?,
            post_norm: atomic(slot("post_norm"), r.norm, bridge)?,
        })
    }

    pub(crate) fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let groups = CP_RANKS / self.width;
        let prepare = concurrent(groups, || {
            let mut ch = vec![self.norm.compile(b)];
            if let Some(x) = &self.exchange {
                ch.push(x.ag.compile(b));
            }
            ch.push(self.q_proj.compile(b));
            if let Some(x) = &self.exchange {
                ch.push(x.q_to_rows.compile(b));
            }
            ch.push(concurrent(self.width, || {
                let mut local = Vec::new();
                if let Some(x) = &self.exchange {
                    local.push(x.kv_index_proj.compile(b));
                }
                local.push(self.glue.compile(b));
                local.extend(self.indexer.compile_write(b));
                CostNode::Sum(local)
            }));
            CostNode::Sum(ch)
        });
        let gather = self.kv_gather.compile(b);
        let attend = concurrent(groups, || {
            let mut ch = vec![concurrent(self.width, || {
                let mut local = self.indexer.compile_prefill_search(b);
                local.push(self.attention.compile(b));
                CostNode::Sum(local)
            })];
            if let Some(x) = &self.exchange {
                ch.push(x.o_to_heads.compile(b));
            }
            ch.push(self.o_proj.compile(b));
            if let Some(x) = &self.exchange {
                ch.push(x.rs.compile(b));
            }
            ch.push(self.post_norm.compile(b));
            CostNode::Sum(ch)
        });
        CostNode::Sum(vec![prepare, gather, attend])
    }

    pub(crate) fn eval(&self, ranks: &[OwnerAttnInput], ev: &mut Evaluator) {
        assert_eq!(ranks.len(), CP_RANKS);
        let mut padded_kv_bytes = 0;
        for group in ranks.chunks_exact(self.width) {
            let (coll, rows, max) = projection_rows(group);
            push(&self.norm, ResidualRmsNormKernelInput { m: max }, rows, ev);
            if let Some(x) = &self.exchange {
                push(&x.ag, coll, rows, ev);
            }
            push(&self.q_proj, SingleGemmKernelInput { m: rows }, rows, ev);
            if let Some(x) = &self.exchange {
                push(&x.q_to_rows, bytes(max, self.q_slice_bytes), rows, ev);
            }
            for rank in group {
                let m = rank.rows;
                if let Some(x) = &self.exchange {
                    push(&x.kv_index_proj, SingleGemmKernelInput { m }, m, ev);
                }
                push(
                    &self.glue,
                    QkNormRopeFp8KvWriteKernelInput { num_tokens: m },
                    m,
                    ev,
                );
                self.indexer
                    .eval_write(&sparse_indexer_input(1, &[], &rank.prefill_chunks), ev);
                let keys: u64 = rank
                    .prefill_chunks
                    .iter()
                    .map(|&(prefix, append)| {
                        u64::from((prefix + append) / self.ratio - prefix / self.ratio)
                    })
                    .sum();
                padded_kv_bytes = padded_kv_bytes.max(
                    u64::from(m) * u64::from(self.kv_bytes) + keys * u64::from(self.index_bytes),
                );
            }
        }
        self.kv_gather.eval(
            &FixedCollectiveKernelInput {
                bytes_per_peer: padded_kv_bytes,
            },
            ev,
        );
        for group in ranks.chunks_exact(self.width) {
            let (coll, rows, max) = projection_rows(group);
            for rank in group {
                self.indexer
                    .eval_prefill_search(&sparse_indexer_input(1, &[], &rank.prefill_chunks), ev);
                eval_sparse_prefill(&self.attention, &rank.prefill_chunks, ev);
            }
            if let Some(x) = &self.exchange {
                push(&x.o_to_heads, bytes(max, self.o_slice_bytes), rows, ev);
            }
            push(&self.o_proj, SingleGemmKernelInput { m: rows }, rows, ev);
            if let Some(x) = &self.exchange {
                push(&x.rs, coll, rows, ev);
            }
            push(
                &self.post_norm,
                ResidualRmsNormKernelInput { m: max },
                rows,
                ev,
            );
        }
    }
}

fn projection_rows(group: &[OwnerAttnInput]) -> (MoeEpCollectiveKernelInput, u32, u32) {
    let per_rank_tokens: Vec<_> = group.iter().map(|r| r.rows).collect();
    let total = per_rank_tokens.iter().sum();
    let max = per_rank_tokens.iter().copied().max().unwrap_or(0);
    (MoeEpCollectiveKernelInput { per_rank_tokens }, total, max)
}

fn bytes(rows: u32, width: u32) -> FixedCollectiveKernelInput {
    FixedCollectiveKernelInput {
        bytes_per_peer: u64::from(rows) * u64::from(width),
    }
}

fn push<K: Probe>(op: &Op<K>, input: K::Input, rows: u32, ev: &mut Evaluator)
where
    K::Input: Clone + Into<SlotInput>,
{
    if rows == 0 {
        ev.push(LeafMetrics::ZERO, || input.into());
    } else {
        op.eval(&input, ev);
    }
}
