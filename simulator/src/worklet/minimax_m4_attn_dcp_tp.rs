//! MiniMax-M4 MSA2 decode with context-parallel attention over the projection
//! group (`MinimaxM4AttnDcpTpWorklet`), for a batch of requests.
//!
//! The scheme is MiniMax's DCP8 decode (MSA `inference/high_tps/msa_v2/tp8/
//! ia_moe_q8_dcp8`: `ia_attn_dcp8.cuh`, `ia_idx_ops.cuh`) generalized from
//! its one resident request to a batch, on the MSA2 kernels of this model:
//!
//! - Every request's shared KV vector and compressed index keys are sharded
//!   by selection block over the `tp` ranks (block `b` on rank `b % tp`, no
//!   replication), so one rank holds `1/tp` of every request's context.
//! - The residual rows are split evenly over the ranks; the big projections
//!   are TP by heads, as under owner attention.
//! - Index phase: every rank needs every row's index queries; it scores its
//!   own blocks of every request, selects its best `top_k` local blocks,
//!   publishes them as `(score, block id)` candidates to all ranks, and every
//!   rank merges the `tp` candidate lists into the global top `top_k`.
//! - Attention phase: every rank needs all heads' queries of every row (the q
//!   all-gather); it attends the selected blocks it holds (on average
//!   `top_k / tp` of them) for all heads and ships each head group's split
//!   output (BF16) and log-sum-exp (FP32) to that group's rank, which merges
//!   the `tp` splits and runs its slice of the O projection.
//!
//! ```text
//! in_norm        residual add + RMSNorm on the rank's rows             (residual_rms_norm)
//! ag             all-gather the residual rows, BF16                    (row_all_gather)
//! q_proj         MXFP8 GEMM T x (heads/tp * 256) x 7168, all rows       (single_gemm)
//! kv_index_proj  MXFP8 GEMM rows x (256 + 16*128 + 128) x 7168, own rows (single_gemm)
//! qk_norm_rope_kv_write  the rank's q heads on all rows; priced as all
//!                128 heads on T/tp rows (equal work)                  (qk_norm_rope_fp8_kv_write)
//! kv_index_all_gather  own rows' index queries (NVFP4, 72 B/head), new
//!                KV vector (FP8) and index key (NVFP4) to every rank    (exchange)
//! q_all_gather   the rank's q heads of all rows (FP8) to every rank     (exchange)
//! indexer        CompressedBlockIndexerOp, every request at its local
//!                context ceil(ctx / tp)
//! candidate_all_gather  top_k (fp32 score, int32 id) per row            (exchange)
//! candidate_merge  top_k of the tp lists, tp * min(top_k, local blocks) (deep_select_topk)
//! attn_decode    sparse_shared_kv_mqa_attention, all heads and rows,
//!                over the rank's share of the selected blocks
//! partial_all_to_all  each head group's split output + LSE to its rank  (exchange)
//! combine        merge tp splits per row and head; a byte-equivalent
//!                proxy on the indexer's decode-compressor row          (elementwise)
//! o_proj         MXFP8 GEMM T x 7168 x heads/tp*192                     (single_gemm)
//! rs             reduce-scatter the partial sums back to the rows, BF16 (moe_ep_reduce_scatter)
//! post_norm      residual add + RMSNorm on the rank's rows              (residual_rms_norm)
//! ```
//!
//! Exchange pricing ([`DcpExchange`]): the official kernels fuse every
//! exchange into the attention / index kernels as NVLink peer writes plus
//! flag waits. `Fused` prices each exchange's bytes at the one-shot NVLink
//! all-gather's measured rate (that row at the byte-equivalent rows per rank
//! minus its one-row point: bandwidth, not launch or sync) and adds the
//! per-layer cross-rank wait measured on the official DCP8 kernels
//! (`dcp_exchange_sync_us`), split over the four exchange leaves. `Nccl`
//! prices four standalone NCCL collectives; `Off` makes them free (an upper
//! bound).
//!
//! Every rank does the same work (rows split evenly, every request's context
//! split evenly), so the tree holds one rank. Proxies: the q glue at equal
//! work, the combine at equal bytes, the selected blocks spread evenly over
//! the ranks, and the indexer's per-row key writes counted on every rank
//! (only the block's owner writes them: an upper bound on small leaves).
//! Decode only: the arch rejects a prefill chunk.

use std::sync::Arc;

use crate::op::attention::attention_prologue::{AttentionPrologueConfig, AttentionPrologueOp};
use crate::op::attention::compressed_block_indexer::{
    CompressedBlockIndexerOp, CompressedBlockIndexerOpResolved,
};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    DeepSelectTopkKernel, DeepSelectTopkKernelConfig, DeepSelectTopkKernelInput, ElementwiseKernel,
    ElementwiseKernelConfig, ElementwiseKernelInput, FixedCollectiveKernel,
    FixedCollectiveKernelConfig, FixedCollectiveKernelInput, FixedCollectiveOp,
    MoeEpReduceScatterKernel, ResidualRmsNormKernel, ResidualRmsNormKernelInput,
    RowAllGatherKernel, RowAllGatherKernelConfig, SingleGemmKernel, SingleGemmKernelInput,
    SparseSharedKvMqaAttentionKernel,
};
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe,
};
use crate::worklet::minimax_m4_attn_owner_tp::{
    MinimaxM4AttnOwnerTpWorklet, MinimaxM4AttnOwnerTpWorkletResolved,
};
use crate::worklet::minimax_m4_attn_tp::{
    eval_sparse_attention, index_key_bytes, nccl_collective, push, sparse_indexer_input,
    MinimaxM4AttnTpWorkletConfig, ResidualNormOp,
};

/// How the DCP exchanges are priced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DcpExchange {
    /// In-kernel NVLink peer writes: bytes at the one-shot NVLink all-gather
    /// rate plus `sync_ns` of cross-rank waits per layer.
    Fused { sync_ns: u32 },
    /// Four standalone NCCL collectives.
    Nccl,
    /// Free exchanges (upper bound).
    Off,
}

impl DcpExchange {
    /// `dcp_exchange` (`fused` | `nccl` | `none`) with its
    /// `dcp_exchange_sync_us`: positive for `fused`, 0 otherwise.
    pub fn parse(mode: &str, sync_us: f64) -> anyhow::Result<Self> {
        Ok(match mode {
            "fused" => {
                anyhow::ensure!(
                    sync_us.is_finite() && sync_us > 0.0,
                    "fused DCP exchanges need dcp_exchange_sync_us > 0 (the measured per-layer \
                     cross-rank wait), got {sync_us}"
                );
                Self::Fused {
                    sync_ns: (sync_us * 1e3).round() as u32,
                }
            }
            "nccl" | "none" => {
                anyhow::ensure!(
                    sync_us == 0.0,
                    "dcp_exchange_sync_us applies to fused exchanges only"
                );
                if mode == "nccl" {
                    Self::Nccl
                } else {
                    Self::Off
                }
            }
            other => anyhow::bail!("dcp_exchange must be fused, nccl or none, got {other:?}"),
        })
    }
}

/// The four exchanges of a layer.
const EXCHANGES: usize = 4;
/// One candidate record: an fp32 score and an int32 block id.
const CANDIDATE_BYTES: u32 = 8;
/// The split log-sum-exp, fp32 per row and head.
const LSE_BYTES: u32 = 4;

#[derive(Clone, Debug)]
pub struct MinimaxM4AttnDcpTpWorkletConfig {
    /// The geometry and backends of the TP worklet; `tp_size` is the context
    /// group, `fused_prologue_backends` must be `None`.
    pub attn: MinimaxM4AttnTpWorkletConfig,
    pub exchange: DcpExchange,
    /// The global top-k merge of the ranks' candidates.
    pub candidate_topk_backends: Vec<&'static str>,
}

/// One exchange's kernel: the NCCL collective, or the one-shot NVLink
/// all-gather whose bandwidth prices a fused exchange.
#[derive(Clone, Debug)]
pub enum ExchangeConfig {
    Nccl(FixedCollectiveKernelConfig),
    Fused(RowAllGatherKernelConfig),
    Off(FixedCollectiveKernelConfig),
}

#[derive(Clone, Debug)]
pub struct MinimaxM4AttnDcpTpWorkletResolved {
    pub raw_cfg: MinimaxM4AttnDcpTpWorkletConfig,
    /// The projections, prologue, indexer and attention, as owner attention.
    pub projections: MinimaxM4AttnOwnerTpWorkletResolved,
    pub indexer: CompressedBlockIndexerOpResolved,
    /// `kv_index_all_gather`, `q_all_gather`, `candidate_all_gather`,
    /// `partial_all_to_all`.
    pub exchanges: [ExchangeConfig; EXCHANGES],
    pub candidate_merge: DeepSelectTopkKernelConfig,
    pub combine: ElementwiseKernelConfig,
    /// Own-row bytes every rank receives after the small projections.
    pub kv_index_row_bytes: u32,
    /// Bytes of one row of the rank's q heads (FP8).
    pub q_row_bytes: u32,
    /// Bytes of one row's split output + LSE for one head group.
    pub partial_row_bytes: u32,
    /// Combine bytes per row: all splits in, the head group's output out.
    pub combine_row_bytes: u64,
    /// BF16 row bytes of the one-shot all-gather that prices fused exchanges.
    pub gather_row_bytes: u64,
    /// Fused exchanges: the per-layer wait, split over the exchange leaves.
    pub sync_ms_per_exchange: f32,
}

/// One step of the group: residual rows per rank and the decode requests.
#[derive(Clone, Debug, Default)]
pub struct MinimaxM4AttnDcpTpWorkletInput {
    /// Graph-padded rows of the step (all requests).
    pub rows: u32,
    /// Residual rows per rank (the collectives' split), `tp` entries.
    pub per_rank_rows: Vec<u32>,
    /// Context (KV length, the step's rows included) of each request.
    pub decode_kv_lens: Vec<u32>,
}

enum ExchangeOp {
    Nccl(Op<FixedCollectiveKernel>),
    Fused(Op<RowAllGatherKernel>),
    Off(Op<FixedCollectiveKernel>),
}

pub struct MinimaxM4AttnDcpTpWorklet {
    pub name: String,
    r: MinimaxM4AttnDcpTpWorkletResolved,
    in_norm: Op<ResidualRmsNormKernel>,
    ag: Op<RowAllGatherKernel>,
    q_proj: Op<SingleGemmKernel>,
    kv_index_proj: Op<SingleGemmKernel>,
    qk_glue: AttentionPrologueOp,
    kv_index_gather: ExchangeOp,
    q_gather: ExchangeOp,
    indexer: CompressedBlockIndexerOp,
    candidate_gather: ExchangeOp,
    candidate_merge: Op<DeepSelectTopkKernel>,
    attn_decode: Op<SparseSharedKvMqaAttentionKernel>,
    attn_prefill: Op<SparseSharedKvMqaAttentionKernel>,
    partial_all_to_all: ExchangeOp,
    combine: Op<ElementwiseKernel>,
    o_proj: Op<SingleGemmKernel>,
    rs: Op<MoeEpReduceScatterKernel>,
    post_norm: Option<ResidualNormOp>,
}

impl MinimaxM4AttnDcpTpWorklet {
    pub fn resolve_config(
        cfg: &MinimaxM4AttnDcpTpWorkletConfig,
    ) -> MinimaxM4AttnDcpTpWorkletResolved {
        let a = &cfg.attn;
        assert!(a.tp_size >= 2, "context-parallel decode needs >= 2 ranks");
        // Each rank stores only its own blocks of the index cache: the fused
        // prologue (every rank writing every new key) is not this layout.
        assert!(
            a.fused_prologue_backends.is_none(),
            "decode context parallelism has no fused attention prologue (attention_prologue = separate)"
        );
        let tp = a.tp_size;
        let projections = MinimaxM4AttnOwnerTpWorklet::resolve_projections(a);
        let indexer = CompressedBlockIndexerOp::resolve(&projections.indexer);
        let combine = indexer
            .key_write
            .as_ref()
            .expect("the separate prologue leaves the indexer its key path")
            .k_compress_decode
            .clone();
        let exchange = |op: FixedCollectiveOp| match cfg.exchange {
            DcpExchange::Nccl => ExchangeConfig::Nccl(nccl_collective(&a.gpu_name, tp, op)),
            DcpExchange::Off => ExchangeConfig::Off(nccl_collective(&a.gpu_name, tp, op)),
            DcpExchange::Fused { .. } => ExchangeConfig::Fused(projections.ag.clone()),
        };
        let heads = projections.heads_per_rank;
        let index_key = index_key_bytes(a.index_head_dim);
        let combine_in = u64::from(tp * heads * (2 * a.v_head_dim + LSE_BYTES));
        let combine_out = u64::from(heads * a.v_head_dim);
        MinimaxM4AttnDcpTpWorkletResolved {
            exchanges: [
                exchange(FixedCollectiveOp::AllGather),
                exchange(FixedCollectiveOp::AllGather),
                exchange(FixedCollectiveOp::AllGather),
                exchange(FixedCollectiveOp::AllToAll),
            ],
            candidate_merge: DeepSelectTopkKernelConfig {
                backends: cfg.candidate_topk_backends.clone(),
                gpu_name: a.gpu_name.clone(),
                top_k: a.select_top_k,
                dtype: DType::Bf16,
                max_row_len: a.max_model_len.div_ceil(a.select_block),
            },
            combine,
            // Index queries (all index heads), the shared KV vector (FP8)
            // and the index key, as the official NVFP4 / FP8 formats.
            kv_index_row_bytes: a.index_heads * index_key + a.head_dim + index_key,
            q_row_bytes: heads * a.head_dim,
            partial_row_bytes: heads * (2 * a.v_head_dim + LSE_BYTES),
            combine_row_bytes: combine_in + combine_out,
            gather_row_bytes: 2 * u64::from(a.hidden_size),
            sync_ms_per_exchange: match cfg.exchange {
                DcpExchange::Fused { sync_ns } => sync_ns as f32 * 1e-6 / EXCHANGES as f32,
                _ => 0.0,
            },
            indexer,
            projections,
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4AttnDcpTpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let slot = |s: &str| format!("{name}.{s}");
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
        let exchange = |s: &str, cfg: &ExchangeConfig| -> Result<ExchangeOp, BuildError> {
            Ok(match cfg {
                ExchangeConfig::Nccl(c) => {
                    ExchangeOp::Nccl(op(slot(s), c, bridge, FixedCollectiveKernel::build)?)
                }
                ExchangeConfig::Off(c) => {
                    ExchangeOp::Off(op(slot(s), c, bridge, FixedCollectiveKernel::build)?)
                }
                ExchangeConfig::Fused(c) => {
                    ExchangeOp::Fused(op(slot(s), c, bridge, RowAllGatherKernel::build)?)
                }
            })
        };
        let p = &r.projections;
        // The q / KV glue alone: the indexer pools and stores its own keys.
        let glue = match &p.prologue {
            AttentionPrologueConfig::Separate(c) => AttentionPrologueConfig::Separate(c.clone()),
            AttentionPrologueConfig::Fused(_) => unreachable!("resolve_config refuses it"),
        };
        Ok(Self {
            in_norm: op(
                slot("in_norm"),
                &p.norm,
                bridge,
                ResidualRmsNormKernel::build,
            )?,
            ag: op(slot("ag"), &p.ag, bridge, RowAllGatherKernel::build)?,
            q_proj: op(slot("q_proj"), &p.q_proj, bridge, SingleGemmKernel::build)?,
            kv_index_proj: op(
                slot("kv_index_proj"),
                &p.owner_proj,
                bridge,
                SingleGemmKernel::build,
            )?,
            qk_glue: AttentionPrologueOp::build(&name, &glue, bridge)?,
            kv_index_gather: exchange("kv_index_all_gather", &r.exchanges[0])?,
            q_gather: exchange("q_all_gather", &r.exchanges[1])?,
            indexer: CompressedBlockIndexerOp::build(slot("indexer"), r.indexer.clone(), bridge)?,
            candidate_gather: exchange("candidate_all_gather", &r.exchanges[2])?,
            candidate_merge: op(
                slot("candidate_merge"),
                &r.candidate_merge,
                bridge,
                DeepSelectTopkKernel::build,
            )?,
            attn_decode: op(
                slot("attn_decode"),
                &p.attn_decode,
                bridge,
                SparseSharedKvMqaAttentionKernel::build,
            )?,
            attn_prefill: op(
                slot("attn_prefill"),
                &p.attn_prefill,
                bridge,
                SparseSharedKvMqaAttentionKernel::build,
            )?,
            partial_all_to_all: exchange("partial_all_to_all", &r.exchanges[3])?,
            combine: op(
                slot("combine"),
                &r.combine,
                bridge,
                ElementwiseKernel::build,
            )?,
            o_proj: op(slot("o_proj"), &p.o_proj, bridge, SingleGemmKernel::build)?,
            rs: op(slot("rs"), &p.rs, bridge, MoeEpReduceScatterKernel::build)?,
            post_norm: p
                .post_norm
                .as_ref()
                .map(|c| ResidualNormOp::build(slot("post_norm"), c, bridge))
                .transpose()?,
            name,
            r,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut ch = vec![
            self.in_norm.compile(b),
            self.ag.compile(b),
            self.q_proj.compile(b),
            self.kv_index_proj.compile(b),
            self.qk_glue.compile(b),
            self.kv_index_gather.compile(b),
            self.q_gather.compile(b),
            self.indexer.compile(b),
            self.candidate_gather.compile(b),
            self.candidate_merge.compile(b),
            self.attn_decode.compile(b),
            self.attn_prefill.compile(b),
            self.partial_all_to_all.compile(b),
            self.combine.compile(b),
            self.o_proj.compile(b),
            self.rs.compile(b),
        ];
        if let Some(op) = &self.post_norm {
            ch.push(op.compile(b));
        }
        let a = &self.r.raw_cfg.attn;
        CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4AttnDcpTpWorklet) [decode context parallel over {} ranks: KV and \
                 index keys sharded by {}-token block; {} q heads/rank projected, all heads \
                 attended per rank; global top-{} merge]",
                self.name,
                a.tp_size,
                a.select_block,
                self.r.projections.heads_per_rank,
                a.select_top_k
            ),
            child: Box::new(CostNode::Sum(ch)),
        }
    }

    pub fn eval(&self, input: &MinimaxM4AttnDcpTpWorkletInput, ev: &mut Evaluator) {
        let a = &self.r.raw_cfg.attn;
        let tp = a.tp_size;
        assert_eq!(
            input.per_rank_rows.len(),
            tp as usize,
            "one row count per rank"
        );
        let total = input.rows;
        let zero = total == 0;
        let own = input.per_rank_rows.iter().copied().max().unwrap_or(0);
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: input.per_rank_rows.clone(),
        };
        push(
            &self.in_norm,
            ResidualRmsNormKernelInput { m: own },
            zero,
            ev,
        );
        push(&self.ag, coll.clone(), zero, ev);
        push(&self.q_proj, SingleGemmKernelInput { m: total }, zero, ev);
        push(
            &self.kv_index_proj,
            SingleGemmKernelInput { m: own },
            zero,
            ev,
        );
        // The rank's q heads on all rows, as all heads on its share of rows.
        let requests = input.decode_kv_lens.len() as u32;
        self.qk_glue.eval(total.div_ceil(tp), requests, ev);
        self.exchange(
            &self.kv_index_gather,
            own,
            self.r.kv_index_row_bytes,
            total,
            ev,
        );
        self.exchange(&self.q_gather, total, self.r.q_row_bytes, total, ev);
        let local_kv: Vec<u32> = input
            .decode_kv_lens
            .iter()
            .map(|&kv| kv.div_ceil(tp))
            .collect();
        self.indexer
            .eval(&sparse_indexer_input(a.decode_q_len, &local_kv, &[]), ev);
        self.exchange(
            &self.candidate_gather,
            total,
            a.select_top_k * CANDIDATE_BYTES,
            total,
            ev,
        );
        let merged = input
            .decode_kv_lens
            .iter()
            .map(|&kv| tp * self.local_blocks(kv).min(a.select_top_k))
            .max()
            .unwrap_or(0);
        push(
            &self.candidate_merge,
            DeepSelectTopkKernelInput {
                num_rows: total,
                row_len: merged.max(1),
            },
            zero,
            ev,
        );
        let attended = attended_contexts(a, &input.decode_kv_lens);
        eval_sparse_attention(
            &self.attn_decode,
            &self.attn_prefill,
            a.decode_q_len,
            &attended,
            &[],
            ev,
        );
        self.exchange(
            &self.partial_all_to_all,
            total,
            self.r.partial_row_bytes,
            total,
            ev,
        );
        let proxy_token_bytes = self.r.combine.input_bytes_per_token.get() as u64
            + self.r.combine.output_bytes_per_token.get() as u64;
        let proxy_tokens =
            (u64::from(total) * self.r.combine_row_bytes).div_ceil(proxy_token_bytes);
        push(
            &self.combine,
            ElementwiseKernelInput {
                num_tokens: u32::try_from(proxy_tokens).unwrap_or(u32::MAX),
            },
            zero,
            ev,
        );
        push(&self.o_proj, SingleGemmKernelInput { m: total }, zero, ev);
        push(&self.rs, coll, zero, ev);
        if let Some(op) = &self.post_norm {
            op.push(own, zero, ev);
        }
    }

    /// The share of a context's blocks one rank holds.
    fn local_blocks(&self, kv: u32) -> u32 {
        let a = &self.r.raw_cfg.attn;
        kv.div_ceil(a.select_block).div_ceil(a.tp_size)
    }

    /// One exchange of `rows x width` bytes from every rank to every peer.
    fn exchange(&self, op: &ExchangeOp, rows: u32, width: u32, step_rows: u32, ev: &mut Evaluator) {
        let bytes_per_peer = u64::from(rows) * u64::from(width);
        match op {
            ExchangeOp::Nccl(op) => push(
                op,
                FixedCollectiveKernelInput { bytes_per_peer },
                step_rows == 0,
                ev,
            ),
            ExchangeOp::Off(_) => ev.push(LeafMetrics::ZERO, || {
                FixedCollectiveKernelInput { bytes_per_peer }.into()
            }),
            ExchangeOp::Fused(op) => {
                let tp = self.r.raw_cfg.attn.tp_size as usize;
                let rows_per_rank = u32::try_from(bytes_per_peer.div_ceil(self.r.gather_row_bytes))
                    .unwrap_or(u32::MAX)
                    .max(1);
                let input = MoeEpCollectiveKernelInput {
                    per_rank_tokens: vec![rows_per_rank; tp],
                };
                if step_rows == 0 {
                    ev.push(LeafMetrics::ZERO, || input.into());
                    return;
                }
                // Bandwidth only: the row above its one-row point (which is
                // the collective's own launch and flag latency).
                let full = op.kernel.eval(&input);
                let floor = op.kernel.eval(&MoeEpCollectiveKernelInput {
                    per_rank_tokens: vec![1; tp],
                });
                let wire = (full.m.time_ms - floor.m.time_ms).max(0.0);
                let time = wire + self.r.sync_ms_per_exchange;
                let mut m = full;
                if full.m.time_ms > 0.0 {
                    m.m.energy_j = full.m.energy_j * time / full.m.time_ms;
                }
                m.m.time_ms = time;
                ev.push(m, || input.into());
            }
        }
    }
}

/// The rank's share of each request's selected blocks, as a context: the
/// selected `min(blocks, top_k)` spread evenly over the ranks.
fn attended_contexts(a: &MinimaxM4AttnTpWorkletConfig, decode_kv_lens: &[u32]) -> Vec<u32> {
    decode_kv_lens
        .iter()
        .map(|&kv| {
            let selected = kv.div_ceil(a.select_block).min(a.select_top_k);
            a.select_block * selected.div_ceil(a.tp_size)
        })
        .collect()
}

impl ExchangeOp {
    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Nccl(op) | Self::Off(op) => op.compile(b),
            Self::Fused(op) => op.compile(b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::SlotInput;
    use crate::worklet::minimax_m4_attn_owner_tp::tests::cfg as owner_cfg;

    fn cfg(exchange: DcpExchange) -> MinimaxM4AttnDcpTpWorkletConfig {
        MinimaxM4AttnDcpTpWorkletConfig {
            attn: MinimaxM4AttnTpWorkletConfig {
                fused_prologue_backends: None,
                ..owner_cfg(8)
            },
            exchange,
            candidate_topk_backends: vec!["deep_select"],
        }
    }

    fn slots(
        exchange: DcpExchange,
        input: &MinimaxM4AttnDcpTpWorkletInput,
    ) -> Vec<(String, SlotInput)> {
        let w = MinimaxM4AttnDcpTpWorklet::build(
            "attn".into(),
            MinimaxM4AttnDcpTpWorklet::resolve_config(&cfg(exchange)),
            &PerfApiBridge::structure_only(),
        )
        .unwrap();
        let mut b = CostTreeBuilder::new();
        let root = w.compile(&mut b);
        let tree = b.finish(root);
        let mut buf = vec![LeafMetrics::ZERO; tree.n_slots()];
        let mut inputs = Vec::new();
        let mut ev = Evaluator::with_inputs(&mut buf, &mut inputs);
        w.eval(input, &mut ev);
        assert_eq!(ev.filled(), tree.n_slots());
        drop(ev);
        tree.slots
            .iter()
            .map(|s| s.name.clone())
            .zip(inputs)
            .collect()
    }

    #[test]
    fn exchange_modes_parse_and_fused_needs_its_wait() {
        assert_eq!(
            DcpExchange::parse("fused", 26.5).unwrap(),
            DcpExchange::Fused { sync_ns: 26_500 }
        );
        assert_eq!(DcpExchange::parse("nccl", 0.0).unwrap(), DcpExchange::Nccl);
        assert_eq!(DcpExchange::parse("none", 0.0).unwrap(), DcpExchange::Off);
        assert!(DcpExchange::parse("fused", 0.0).is_err());
        assert!(DcpExchange::parse("nccl", 3.0).is_err());
        assert!(DcpExchange::parse("ring", 0.0).is_err());
    }

    /// 262144 tokens = 16384 blocks, 2048 per rank; top-128 spreads 16
    /// selected blocks (256 tokens) per rank. A 640-token context: 40
    /// blocks, 5 per rank, all selected.
    #[test]
    fn local_shares_follow_the_block_sharding() {
        let a = cfg(DcpExchange::Nccl).attn;
        assert_eq!(attended_contexts(&a, &[262_144, 640]), vec![256, 80]);
        let input = MinimaxM4AttnDcpTpWorkletInput {
            rows: 16,
            per_rank_rows: vec![2; 8],
            decode_kv_lens: vec![262_144, 640],
        };
        let s = slots(DcpExchange::Nccl, &input);
        let get = |n: &str| {
            serde_json::to_value(&s.iter().find(|(name, _)| name == n).unwrap().1).unwrap()
        };
        // The merge sees 8 lists of min(2048, 128) candidates.
        assert_eq!(
            get("attn.candidate_merge"),
            serde_json::json!({"num_rows": 16, "row_len": 1024})
        );
        // The decode indexer scores the local contexts, at their mean.
        assert_eq!(
            get("attn.indexer.decode_fused")["context_len"],
            (32_768 + 80) / 2
        );
    }

    /// The exchange leaves carry their bytes: NCCL and none as fixed
    /// collectives of `rows x row bytes` per peer, fused as the one-shot
    /// all-gather at the byte-equivalent BF16 rows per rank.
    #[test]
    fn exchange_pricing_modes_size_each_exchange() {
        let input = MinimaxM4AttnDcpTpWorkletInput {
            rows: 64,
            per_rank_rows: vec![8; 8],
            decode_kv_lens: vec![65_536; 8],
        };
        let get = |s: &[(String, SlotInput)], n: &str| {
            serde_json::to_value(&s.iter().find(|(name, _)| name == n).unwrap().1).unwrap()
        };
        // Own rows x (16 index heads x 72 + 256 + 72); all rows x 16 heads x 256;
        // all rows x 128 x 8; all rows x 16 x (2 x 192 + 4).
        let bytes = [
            ("attn.kv_index_all_gather", 8 * (16 * 72 + 256 + 72)),
            ("attn.q_all_gather", 64 * 16 * 256),
            ("attn.candidate_all_gather", 64 * 128 * 8),
            ("attn.partial_all_to_all", 64 * 16 * (2 * 192 + 4)),
        ];
        for exchange in [DcpExchange::Nccl, DcpExchange::Off] {
            let s = slots(exchange, &input);
            for (name, b) in bytes {
                assert_eq!(get(&s, name)["bytes_per_peer"], b, "{exchange:?} {name}");
            }
        }
        let fused = slots(DcpExchange::Fused { sync_ns: 20_340 }, &input);
        for (name, b) in bytes {
            let rows = (b as u64).div_ceil(2 * 7168) as u32;
            assert_eq!(
                get(&fused, name)["per_rank_tokens"],
                serde_json::json!(vec![rows.max(1); 8]),
                "{name}"
            );
        }
        let r =
            MinimaxM4AttnDcpTpWorklet::resolve_config(&cfg(DcpExchange::Fused { sync_ns: 20_340 }));
        assert!((r.sync_ms_per_exchange - 0.020_34 / 4.0).abs() < 1e-9);
        assert_eq!(
            (r.combine_row_bytes, r.combine.input_bytes_per_token.get()),
            (8 * 16 * 388 + 16 * 192, 1024)
        );
    }

    /// Fused exchanges price bandwidth above the one-row point plus the
    /// measured wait (the structure-only bridge prices every row at zero, so
    /// each fused leaf is exactly its quarter of the wait); `none` is free;
    /// an empty step is free in every mode.
    #[test]
    fn fused_exchange_is_bandwidth_plus_the_wait() {
        let times = |exchange: DcpExchange, rows: u32| -> Vec<f32> {
            let w = MinimaxM4AttnDcpTpWorklet::build(
                "attn".into(),
                MinimaxM4AttnDcpTpWorklet::resolve_config(&cfg(exchange)),
                &PerfApiBridge::structure_only(),
            )
            .unwrap();
            let mut b = CostTreeBuilder::new();
            let root = w.compile(&mut b);
            let tree = b.finish(root);
            let mut buf = vec![LeafMetrics::ZERO; tree.n_slots()];
            let mut ev = Evaluator::new(&mut buf);
            w.eval(
                &MinimaxM4AttnDcpTpWorkletInput {
                    rows,
                    per_rank_rows: vec![rows.div_ceil(8); 8],
                    decode_kv_lens: vec![65_536; rows as usize / 8],
                },
                &mut ev,
            );
            drop(ev);
            tree.slots
                .iter()
                .zip(&buf)
                .filter(|(s, _)| s.name.ends_with("_all_gather") || s.name.ends_with("_all_to_all"))
                .map(|(_, m)| m.m.time_ms)
                .collect()
        };
        let fused = DcpExchange::Fused { sync_ns: 20_340 };
        assert_eq!(times(fused, 64), vec![0.020_34 / 4.0; 4]);
        assert_eq!(times(fused, 0), vec![0.0; 4]);
        assert_eq!(times(DcpExchange::Off, 64), vec![0.0; 4]);
    }

    #[test]
    #[should_panic(expected = "no fused attention prologue")]
    fn refuses_the_fused_prologue() {
        let mut c = cfg(DcpExchange::Nccl);
        c.attn.fused_prologue_backends = Some(vec!["cuda_one_launch"]);
        MinimaxM4AttnDcpTpWorklet::resolve_config(&c);
    }
}
