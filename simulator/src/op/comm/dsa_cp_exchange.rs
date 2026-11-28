//! DSA context-parallel traffic: the collectives that let every attention DP
//! rank run a segment of another rank's prefill chunk through a DSA layer.
//!
//! Per DSA layer ([`DsaCpLayerExchange`]), for the step's context-parallel
//! chunks:
//!
//! ```text
//! owner -> peers   scatter of each peer's segment of hidden rows (bf16 4096)
//! every rank       DSA over its own requests and its segments
//! all ranks        all-gather of the segments' new MLA latent (512 B/row)
//! all ranks        all-gather of the segments' new indexer entries
//! peers -> owner   gather of the segments' attention output rows (bf16 4096)
//! ```
//!
//! and once per step ([`DsaCpPrefixBroadcast`]) each owner's broadcast of the
//! prefix DSA KV its peers do not hold yet, every DSA layer in one buffer.
//!
//! Every leg is a measured L1 kernel: `row_scatter_gather` (NCCL grouped
//! point-to-point, the owner as root), `row_all_gather` (the fixed-pattern
//! MNNVL rows, faster of push and pull) and `nccl_broadcast`. Several owners
//! in one step run their scatters, gathers and broadcasts one after another
//! (one slot each, summed); the all-gathers carry every chunk's segments in
//! one call.
//!
//! The indexer rows are bf16 rows of [`INDEXER_ROW_VALUES`] (144 B, the
//! profiled width) for the 132 B entry (128 fp8 keys + an fp32 scale) of
//! every 4 tokens: a segment carries the entries its tokens touch.

use std::sync::Arc;

use crate::common::Fabric;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    MoeEpCollectiveKernelInput, NcclBroadcastKernel, NcclBroadcastKernelConfig,
    NcclBroadcastKernelInput, RowAllGatherKernel, RowAllGatherKernelConfig,
    RowScatterGatherDirection, RowScatterGatherKernel, RowScatterGatherKernelConfig,
    RowScatterGatherKernelInput,
};
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe,
};

const NCCL_BACKENDS: &[&str] = &["nccl"];
/// Push, or each rank reading its peers' fabric-mapped buffers.
const PUSH_OR_PULL_BACKENDS: &[&str] = &["mnnvl_lamport", "mnnvl_pull"];
/// One MLA latent row: 512 B as bf16 values.
pub const LATENT_ROW_VALUES: u32 = 256;
/// One indexer entry (132 B) padded to the profiled 144 B bf16 row.
pub const INDEXER_ROW_VALUES: u32 = 72;
/// Indexer entries per token row of the kpool.
pub const INDEXER_TOKENS_PER_ENTRY: u32 = 4;

/// The four per-layer kernels and the broadcast, for one group of `ranks`.
#[derive(Clone, Debug)]
pub struct DsaCpExchangeConfig {
    pub scatter: RowScatterGatherKernelConfig,
    pub gather: RowScatterGatherKernelConfig,
    pub latent: RowAllGatherKernelConfig,
    pub indexer: RowAllGatherKernelConfig,
    pub broadcast: NcclBroadcastKernelConfig,
}

impl DsaCpExchangeConfig {
    /// `max_chunk_tokens` bounds one owner's context-parallel rows (a rank's
    /// token budget): the scatter and gather grids stop there. The
    /// all-gathers carry every owner's segments in one call, so their grids
    /// run to `ranks * max_chunk_tokens` rows.
    pub fn new(gpu_name: &str, ranks: u32, hidden: u32, max_chunk_tokens: u32) -> Self {
        Self::with_rows(
            gpu_name,
            ranks,
            hidden,
            max_chunk_tokens,
            LATENT_ROW_VALUES,
            INDEXER_ROW_VALUES,
            INDEXER_TOKENS_PER_ENTRY,
        )
    }

    /// [`Self::new`] for a model whose cache rows differ from
    /// GLM-5.3-Flash's: `latent_values` / `indexer_values` bf16 values per
    /// latent row / indexer entry, one entry per
    /// `indexer_tokens_per_entry` tokens (GLM-5.2: 576 B latent = 288, a
    /// 132 B index key per token padded to 144 B = 72, 1).
    pub fn with_rows(
        gpu_name: &str,
        ranks: u32,
        hidden: u32,
        max_chunk_tokens: u32,
        latent_values: u32,
        indexer_values: u32,
        indexer_tokens_per_entry: u32,
    ) -> Self {
        let rows = |direction| RowScatterGatherKernelConfig {
            backends: NCCL_BACKENDS.to_vec(),
            gpu_name: gpu_name.to_string(),
            num_gpus: ranks,
            hidden_size: hidden.into(),
            dtype: DType::Bf16,
            direction,
            fabric: Fabric::Nvlink,
            max_total_tokens: max_chunk_tokens,
        };
        let all_gather = |values: u32, max_total_tokens| RowAllGatherKernelConfig {
            backends: PUSH_OR_PULL_BACKENDS.to_vec(),
            gpu_name: gpu_name.to_string(),
            num_gpus: ranks,
            hidden_size: values.into(),
            dtype: DType::Bf16,
            fabric: "nvlink".into(),
            max_total_tokens,
        };
        Self {
            scatter: rows(RowScatterGatherDirection::Scatter),
            gather: rows(RowScatterGatherDirection::Gather),
            latent: all_gather(latent_values, ranks * max_chunk_tokens),
            indexer: all_gather(
                indexer_values,
                ranks * max_chunk_tokens / indexer_tokens_per_entry,
            ),
            broadcast: NcclBroadcastKernelConfig {
                backends: NCCL_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                num_gpus: ranks,
                fabric: Fabric::Nvlink,
            },
        }
    }
}

/// One step's context-parallel traffic, the same in every DSA layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DsaCpTraffic {
    /// Per owner with context-parallel chunks: the rows it exchanges with
    /// each other rank, in rank order without itself.
    pub owner_peer_rows: Vec<(u16, Vec<u32>)>,
    /// Each rank's new latent rows (its segments' tokens).
    pub latent_rows: Vec<u32>,
    /// Each rank's new indexer entries.
    pub indexer_rows: Vec<u32>,
    /// Per owner: the prefix bytes it broadcasts (zero when none).
    pub broadcast_bytes: Vec<u64>,
}

impl DsaCpTraffic {
    /// No context-parallel chunk this step (every chunk's segments write
    /// new latent rows; only a DSA-scope chunk has `owner_peer_rows`).
    pub fn is_empty(&self) -> bool {
        self.latent_rows.iter().all(|&rows| rows == 0)
    }
}

/// Indexer entries a segment of `tokens` after `prefix` writes.
pub fn indexer_entries(prefix: u32, tokens: u32) -> u32 {
    (prefix + tokens).div_ceil(INDEXER_TOKENS_PER_ENTRY) - prefix / INDEXER_TOKENS_PER_ENTRY
}

/// One DSA layer's context-parallel collectives.
pub struct DsaCpLayerExchange {
    scatter: Op<RowScatterGatherKernel>,
    latent: Op<RowAllGatherKernel>,
    /// `None` on a layer that keeps no index cache (GLM-5.2's IndexShare).
    indexer: Option<Op<RowAllGatherKernel>>,
    gather: Op<RowScatterGatherKernel>,
}

impl DsaCpLayerExchange {
    /// The leaves are `<prefix>.dsa_cp_{hidden_scatter, kv_latent_all_gather,
    /// kv_indexer_all_gather, output_gather}`.
    pub fn build(
        prefix: &str,
        config: &DsaCpExchangeConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Self::build_with(prefix, config, true, bridge)
    }

    /// [`Self::build`]; without `indexer` the layer has no indexer
    /// all-gather leaf.
    pub fn build_with(
        prefix: &str,
        config: &DsaCpExchangeConfig,
        indexer: bool,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Ok(Self {
            scatter: atomic(
                format!("{prefix}.dsa_cp_hidden_scatter"),
                config.scatter.clone(),
                RowScatterGatherKernel::build,
                bridge,
            )?,
            latent: atomic(
                format!("{prefix}.dsa_cp_kv_latent_all_gather"),
                config.latent.clone(),
                RowAllGatherKernel::build,
                bridge,
            )?,
            indexer: indexer
                .then(|| {
                    atomic(
                        format!("{prefix}.dsa_cp_kv_indexer_all_gather"),
                        config.indexer.clone(),
                        RowAllGatherKernel::build,
                        bridge,
                    )
                })
                .transpose()?,
            gather: atomic(
                format!("{prefix}.dsa_cp_output_gather"),
                config.gather.clone(),
                RowScatterGatherKernel::build,
                bridge,
            )?,
        })
    }

    /// The scatter ahead of the layer's DSA.
    pub fn compile_scatter(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.scatter.compile(builder)
    }

    /// The all-gathers and the gather after it.
    pub fn compile_after(&self, builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        let mut leaves = vec![self.latent.compile(builder)];
        leaves.extend(
            self.indexer
                .as_ref()
                .map(|indexer| indexer.compile(builder)),
        );
        leaves.push(self.gather.compile(builder));
        leaves
    }

    pub fn eval_scatter(&self, traffic: &DsaCpTraffic, ev: &mut Evaluator) {
        push_per_owner(&self.scatter, traffic, ev);
    }

    pub fn eval_after(&self, traffic: &DsaCpTraffic, ev: &mut Evaluator) {
        push_all_gather(&self.latent, &traffic.latent_rows, ev);
        if let Some(indexer) = &self.indexer {
            push_all_gather(indexer, &traffic.indexer_rows, ev);
        }
        push_per_owner(&self.gather, traffic, ev);
    }
}

/// Each owner's prefix broadcast, once per step.
pub struct DsaCpPrefixBroadcast {
    broadcast: Op<NcclBroadcastKernel>,
}

impl DsaCpPrefixBroadcast {
    /// The leaf is `<prefix>.dsa_cp_prefix_broadcast`.
    pub fn build(
        prefix: &str,
        config: &DsaCpExchangeConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Ok(Self {
            broadcast: atomic(
                format!("{prefix}.dsa_cp_prefix_broadcast"),
                config.broadcast.clone(),
                NcclBroadcastKernel::build,
                bridge,
            )?,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.broadcast.compile(builder)
    }

    pub fn eval(&self, traffic: &DsaCpTraffic, ev: &mut Evaluator) {
        let mut total = LeafMetrics::ZERO;
        let mut last = NcclBroadcastKernelInput {
            message_size_bytes: 0,
        };
        for &bytes in traffic.broadcast_bytes.iter().filter(|&&bytes| bytes > 0) {
            last = NcclBroadcastKernelInput {
                message_size_bytes: bytes,
            };
            total.add_fanin(self.broadcast.kernel.eval(&last));
        }
        ev.push(total, || last.into());
    }
}

/// One owner after another; the slot is their sum (zero with no owner).
fn push_per_owner(op: &Op<RowScatterGatherKernel>, traffic: &DsaCpTraffic, ev: &mut Evaluator) {
    let mut total = LeafMetrics::ZERO;
    let mut last = RowScatterGatherKernelInput {
        peer_tokens: Vec::new(),
    };
    for (_, peer_rows) in &traffic.owner_peer_rows {
        if peer_rows.iter().all(|&rows| rows == 0) {
            continue;
        }
        last = RowScatterGatherKernelInput {
            peer_tokens: peer_rows.clone(),
        };
        total.add_fanin(op.kernel.eval(&last));
    }
    ev.push(total, || last.into());
}

fn push_all_gather(op: &Op<RowAllGatherKernel>, rows: &[u32], ev: &mut Evaluator) {
    let input = MoeEpCollectiveKernelInput {
        per_rank_tokens: rows.to_vec(),
    };
    let metrics = if rows.iter().all(|&rows| rows == 0) {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input)
    };
    ev.push(metrics, || input.into());
}

fn atomic<K, C, F>(
    name: String,
    config: C,
    build_kernel: F,
    bridge: &PerfApiBridge,
) -> Result<Op<K>, BuildError>
where
    K: Probe,
    F: FnOnce(String, C, &PerfApiBridge) -> Result<K, BuildError>,
{
    let kernel = build_kernel(name.clone(), config, bridge)?;
    Ok(Op::new(name, Arc::new(kernel)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_segment_carries_the_indexer_entries_its_tokens_touch() {
        assert_eq!(indexer_entries(0, 4), 1);
        assert_eq!(indexer_entries(0, 5), 2);
        assert_eq!(indexer_entries(3, 2), 2);
        assert_eq!(indexer_entries(4, 4), 1);
        assert_eq!(indexer_entries(1000, 513), 129);
    }
}
