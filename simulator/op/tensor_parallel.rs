//! Tensor parallelism that splits the residual stream by row (SP / MNNVL deployments): its rows are spread over the group's ranks,
//! all-gathered by row before a projection and reduce-scattered as partial sums after it. → L1 `row_all_gather`, `moe_ep_reduce_scatter`,
//! and `fused_ag_gemm` and `cute_gemm_rs`, which fuse the communication with the GEMM in one launch; NCCL communication with equal bytes
//! → L1 `fixed_collective`; [`direct_write_all_gather`] is `row_all_gather` for rows of any width;
//! [`partial_output_all_to_all`] sends each rank its own part of split attention outputs.

use contract::kv_layout::KvCachePart;
use kernel::bridge::DType;
use kernel::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use kernel::kernels::{
    AllReduceFusionKernel, AllReduceFusionKernelConfig, AllReduceFusionKernelInput, AllReduceFusionSpec, AllReduceKernel, AllReduceKernelConfig,
    AllReduceKernelInput, AllReduceSpec, CuteGemmRsKernelConfig, CuteGemmRsKernelInput, CuteGemmRsSpec, FixedCollectiveKernel,
    FixedCollectiveKernelConfig, FixedCollectiveKernelInput, FixedCollectiveOp, FixedCollectiveSpec, FusedAgGemmKernelConfig,
    FusedAgGemmKernelInput, FusedAgGemmSpec, MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig, MoeEpReduceScatterSpec,
    PartialOutputAllToAllKernelConfig, PartialOutputAllToAllKernelInput, PartialOutputAllToAllSpec, RowAllGatherKernel,
    RowAllGatherKernelConfig, RowAllGatherSpec,
};
use kernel::LeafMetrics;
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::communication::{all_reduce_fusion_config, vllm_mnnvl_all_reduce_workspace, CommunicationGroup};
use crate::moe_ep::ExpertParallelGroup;
use crate::{eval_atomic_op, sum_launches, BuiltOp, FusedAllReduceLimit, OpDescription, OpLaunches, SingleKernelOp};
use language::workspace::{Workspace, WorkspaceQuery};

/// How many rows each rank contributes to a communication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsPerRank {
    /// The same for every rank: this row count of the current batch.
    Even(RowCountSource),
    /// Different per rank: this row count of each batch in the current batch's `rank_batches`.
    RankBatches(RowCountSource),
}

impl RowsPerRank {
    pub(super) fn resolve(self, batch: &IterationBatch, rank_count: u32) -> MoeEpCollectiveKernelInput {
        let per_rank_tokens = match self {
            RowsPerRank::Even(source) => vec![batch.resolve_row_count(source); rank_count as usize],
            RowsPerRank::RankBatches(source) => {
                assert_eq!(batch.rank_batches.len(), rank_count as usize, "the communication group has {rank_count} ranks");
                batch.rank_batches.iter().map(|rank_batch| rank_batch.resolve_row_count(source)).collect()
            }
        };
        MoeEpCollectiveKernelInput { per_rank_tokens }
    }
}

/// The launches of one collective, as (one launch, how many): when a rank's rows exceed the per-launch limit, k of ceil(rows / k) rows
/// per rank. When k does not divide the rows this estimates the uneven pieces by equal, slightly larger ones; that the engine pads them
/// so was not checked.
fn split_launches(input: &MoeEpCollectiveKernelInput, max_rank_tokens_per_launch: Option<u32>) -> (MoeEpCollectiveKernelInput, u32) {
    let largest = input.per_rank_tokens.iter().copied().max().unwrap_or(0);
    let count = max_rank_tokens_per_launch.map_or(1, |limit| largest.div_ceil(limit).max(1));
    (MoeEpCollectiveKernelInput { per_rank_tokens: input.per_rank_tokens.iter().map(|rows| rows.div_ceil(count)).collect() }, count)
}

fn listed_launches(input: &MoeEpCollectiveKernelInput, max_rank_tokens_per_launch: Option<u32>) -> OpLaunches {
    let (launch, count) = split_launches(input, max_rank_tokens_per_launch);
    OpLaunches::of(std::iter::repeat_n(launch, count as usize))
}

/// One collective in [`split_launches`]. The Input records the rows before splitting.
fn eval_in_launches<K: Probe<Input = MoeEpCollectiveKernelInput>>(kernel: &K, input: MoeEpCollectiveKernelInput, max_rank_tokens_per_launch: Option<u32>,
    active: bool, evaluator: &mut Evaluator) {
    let mut metrics = LeafMetrics::ZERO;
    if active {
        let (launch, count) = split_launches(&input, max_rank_tokens_per_launch);
        metrics = kernel.eval(&launch);
        if count > 1 {
            metrics.scale(count as f32);
        }
    }
    evaluator.push(metrics, || input.into());
}

fn with_rows(shape: &[Extent], row_count_source: RowCountSource) -> Vec<Extent> {
    let mut shape = shape.to_vec();
    shape[0] = Extent::BatchRows(row_count_source);
    shape
}

/// Gathers all ranks' rows on every rank and returns [gathered_rows, …]. shards are the rows of every rank in the group (equal
/// shapes), or only this rank's when the program is written from one rank's view.
///
/// Quantized rows (FP8) are priced as bf16 with the same bytes (L1 only measured bf16): half the width.
pub fn row_all_gather(name: &str, shards: &[Tensor], rows_per_rank: RowsPerRank, gathered_rows: RowCountSource, group: &ExpertParallelGroup) -> Tensor {
    let shard_info = dsl::tensor_info(shards[0]);
    assert!(shards.len() == 1 || shards.len() == group.rank_count as usize, "{name}: pass one rank's rows, or one set per rank of the group");
    for &shard in shards {
        dsl::expect_shape(name, shard, &shard_info.shape);
        assert_eq!(shard.dtype(), shard_info.dtype, "{name}: the shards have different dtypes");
    }
    let description = RowAllGatherOpDescription {
        config: RowAllGatherKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            hidden_size: bf16_equivalent_width(name, &shard_info),
            dtype: DType::Bf16,
            fabric: group.fabric.as_str().to_string(),
            max_total_tokens: group.max_total_tokens,
            extra_total_tokens: group.extra_total_tokens.clone(),
        },
        rows_per_rank,
        max_rank_tokens_per_launch: group.max_rank_tokens_per_launch,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: with_rows(&shard_info.shape, gathered_rows), dtype: shard_info.dtype };
    dsl::record_op(name, Box::new(description), shards.to_vec(), vec![output], vec![])[0]
}

/// One row's bytes as a number of bf16 elements.
fn bf16_equivalent_width(name: &str, info: &dsl::TensorInfo) -> Dim {
    assert_eq!(info.shape.len(), 2, "{name}: {} must be [rows, width]", info.name);
    let width = info.last_fixed_dimension();
    match info.dtype.size_bytes() {
        2 => width.clone(),
        1 => {
            assert_eq!(width.get() % 2, 0, "{name}: a row of {width} bytes is not a whole number of bf16 elements");
            Dim::lit(width.get() / 2)
        }
        bytes => panic!("{name}: rows with {bytes} bytes per element have no equivalent bf16 communication"),
    }
}

struct RowAllGatherOpDescription {
    config: RowAllGatherKernelConfig,
    rows_per_rank: RowsPerRank,
    max_rank_tokens_per_launch: Option<u32>,
}

impl OpDescription for RowAllGatherOpDescription {
    fn fold_key(&self) -> String {
        format!("row_all_gather {:?} rows_per_rank={:?} per_launch={:?}", self.config, self.rows_per_rank, self.max_rank_tokens_per_launch)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<RowAllGatherSpec>(call_name, config.compute_dtype())?;
        let kernel = RowAllGatherKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRowAllGatherOp { rank_count: self.config.num_gpus, name, kernel, rows_per_rank: self.rows_per_rank, max_rank_tokens_per_launch: self.max_rank_tokens_per_launch }))
    }
}

struct BuiltRowAllGatherOp {
    rank_count: u32,
    name: String,
    kernel: RowAllGatherKernel,
    rows_per_rank: RowsPerRank,
    max_rank_tokens_per_launch: Option<u32>,
}

impl BuiltOp for BuiltRowAllGatherOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_in_launches(&self.kernel, self.rows_per_rank.resolve(batch, self.rank_count), self.max_rank_tokens_per_launch, active, evaluator);
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(listed_launches(&self.rows_per_rank.resolve(batch, self.rank_count), self.max_rank_tokens_per_launch))
    }
}

/// Sums every rank's partial output over all rows and splits it by row to the ranks: partial is [all rows, width]; returns this rank's rows
/// [shard_rows, width]. Quantized rows are priced as bf16 with the same bytes (as in [`row_all_gather`]).
pub fn row_reduce_scatter(name: &str, partial: Tensor, rows_per_rank: RowsPerRank, shard_rows: RowCountSource, group: &ExpertParallelGroup) -> Tensor {
    let partial_info = dsl::tensor_info(partial);
    let description = RowReduceScatterOpDescription {
        config: MoeEpReduceScatterKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            hidden_size: bf16_equivalent_width(name, &partial_info),
            dtype: DType::Bf16,
            fabric: group.fabric.as_str().to_string(),
            max_total_tokens: group.max_total_tokens,
            extra_total_tokens: group.extra_total_tokens.clone(),
        },
        rows_per_rank,
        max_rank_tokens_per_launch: group.max_rank_tokens_per_launch,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: with_rows(&partial_info.shape, shard_rows), dtype: partial_info.dtype };
    dsl::record_op(name, Box::new(description), vec![partial], vec![output], vec![])[0]
}

pub(super) struct RowReduceScatterOpDescription {
    pub(super) config: MoeEpReduceScatterKernelConfig,
    pub(super) rows_per_rank: RowsPerRank,
    pub(super) max_rank_tokens_per_launch: Option<u32>,
}

impl OpDescription for RowReduceScatterOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_ep_reduce_scatter {:?} rows_per_rank={:?} per_launch={:?}", self.config, self.rows_per_rank, self.max_rank_tokens_per_launch)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeEpReduceScatterSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeEpReduceScatterKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRowReduceScatterOp { rank_count: self.config.num_gpus, name, kernel, rows_per_rank: self.rows_per_rank, max_rank_tokens_per_launch: self.max_rank_tokens_per_launch }))
    }
}

struct BuiltRowReduceScatterOp {
    rank_count: u32,
    name: String,
    kernel: MoeEpReduceScatterKernel,
    rows_per_rank: RowsPerRank,
    max_rank_tokens_per_launch: Option<u32>,
}

impl BuiltOp for BuiltRowReduceScatterOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_in_launches(&self.kernel, self.rows_per_rank.resolve(batch, self.rank_count), self.max_rank_tokens_per_launch, active, evaluator);
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(listed_launches(&self.rows_per_rank.resolve(batch, self.rank_count), self.max_rank_tokens_per_launch))
    }
}

/// An all-gather and the GEMM after it in one launch (the GEMM reads rows directly from the peers' memory): shard is this rank's
/// bf16 rows, weight is [n, k]. Every rank's rows are padded to the same count, so it is priced by the padded total padded_rows.
/// Output [gathered_rows, n].
pub fn fused_all_gather_gemm(name: &str, shard: Tensor, weight: Tensor, padded_rows: RowCountSource, gathered_rows: RowCountSource, group: &ExpertParallelGroup) -> Tensor {
    let (shard_info, weight_info) = (dsl::tensor_info(shard), dsl::tensor_info(weight));
    let [output_width, input_width] = weight_info.shape.as_slice() else { panic!("{name}: weight must be [n, k]") };
    assert_eq!(input_width.fixed(), shard_info.last_fixed_dimension(), "{name}: inner dimensions do not match");
    let description = FusedAllGatherGemm {
        config: FusedAgGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            n: output_width.fixed().clone(),
            k: input_width.fixed().clone(),
            dtype: shard_info.dtype,
            fabric: group.fabric,
        },
        padded_rows,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(gathered_rows), output_width.clone()], dtype: shard_info.dtype };
    dsl::record_op(name, Box::new(description), vec![shard, weight], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct FusedAllGatherGemm {
    config: FusedAgGemmKernelConfig,
    padded_rows: RowCountSource,
}

impl SingleKernelOp for FusedAllGatherGemm {
    type Spec = FusedAgGemmSpec;

    fn config(&self) -> &FusedAgGemmKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> FusedAgGemmKernelInput {
        FusedAgGemmKernelInput { m: batch.resolve_row_count(self.padded_rows) }
    }
}

/// A GEMM and the reduce-scatter after it in one launch: input is all rows [rows, k], weight is [n, k]; returns this rank's rows
/// [shard_rows, n]. Priced by the padded total row count padded_rows.
pub fn fused_gemm_reduce_scatter(name: &str, input: Tensor, weight: Tensor, padded_rows: RowCountSource, shard_rows: RowCountSource, group: &ExpertParallelGroup) -> Tensor {
    let (input_info, weight_info) = (dsl::tensor_info(input), dsl::tensor_info(weight));
    let [output_width, input_width] = weight_info.shape.as_slice() else { panic!("{name}: weight must be [n, k]") };
    assert_eq!(input_width.fixed(), input_info.last_fixed_dimension(), "{name}: inner dimensions do not match");
    let description = FusedGemmReduceScatter {
        config: CuteGemmRsKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            n: output_width.fixed().clone(),
            k: input_width.fixed().clone(),
            dtype: DType::Bf16,
            fabric: group.fabric,
        },
        padded_rows,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(shard_rows), output_width.clone()], dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(description), vec![input, weight], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct FusedGemmReduceScatter {
    config: CuteGemmRsKernelConfig,
    padded_rows: RowCountSource,
}

impl SingleKernelOp for FusedGemmReduceScatter {
    type Spec = CuteGemmRsSpec;

    fn config(&self) -> &CuteGemmRsKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> CuteGemmRsKernelInput {
        CuteGemmRsKernelInput { m: batch.resolve_row_count(self.padded_rows) }
    }
}

/// Whose row count sets the message size of [`fixed_collective`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageRows {
    /// The current batch's row count.
    ThisBatch,
    /// The rank with the most bytes in the current batch's `rank_batches` (an equal-size communication pads every rank to it).
    BusiestRank,
}

/// NCCL communication in which every peer sends and receives the same bytes. The message is the total bytes of all rows of every
/// tensor in sent (each by its own row count symbol). Returns the received tensors with unchanged row counts (the caller views an
/// all-gather's gathered layout with `dsl::view_with_rows`). Writes zero without bytes. extra_bytes_per_peer are message sizes
/// measured in addition to the standard grid.
pub fn fixed_collective(name: &str, operation: FixedCollectiveOp, sent: &[Tensor], message_rows: MessageRows, group: CommunicationGroup, extra_bytes_per_peer: Vec<u64>) -> Vec<Tensor> {
    let sent_info: Vec<dsl::TensorInfo> = sent.iter().map(|&tensor| dsl::tensor_info(tensor)).collect();
    let description = FixedCollective {
        config: FixedCollectiveKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            operation,
            fabric: group.fabric,
            extra_bytes_per_peer,
        },
        row_bytes: sent_info.iter().map(|info| (info.row_count_source(), info.bytes_per_row())).collect(),
        message_rows,
    };
    let outputs = sent_info.iter().enumerate()
        .map(|(index, info)| NewOutput { name: format!("{name}.output{index}"), shape: info.shape.clone(), dtype: info.dtype })
        .collect();
    dsl::record_op(name, Box::new(description), sent.to_vec(), outputs, vec![])
}

fn message_bytes(row_bytes: &[(RowCountSource, u64)], message_rows: MessageRows, batch: &IterationBatch) -> u64 {
    let bytes = |batch: &IterationBatch| row_bytes.iter().map(|&(rows, bytes)| u64::from(batch.resolve_row_count(rows)) * bytes).sum::<u64>();
    match message_rows {
        MessageRows::ThisBatch => bytes(batch),
        MessageRows::BusiestRank => batch.rank_batches.iter().map(bytes).max().expect("BusiestRank needs every rank's batch"),
    }
}

#[derive(Clone, Debug)]
struct FixedCollective {
    config: FixedCollectiveKernelConfig,
    row_bytes: Vec<(RowCountSource, u64)>,
    message_rows: MessageRows,
}

impl SingleKernelOp for FixedCollective {
    type Spec = FixedCollectiveSpec;

    fn config(&self) -> &FixedCollectiveKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> FixedCollectiveKernelInput {
        let bytes_per_peer = message_bytes(&self.row_bytes, self.message_rows, batch);
        FixedCollectiveKernelInput { bytes_per_peer }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        message_bytes(&self.row_bytes, self.message_rows, batch) > 0
    }
}

/// Broadcasts the cache of the requests' existing prefixes from one rank to the others in the group: one broadcast per `(prefix, _)`
/// of the current batch, whose message is that many tokens' bytes over all cache parts. One slot records the sum of all broadcasts.
pub fn broadcast_prefixes(name: &str, cache_parts: &[KvCachePart], group: CommunicationGroup) {
    copy_prefixes(name, FixedCollectiveOp::Broadcast, cache_parts, group);
}

/// The largest share an all-gather of a prefix moves at once: the top of the all-gather's measured sizes ([`FixedCollectiveKernel`]'s grid).
const MAX_ALL_GATHER_BYTES: u64 = 1 << 28;

/// Like [`broadcast_prefixes`] for prefixes the ranks hold once between them: each rank sends its equal share, in pieces of at most
/// [`MAX_ALL_GATHER_BYTES`]. The slot logs one rank's bytes over all prefixes.
pub fn all_gather_prefixes(name: &str, cache_parts: &[KvCachePart], group: CommunicationGroup) {
    copy_prefixes(name, FixedCollectiveOp::AllGather, cache_parts, group);
}

fn copy_prefixes(name: &str, operation: FixedCollectiveOp, cache_parts: &[KvCachePart], group: CommunicationGroup) {
    let description = CopyPrefixesOpDescription {
        config: FixedCollectiveKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            operation,
            fabric: group.fabric,
            extra_bytes_per_peer: Vec::new(),
        },
        cache_parts: cache_parts.to_vec(),
    };
    dsl::record_op(name, Box::new(description), vec![], vec![], vec![]);
}

struct CopyPrefixesOpDescription {
    config: FixedCollectiveKernelConfig,
    cache_parts: Vec<KvCachePart>,
}

impl OpDescription for CopyPrefixesOpDescription {
    fn fold_key(&self) -> String {
        format!("fixed_collective copy_prefixes {:?} cache_parts={:?}", self.config, self.cache_parts)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FixedCollectiveSpec>(call_name, config.compute_dtype())?;
        let kernel = FixedCollectiveKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltCopyPrefixesOp { name, kernel, cache_parts: self.cache_parts.clone() }))
    }
}

struct BuiltCopyPrefixesOp {
    name: String,
    kernel: FixedCollectiveKernel,
    cache_parts: Vec<KvCachePart>,
}

impl BuiltCopyPrefixesOp {
    /// The bytes each peer sends for one request's prefix.
    fn bytes(&self, prefix_tokens: u32) -> u64 {
        let ranks_sharing = match self.kernel.config.operation {
            FixedCollectiveOp::AllGather => u64::from(self.kernel.config.num_gpus),
            _ => 1,
        };
        self.cache_parts.iter().map(|part| part.one_copy_bytes_at(u64::from(prefix_tokens))).sum::<u64>().div_ceil(ranks_sharing)
    }
    /// Each request's bytes, in pieces no larger than one launch takes.
    fn launches<'a>(&'a self, batch: &'a IterationBatch) -> impl Iterator<Item = FixedCollectiveKernelInput> + 'a {
        let piece = if self.kernel.config.operation == FixedCollectiveOp::AllGather { MAX_ALL_GATHER_BYTES } else { u64::MAX };
        batch.prefill_chunk_pairs.iter().flat_map(move |&(prefix_tokens, _)| {
            let bytes = self.bytes(prefix_tokens);
            (0..bytes.div_ceil(piece)).map(move |index| FixedCollectiveKernelInput { bytes_per_peer: piece.min(bytes - index * piece) })
        })
    }
}

impl BuiltOp for BuiltCopyPrefixesOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let total = if active { sum_launches(&self.kernel, self.launches(batch)) } else { LeafMetrics::ZERO };
        evaluator.push(total, || {
            let bytes_per_peer = batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, _)| self.bytes(prefix_tokens)).sum();
            FixedCollectiveKernelInput { bytes_per_peer }.into()
        });
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.launches(batch).next().is_some()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch)))
    }
}

/// An all-gather in one launch that stores each rank's bytes directly into its peers' memory over NVLink; every rank sends all rows of
/// sent. Returns the received tensor with unchanged row counts.
///
/// L1 measured it on bf16 rows of gather_width elements; sent's bytes are padded to whole such rows. The kernel
/// (`profiling/runners/comm/csrc/mnnvl_fixed_exchange.cuh`) moves 16-byte vectors and never computes on them. Another data type
/// changes only which bit pattern it rewrites on the wire.
pub fn direct_write_all_gather(name: &str, sent: Tensor, gather_width: Dim, group: &ExpertParallelGroup) -> Tensor {
    let sent_info = dsl::tensor_info(sent);
    let mut description = DirectWriteAllGather {
        config: RowAllGatherKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            hidden_size: gather_width,
            dtype: DType::Bf16,
            fabric: group.fabric.as_str().to_string(),
            max_total_tokens: 0,
            extra_total_tokens: Vec::new(),
        },
        row_count_source: sent_info.row_count_source(),
        row_bytes: sent_info.bytes_per_row(),
    };
    // The measured totals are powers of two: up to the first that covers every rank sending the group's largest batch.
    description.config.max_total_tokens = (description.gathered_rows(group.max_total_tokens) * group.rank_count).next_power_of_two();
    let output = NewOutput { name: format!("{name}.output"), shape: sent_info.shape.clone(), dtype: sent_info.dtype };
    dsl::record_op(name, Box::new(description), vec![sent], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct DirectWriteAllGather {
    config: RowAllGatherKernelConfig,
    row_count_source: RowCountSource,
    row_bytes: u64,
}

impl DirectWriteAllGather {
    /// The measured rows that hold one rank's `rows` rows of sent.
    fn gathered_rows(&self, rows: u32) -> u32 {
        let bytes = u64::from(rows) * self.row_bytes;
        u32::try_from(bytes.div_ceil(2 * u64::from(self.config.hidden_size.get()))).expect("the all-gather's rows fit u32")
    }
}

impl SingleKernelOp for DirectWriteAllGather {
    type Spec = RowAllGatherSpec;

    fn config(&self) -> &RowAllGatherKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeEpCollectiveKernelInput {
        let rows = self.gathered_rows(batch.resolve_row_count(self.row_count_source));
        MoeEpCollectiveKernelInput { per_rank_tokens: vec![rows; self.config.num_gpus as usize] }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        batch.resolve_row_count(self.row_count_source) > 0
    }
}

/// Every rank sends each rank the partial attention outputs of heads heads for all rows of sent: per row and head a bf16 output of
/// value_dim elements and one fp32 log-sum-exp. One block of the kernel is one row with all its heads at every size: a block per head is
/// under 1 us faster for a single row and more than twice as slow for hundreds. Returns what one rank receives from one peer, with sent's
/// shape.
pub fn partial_output_all_to_all(name: &str, sent: Tensor, heads: Dim, value_dim: Dim, group: &ExpertParallelGroup) -> Tensor {
    let sent_info = dsl::tensor_info(sent);
    let description = PartialOutputAllToAll {
        config: PartialOutputAllToAllKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            value_elements: heads.clone() * value_dim,
            // The kernel takes an even number of statistics.
            stats_elements: heads.get().next_multiple_of(2),
            value_dtype: DType::Bf16,
            fabric: group.fabric,
            max_blocks_per_peer: group.max_total_tokens,
        },
        row_count_source: sent_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: sent_info.shape.clone(), dtype: sent_info.dtype };
    dsl::record_op(name, Box::new(description), vec![sent], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct PartialOutputAllToAll {
    config: PartialOutputAllToAllKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for PartialOutputAllToAll {
    type Spec = PartialOutputAllToAllSpec;

    fn config(&self) -> &PartialOutputAllToAllKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> PartialOutputAllToAllKernelInput {
        PartialOutputAllToAllKernelInput { blocks_per_peer: batch.resolve_row_count(self.row_count_source) }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        batch.resolve_row_count(self.row_count_source) > 0
    }
}

/// Which implementation the TP all-reduce takes; set by the deployment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllReducePath {
    /// The shared-memory kernels (`all_reduce_fusion`) when the message fits their workspace, the communicator (`all_reduce`) when it does
    /// not. max_rows is the most rows the deployment sends at once; when all of them fit, the communicator's slot is not created.
    FusionThenCommunicator { max_rows: u32 },
    /// The communicator for every size. The `all_reduce` backend says whose it is.
    Communicator,
}

/// Sums input within the group. The message is all of input's bytes and the row count picks the implementation (see
/// [`AllReducePath`]). Writes zero without rows.
///
/// It follows the same rule as [`fusion_or_nccl_all_reduce`](crate::fusion_or_nccl_all_reduce), but as a single op:
/// it can go inside [`repeat`](crate::repeat) and does not create slots that are never used.
pub fn tensor_parallel_all_reduce(name: &str, input: Tensor, path: AllReducePath, group: CommunicationGroup) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let fusion_config = || all_reduce_fusion_config(input_info.last_fixed_dimension().get(), input_info.dtype, group, FusedAllReduceLimit::VllmMessageSize);
    let (fused, max_rows) = match path {
        AllReducePath::FusionThenCommunicator { max_rows } => (Some(fusion_config()), max_rows),
        AllReducePath::Communicator => (None, u32::MAX),
    };
    let max_fused_rows = fused.as_ref().map_or(0, |config| config.fused_token_limit);
    let description = TensorParallelAllReduceOpDescription {
        fused,
        communicator: (max_rows > max_fused_rows).then(|| AllReduceKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric }),
        max_fused_rows,
        bytes_per_row: input_info.bytes_per_row(),
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(description), vec![input], vec![output], vec![])[0]
}

struct TensorParallelAllReduceOpDescription {
    fused: Option<AllReduceFusionKernelConfig>,
    communicator: Option<AllReduceKernelConfig>,
    max_fused_rows: u32,
    bytes_per_row: u64,
    row_count_source: RowCountSource,
}

impl OpDescription for TensorParallelAllReduceOpDescription {
    fn fold_key(&self) -> String {
        format!("tensor_parallel_all_reduce {:?} {:?} max_fused_rows={} rows={:?}*{}", self.fused, self.communicator, self.max_fused_rows, self.row_count_source, self.bytes_per_row)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let fused = self.fused.clone().map(|mut config| {
            config.backends = backend_defaults.backends_for::<AllReduceFusionSpec>(call_name, config.compute_dtype())?;
            AllReduceFusionKernel::build(name.clone(), config, bridge)
        }).transpose()?;
        let communicator = self.communicator.clone().map(|mut config| {
            config.backends = backend_defaults.backends_for::<AllReduceSpec>(call_name, config.compute_dtype())?;
            AllReduceKernel::build(format!("{name}_large"), config, bridge)
        }).transpose()?;
        Ok(Box::new(BuiltTensorParallelAllReduceOp { name, fused, communicator, max_fused_rows: self.max_fused_rows, bytes_per_row: self.bytes_per_row, row_count_source: self.row_count_source }))
    }
}

struct BuiltTensorParallelAllReduceOp {
    name: String,
    fused: Option<AllReduceFusionKernel>,
    communicator: Option<AllReduceKernel>,
    max_fused_rows: u32,
    bytes_per_row: u64,
    row_count_source: RowCountSource,
}

impl BuiltTensorParallelAllReduceOp {
    /// Without a communicator slot the deployment said that every step fits the fused kernel. A step that does not is still priced by it. The answer
    /// says `EXTRAPOLATED` only where the backend's grid ends at the same limit: a backend measured past the engine's workspace has the row.
    fn uses_fused(&self, rows: u32) -> bool {
        self.fused.is_some() && (rows <= self.max_fused_rows || self.communicator.is_none())
    }
}

impl BuiltOp for BuiltTensorParallelAllReduceOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut leaves = Vec::new();
        leaves.extend(self.fused.as_ref().map(|kernel| builder.leaf(self.name.clone(), kernel.kind(), kernel.describe_config())));
        leaves.extend(self.communicator.as_ref().map(|kernel| builder.leaf(format!("{}_large", self.name), kernel.kind(), kernel.describe_config())));
        CostNode::Sum(leaves)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        let active = active && rows > 0;
        let use_fused = self.uses_fused(rows);
        if let Some(kernel) = &self.fused {
            eval_atomic_op(kernel, AllReduceFusionKernelInput { num_tokens: rows }, active && use_fused, evaluator);
        }
        if let Some(kernel) = &self.communicator {
            eval_atomic_op(kernel, AllReduceKernelInput { message_size_bytes: u64::from(rows) * self.bytes_per_row }, active && !use_fused, evaluator);
        }
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        let rows = batch.resolve_row_count(self.row_count_source);
        let is_fused_slot = self.fused.is_some() && slot == 0;
        rows > 0 && is_fused_slot == self.uses_fused(rows)
    }
    /// The fused kernel's, see [`vllm_mnnvl_all_reduce_workspace`]; the communicator's own buffers are not known.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        self.fused.as_ref().filter(|_| query.slot == 0).and_then(|kernel| vllm_mnnvl_all_reduce_workspace(&kernel.config, query.backend))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_collective_over_its_limit_is_split_into_equal_pieces() {
        let split = |rows: &[u32], limit| {
            let (launch, count) = super::split_launches(&super::MoeEpCollectiveKernelInput { per_rank_tokens: rows.to_vec() }, limit);
            (launch.per_rank_tokens, count)
        };
        assert_eq!(split(&[20000, 100, 0], Some(8192)), (vec![6667, 34, 0], 3));
        assert_eq!(split(&[20000, 100, 0], None), (vec![20000, 100, 0], 1));
        assert_eq!(split(&[0, 0], Some(8192)), (vec![0, 0], 1));
    }

    use std::sync::Mutex;

    use super::*;
    use kernel::{CoverageFlags, Metrics4};

    /// 0.001 ms per row summed over the ranks; records every input it is asked for.
    #[derive(Default)]
    struct RowCost {
        seen: Mutex<Vec<Vec<u32>>>,
    }

    impl Probe for RowCost {
        type Input = MoeEpCollectiveKernelInput;
        fn eval(&self, input: &MoeEpCollectiveKernelInput) -> LeafMetrics {
            self.seen.lock().unwrap().push(input.per_rank_tokens.clone());
            let time_ms = input.per_rank_tokens.iter().sum::<u32>() as f32 * 0.001;
            LeafMetrics { m: Metrics4 { time_ms, flops: 0.0, bytes: 0.0, energy_j: 0.0 }, coverage: CoverageFlags::EMPTY, backend_index: 0, routing_imbalance_ms: 0.0 }
        }
        fn kind(&self) -> &'static str {
            "row_all_gather"
        }
        fn describe_config(&self) -> serde_json::Value {
            serde_json::json!({})
        }
    }

    /// L1 has at most 8192 rows per rank (`MAX_RANK_TOKENS`): 20000 rows are 3 launches of 6667, each billed; the logged input stays whole.
    #[test]
    fn rows_past_the_measured_limit_split_into_launches() {
        let launch = |rows: &[u32]| {
            let kernel = RowCost::default();
            let (mut slots, mut inputs) = ([LeafMetrics::MISS], Vec::new());
            eval_in_launches(&kernel, MoeEpCollectiveKernelInput { per_rank_tokens: rows.to_vec() }, Some(8192), true, &mut Evaluator::with_inputs(&mut slots, &mut inputs));
            let logged = serde_json::to_value(&inputs[0]).unwrap()["per_rank_tokens"].clone();
            (kernel.seen.into_inner().unwrap(), slots[0].m.time_ms, logged)
        };
        let (seen, time_ms, logged) = launch(&[20000, 100, 0]);
        assert_eq!(seen, [[6667, 34, 0]]);
        assert!((time_ms - 3.0 * 6.701).abs() < 1e-3, "{time_ms}");
        assert_eq!(logged, serde_json::json!([20000, 100, 0]));
        let (seen, time_ms, _) = launch(&[8192, 0]);
        assert_eq!(seen, [[8192, 0]]);
        assert!((time_ms - 8.192).abs() < 1e-4, "{time_ms}");
    }
}
