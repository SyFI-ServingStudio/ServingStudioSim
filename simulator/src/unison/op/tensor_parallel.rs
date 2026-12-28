//! 按行切残差流的 tensor parallel（SP / MNNVL 一类部署）：残差流的行分在组内各 rank 上，投影前按行 all-gather，投影后把
//! 部分和按行 reduce-scatter。→ L1 `row_all_gather`、`moe_ep_reduce_scatter`，和把通信与 GEMM 合成一次发射的
//! `fused_ag_gemm`、`cute_gemm_rs`；字节等量的 NCCL 通信 → L1 `fixed_collective`；
//! 拿 bf16 all-gather 的带宽给 kernel 内的 NVLink 直写计价的 [`in_kernel_exchange`]。

use crate::contract::kv_layout::KvCachePart;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    AllReduceFusionKernel, AllReduceFusionKernelConfig, AllReduceFusionKernelInput, AllReduceFusionSpec, AllReduceKernel, AllReduceKernelConfig,
    AllReduceKernelInput, AllReduceSpec, CuteGemmRsKernel, CuteGemmRsKernelConfig, CuteGemmRsKernelInput, CuteGemmRsSpec, FixedCollectiveKernel,
    FixedCollectiveKernelConfig, FixedCollectiveKernelInput, FixedCollectiveOp, FixedCollectiveSpec, FusedAgGemmKernel, FusedAgGemmKernelConfig,
    FusedAgGemmKernelInput, FusedAgGemmSpec, MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig, MoeEpReduceScatterSpec, RowAllGatherKernel,
    RowAllGatherKernelConfig, RowAllGatherSpec,
};
use crate::timing::LeafMetrics;
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Approximation, Extent, NewOutput, Tensor};
use crate::unison::op::communication::{mnnvl_all_reduce_workspace, CommunicationGroup};
use crate::unison::op::moe_ep::ExpertParallelGroup;
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};

/// 一次通信里各 rank 贡献多少行。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsPerRank {
    /// 每个 rank 一样多：当前批次的这个行数。
    Even(RowCountSource),
    /// 各 rank 不同：当前批次的 `rank_batches` 里各自的这个行数。
    RankBatches(RowCountSource),
}

impl RowsPerRank {
    pub(super) fn resolve(self, batch: &IterationBatch, rank_count: u32) -> MoeEpCollectiveKernelInput {
        let per_rank_tokens = match self {
            RowsPerRank::Even(source) => vec![batch.resolve_row_count(source); rank_count as usize],
            RowsPerRank::RankBatches(source) => {
                assert_eq!(batch.rank_batches.len(), rank_count as usize, "通信组有 {rank_count} 个 rank");
                batch.rank_batches.iter().map(|rank_batch| rank_batch.resolve_row_count(source)).collect()
            }
        };
        MoeEpCollectiveKernelInput { per_rank_tokens }
    }
}

/// 一次集合通信；rank 的行数超过一次发射的上限时分 k 次，每次每个 rank ceil(行数 / k) 行。Input 记没分之前的行数。
fn eval_in_launches<K: Probe<Input = MoeEpCollectiveKernelInput>>(kernel: &K, input: MoeEpCollectiveKernelInput, max_rank_tokens_per_launch: Option<u32>,
    active: bool, evaluator: &mut Evaluator) {
    let largest = input.per_rank_tokens.iter().copied().max().unwrap_or(0);
    let launches = max_rank_tokens_per_launch.map_or(1, |limit| largest.div_ceil(limit).max(1));
    if !active || launches == 1 {
        return eval_atomic_op(kernel, input, active, evaluator);
    }
    let mut metrics = kernel.eval(&MoeEpCollectiveKernelInput { per_rank_tokens: input.per_rank_tokens.iter().map(|rows| rows.div_ceil(launches)).collect() });
    metrics.scale(launches as f32);
    evaluator.push(metrics, || input.into());
}

fn with_rows(shape: &[Extent], row_count_source: RowCountSource) -> Vec<Extent> {
    let mut shape = shape.to_vec();
    shape[0] = Extent::BatchRows(row_count_source);
    shape
}

/// 各 rank 的行收齐到每个 rank，返回 [gathered_rows, …]。shards 是组里每个 rank 的行（形状相同）；程序只写一个 rank 的视角时就给
/// 这个 rank 的一份。
///
/// 量化的行（FP8）按同样字节数的 bf16 计价（L1 只测 bf16）：宽度折半。
pub fn row_all_gather(name: &str, shards: &[Tensor], rows_per_rank: RowsPerRank, gathered_rows: RowCountSource, group: &ExpertParallelGroup) -> Tensor {
    let shard_info = dsl::tensor_info(shards[0]);
    assert!(shards.len() == 1 || shards.len() == group.rank_count as usize, "{name}: 给一个 rank 的行，或组里每个 rank 各一份");
    shards.iter().for_each(|&shard| dsl::expect_shape(name, shard, &shard_info.shape));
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

/// 一行的字节数折成多少个 bf16 元素。
fn bf16_equivalent_width(name: &str, info: &dsl::TensorInfo) -> Dim {
    let width = info.last_fixed_dimension();
    match info.dtype.size_bytes() {
        2 => width.clone(),
        1 => {
            assert_eq!(width.get() % 2, 0, "{name}: 一行 {width} 字节不是整数个 bf16");
            Dim::lit(width.get() / 2)
        }
        bytes => panic!("{name}: 每元素 {bytes} 字节的行没有对应的 bf16 通信"),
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
}

/// 每个 rank 对全部行的部分输出求和，按行切回各 rank：partial 是 [全部行, 宽]，返回这个 rank 的行 [shard_rows, 宽]。
/// 量化的行按同样字节数的 bf16 计价（同 [`row_all_gather`]）。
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
}

/// all-gather 和它后面的 GEMM 合成一次发射（GEMM 从 peer 的显存直接读行）：shard 是这个 rank 的 bf16 行，weight 是 [n, k]。
/// 每个 rank 的行补齐到一样多，所以按补齐后的总行数 padded_rows 计价；输出 [gathered_rows, n]。
pub fn fused_all_gather_gemm(name: &str, shard: Tensor, weight: Tensor, padded_rows: RowCountSource, gathered_rows: RowCountSource, group: &ExpertParallelGroup) -> Tensor {
    let (shard_info, weight_info) = (dsl::tensor_info(shard), dsl::tensor_info(weight));
    let [output_width, input_width] = weight_info.shape.as_slice() else { panic!("{name}: weight 应为 [n, k]") };
    assert_eq!(input_width.fixed(), shard_info.last_fixed_dimension(), "{name}: 内维不匹配");
    let description = FusedAllGatherGemmOpDescription {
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

struct FusedAllGatherGemmOpDescription {
    config: FusedAgGemmKernelConfig,
    padded_rows: RowCountSource,
}

impl OpDescription for FusedAllGatherGemmOpDescription {
    fn fold_key(&self) -> String {
        format!("fused_ag_gemm {:?} padded_rows={:?}", self.config, self.padded_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FusedAgGemmSpec>(call_name, config.compute_dtype())?;
        let kernel = FusedAgGemmKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFusedAllGatherGemmOp { name, kernel, padded_rows: self.padded_rows }))
    }
}

struct BuiltFusedAllGatherGemmOp {
    name: String,
    kernel: FusedAgGemmKernel,
    padded_rows: RowCountSource,
}

impl BuiltOp for BuiltFusedAllGatherGemmOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, FusedAgGemmKernelInput { m: batch.resolve_row_count(self.padded_rows) }, active, evaluator);
    }
}

/// GEMM 和它后面的 reduce-scatter 合成一次发射：input 是全部行 [rows, k]，weight 是 [n, k]，返回这个 rank 的行 [shard_rows, n]。
/// 按补齐后的总行数 padded_rows 计价。
pub fn fused_gemm_reduce_scatter(name: &str, input: Tensor, weight: Tensor, padded_rows: RowCountSource, shard_rows: RowCountSource, group: &ExpertParallelGroup) -> Tensor {
    let (input_info, weight_info) = (dsl::tensor_info(input), dsl::tensor_info(weight));
    let [output_width, input_width] = weight_info.shape.as_slice() else { panic!("{name}: weight 应为 [n, k]") };
    assert_eq!(input_width.fixed(), input_info.last_fixed_dimension(), "{name}: 内维不匹配");
    let description = FusedGemmReduceScatterOpDescription {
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

struct FusedGemmReduceScatterOpDescription {
    config: CuteGemmRsKernelConfig,
    padded_rows: RowCountSource,
}

impl OpDescription for FusedGemmReduceScatterOpDescription {
    fn fold_key(&self) -> String {
        format!("cute_gemm_rs {:?} padded_rows={:?}", self.config, self.padded_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<CuteGemmRsSpec>(call_name, config.compute_dtype())?;
        let kernel = CuteGemmRsKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFusedGemmReduceScatterOp { name, kernel, padded_rows: self.padded_rows }))
    }
}

struct BuiltFusedGemmReduceScatterOp {
    name: String,
    kernel: CuteGemmRsKernel,
    padded_rows: RowCountSource,
}

impl BuiltOp for BuiltFusedGemmReduceScatterOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, CuteGemmRsKernelInput { m: batch.resolve_row_count(self.padded_rows) }, active, evaluator);
    }
}

/// [`fixed_collective`] 的消息按谁的行数算。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageRows {
    /// 当前批次的行数。
    ThisBatch,
    /// 当前批次的 `rank_batches` 里字节最多的那个 rank（等量通信把每个 rank 补齐到它）。
    BusiestRank,
}

/// 每个 peer 收发同样字节数的 NCCL 通信。消息是 sent 里每个张量的全部行（按各自的行数符号）的字节之和；
/// 返回收到的张量，行数不变（all-gather 收齐后的布局由调用方用 `dsl::view_with_rows` 看）。没有字节时写零。
/// extra_bytes_per_peer 是标准网格以外直接测的消息大小。
pub fn fixed_collective(name: &str, operation: FixedCollectiveOp, sent: &[Tensor], message_rows: MessageRows, group: CommunicationGroup, extra_bytes_per_peer: Vec<u64>) -> Vec<Tensor> {
    let sent_info: Vec<dsl::TensorInfo> = sent.iter().map(|&tensor| dsl::tensor_info(tensor)).collect();
    let row_bytes = |info: &dsl::TensorInfo| info.shape[1..].iter().map(|extent| u64::from(extent.fixed().get())).product::<u64>() * u64::from(info.dtype.size_bytes());
    let description = FixedCollectiveOpDescription {
        config: FixedCollectiveKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            operation,
            fabric: group.fabric,
            extra_bytes_per_peer,
        },
        row_bytes: sent_info.iter().map(|info| (info.row_count_source(), row_bytes(info))).collect(),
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
        MessageRows::BusiestRank => batch.rank_batches.iter().map(bytes).max().expect("BusiestRank 要有各 rank 的批次"),
    }
}

struct FixedCollectiveOpDescription {
    config: FixedCollectiveKernelConfig,
    row_bytes: Vec<(RowCountSource, u64)>,
    message_rows: MessageRows,
}

impl OpDescription for FixedCollectiveOpDescription {
    fn fold_key(&self) -> String {
        format!("fixed_collective {:?} row_bytes={:?} message_rows={:?}", self.config, self.row_bytes, self.message_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FixedCollectiveSpec>(call_name, config.compute_dtype())?;
        let kernel = FixedCollectiveKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFixedCollectiveOp { name, kernel, row_bytes: self.row_bytes.clone(), message_rows: self.message_rows }))
    }
}

struct BuiltFixedCollectiveOp {
    name: String,
    kernel: FixedCollectiveKernel,
    row_bytes: Vec<(RowCountSource, u64)>,
    message_rows: MessageRows,
}

impl BuiltOp for BuiltFixedCollectiveOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let bytes_per_peer = message_bytes(&self.row_bytes, self.message_rows, batch);
        eval_atomic_op(&self.kernel, FixedCollectiveKernelInput { bytes_per_peer }, active && bytes_per_peer > 0, evaluator);
    }
}

/// 把请求已有前缀的 cache 从一个 rank 广播到组里其他 rank：当前批次的每个 `(prefix, _)` 一次广播，消息是 cache 各部分
/// 这么多 token 的一份字节。一个 slot 记全部广播之和。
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

impl BuiltOp for BuiltCopyPrefixesOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let (ranks_sharing, piece) = match self.kernel.config.operation {
            FixedCollectiveOp::AllGather => (u64::from(self.kernel.config.num_gpus), MAX_ALL_GATHER_BYTES),
            _ => (1, u64::MAX),
        };
        let bytes = |prefix_tokens: u32| self.cache_parts.iter().map(|part| part.one_copy_bytes_at(u64::from(prefix_tokens))).sum::<u64>().div_ceil(ranks_sharing);
        let mut total = LeafMetrics::ZERO;
        if active {
            for &(prefix_tokens, _) in &batch.prefill_chunk_pairs {
                let mut left = bytes(prefix_tokens);
                while left > 0 {
                    let bytes_per_peer = left.min(piece);
                    total.add_fanin(self.kernel.eval(&FixedCollectiveKernelInput { bytes_per_peer }));
                    left -= bytes_per_peer;
                }
            }
        }
        evaluator.push(total, || {
            let bytes_per_peer = batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, _)| bytes(prefix_tokens)).sum();
            FixedCollectiveKernelInput { bytes_per_peer }.into()
        });
    }
}

/// 写在 kernel 里的跨 rank 交换（NVLink 直写 peer 的显存），每个 rank 发 sent 的全部行：没有单独的 launch，按同样字节数的
/// bf16 all-gather 减去它一行时的时间（launch 和同步的固定开销）计价，再加实测的跨 rank 等待 sync_ms。
/// gather_width 是拿来计价的 all-gather 一行多少个 bf16 元素。返回收到的张量。
pub fn in_kernel_exchange(name: &str, sent: Tensor, gather_width: Dim, sync_ms: f32, group: &ExpertParallelGroup) -> Tensor {
    let sent_info = dsl::tensor_info(sent);
    let row_bytes = u64::from(sent_info.last_fixed_dimension().get()) * u64::from(sent_info.dtype.size_bytes());
    let description = InKernelExchangeOpDescription {
        config: RowAllGatherKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            hidden_size: gather_width,
            dtype: DType::Bf16,
            fabric: group.fabric.as_str().to_string(),
            max_total_tokens: group.max_total_tokens,
            extra_total_tokens: group.extra_total_tokens.clone(),
        },
        row_count_source: sent_info.row_count_source(),
        row_bytes,
        sync_ms,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: sent_info.shape.clone(), dtype: sent_info.dtype };
    dsl::record_op(name, Box::new(description), vec![sent], vec![output], vec![])[0]
        .approximated(Approximation::PriceOnly("peer writes inside the neighbouring kernel, no launch of their own; priced at an all-gather's rate plus a measured wait"))
}

struct InKernelExchangeOpDescription {
    config: RowAllGatherKernelConfig,
    row_count_source: RowCountSource,
    row_bytes: u64,
    sync_ms: f32,
}

impl OpDescription for InKernelExchangeOpDescription {
    fn fold_key(&self) -> String {
        format!("in_kernel_exchange row_all_gather {:?} row_count_source={:?} row_bytes={:?} sync_ms={:?}", self.config, self.row_count_source, self.row_bytes, self.sync_ms)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<RowAllGatherSpec>(call_name, config.compute_dtype())?;
        let kernel = RowAllGatherKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltInKernelExchangeOp { rank_count: self.config.num_gpus, gather_row_bytes: 2 * u64::from(self.config.hidden_size.get()), name, kernel, row_count_source: self.row_count_source, row_bytes: self.row_bytes, sync_ms: self.sync_ms }))
    }
}

struct BuiltInKernelExchangeOp {
    rank_count: u32,
    gather_row_bytes: u64,
    name: String,
    kernel: RowAllGatherKernel,
    row_count_source: RowCountSource,
    row_bytes: u64,
    sync_ms: f32,
}

impl BuiltOp for BuiltInKernelExchangeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let bytes = u64::from(batch.resolve_row_count(self.row_count_source)) * self.row_bytes;
        let rows_per_rank = u32::try_from(bytes.div_ceil(self.gather_row_bytes)).unwrap_or(u32::MAX).max(1);
        let gather = |rows: u32| MoeEpCollectiveKernelInput { per_rank_tokens: vec![rows; self.rank_count as usize] };
        let mut metrics = LeafMetrics::ZERO;
        if active {
            metrics = self.kernel.eval(&gather(rows_per_rank));
            let (full_ms, launch_ms) = (metrics.m.time_ms, self.kernel.eval(&gather(1)).m.time_ms);
            let time_ms = (full_ms - launch_ms).max(0.0) + self.sync_ms;
            if full_ms > 0.0 {
                metrics.m.energy_j = metrics.m.energy_j * time_ms / full_ms;
            }
            metrics.m.time_ms = time_ms;
        }
        evaluator.push(metrics, || gather(rows_per_rank).into());
    }
}

/// TP all-reduce 走哪条实现。部署决定。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllReducePath {
    /// 消息放得进 FlashInfer workspace 时走 `all_reduce_fusion`，超过时走 NCCL（`all_reduce`）。max_rows 是部署一次最多多少行：
    /// 全都放得进时不建 NCCL 的 slot。
    FusionThenNccl { max_rows: u32 },
    Nccl,
}

/// 组内求和，消息是 input 的全部字节，按行数选实现（见 [`AllReducePath`]）。没有行时写零。
///
/// 和 [`fusion_or_nccl_all_reduce`](crate::unison::op::fusion_or_nccl_all_reduce) 是同一个选择规则；这里是一个 op，
/// 可以放进 [`repeat`](crate::unison::op::repeat)，并且不建用不到的 slot。
pub fn tensor_parallel_all_reduce(name: &str, input: Tensor, path: AllReducePath, group: CommunicationGroup) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let fused = AllReduceFusionKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        num_gpus: group.rank_count,
        hidden_dim: input_info.last_fixed_dimension().get(),
        dtype: input_info.dtype,
        fabric: group.fabric,
        fused_token_limit: None,
    };
    let max_fused_rows = match path {
        AllReducePath::FusionThenNccl { .. } => AllReduceFusionSpec::max_fused_tokens(&fused),
        AllReducePath::Nccl => 0,
    };
    let needs_nccl = !matches!(path, AllReducePath::FusionThenNccl { max_rows } if max_rows <= max_fused_rows);
    let description = TensorParallelAllReduceOpDescription {
        fused: (path != AllReducePath::Nccl).then_some(fused),
        nccl: needs_nccl.then(|| AllReduceKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric }),
        max_fused_rows,
        bytes_per_row: u64::from(input_info.last_fixed_dimension().get()) * u64::from(input_info.dtype.size_bytes()),
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(description), vec![input], vec![output], vec![])[0]
}

struct TensorParallelAllReduceOpDescription {
    fused: Option<AllReduceFusionKernelConfig>,
    nccl: Option<AllReduceKernelConfig>,
    max_fused_rows: u32,
    bytes_per_row: u64,
    row_count_source: RowCountSource,
}

impl OpDescription for TensorParallelAllReduceOpDescription {
    fn fold_key(&self) -> String {
        format!("tensor_parallel_all_reduce {:?} {:?} rows={:?}*{}", self.fused, self.nccl, self.row_count_source, self.bytes_per_row)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let fused = self.fused.clone().map(|mut config| {
            config.backends = backend_defaults.backends_for::<AllReduceFusionSpec>(call_name, config.compute_dtype())?;
            AllReduceFusionKernel::build(name.clone(), config, bridge)
        }).transpose()?;
        let nccl = self.nccl.clone().map(|mut config| {
            config.backends = backend_defaults.backends_for::<AllReduceSpec>(call_name, config.compute_dtype())?;
            AllReduceKernel::build(format!("{name}_large"), config, bridge)
        }).transpose()?;
        Ok(Box::new(BuiltTensorParallelAllReduceOp { name, fused, nccl, max_fused_rows: self.max_fused_rows, bytes_per_row: self.bytes_per_row, row_count_source: self.row_count_source }))
    }
}

struct BuiltTensorParallelAllReduceOp {
    name: String,
    fused: Option<AllReduceFusionKernel>,
    nccl: Option<AllReduceKernel>,
    max_fused_rows: u32,
    bytes_per_row: u64,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltTensorParallelAllReduceOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut leaves = Vec::new();
        leaves.extend(self.fused.as_ref().map(|kernel| builder.leaf(self.name.clone(), kernel.kind(), kernel.describe_config())));
        leaves.extend(self.nccl.as_ref().map(|kernel| builder.leaf(format!("{}_large", self.name), kernel.kind(), kernel.describe_config())));
        CostNode::Sum(leaves)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        let active = active && rows > 0;
        let use_fused = self.fused.is_some() && (rows <= self.max_fused_rows || self.nccl.is_none());
        if let Some(kernel) = &self.fused {
            eval_atomic_op(kernel, AllReduceFusionKernelInput { num_tokens: rows }, active && use_fused, evaluator);
        }
        if let Some(kernel) = &self.nccl {
            eval_atomic_op(kernel, AllReduceKernelInput { message_size_bytes: u64::from(rows) * self.bytes_per_row }, active && !use_fused, evaluator);
        }
    }
    /// The fused kernel's, see [`mnnvl_all_reduce_workspace`]; NCCL's own buffers are not known.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        self.fused.as_ref().filter(|_| query.slot == 0).and_then(|kernel| mnnvl_all_reduce_workspace(&kernel.config, query.backend))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::timing::{CoverageFlags, Metrics4};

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
