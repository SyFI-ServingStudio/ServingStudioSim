//! NCCL version of exchanging rows within a group of ranks: every rank that has rows acts as root once. The result equals
//! [`row_all_gather`](crate::unison::op::row_all_gather) and [`moe_ep_reduce_scatter`](crate::unison::op::moe_ep_reduce_scatter) (where
//! ranks write or read each other's memory directly); which is faster depends on the ranks' row counts, so deployments choose per iteration
//! with [`fastest`](crate::unison::op::fastest).
//!
//! The roots' calls share the ring in one NCCL group and every byte still goes around once, so they are priced as one call of the group's
//! total bytes. A group with no rows does not launch; callers exclude it with `only_if`.

use crate::timing::kernels::{
    NcclBroadcastKernel, NcclBroadcastKernelConfig, NcclBroadcastKernelInput, NcclBroadcastSpec, NcclReduceKernel, NcclReduceKernelConfig,
    NcclReduceKernelInput, NcclReduceSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, CommunicationGroup, OpDescription, RowsPerRank};

fn bytes_per_row(info: &dsl::TensorInfo) -> u64 {
    u64::from(info.last_fixed_dimension().get()) * u64::from(info.dtype.size_bytes())
}

fn group_bytes(batch: &IterationBatch, rows: RowsPerRank, rank_count: u32, bytes_per_row: u64) -> u64 {
    rows.resolve(batch, rank_count).per_rank_tokens.into_iter().map(u64::from).sum::<u64>() * bytes_per_row
}

/// Gathers every rank's rows, shards (all the same shape), onto every rank; returns [gathered_rows, width].
pub fn broadcast_rows(name: &str, shards: &[Tensor], rows_per_rank: RowsPerRank, gathered_rows: RowCountSource, group: CommunicationGroup) -> Tensor {
    let mut shape = shards[0].shape();
    shards.iter().for_each(|&shard| dsl::expect_shape(name, shard, &shape));
    shape[0] = Extent::BatchRows(gathered_rows);
    let description = BroadcastRowsOpDescription {
        config: NcclBroadcastKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        rows: rows_per_rank,
        bytes_per_row: bytes_per_row(&dsl::tensor_info(shards[0])),
    };
    dsl::record_op(name, Box::new(description), shards.to_vec(), vec![NewOutput { name: format!("{name}.output"), shape, dtype: shards[0].dtype() }], vec![])[0]
}

struct BroadcastRowsOpDescription {
    config: NcclBroadcastKernelConfig,
    rows: RowsPerRank,
    bytes_per_row: u64,
}

impl OpDescription for BroadcastRowsOpDescription {
    fn fold_key(&self) -> String {
        format!("broadcast_rows {:?} rows={:?} bytes_per_row={}", self.config, self.rows, self.bytes_per_row)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<NcclBroadcastSpec>(call_name, config.compute_dtype())?;
        let kernel = NcclBroadcastKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltBroadcastRowsOp { rank_count: self.config.num_gpus, name, kernel, rows: self.rows, bytes_per_row: self.bytes_per_row }))
    }
}

struct BuiltBroadcastRowsOp {
    rank_count: u32,
    name: String,
    kernel: NcclBroadcastKernel,
    rows: RowsPerRank,
    bytes_per_row: u64,
}

impl BuiltOp for BuiltBroadcastRowsOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, NcclBroadcastKernelInput { message_size_bytes: group_bytes(batch, self.rows, self.rank_count, self.bytes_per_row) }, active, evaluator);
    }
}

/// Sums the partial results the ranks computed for the group's rows; each rank gets its own rows back [shard_rows, width]. partial stands
/// for every rank's copy (same shape).
pub fn reduce_rows(name: &str, partial: Tensor, shard_rows: RowCountSource, group: CommunicationGroup) -> Vec<Tensor> {
    let rank_shape = |rank: u32| std::iter::once(dsl::rank_rows(shard_rows, rank)).chain(partial.shape().into_iter().skip(1)).collect();
    let outputs = (0..group.rank_count).map(|rank| NewOutput { name: format!("{name}.output.dp_rank{rank}"), shape: rank_shape(rank), dtype: partial.dtype() }).collect();
    let description = ReduceRowsOpDescription {
        config: NcclReduceKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        rows: RowsPerRank::RankBatches(shard_rows),
        bytes_per_row: bytes_per_row(&dsl::tensor_info(partial)),
    };
    dsl::record_op(name, Box::new(description), vec![partial], outputs, vec![])
}

struct ReduceRowsOpDescription {
    config: NcclReduceKernelConfig,
    rows: RowsPerRank,
    bytes_per_row: u64,
}

impl OpDescription for ReduceRowsOpDescription {
    fn fold_key(&self) -> String {
        format!("reduce_rows {:?} rows={:?} bytes_per_row={}", self.config, self.rows, self.bytes_per_row)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<NcclReduceSpec>(call_name, config.compute_dtype())?;
        let kernel = NcclReduceKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltReduceRowsOp { rank_count: self.config.num_gpus, name, kernel, rows: self.rows, bytes_per_row: self.bytes_per_row }))
    }
}

struct BuiltReduceRowsOp {
    rank_count: u32,
    name: String,
    kernel: NcclReduceKernel,
    rows: RowsPerRank,
    bytes_per_row: u64,
}

impl BuiltOp for BuiltReduceRowsOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, NcclReduceKernelInput { message_size_bytes: group_bytes(batch, self.rows, self.rank_count, self.bytes_per_row) }, active, evaluator);
    }
}
