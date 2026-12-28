//! EP's two-sided all-to-all (FlashInfer MNNVL): each token goes to the ranks of its selected experts, and the expert outputs
//! come back. Counting send rows and building indices → L1 `moe_alltoall_prepare`; the transfer → L1 `moe_alltoall` (dispatch and
//! combine are its directions).
//!
//! A collective waits for the slowest rank, so the Input is the rows of the busiest sender and the busiest receiver. Training
//! computes them from the rank's token count with balanced routing ([`moe_alltoall`](crate::unison::op::moe_train::moe_alltoall));
//! an inference deployment computes them from each rank's tokens and expert load and puts them in the batch.

use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_alltoall::MoeAlltoallDirection;
use crate::timing::kernels::{
    MoeAlltoallKernel, MoeAlltoallKernelConfig, MoeAlltoallKernelInput, MoeAlltoallPrepareKernel, MoeAlltoallPrepareKernelConfig, MoeAlltoallPrepareKernelInput,
    MoeAlltoallPrepareSpec, MoeAlltoallSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// The EP group that does the all-to-all, and its routing rule.
#[derive(Clone, Copy, Debug)]
pub struct ExpertAlltoall {
    pub ep_size: u32,
    pub experts_per_token: u32,
    pub num_experts: u32,
    pub fabric: Fabric,
}

/// Before dispatch: each rank counts the rows for every other rank and builds the send indices. Buffers are sized for the busiest
/// rank, so the row count is busiest_rank_rows. topk_ids: the experts each rank selected. Returns the send indices
/// [busiest_rank_rows, experts_per_token] (int32, held as Fp32 for their 4 bytes).
pub fn moe_alltoall_prepare(name: &str, topk_ids: &[Tensor], busiest_rank_rows: RowCountSource, exchange: &ExpertAlltoall) -> Tensor {
    let op_description = MoeAlltoallPrepareOpDescription {
        config: MoeAlltoallPrepareKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            ep_size: exchange.ep_size,
            top_k: exchange.experts_per_token,
            slot_count: exchange.num_experts,
            fabric: exchange.fabric,
        },
        busiest_rank_rows,
    };
    let shape = vec![Extent::BatchRows(busiest_rank_rows), Extent::Fixed(Dim::param("top_k", exchange.experts_per_token))];
    let output = NewOutput { name: format!("{name}.send_indices"), shape, dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), topk_ids.to_vec(), vec![output], vec![])[0]
}

/// The transfer itself. rows: what each rank sends (equal widths). Returns the rows one rank receives [busiest receiver, width].
pub fn moe_alltoall_with_rows(name: &str, rows: &[Tensor], send_indices: Tensor, direction: MoeAlltoallDirection, busiest_sender: RowCountSource, busiest_receiver: RowCountSource,
    exchange: &ExpertAlltoall) -> Tensor {
    let sent = dsl::tensor_info(rows[0]);
    let width = sent.last_fixed_dimension().clone();
    let op_description = MoeAlltoallOpDescription::new(exchange, width.clone() * sent.dtype.size_bytes(), direction, None, WireRows::Busiest { sender: busiest_sender, receiver: busiest_receiver });
    let output = NewOutput { name: format!("{name}.received"), shape: vec![Extent::BatchRows(busiest_receiver), Extent::Fixed(width)], dtype: sent.dtype };
    let inputs = rows.iter().copied().chain([send_indices]).collect();
    dsl::record_op(name, Box::new(op_description), inputs, vec![output], vec![])[0]
}

/// Where the row counts on the wire come from.
#[derive(Clone, Copy, Debug)]
pub(super) enum WireRows {
    /// All ranks equally busy: the rank's own rows × the distinct ranks each row goes to, the same for sending and receiving.
    Balanced { local_rows: RowCountSource, destinations_per_token: f64 },
    /// The busiest sender and busiest receiver, computed by the deployment.
    Busiest { sender: RowCountSource, receiver: RowCountSource },
}

pub(super) struct MoeAlltoallOpDescription {
    config: MoeAlltoallKernelConfig,
    rows: WireRows,
}

impl MoeAlltoallOpDescription {
    pub(super) fn new(exchange: &ExpertAlltoall, row_bytes: Dim, direction: MoeAlltoallDirection, max_rows: Option<u32>, rows: WireRows) -> Self {
        let config = MoeAlltoallKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            ep_size: exchange.ep_size,
            top_k: exchange.experts_per_token,
            slot_count: exchange.num_experts,
            hidden_bytes: row_bytes,
            direction,
            fabric: exchange.fabric,
            max_rows,
        };
        MoeAlltoallOpDescription { config, rows }
    }
}

impl OpDescription for MoeAlltoallOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_alltoall {:?} rows={:?}", self.config, self.rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeAlltoallSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeAlltoallKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeAlltoallOp { name, kernel, rows: self.rows }))
    }
}

struct BuiltMoeAlltoallOp {
    name: String,
    kernel: MoeAlltoallKernel,
    rows: WireRows,
}

impl BuiltOp for BuiltMoeAlltoallOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let (max_send_rows, max_recv_rows) = match self.rows {
            WireRows::Balanced { local_rows, destinations_per_token } => {
                let rows = (f64::from(batch.resolve_row_count(local_rows)) * destinations_per_token).round() as u32;
                (rows, rows)
            }
            WireRows::Busiest { sender, receiver } => (batch.resolve_row_count(sender), batch.resolve_row_count(receiver)),
        };
        eval_atomic_op(&self.kernel, MoeAlltoallKernelInput { max_send_rows, max_recv_rows }, active, evaluator);
    }
}

struct MoeAlltoallPrepareOpDescription {
    config: MoeAlltoallPrepareKernelConfig,
    busiest_rank_rows: RowCountSource,
}

impl OpDescription for MoeAlltoallPrepareOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_alltoall_prepare {:?} tokens_per_rank={:?}", self.config, self.busiest_rank_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeAlltoallPrepareSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeAlltoallPrepareKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeAlltoallPrepareOp { name, kernel, busiest_rank_rows: self.busiest_rank_rows }))
    }
}

struct BuiltMoeAlltoallPrepareOp {
    name: String,
    kernel: MoeAlltoallPrepareKernel,
    busiest_rank_rows: RowCountSource,
}

impl BuiltOp for BuiltMoeAlltoallPrepareOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MoeAlltoallPrepareKernelInput { tokens_per_rank: batch.resolve_row_count(self.busiest_rank_rows) }, active, evaluator);
    }
}
