//! EP 的双边 all-to-all（FlashInfer MNNVL）：每个 token 发到它选中的专家所在的 rank，专家输出再发回来。
//! 数发送行和建索引 → L1 `moe_alltoall_prepare`，传输 → L1 `moe_alltoall`（dispatch 和 combine 是两个方向）。
//!
//! 一次集合通信等最慢的 rank，所以 Input 是最忙的发送方和最忙的接收方各多少行。训练按均衡路由从本 rank 的 token 数算
//! （[`moe_alltoall`](crate::unison::op::moe_train::moe_alltoall)）；推理的部署按各 rank 的 token 和专家负载算好放进批次。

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

/// 做 all-to-all 的 EP 组和路由规则。
#[derive(Clone, Copy, Debug)]
pub struct ExpertAlltoall {
    pub ep_size: u32,
    pub experts_per_token: u32,
    pub num_experts: u32,
    pub fabric: Fabric,
}

/// dispatch 之前：每个 rank 数出发给各 rank 的行、建发送索引。各 rank 的缓冲按最忙的 rank 开，所以行数是 busiest_rank_rows。
/// topk_ids: 各 rank 选中的专家。返回发送索引 [busiest_rank_rows, experts_per_token]（int32，借 Fp32 表示 4 字节）。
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

/// 传输本身。rows: 各 rank 要发的行（同宽）；返回一个 rank 收到的行 [最忙的接收方, 宽]。
pub fn moe_alltoall_with_rows(name: &str, rows: &[Tensor], send_indices: Tensor, direction: MoeAlltoallDirection, busiest_sender: RowCountSource, busiest_receiver: RowCountSource,
    exchange: &ExpertAlltoall) -> Tensor {
    let sent = dsl::tensor_info(rows[0]);
    let width = sent.last_fixed_dimension().clone();
    let op_description = MoeAlltoallOpDescription::new(exchange, width.clone() * sent.dtype.size_bytes(), direction, None, WireRows::Busiest { sender: busiest_sender, receiver: busiest_receiver });
    let output = NewOutput { name: format!("{name}.received"), shape: vec![Extent::BatchRows(busiest_receiver), Extent::Fixed(width)], dtype: sent.dtype };
    let inputs = rows.iter().copied().chain([send_indices]).collect();
    dsl::record_op(name, Box::new(op_description), inputs, vec![output], vec![])[0]
}

/// 线上的行数从哪来。
#[derive(Clone, Copy, Debug)]
pub(super) enum WireRows {
    /// 各 rank 一样忙：本 rank 的行数 × 每行去几个不同的 rank，发送和接收相同。
    Balanced { local_rows: RowCountSource, destinations_per_token: f64 },
    /// 部署算好的最忙发送方和最忙接收方。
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
