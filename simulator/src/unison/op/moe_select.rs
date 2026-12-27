//! router logits 之后单独发射的专家选择 → L1`moe_align_block_size`（按专家把行分块）、
//! `moe_sink_gate_select`（top-k 加常驻的共享专家）。

use crate::timing::bridge::DType;
use crate::timing::kernels::mxfp4_marlin_moe_gemm::marlin_block_size_m;
use crate::timing::kernels::{
    MoeAlignBlockSizeKernel, MoeAlignBlockSizeKernelConfig, MoeAlignBlockSizeKernelInput, MoeAlignBlockSizeSpec, MoeSinkGateSelectKernel, MoeSinkGateSelectKernelConfig, MoeSinkGateSelectKernelInput, MoeSinkGateSelectSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// 每个专家补齐到几行。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertBlockRows {
    /// 引擎定死的行数。
    Fixed(u32),
    /// vLLM 的 Marlin GEMM：按这一次的行数算平均每个本地专家分到几行，再选块的大小。
    MarlinAverageLoad { local_experts: u32 },
}

impl ExpertBlockRows {
    fn resolve(self, rows: u32, top_k: u32) -> u32 {
        match self {
            ExpertBlockRows::Fixed(rows) => rows,
            ExpertBlockRows::MarlinAverageLoad { local_experts } => marlin_block_size_m(rows, top_k, local_experts),
        }
    }
}

/// 把每行选中的专家号整理成按专家排好、每个专家补齐到整块的下标，给 grouped GEMM 用。
pub fn moe_align_block_size(name: &str, expert_ids: Tensor, num_experts: Dim, block_size: ExpertBlockRows) -> Tensor {
    let info = dsl::tensor_info(expert_ids);
    let op_description = MoeAlignBlockSizeOpDescription {
        config: MoeAlignBlockSizeKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_experts, top_k: info.last_fixed_dimension().get() },
        row_count_source: info.row_count_source(),
        block_size,
    };
    let output = NewOutput { name: format!("{name}.sorted_rows"), shape: info.shape.clone(), dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![expert_ids], vec![output], vec![])[0]
}

/// 每个 token 选 top_k 个 routed 专家，另外算 shared_experts 个常驻专家的门。router_logits 每行可以比专家数宽（对齐的列）。
/// global_scale 是每层一个的输出缩放，score_bias 是选择时加的偏置；没有就是 None。返回 (权重, 专家号)，各 [rows, top_k]。
pub fn moe_sink_gate_select(name: &str, router_logits: Tensor, routed_experts: u32, shared_experts: u32, top_k: u32, score_bias: Option<Tensor>, global_scale: Option<Tensor>)
    -> (Tensor, Tensor) {
    let info = dsl::tensor_info(router_logits);
    let logits_row_stride = info.last_fixed_dimension().get();
    assert!(logits_row_stride >= routed_experts + shared_experts, "{name}: logits 每行应放得下全部专家");
    let op_description = MoeSinkGateSelectOpDescription {
        config: MoeSinkGateSelectKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_routed_experts: routed_experts,
            num_shared_experts: shared_experts,
            top_k,
            logits_row_stride,
            has_bias: score_bias.is_some(),
            has_global_scale: global_scale.is_some(),
            logits_dtype: info.dtype,
        },
        row_count_source: info.row_count_source(),
    };
    let reads = [router_logits].into_iter().chain(score_bias).chain(global_scale).collect();
    record_selection(name, Box::new(op_description), reads, info.row_count_source(), top_k)
}

/// 专家号是整数，借 Fp32 表示每个 4 字节。
fn record_selection(name: &str, op_description: Box<dyn OpDescription>, reads: Vec<Tensor>, rows: RowCountSource, top_k: u32) -> (Tensor, Tensor) {
    let shape = vec![Extent::BatchRows(rows), Extent::Fixed(Dim::from(top_k))];
    let output = |part: &str| NewOutput { name: format!("{name}.{part}"), shape: shape.clone(), dtype: DType::Fp32 };
    let outputs = dsl::record_op(name, op_description, reads, vec![output("weights"), output("expert_ids")], vec![]);
    (outputs[0], outputs[1])
}

struct MoeAlignBlockSizeOpDescription {
    config: MoeAlignBlockSizeKernelConfig,
    row_count_source: RowCountSource,
    block_size: ExpertBlockRows,
}

impl OpDescription for MoeAlignBlockSizeOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_align_block_size {:?} num_tokens={:?} block_size={:?}", self.config, self.row_count_source, self.block_size)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeAlignBlockSizeSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeAlignBlockSizeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeAlignBlockSizeOp { name, kernel, row_count_source: self.row_count_source, block_size: self.block_size }))
    }
}

struct BuiltMoeAlignBlockSizeOp {
    name: String,
    kernel: MoeAlignBlockSizeKernel,
    row_count_source: RowCountSource,
    block_size: ExpertBlockRows,
}

impl BuiltOp for BuiltMoeAlignBlockSizeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, MoeAlignBlockSizeKernelInput { num_tokens: rows, block_size: self.block_size.resolve(rows, self.kernel.config.top_k) }, active, evaluator);
    }
}

struct MoeSinkGateSelectOpDescription {
    config: MoeSinkGateSelectKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MoeSinkGateSelectOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_sink_gate_select {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeSinkGateSelectSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeSinkGateSelectKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeSinkGateSelectOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMoeSinkGateSelectOp {
    name: String,
    kernel: MoeSinkGateSelectKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMoeSinkGateSelectOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, MoeSinkGateSelectKernelInput { num_tokens: rows }, active, evaluator);
    }
}
