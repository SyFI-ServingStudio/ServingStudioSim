//! Expert gemms of one EP rank and the kernels around them: `grouped_gemm` (all local experts in one launch), per-expert fp8 activation
//! quantization `fp8_block_quant`, `fp8_blockscale_grouped_gemm` that takes fp8 block scales directly, vLLM's Triton `vllm_fused_moe`, and
//! `moe_finalize_routing`, which adds the weighted expert outputs back to the tokens.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    Fp8BlockQuantKernel, Fp8BlockQuantKernelConfig, Fp8BlockQuantKernelInput, Fp8BlockQuantSpec, Fp8BlockscaleGroupedGemmKernel,
    Fp8BlockscaleGroupedGemmKernelConfig, Fp8BlockscaleGroupedGemmKernelInput, Fp8BlockscaleGroupedGemmSpec, GroupedGemmKernel,
    GroupedGemmKernelConfig, GroupedGemmKernelInput, GroupedGemmSpec, MoeFinalizeRoutingKernel, MoeFinalizeRoutingKernelConfig,
    MoeFinalizeRoutingKernelInput, MoeFinalizeRoutingSpec, VllmFusedMoeKernel, VllmFusedMoeKernelConfig, VllmFusedMoeKernelInput, VllmFusedMoeSpec,
};
use crate::timing::kernels::{LAUNCH_ROLE_DOWN, LAUNCH_ROLE_GATE_UP};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// The expert load of one EP rank. Routing is known only as a distribution, not as real per-iteration values.
#[derive(Clone, Debug)]
pub struct ExpertLoad {
    /// Each local expert's share of assignments (parts per million; all experts sum to 1e6).
    pub local_ppm: Vec<u32>,
    pub experts_per_token: u32,
    /// All tokens of the EP group in this iteration.
    pub token_rows: RowCountSource,
    /// The (token, expert) rows of those that land on this rank. The deployment computes it from local_ppm and puts it in the batch.
    pub routed_rows: RowCountSource,
}

/// (n, k) of the expert weight [local experts, n, k].
fn expert_weight_dims(name: &str, weight: Tensor, load: &ExpertLoad) -> (Dim, Dim) {
    let weight_info = dsl::tensor_info(weight);
    let [experts, rows, columns] = weight_info.shape.as_slice() else { panic!("{name}: {} should be [local experts, n, k]", weight_info.name) };
    assert_eq!(experts.fixed().get() as usize, load.local_ppm.len(), "{name}: weight should have as many experts as this rank");
    (rows.fixed().clone(), columns.fixed().clone())
}

fn routed_output(name: &str, load: &ExpertLoad, width: Dim, dtype: DType) -> NewOutput {
    NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(load.routed_rows), Extent::Fixed(width)], dtype }
}

/// Gemm of the local experts (NT) → L1 `grouped_gemm`: input's last dimension is k (rows may be tokens not yet expanded per expert), weight
/// [local experts, n, k], output [routed_rows, n] in input's dtype. The Input is the EP group's total assignments.
pub fn grouped_gemm(name: &str, input: Tensor, weight: Tensor, load: &ExpertLoad) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let (n, k) = expert_weight_dims(name, weight, load);
    assert_eq!(input_info.last_fixed_dimension(), &k, "{name}: input width should be weight's column count");
    let op_description = GroupedGemmOpDescription {
        config: GroupedGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: n.clone(),
            k,
            dtype: dsl::tensor_info(weight).dtype,
            local_ppm: load.local_ppm.clone(),
            max_global_expert_selections: None,
        },
        token_rows: load.token_rows,
        selections_per_row: load.experts_per_token,
    };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![routed_output(name, load, n, input_info.dtype)], vec![])[0]
}

/// Description of `grouped_gemm`, shared by inference and training. Input = token_rows × selections_per_row.
pub(super) struct GroupedGemmOpDescription {
    pub config: GroupedGemmKernelConfig,
    pub token_rows: RowCountSource,
    /// Assignments in the EP group per token row: top_k in inference (rows are the group's tokens), top_k × rank count in training (rows
    /// are this rank's tokens).
    pub selections_per_row: u32,
}

impl OpDescription for GroupedGemmOpDescription {
    fn fold_key(&self) -> String {
        format!("grouped_gemm {:?} selections={:?}×{}", self.config, self.token_rows, self.selections_per_row)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GroupedGemmSpec>(call_name, config.compute_dtype())?;
        let kernel = GroupedGemmKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGroupedGemmOp { name, kernel, token_rows: self.token_rows, selections_per_row: self.selections_per_row }))
    }
}

struct BuiltGroupedGemmOp {
    name: String,
    kernel: GroupedGemmKernel,
    token_rows: RowCountSource,
    selections_per_row: u32,
}

impl BuiltOp for BuiltGroupedGemmOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let global_expert_selections = batch.resolve_row_count(self.token_rows) * self.selections_per_row;
        eval_atomic_op(&self.kernel, GroupedGemmKernelInput { global_expert_selections }, active, evaluator);
    }
}

/// Per-expert fp8 activation quantization → L1 `fp8_block_quant`: expands and quantizes the rows that land on this rank. input can be token
/// rows or expanded rows; output [routed_rows, width] fp8.
pub fn fp8_block_quant(name: &str, input: Tensor, load: &ExpertLoad) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let width = input_info.last_fixed_dimension().clone();
    let op_description = Fp8BlockQuantOpDescription {
        config: Fp8BlockQuantKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: width.clone(),
            num_problems: Dim::param("local_experts", load.local_ppm.len() as u32),
            input_dtype: input_info.dtype,
        },
        routed_rows: load.routed_rows,
    };
    dsl::record_op(name, Box::new(op_description), vec![input], vec![routed_output(name, load, width, DType::Fp8E4m3)], vec![])[0]
}

struct Fp8BlockQuantOpDescription {
    config: Fp8BlockQuantKernelConfig,
    routed_rows: RowCountSource,
}

impl OpDescription for Fp8BlockQuantOpDescription {
    fn fold_key(&self) -> String {
        format!("fp8_block_quant {:?} num_tokens={:?}", self.config, self.routed_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Fp8BlockQuantSpec>(call_name, config.compute_dtype())?;
        let kernel = Fp8BlockQuantKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFp8BlockQuantOp { name, kernel, routed_rows: self.routed_rows }))
    }
}

struct BuiltFp8BlockQuantOp {
    name: String,
    kernel: Fp8BlockQuantKernel,
    routed_rows: RowCountSource,
}

impl BuiltOp for BuiltFp8BlockQuantOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, Fp8BlockQuantKernelInput { num_tokens: batch.resolve_row_count(self.routed_rows) }, active, evaluator);
    }
}

/// fp8 block-scale gemm of the local experts → L1 `fp8_blockscale_grouped_gemm`: input [routed_rows, k] fp8, weight [local experts, n, k]
/// fp8, output [routed_rows, n] bf16. The Input is the EP group's total tokens.
pub fn fp8_blockscale_grouped_gemm(name: &str, input: Tensor, weight: Tensor, load: &ExpertLoad) -> Tensor {
    let (n, k) = expert_weight_dims(name, weight, load);
    let (input_info, weight_info) = (dsl::tensor_info(input), dsl::tensor_info(weight));
    dsl::expect_shape(name, input, &[Extent::BatchRows(load.routed_rows), Extent::Fixed(k.clone())]);
    assert_eq!(input_info.dtype, weight_info.dtype, "{name}: quantize the input first");
    let op_description = Fp8BlockscaleGroupedGemmOpDescription {
        config: Fp8BlockscaleGroupedGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: n.clone(),
            k,
            dtype: weight_info.dtype,
            experts_per_token: load.experts_per_token,
            local_ppm: load.local_ppm.clone(),
        },
        token_rows: load.token_rows,
    };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![routed_output(name, load, n, DType::Bf16)], vec![])[0]
}

struct Fp8BlockscaleGroupedGemmOpDescription {
    config: Fp8BlockscaleGroupedGemmKernelConfig,
    token_rows: RowCountSource,
}

impl OpDescription for Fp8BlockscaleGroupedGemmOpDescription {
    fn fold_key(&self) -> String {
        format!("fp8_blockscale_grouped_gemm {:?} num_input_tokens={:?}", self.config, self.token_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Fp8BlockscaleGroupedGemmSpec>(call_name, config.compute_dtype())?;
        let kernel = Fp8BlockscaleGroupedGemmKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFp8BlockscaleGroupedGemmOp { name, kernel, token_rows: self.token_rows }))
    }
}

struct BuiltFp8BlockscaleGroupedGemmOp {
    name: String,
    kernel: Fp8BlockscaleGroupedGemmKernel,
    token_rows: RowCountSource,
}

impl BuiltOp for BuiltFp8BlockscaleGroupedGemmOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, Fp8BlockscaleGroupedGemmKernelInput { num_input_tokens: batch.resolve_row_count(self.token_rows) }, active, evaluator);
    }
}

/// Which gemm of the expert network [`vllm_fused_moe`] is: gate‖up takes token rows, down takes rows expanded per expert.
#[derive(Clone, Copy, Debug)]
pub enum FusedMoeLaunch {
    GateUp,
    Down,
}

/// vLLM's Triton expert gemm → L1 `vllm_fused_moe`: input's last dimension is k (fp8), weight [local experts, n, k] fp8 (one scale per
/// block_size × block_size block), output [routed_rows, n] bf16. The Input is the EP group's total tokens.
pub fn vllm_fused_moe(name: &str, input: Tensor, weight: Tensor, load: &ExpertLoad, launch: FusedMoeLaunch, block_size: u32) -> Tensor {
    let (n, k) = expert_weight_dims(name, weight, load);
    let (input_info, weight_info) = (dsl::tensor_info(input), dsl::tensor_info(weight));
    assert_eq!((input_info.last_fixed_dimension(), input_info.dtype), (&k, weight_info.dtype), "{name}: input should be quantized first, with weight's column count as its width");
    let op_description = VllmFusedMoeOpDescription {
        config: VllmFusedMoeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: n.clone(),
            k,
            dtype: weight_info.dtype,
            experts_per_token: load.experts_per_token,
            launch_role: match launch {
                FusedMoeLaunch::GateUp => LAUNCH_ROLE_GATE_UP,
                FusedMoeLaunch::Down => LAUNCH_ROLE_DOWN,
            }.to_string(),
            block_size,
            local_ppm: load.local_ppm.clone(),
        },
        row_count_source: load.token_rows,
    };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![routed_output(name, load, n, DType::Bf16)], vec![])[0]
}

struct VllmFusedMoeOpDescription {
    config: VllmFusedMoeKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for VllmFusedMoeOpDescription {
    fn fold_key(&self) -> String {
        format!("vllm_fused_moe {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<VllmFusedMoeSpec>(call_name, config.compute_dtype())?;
        let kernel = VllmFusedMoeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltVllmFusedMoeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltVllmFusedMoeOp {
    name: String,
    kernel: VllmFusedMoeKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltVllmFusedMoeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, VllmFusedMoeKernelInput { num_tokens: rows }, active, evaluator);
    }
}

/// Adds this rank's expert outputs [routed_rows, hidden] back to the tokens by routing weight → L1 `moe_finalize_routing`; output
/// [token_rows, hidden].
pub fn moe_finalize_routing(name: &str, expert_output: Tensor, load: &ExpertLoad) -> Tensor {
    let output_info = dsl::tensor_info(expert_output);
    let hidden = output_info.last_fixed_dimension().clone();
    dsl::expect_shape(name, expert_output, &[Extent::BatchRows(load.routed_rows), Extent::Fixed(hidden.clone())]);
    let op_description = MoeFinalizeRoutingOpDescription {
        config: MoeFinalizeRoutingKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: hidden.clone(),
            top_k: load.experts_per_token,
            num_experts_per_rank: load.local_ppm.len() as u32,
            local_ppm: load.local_ppm.clone(),
            dtype: output_info.dtype,
        },
        token_rows: load.token_rows,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(load.token_rows), Extent::Fixed(hidden)], dtype: output_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![expert_output], vec![output], vec![])[0]
}

struct MoeFinalizeRoutingOpDescription {
    config: MoeFinalizeRoutingKernelConfig,
    token_rows: RowCountSource,
}

impl OpDescription for MoeFinalizeRoutingOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_finalize_routing {:?} token_count={:?}", self.config, self.token_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeFinalizeRoutingSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeFinalizeRoutingKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeFinalizeRoutingOp { name, kernel, token_rows: self.token_rows }))
    }
}

struct BuiltMoeFinalizeRoutingOp {
    name: String,
    kernel: MoeFinalizeRoutingKernel,
    token_rows: RowCountSource,
}

impl BuiltOp for BuiltMoeFinalizeRoutingOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MoeFinalizeRoutingKernelInput { token_count: batch.resolve_row_count(self.token_rows) }, active, evaluator);
    }
}
