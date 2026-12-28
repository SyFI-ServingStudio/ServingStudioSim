//! rms_norm → L1 `rms_norm` (inference and training forward), `rms_norm_backward` (training), `sigmoid_gated_rms_norm` (KDA's output norm).

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    RmsNormBackwardKernel, RmsNormBackwardKernelConfig, RmsNormBackwardKernelInput, RmsNormKernel, RmsNormKernelConfig, RmsNormKernelInput,
    SigmoidGatedRmsNormKernel, SigmoidGatedRmsNormKernelConfig, SigmoidGatedRmsNormKernelInput,
};
use crate::timing::kernels::{RmsNormBackwardSpec, RmsNormSpec, SigmoidGatedRmsNormSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::OpMath;
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};

/// Inference RMSNorm: output = input / rms(input) · weight. hidden and dtype come from input.
/// eps is only written into the recording and does not affect the price; None means it is not wired from the model's config yet.
pub fn rms_norm(name: &str, input: Tensor, weight: Tensor, eps: Option<f64>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension().clone();
    assert_eq!(dsl::tensor_info(weight).shape[0].fixed(), &hidden, "{name}: the norm weight's width differs from the input's");
    let op_description = RmsNormOpDescription {
        config: RmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden,
            dtype: input_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
        heads_per_row: 1,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::RmsNorm { eps }, vec![input, weight], vec![output], vec![])[0]
}

/// RMSNorm with one row per head (QK norm): input is [rows, heads·head_dim], weight is [head_dim] (shared by the heads); L1's row count is
/// rows·heads. When several layers' heads are normalized together in one row, weight is [layers, head_dim] and heads covers all layers.
pub fn per_head_rms_norm(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let head_dim = weight.last_dim();
    let width = input_info.last_fixed_dimension().get();
    assert_eq!(width % head_dim.get(), 0, "{name}: {} has width {width}, not a multiple of head_dim {}", input_info.name, head_dim.get());
    let op_description = RmsNormOpDescription {
        heads_per_row: width / head_dim.get(),
        config: RmsNormKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden: head_dim, dtype: input_info.dtype },
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output], vec![])[0]
}

/// Per-head RMSNorm with a sigmoid gate: output = rmsnorm(input) · weight · sigmoid(gate). input and gate are [rows, heads·head_dim],
/// weight is [head_dim] (shared by the heads); one row per head, so L1's row count is rows·heads.
pub fn sigmoid_gated_rms_norm(name: &str, input: Tensor, gate: Tensor, weight: Tensor, eps: Option<f64>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let head_dim = dsl::tensor_info(weight).shape[0].fixed().clone();
    let width = input_info.last_fixed_dimension().get();
    assert_eq!(width % head_dim.get(), 0, "{name}: {} has width {width}, not a multiple of head_dim {}", input_info.name, head_dim.get());
    dsl::expect_shape(name, gate, &input_info.shape);
    let op_description = SigmoidGatedRmsNormOpDescription {
        config: SigmoidGatedRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden: head_dim.clone(),
            dtype: input_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
        heads_per_row: width / head_dim.get(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::SigmoidGatedRmsNorm { eps }, vec![input, gate, weight], vec![output], vec![])[0]
}

/// The training forward's RMSNorm: [`rms_norm`] that also outputs each row's rstd ([rows] fp32) for backward. Priced as inference
/// `rms_norm` (same L1 kind and config): rstd's 4 bytes per row are negligible beside the hidden·2 bytes of output. Returns (output, rstd).
pub fn rms_norm_with_rstd(name: &str, input: Tensor, weight: Tensor) -> (Tensor, Tensor) {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension().clone();
    assert_eq!(dsl::tensor_info(weight).shape[0].fixed(), &hidden, "{name}: the norm weight's width differs from the input's");
    let op_description = RmsNormOpDescription {
        config: RmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden,
            dtype: input_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
        heads_per_row: 1,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    let rstd = NewOutput { name: format!("{name}.rstd"), shape: vec![input_info.shape[0].clone()], dtype: DType::Fp32 };
    let outputs = dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output, rstd], vec![]);
    (outputs[0], outputs[1])
}

/// RMSNorm backward: reads output_grad, forward's input and rstd, and weight; outputs a new input_grad. The weight's gradient
/// accumulates in place in weight_gradient (the fp32 gradient buffer; Transformer Engine's `rmsnorm_bwd` reduces it by token blocks).
pub fn rms_norm_backward(name: &str, output_grad: Tensor, input: Tensor, rstd: Tensor, weight: Tensor, weight_gradient: Tensor) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension().clone();
    dsl::expect_shape(name, output_grad, &input_info.shape);
    dsl::expect_shape(name, rstd, &[input_info.shape[0].clone()]);
    dsl::expect_shape(name, weight_gradient, &[Extent::Fixed(hidden.clone())]);
    let op_description = RmsNormBackwardOpDescription {
        config: RmsNormBackwardKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden,
            dtype: input_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
    };
    let input_grad = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![output_grad, input, rstd, weight, weight_gradient], vec![input_grad], vec![weight_gradient])[0]
}

/// [`rms_norm_backward`] that writes the weight's gradient to a new fp32 [hidden]: under FSDP the weight is a temporary tensor
/// from an all-gather with no resident full gradient buffer, and the full gradient is later reduce-scattered into the sharded
/// buffer. Same price (same L1 kind and config). Returns (input_grad, weight_grad).
pub fn rms_norm_backward_new_gradient(name: &str, output_grad: Tensor, input: Tensor, rstd: Tensor, weight: Tensor) -> (Tensor, Tensor) {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension().clone();
    dsl::expect_shape(name, output_grad, &input_info.shape);
    dsl::expect_shape(name, rstd, &[input_info.shape[0].clone()]);
    let op_description = RmsNormBackwardOpDescription {
        config: RmsNormBackwardKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden: hidden.clone(),
            dtype: input_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
    };
    let input_grad = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    let weight_grad = NewOutput { name: format!("{name}.weight_grad"), shape: vec![Extent::Fixed(hidden)], dtype: DType::Fp32 };
    let outputs = dsl::record_op(name, Box::new(op_description), vec![output_grad, input, rstd, weight], vec![input_grad, weight_grad], vec![]);
    (outputs[0], outputs[1])
}

struct RmsNormBackwardOpDescription {
    config: RmsNormBackwardKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for RmsNormBackwardOpDescription {
    fn fold_key(&self) -> String {
        format!("rms_norm_backward {:?} m={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<RmsNormBackwardSpec>(call_name, config.compute_dtype())?;
        let kernel = RmsNormBackwardKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRmsNormBackwardOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltRmsNormBackwardOp {
    name: String,
    kernel: RmsNormBackwardKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltRmsNormBackwardOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, RmsNormBackwardKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct RmsNormOpDescription {
    config: RmsNormKernelConfig,
    row_count_source: RowCountSource,
    /// How many heads each row is split into for separate norms; 1 normalizes the whole row.
    heads_per_row: u32,
}

impl OpDescription for RmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("rms_norm {:?} m={:?}×{}", self.config, self.row_count_source, self.heads_per_row)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<RmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = RmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRmsNormOp { name, kernel, row_count_source: self.row_count_source, heads_per_row: self.heads_per_row }))
    }
}

struct BuiltRmsNormOp {
    name: String,
    kernel: RmsNormKernel,
    row_count_source: RowCountSource,
    heads_per_row: u32,
}

impl BuiltOp for BuiltRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, RmsNormKernelInput { m: batch.resolve_row_count(self.row_count_source) * self.heads_per_row }, active, evaluator);
    }
    /// vLLM `csrc/layernorm_kernels.cu`, `rms_norm`: one launch on its operands (only an input strided along its last dimension is copied first).
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_cuda").then(Vec::new)
    }
}

struct SigmoidGatedRmsNormOpDescription {
    config: SigmoidGatedRmsNormKernelConfig,
    row_count_source: RowCountSource,
    heads_per_row: u32,
}

impl OpDescription for SigmoidGatedRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("sigmoid_gated_rms_norm {:?} m={:?}×{}", self.config, self.row_count_source, self.heads_per_row)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "gate", "weight"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SigmoidGatedRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = SigmoidGatedRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSigmoidGatedRmsNormOp { name, kernel, row_count_source: self.row_count_source, heads_per_row: self.heads_per_row }))
    }
}

struct BuiltSigmoidGatedRmsNormOp {
    name: String,
    kernel: SigmoidGatedRmsNormKernel,
    row_count_source: RowCountSource,
    heads_per_row: u32,
}

impl BuiltOp for BuiltSigmoidGatedRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let m = batch.resolve_row_count(self.row_count_source) * self.heads_per_row;
        eval_atomic_op(&self.kernel, SigmoidGatedRmsNormKernelInput { m }, active, evaluator);
    }
    /// vLLM `third_party/flash_linear_attention/ops/kda.py`: `rstd`, one fp32 per row and head.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        let rows = u64::from(query.batch.resolve_row_count(self.row_count_source) * self.heads_per_row);
        (query.backend == "vllm_fla_triton").then(|| vec![Workspace::during_launch("rstd", rows * 4)])
    }
}
