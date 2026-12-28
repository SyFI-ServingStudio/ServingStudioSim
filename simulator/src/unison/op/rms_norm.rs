//! rms_norm → L1 `rms_norm`（推理和训练的 forward）、`rms_norm_backward`（训练）、`sigmoid_gated_rms_norm`（KDA 的输出 norm）。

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

/// 推理的 RMSNorm：output = input / rms(input) · weight。hidden 和 dtype 取自 input。
/// eps 只写进录制，不影响计价；None 是还没从模型的 config 接进来。
pub fn rms_norm(name: &str, input: Tensor, weight: Tensor, eps: Option<f64>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension().clone();
    assert_eq!(dsl::tensor_info(weight).shape[0].fixed(), &hidden, "{name}: norm weight 宽度与输入不符");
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

/// 每个头一行的 RMSNorm（QK norm）：input 是 [rows, heads·head_dim]，weight 是 [head_dim]（各头共用），L1 的行数是 rows·heads。
/// 几层的头拼在一行里一起归一化时，weight 是 [层数, head_dim]，heads 含全部层。
pub fn per_head_rms_norm(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let head_dim = weight.last_dim();
    let width = input_info.last_fixed_dimension().get();
    assert_eq!(width % head_dim.get(), 0, "{name}: {} 的宽度 {width} 不是 head_dim {} 的整数倍", input_info.name, head_dim.get());
    let op_description = RmsNormOpDescription {
        heads_per_row: width / head_dim.get(),
        config: RmsNormKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden: head_dim, dtype: input_info.dtype },
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output], vec![])[0]
}

/// 按头的 RMSNorm 带 sigmoid 门：output = rmsnorm(input) · weight · sigmoid(gate)。input 和 gate 是 [rows, heads·head_dim]，
/// weight 是 [head_dim]（各头共用），每个头一行，L1 的行数是 rows·heads。
pub fn sigmoid_gated_rms_norm(name: &str, input: Tensor, gate: Tensor, weight: Tensor, eps: Option<f64>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let head_dim = dsl::tensor_info(weight).shape[0].fixed().clone();
    let width = input_info.last_fixed_dimension().get();
    assert_eq!(width % head_dim.get(), 0, "{name}: {} 的宽度 {width} 不是 head_dim {} 的整数倍", input_info.name, head_dim.get());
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

/// 训练 forward 的 RMSNorm：同 [`rms_norm`]，另外输出每行的 rstd（[rows] fp32），存给 backward。
/// 计价同推理的 `rms_norm`（同一个 L1 kind、同一个 config）：rstd 每行 4 字节，相对 hidden·2 字节的输出可以忽略。
/// 返回 (output, rstd)。
pub fn rms_norm_with_rstd(name: &str, input: Tensor, weight: Tensor) -> (Tensor, Tensor) {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension().clone();
    assert_eq!(dsl::tensor_info(weight).shape[0].fixed(), &hidden, "{name}: norm weight 宽度与输入不符");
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

/// RMSNorm 的反向：读 output_grad、forward 的 input 和 rstd、weight，新输出 input_grad；
/// weight 的梯度原地累加进 weight_gradient（fp32 梯度缓冲，Transformer Engine 的 `rmsnorm_bwd` 按 token 分块归约）。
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

/// 同 [`rms_norm_backward`]，但 weight 的梯度写进新分配的 fp32 [hidden]（FSDP 下 weight 是 all-gather 来的临时张量，
/// 没有常驻的完整梯度缓冲可累加，完整梯度之后 reduce-scatter 进分片的缓冲）。计价相同（同一个 L1 kind、同一个 config）。
/// 返回 (input_grad, weight_grad)。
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
    /// 每行切成几个头分别做 norm；整行一次是 1。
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
