//! 残差加和 + RMSNorm 合在一次发射：→ L1 `residual_rms_norm`（bf16 输出）、`rms_norm_mxfp8`（同一次发射里把输出 cast 成
//! 下游 kernel 要的 MXFP8 / NVFP4 操作数）、`sandwich_gated_residual_rms_norm`（子层输出先归一化再带门加进 fp32 残差流）。

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ResidualRmsNormKernel, ResidualRmsNormKernelConfig, ResidualRmsNormKernelInput, ResidualRmsNormSpec, RmsNormMxfp8Kernel, RmsNormMxfp8KernelConfig,
    RmsNormMxfp8KernelInput, RmsNormMxfp8Spec, SandwichGatedResidualRmsNormKernel, SandwichGatedResidualRmsNormKernelConfig,
    SandwichGatedResidualRmsNormKernelInput, SandwichGatedResidualRmsNormSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// residual += sublayer_output（原地），normed = rms_norm(residual)·weight，bf16 输出。返回 normed。
pub fn residual_rms_norm(name: &str, sublayer_output: Tensor, residual: Tensor, weight: Tensor) -> Tensor {
    let residual_info = dsl::tensor_info(residual);
    dsl::expect_shape(name, sublayer_output, &residual_info.shape);
    let description = ResidualRmsNormOpDescription {
        config: ResidualRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden: residual_info.last_fixed_dimension().clone(),
            dtype: residual_info.dtype,
        },
        row_count_source: residual_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: residual_info.shape.clone(), dtype: residual_info.dtype };
    dsl::record_op(name, Box::new(description), vec![sublayer_output, residual, weight], vec![output], vec![residual])[0]
}

struct ResidualRmsNormOpDescription {
    config: ResidualRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for ResidualRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("residual_rms_norm {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ResidualRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = ResidualRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltResidualRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltResidualRmsNormOp {
    name: String,
    kernel: ResidualRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltResidualRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, ResidualRmsNormKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// [`residual_rms_norm_cast`] 除了 MXFP8 以外还写哪些输出，以及 profile 的行数上限。
#[derive(Clone, Debug)]
pub struct NormCastOutputs {
    pub bf16: bool,
    pub nvfp4: bool,
    /// MXFP8 输出另外按这个布局写一份 scale（例如 MegaMoE 融合共享专家要的）。
    pub extra_scale_layout: Option<String>,
    /// 一个 rank 最多多少行（profile 网格的上限）。
    pub max_rows: u32,
}

/// [`residual_rms_norm_cast`] 的输出；没要的是 None。
#[derive(Clone, Copy)]
pub struct NormCast {
    pub mxfp8: Tensor,
    pub bf16: Option<Tensor>,
    pub nvfp4: Option<Tensor>,
}

/// 同 [`residual_rms_norm`]，同一次发射里把输出 cast 成 MXFP8，可选再写 NVFP4 和 bf16 各一份。
pub fn residual_rms_norm_cast(name: &str, sublayer_output: Tensor, residual: Tensor, weight: Tensor, outputs: &NormCastOutputs) -> NormCast {
    let residual_info = dsl::tensor_info(residual);
    dsl::expect_shape(name, sublayer_output, &residual_info.shape);
    let description = RmsNormMxfp8OpDescription {
        config: RmsNormMxfp8KernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden: residual_info.last_fixed_dimension().get(),
            return_bf16: outputs.bf16,
            residual: true,
            extra_sf_layout: outputs.extra_scale_layout.clone(),
            nvfp4_out: outputs.nvfp4,
            dtype: residual_info.dtype,
            max_tokens_per_rank: outputs.max_rows,
        },
        row_count_source: residual_info.row_count_source(),
    };
    let output = |suffix: &str, dtype: DType| NewOutput { name: format!("{name}.{suffix}"), shape: residual_info.shape.clone(), dtype };
    let mut new_outputs = vec![output("mxfp8", DType::Mxfp8E4m3)];
    new_outputs.extend(outputs.bf16.then(|| output("bf16", residual_info.dtype)));
    new_outputs.extend(outputs.nvfp4.then(|| output("nvfp4", DType::Nvfp4E2m1)));
    let mut written = dsl::record_op(name, Box::new(description), vec![sublayer_output, residual, weight], new_outputs, vec![residual]).into_iter();
    NormCast {
        mxfp8: written.next().expect("MXFP8 输出总是写"),
        bf16: outputs.bf16.then(|| written.next().expect("要了 bf16")),
        nvfp4: outputs.nvfp4.then(|| written.next().expect("要了 NVFP4")),
    }
}

/// 不带残差：RMSNorm 后 cast 成 MXFP8，return_bf16 时同一次发射再写一份 bf16。返回 (MXFP8, bf16)。
pub fn rms_norm_cast(name: &str, input: Tensor, weight: Tensor, return_bf16: bool, max_rows: u32) -> (Tensor, Option<Tensor>) {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension();
    assert_eq!(dsl::tensor_info(weight).shape[0].fixed(), hidden, "{name}: norm weight 宽度与输入不符");
    let description = RmsNormMxfp8OpDescription {
        config: RmsNormMxfp8KernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden: hidden.get(),
            return_bf16,
            residual: false,
            extra_sf_layout: None,
            nvfp4_out: false,
            dtype: input_info.dtype,
            max_tokens_per_rank: max_rows,
        },
        row_count_source: input_info.row_count_source(),
    };
    let output = |suffix: &str, dtype: DType| NewOutput { name: format!("{name}.{suffix}"), shape: input_info.shape.clone(), dtype };
    let mut new_outputs = vec![output("mxfp8", DType::Mxfp8E4m3)];
    new_outputs.extend(return_bf16.then(|| output("bf16", input_info.dtype)));
    let written = dsl::record_op(name, Box::new(description), vec![input, weight], new_outputs, vec![]);
    (written[0], written.get(1).copied())
}

struct RmsNormMxfp8OpDescription {
    config: RmsNormMxfp8KernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for RmsNormMxfp8OpDescription {
    fn fold_key(&self) -> String {
        format!("rms_norm_mxfp8 {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<RmsNormMxfp8Spec>(call_name, config.compute_dtype())?;
        let kernel = RmsNormMxfp8Kernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRmsNormMxfp8Op { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltRmsNormMxfp8Op {
    name: String,
    kernel: RmsNormMxfp8Kernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltRmsNormMxfp8Op {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, RmsNormMxfp8KernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// [`sandwich_gated_residual_rms_norm`] 的权重，每个都是 [hidden]。
#[derive(Clone, Copy)]
pub struct SandwichNormWeights {
    /// 子层输出的 norm。
    pub post_norm: Tensor,
    /// 残差更新 `branch·子层输出 + residual·残差流` 的两组逐通道系数。
    pub branch_coefficient: Tensor,
    pub residual_coefficient: Tensor,
    /// 下一个子层输入的 norm。
    pub next_norm: Tensor,
}

/// 夹心 norm 一次发射：子层输出归一化，带门加进残差流，再归一化成下一个子层的输入。
/// 返回 (新的残差流，dtype 同 residual；下一个子层的输入，dtype 同 sublayer_output)。
pub fn sandwich_gated_residual_rms_norm(name: &str, sublayer_output: Tensor, residual: Tensor, weights: SandwichNormWeights) -> (Tensor, Tensor) {
    let (output_info, residual_info) = (dsl::tensor_info(sublayer_output), dsl::tensor_info(residual));
    dsl::expect_shape(name, sublayer_output, &residual_info.shape);
    let description = SandwichNormOpDescription {
        config: SandwichGatedResidualRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden: residual_info.last_fixed_dimension().clone(),
            dtype: output_info.dtype,
            residual_dtype: residual_info.dtype,
            has_shared: false,
        },
        row_count_source: residual_info.row_count_source(),
    };
    let new_output = |suffix: &str, dtype: DType| NewOutput { name: format!("{name}.{suffix}"), shape: residual_info.shape.clone(), dtype };
    let reads = vec![sublayer_output, residual, weights.post_norm, weights.branch_coefficient, weights.residual_coefficient, weights.next_norm];
    let written = dsl::record_op(name, Box::new(description), reads, vec![new_output("residual", residual_info.dtype), new_output("next_input", output_info.dtype)], vec![]);
    (written[0], written[1])
}

struct SandwichNormOpDescription {
    config: SandwichGatedResidualRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for SandwichNormOpDescription {
    fn fold_key(&self) -> String {
        format!("sandwich_gated_residual_rms_norm {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SandwichGatedResidualRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = SandwichGatedResidualRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSandwichNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltSandwichNormOp {
    name: String,
    kernel: SandwichGatedResidualRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltSandwichNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, SandwichGatedResidualRmsNormKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
