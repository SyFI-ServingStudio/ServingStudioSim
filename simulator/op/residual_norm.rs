//! Residual add + RMSNorm in one launch → L1 `residual_rms_norm` (bf16 output), `rms_norm_mxfp8` (the launch also casts the
//! output to the MXFP8 / NVFP4 operand the downstream kernel needs), `sandwich_gated_residual_rms_norm` (normalizes the sublayer
//! output, then adds it to the fp32 residual stream with gates).

use kernel::bridge::DType;
use kernel::kernels::{
    ResidualRmsNormKernelConfig, ResidualRmsNormKernelInput, ResidualRmsNormSpec, RmsNormMxfp8KernelConfig,
    RmsNormMxfp8KernelInput, RmsNormMxfp8Spec, SandwichGatedResidualRmsNormKernelConfig,
    SandwichGatedResidualRmsNormKernelInput, SandwichGatedResidualRmsNormSpec,
};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, NewOutput, Tensor};
use crate::SingleKernelOp;

/// residual += sublayer_output (in place), normed = rms_norm(residual)·weight in bf16. Returns normed.
pub fn residual_rms_norm(name: &str, sublayer_output: Tensor, residual: Tensor, weight: Tensor) -> Tensor {
    let residual_info = dsl::tensor_info(residual);
    dsl::expect_shape(name, sublayer_output, &residual_info.shape);
    let description = ResidualRmsNorm {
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

#[derive(Clone, Debug)]
struct ResidualRmsNorm {
    config: ResidualRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for ResidualRmsNorm {
    type Spec = ResidualRmsNormSpec;

    fn config(&self) -> &ResidualRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> ResidualRmsNormKernelInput {
        ResidualRmsNormKernelInput { m: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Which outputs [`residual_rms_norm_cast`] writes besides MXFP8, and the row limit of the profile.
#[derive(Clone, Debug)]
pub struct NormCastOutputs {
    pub bf16: bool,
    pub nvfp4: bool,
    /// Also write the MXFP8 output's scales in this layout (such as for the shared experts fused into MegaMoE).
    pub extra_scale_layout: Option<String>,
    /// The most rows one rank can have (the upper bound of the profile grid).
    pub max_rows: u32,
}

/// The outputs of [`residual_rms_norm_cast`]; None for those not requested.
#[derive(Clone, Copy)]
pub struct NormCast {
    pub mxfp8: Tensor,
    pub bf16: Option<Tensor>,
    pub nvfp4: Option<Tensor>,
}

/// [`residual_rms_norm`] that also casts the output to MXFP8 in the same launch, and optionally writes NVFP4 and bf16 copies.
pub fn residual_rms_norm_cast(name: &str, sublayer_output: Tensor, residual: Tensor, weight: Tensor, outputs: &NormCastOutputs) -> NormCast {
    let residual_info = dsl::tensor_info(residual);
    dsl::expect_shape(name, sublayer_output, &residual_info.shape);
    let description = RmsNormMxfp8 {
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
    let cast = NormCast {
        mxfp8: written.next().expect("the MXFP8 output is always written"),
        bf16: outputs.bf16.then(|| written.next().expect("bf16 was requested")),
        nvfp4: outputs.nvfp4.then(|| written.next().expect("NVFP4 was requested")),
    };
    // An E4M3 scale per 16 elements and an fp32 factor per row (`sf4` and `ts` in profiling/runners/attention/deepinfer_kv_tilelang.py).
    if let Some(nvfp4) = cast.nvfp4 {
        let group_scales = u64::from(residual_info.last_fixed_dimension().get() / 16);
        dsl::attach_buffer(nvfp4, "scale", Some(group_scales + 4), 1);
    }
    cast
}

/// Without a residual: RMSNorm cast to MXFP8; with return_bf16 the same launch also writes bf16. Returns (MXFP8, bf16).
pub fn rms_norm_cast(name: &str, input: Tensor, weight: Tensor, return_bf16: bool, max_rows: u32) -> (Tensor, Option<Tensor>) {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension();
    assert_eq!(dsl::tensor_info(weight).shape[0].fixed(), hidden, "{name}: the norm weight's width differs from the input's");
    let description = RmsNormMxfp8 {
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

#[derive(Clone, Debug)]
struct RmsNormMxfp8 {
    config: RmsNormMxfp8KernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for RmsNormMxfp8 {
    type Spec = RmsNormMxfp8Spec;

    fn config(&self) -> &RmsNormMxfp8KernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> RmsNormMxfp8KernelInput {
        RmsNormMxfp8KernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// The weights of [`sandwich_gated_residual_rms_norm`], each [hidden].
#[derive(Clone, Copy)]
pub struct SandwichNormWeights {
    /// The norm of the sublayer output.
    pub post_norm: Tensor,
    /// The two per-channel coefficients of the residual update `branch·sublayer output + residual·residual stream`.
    pub branch_coefficient: Tensor,
    pub residual_coefficient: Tensor,
    /// The norm of the next sublayer's input.
    pub next_norm: Tensor,
}

/// Sandwich norm in one launch: normalizes the sublayer output, adds it to the residual stream with gates, and normalizes again
/// for the next sublayer. Returns (new residual stream in residual's dtype, next sublayer input in sublayer_output's dtype).
pub fn sandwich_gated_residual_rms_norm(name: &str, sublayer_output: Tensor, residual: Tensor, weights: SandwichNormWeights) -> (Tensor, Tensor) {
    let (output_info, residual_info) = (dsl::tensor_info(sublayer_output), dsl::tensor_info(residual));
    dsl::expect_shape(name, sublayer_output, &residual_info.shape);
    let description = SandwichNorm {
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

#[derive(Clone, Debug)]
struct SandwichNorm {
    config: SandwichGatedResidualRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for SandwichNorm {
    type Spec = SandwichGatedResidualRmsNormSpec;

    fn config(&self) -> &SandwichGatedResidualRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> SandwichGatedResidualRmsNormKernelInput {
        SandwichGatedResidualRmsNormKernelInput { m: batch.resolve_row_count(self.row_count_source) }
    }
}

