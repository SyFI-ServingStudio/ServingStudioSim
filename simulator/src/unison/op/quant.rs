//! Activation quantization → L1 `fp8_per_token_group_quant`, `nvfp4_quant`, `static_fp8_quant`, `hadamard_fp8_quant`.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    Fp8PerTokenGroupQuantKernel, Fp8PerTokenGroupQuantKernelConfig, Fp8PerTokenGroupQuantKernelInput, HadamardFp8QuantKernel,
    HadamardFp8QuantKernelConfig, HadamardFp8QuantKernelInput, Nvfp4QuantKernel, Nvfp4QuantKernelConfig, Nvfp4QuantKernelInput,
    StaticFp8QuantKernel, StaticFp8QuantKernelConfig, StaticFp8QuantKernelInput,
};
use crate::timing::kernels::{Fp8PerTokenGroupQuantSpec, HadamardFp8QuantSpec, Nvfp4QuantSpec, StaticFp8QuantSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::{BlockScaleLayout, OpMath, BLOCK_FP8_QUANT, INDEX_FP8_QUANT};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::unison::op::elementwise::record_in_place_elementwise;
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};

/// FP8 (e4m3) quantization per token with one scale per group_size elements. scale_format picks the scale layout that pricing queries.
pub fn fp8_per_token_group_quant(name: &str, input: Tensor, group_size: u32, scale_format: &str) -> Tensor {
    record_block_quant(name, input, group_size, scale_format, None)
}

/// [`fp8_per_token_group_quant`] that also writes the engine's real scale layout into `math`, for models checked against the source.
pub fn fp8_quant_with_scale_layout(name: &str, input: Tensor, group_size: u32, scale_format: &str, scale_layout: BlockScaleLayout) -> Tensor {
    record_block_quant(name, input, group_size, scale_format, Some(OpMath::BlockFp8Quant { group_size, quant: BLOCK_FP8_QUANT, scale_layout }))
}

fn record_block_quant(name: &str, input: Tensor, group_size: u32, scale_format: &str, math: Option<OpMath>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let op_description = Fp8PerTokenGroupQuantOpDescription {
        config: Fp8PerTokenGroupQuantKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: input_info.last_fixed_dimension().clone(),
            group_size,
            input_dtype: input_info.dtype,
            scale_format: scale_format.to_string(),
        },
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: DType::Fp8E4m3 };
    let quantized = match math {
        Some(math) => dsl::record_op_with_math(name, Box::new(op_description), math, vec![input], vec![output], vec![])[0],
        None => dsl::record_op(name, Box::new(op_description), vec![input], vec![output], vec![])[0],
    };
    record_scale(quantized, group_size, scale_format);
    quantized
}

/// The 128×128 block scales a dense FP8 weight [out, in] is loaded with, in DeepGEMM's packed layout: a UE8M0 byte per output row and
/// block of 128 inputs, four to an int32, the rows padded to a multiple of 4 (vLLM `deepgemm_post_process_weight_scale_block`).
pub fn attach_packed_weight_scale(weight: Tensor) {
    let blocks = u64::from(weight.last_dim().get().div_ceil(128));
    dsl::attach_loaded_buffer(weight, "scale", blocks.next_multiple_of(4), 4);
}

/// The 128×128 block scales of the experts' FP8 weights [experts, out, in], as the fused MoE kernel reads them: fp32
/// [experts, out / 128, in / 128].
pub fn attach_expert_weight_scale(weight: Tensor) {
    let shape = weight.shape();
    let blocks = |extent: &Extent| u64::from(extent.fixed().get().div_ceil(128));
    dsl::attach_loaded_buffer(weight, "scale", blocks(&shape[1]) * blocks(&shape[2]) * 4, 1);
}

/// The scales the call just recorded writes beside `quantized`, one per row and group. The packed format is one byte each, four to an
/// int32, with the rows padded to a multiple of 4 (vLLM `per_token_group_quant_fp8_packed_for_deepgemm`); the other ue8m0 ones are fp32.
/// The e4m3 ones are one byte each; the swizzled layout pads to whole tiles of 128 rows by 4 groups.
pub(super) fn record_scale(quantized: Tensor, group_size: u32, scale_format: &str) {
    let groups = u64::from(quantized.last_dim().get().div_ceil(group_size));
    let (bytes_per_row, row_multiple) = match scale_format {
        "ue8m0_row_major" | "ue8m0_column_major" => (Some(groups * 4), 1),
        "ue8m0_packed_int32" => (Some(groups.next_multiple_of(4)), 4),
        "linear_e4m3" => (Some(groups), 1),
        "swizzled_e4m3" => (Some(groups.next_multiple_of(4)), 128),
        _ => (None, 1),
    };
    dsl::attach_buffer(quantized, "scale", bytes_per_row, row_multiple);
}

/// Transposes the scales that [`fp8_per_token_group_quant`] wrote by row to [groups, rows]: one read and one write of [rows,
/// hidden / group_size] fp32. The scales belong to the quantized result and are not an operand, so the call is recorded as
/// rewriting quantized in place; the scale buffer the engine really allocates is recorded as a [`dsl::AttachedBuffer`].
pub fn transpose_block_scale(name: &str, quantized: Tensor, group_size: u32) {
    let scale_bytes = quantized.last_dim() / Dim::lit(group_size) * DType::Fp32.size_bytes();
    let bytes_per_row = u64::from(scale_bytes.get());
    record_in_place_elementwise(name, quantized, scale_bytes);
    dsl::attach_buffer(quantized, "transposed_scale", Some(bytes_per_row), 1);
}

/// NVFP4 quantization (e2m1, one fp8 scale per group_size elements).
pub fn nvfp4_quant(name: &str, input: Tensor, group_size: u32, scale_format: &str) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let op_description = Nvfp4QuantOpDescription {
        config: Nvfp4QuantKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: input_info.last_fixed_dimension().clone(),
            group_size,
            input_dtype: input_info.dtype,
            scale_format: scale_format.to_string(),
        },
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: DType::Nvfp4E2m1 };
    let quantized = dsl::record_op(name, Box::new(op_description), vec![input], vec![output], vec![])[0];
    record_scale(quantized, group_size, scale_format);
    quantized
}

/// fp8 quantization with a static scale → L1 `static_fp8_quant`: quantizes several bf16 inputs (such as the latent and rope parts
/// of an MLA query) into one contiguous fp8 tensor as wide as all of them. scale is the engine's constant and only goes into
/// `math`; None for models not checked.
pub fn static_fp8_quant(name: &str, inputs: &[Tensor], scale: Option<f64>) -> Tensor {
    record_static_fp8_quant(name, inputs, None, scale)
}

/// [`static_fp8_quant`] that first multiplies by sigmoid(gate) (gate has input's shape), in one launch.
pub fn gated_static_fp8_quant(name: &str, input: Tensor, gate: Tensor) -> Tensor {
    dsl::expect_shape(name, gate, &input.shape());
    record_static_fp8_quant(name, &[input], Some(gate), None)
}

fn record_static_fp8_quant(name: &str, inputs: &[Tensor], gate: Option<Tensor>, scale: Option<f64>) -> Tensor {
    let first_info = dsl::tensor_info(inputs[0]);
    let width = inputs.iter().map(|&input| {
        let input_info = dsl::tensor_info(input);
        assert_eq!((&input_info.shape[0], input_info.dtype), (&first_info.shape[0], first_info.dtype), "{name}: all inputs must have the same row count and dtype");
        input_info.last_fixed_dimension().clone()
    }).reduce(|sum, width| sum + width).expect("at least one input");
    let op_description = StaticFp8QuantOpDescription {
        config: StaticFp8QuantKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_dim: width.clone(), gated: gate.is_some(), dtype: first_info.dtype },
        row_count_source: first_info.row_count_source(),
        segment_count: inputs.len(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![first_info.shape[0].clone(), Extent::Fixed(width)], dtype: DType::Fp8E4m3 };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::StaticFp8Quant { scale }, inputs.iter().copied().chain(gate).collect(), vec![output], vec![])[0]
}

/// Hadamard rotation with one row per head, then FP8 quantization by row. input is [rows, heads·head_dim]; L1's row count is rows·heads.
/// Returns (quantized [rows, heads·head_dim] fp8, per-head scale [rows, heads] fp32).
pub fn hadamard_fp8_quant(name: &str, input: Tensor, heads: Dim, head_dim: Dim) -> (Tensor, Tensor) {
    let input_info = dsl::tensor_info(input);
    assert_eq!(input_info.last_fixed_dimension().get(), heads.get() * head_dim.get(), "{name}: {} must be heads·head_dim wide", input_info.name);
    let op_description = HadamardFp8QuantOpDescription {
        config: HadamardFp8QuantKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            head_dim: head_dim.get(),
            input_dtype: input_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
        heads_per_row: heads.get(),
    };
    let quantized = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: DType::Fp8E4m3 };
    let scale = NewOutput { name: format!("{name}.scale"), shape: vec![input_info.shape[0].clone(), Extent::Fixed(heads)], dtype: DType::Fp32 };
    let math = OpMath::HadamardFp8Quant { quant: INDEX_FP8_QUANT, weight_scale: None };
    let outputs = dsl::record_op_with_math(name, Box::new(op_description), math, vec![input], vec![quantized, scale], vec![]);
    (outputs[0], outputs[1])
}

struct Fp8PerTokenGroupQuantOpDescription {
    config: Fp8PerTokenGroupQuantKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for Fp8PerTokenGroupQuantOpDescription {
    fn fold_key(&self) -> String {
        format!("fp8_per_token_group_quant {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Fp8PerTokenGroupQuantSpec>(call_name, config.compute_dtype())?;
        let kernel = Fp8PerTokenGroupQuantKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFp8PerTokenGroupQuantOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltFp8PerTokenGroupQuantOp {
    name: String,
    kernel: Fp8PerTokenGroupQuantKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltFp8PerTokenGroupQuantOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, Fp8PerTokenGroupQuantKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// vLLM `quantization/utils/fp8_utils.py`: it allocates its outputs only, the scales among them ([`record_scale`]).
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_cuda").then(Vec::new)
    }
}

struct Nvfp4QuantOpDescription {
    config: Nvfp4QuantKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for Nvfp4QuantOpDescription {
    fn fold_key(&self) -> String {
        format!("nvfp4_quant {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Nvfp4QuantSpec>(call_name, config.compute_dtype())?;
        let kernel = Nvfp4QuantKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltNvfp4QuantOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltNvfp4QuantOp {
    name: String,
    kernel: Nvfp4QuantKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltNvfp4QuantOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, Nvfp4QuantKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct StaticFp8QuantOpDescription {
    config: StaticFp8QuantKernelConfig,
    row_count_source: RowCountSource,
    /// How many inputs there are; with several, the number varies and the operands have no names.
    segment_count: usize,
}

impl OpDescription for StaticFp8QuantOpDescription {
    fn fold_key(&self) -> String {
        format!("static_fp8_quant {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        match (self.segment_count, self.config.gated) {
            (1, false) => OperandNames { reads: &["input"], writes: &["output"] },
            (1, true) => OperandNames { reads: &["input", "gate"], writes: &["output"] },
            _ => OperandNames::default(),
        }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<StaticFp8QuantSpec>(call_name, config.compute_dtype())?;
        let kernel = StaticFp8QuantKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltStaticFp8QuantOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltStaticFp8QuantOp {
    name: String,
    kernel: StaticFp8QuantKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltStaticFp8QuantOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, StaticFp8QuantKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// vLLM `csrc/quantization/w8a8/fp8/common.cu`, `static_scaled_fp8_quant`: one launch on its operands.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_cuda").then(Vec::new)
    }
}

struct HadamardFp8QuantOpDescription {
    config: HadamardFp8QuantKernelConfig,
    row_count_source: RowCountSource,
    heads_per_row: u32,
}

impl OpDescription for HadamardFp8QuantOpDescription {
    fn fold_key(&self) -> String {
        format!("hadamard_fp8_quant {:?} num_rows={:?}×{}", self.config, self.row_count_source, self.heads_per_row)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input"], writes: &["output", "scale"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<HadamardFp8QuantSpec>(call_name, config.compute_dtype())?;
        let kernel = HadamardFp8QuantKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltHadamardFp8QuantOp { name, kernel, row_count_source: self.row_count_source, heads_per_row: self.heads_per_row }))
    }
}

struct BuiltHadamardFp8QuantOp {
    name: String,
    kernel: HadamardFp8QuantKernel,
    row_count_source: RowCountSource,
    heads_per_row: u32,
}

impl BuiltOp for BuiltHadamardFp8QuantOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_rows = batch.resolve_row_count(self.row_count_source) * self.heads_per_row;
        eval_atomic_op(&self.kernel, HadamardFp8QuantKernelInput { num_rows }, active, evaluator);
    }
    /// vLLM `models/glm5next/nvidia/ops/kpool_compress.py`: it allocates its outputs only.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_triton").then(Vec::new)
    }
}
