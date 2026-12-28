//! gemm → L1 `single_gemm` (forward), `gemm_dgrad` / `gemm_wgrad` (training backward), chosen by operand layout;
//! the router's gemm with fp32 output → L1 `gemm_fp32_output`.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    GemmDgradKernel, GemmDgradKernelConfig, GemmDgradKernelInput, GemmWgradKernel, GemmWgradKernelConfig, GemmWgradKernelInput,
    GemmFp32OutputKernel, GemmFp32OutputKernelConfig, GemmFp32OutputKernelInput, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput, GemmFp32AccumulateKernel, GemmFp32AccumulateKernelConfig, GemmFp32AccumulateKernelInput, GemmFp32AccumulateSpec,
};
use crate::timing::kernels::{GemmDgradSpec, GemmFp32OutputSpec, GemmWgradSpec, SingleGemmSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::{OpMath, ROUTER_GATE_LOW_LATENCY_KERNEL, ROUTER_GATE_LOW_LATENCY_MAX_ROWS};
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};

/// One GEMM operand: a tensor itself (pass the Tensor) or its transpose (`value.transposed()`).
#[derive(Clone, Copy)]
pub struct GemmOperand {
    value: Tensor,
    transposed: bool,
}

impl Tensor {
    /// Transposed as a GEMM operand. Only a mark on the argument: no launch, no allocation.
    pub fn transposed(self) -> GemmOperand {
        GemmOperand { value: self, transposed: true }
    }
}

impl From<Tensor> for GemmOperand {
    fn from(value: Tensor) -> Self {
        GemmOperand { value, transposed: false }
    }
}

impl GemmOperand {
    /// [rows, columns] as multiplied.
    fn dims(self) -> [Extent; 2] {
        let operand_info = dsl::tensor_info(self.value);
        let [rows, columns] = match operand_info.shape.as_slice() {
            [rows, columns] => [rows.clone(), columns.clone()],
            _ => panic!("{} is not 2-D", operand_info.name),
        };
        if self.transposed { [columns, rows] } else { [rows, columns] }
    }
}

/// Where the output goes.
pub enum GemmOutput {
    /// Allocates a new output: the input's dtype for 16-bit inputs; bf16 for quantized (fp8 / nvfp4) inputs (as vLLM's quantized linears
    /// do).
    New,
    /// Accumulates in place into an existing fp32 buffer (C += A·B, beta = 1). For training wgrad (TN layout).
    AccumulateInto(Tensor),
}

/// output[m, n] = left[m, k] · right[k, n]. m, n, k and the layout follow from the operands, and the layout picks the L1 kind:
///
/// - NT + `New`: input[m, k] · weight[n, k]ᵀ (torch linear forward) → `single_gemm`; m is the iteration's row count.
/// - NN + `New`: output_grad[m, n] · weight[n, k] (training linear dgrad) → `gemm_dgrad`; m is the iteration's row count.
/// - TN + `AccumulateInto(fp32 gradient buffer)`: output_gradᵀ[n, m] · input[m, k] (training linear wgrad) → `gemm_wgrad`; m is the
///   inner dimension (varies by batch); accumulates in place into the buffer (Megatron's gradient_accumulation_fusion) and returns it.
///
/// Other combinations have no L1 kind and panic. Both operands share one dtype, which is L1's dtype; the backend comes from the deployment
/// by `{kind}/{dtype}`. Each layout has its own branch because its config and Input come from different dimensions.
pub fn gemm(name: &str, left: impl Into<GemmOperand>, right: impl Into<GemmOperand>, write: GemmOutput) -> Tensor {
    let (left, right) = (left.into(), right.into());
    let [output_rows, left_inner_dimension] = left.dims();
    let [right_inner_dimension, output_columns] = right.dims();
    let left_info = dsl::tensor_info(left.value);
    let right_info = dsl::tensor_info(right.value);
    assert_eq!(left_inner_dimension, right_inner_dimension, "{name}: inner dimensions do not match: {} has shape {:?}, {} has shape {:?}",
        left_info.name, left_info.shape, right_info.name, right_info.shape);
    assert_eq!(left_info.dtype, right_info.dtype, "{name}: {} is {:?}, {} is {:?}: quantize the input first", left_info.name, left_info.dtype, right_info.name, right_info.dtype);
    let dtype = right_info.dtype;
    match (left.transposed, right.transposed, write) {
        // NT: forward linear.
        (false, true, GemmOutput::New) => {
            let op_description = GemmOpDescription {
                config: SingleGemmKernelConfig {
                    backends: Vec::new(),
                    gpu_name: dsl::gpu_name(),
                    n: output_columns.fixed().clone(),
                    k: left_inner_dimension.fixed().clone(),
                    dtype,
                },
                row_count_source: output_rows.row_count_source(),
            };
            let output = NewOutput { name: format!("{name}.output"), shape: vec![output_rows, output_columns], dtype: output_dtype(dtype) };
            dsl::record_op(name, Box::new(op_description), vec![left.value, right.value], vec![output], vec![])[0]
        }
        // NN: dgrad. L1's n is the forward linear's output width (here the inner dimension, weight's rows); k is its input width (here the
        // output columns).
        (false, false, GemmOutput::New) => {
            let op_description = GemmDgradOpDescription {
                config: GemmDgradKernelConfig {
                    backends: Vec::new(),
                    gpu_name: dsl::gpu_name(),
                    n: left_inner_dimension.fixed().clone(),
                    k: output_columns.fixed().clone(),
                    dtype,
                },
                row_count_source: output_rows.row_count_source(),
            };
            let output = NewOutput { name: format!("{name}.output"), shape: vec![output_rows, output_columns], dtype: output_dtype(dtype) };
            dsl::record_op(name, Box::new(op_description), vec![left.value, right.value], vec![output], vec![])[0]
        }
        // TN: wgrad. L1's n and k are weight's shape (here the output rows and columns); m is the inner dimension (tokens).
        (true, false, GemmOutput::AccumulateInto(gradient_buffer)) => {
            let buffer_info = dsl::tensor_info(gradient_buffer);
            dsl::expect_shape(name, gradient_buffer, &[output_rows.clone(), output_columns.clone()]);
            assert_eq!(buffer_info.dtype, DType::Fp32, "{name}: gradient buffer {} should be fp32", buffer_info.name);
            let op_description = GemmWgradOpDescription {
                config: GemmWgradKernelConfig {
                    backends: Vec::new(),
                    gpu_name: dsl::gpu_name(),
                    n: output_rows.fixed().clone(),
                    k: output_columns.fixed().clone(),
                    dtype,
                },
                row_count_source: left_inner_dimension.row_count_source(),
            };
            // Reads both operands and the buffer's old value (beta = 1); writes the buffer in place.
            dsl::record_op(name, Box::new(op_description), vec![left.value, right.value, gradient_buffer], vec![], vec![gradient_buffer]);
            gradient_buffer
        }
        (left_transposed, right_transposed, _) => panic!("{name}: no L1 kind for layout {}{} with this output mode",
            if left_transposed { 'T' } else { 'N' }, if right_transposed { 'T' } else { 'N' }),
    }
}

/// Training linear wgrad into a new full fp32 gradient (beta = 0) → L1 `gemm_wgrad`: weight_grad[n, k] = output_grad[m, n]ᵀ · input[m, k].
/// Under FSDP only the parameter's shard is resident; the full gradient is a temporary, later reduce-scattered into the shard's gradient
/// buffer (Megatron instead accumulates into a resident main_grad, [`GemmOutput::AccumulateInto`]; here there is no resident full buffer).
/// m is the inner dimension (the iteration's rows).
pub fn gemm_wgrad_new_gradient(name: &str, output_grad: Tensor, input: Tensor) -> Tensor {
    let gradient_info = dsl::tensor_info(output_grad);
    let input_info = dsl::tensor_info(input);
    let ([gradient_rows, output_columns], [input_rows, input_columns]) = (match gradient_info.shape.as_slice() {
        [rows, columns] => [rows.clone(), columns.clone()],
        _ => panic!("{name}: {} is not 2-D", gradient_info.name),
    }, match input_info.shape.as_slice() {
        [rows, columns] => [rows.clone(), columns.clone()],
        _ => panic!("{name}: {} is not 2-D", input_info.name),
    });
    assert_eq!(gradient_rows, input_rows, "{name}: output gradient and input have different row counts");
    assert_eq!(gradient_info.dtype, input_info.dtype, "{name}: the operands have different dtypes");
    let op_description = GemmWgradOpDescription {
        config: GemmWgradKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: output_columns.fixed().clone(),
            k: input_columns.fixed().clone(),
            dtype: input_info.dtype,
        },
        row_count_source: gradient_rows.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![output_columns, input_columns], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![output_grad, input], vec![output], vec![])[0]
}

fn output_dtype(operand: DType) -> DType {
    match operand {
        DType::Bf16 | DType::Fp16 | DType::Fp32 => operand,
        _ => DType::Bf16,
    }
}

/// The router's gemm: bf16 input, fp32 output (logits) → L1 `gemm_fp32_output`. input[m, k] · weight[n, k]ᵀ.
pub fn gemm_fp32_output(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    record_gemm_fp32_output(name, input, weight, None)
}

fn record_gemm_fp32_output(name: &str, input: Tensor, weight: Tensor, math: Option<OpMath>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let weight_info = dsl::tensor_info(weight);
    let inner_dimension = input_info.last_fixed_dimension().clone();
    assert_eq!(weight_info.shape[1].fixed(), &inner_dimension, "{name}: inner dimensions do not match");
    let output_columns = weight_info.shape[0].clone();
    let op_description = GemmFp32OutputOpDescription {
        config: GemmFp32OutputKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: output_columns.fixed().clone(),
            k: inner_dimension,
            input_dtype: input_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![input_info.shape[0].clone(), output_columns], dtype: DType::Fp32 };
    match math {
        Some(math) => dsl::record_op_with_math(name, Box::new(op_description), math, vec![input, weight], vec![output], vec![])[0],
        None => dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output], vec![])[0],
    }
}

/// vLLM's MoE router gate (`GateLinear`). Priced as [`gemm_fp32_output`]; the recording also notes the engine's kernel switch at few rows.
pub fn router_gate(name: &str, hidden: Tensor, weight: Tensor) -> Tensor {
    let math = OpMath::RouterGate { low_latency_max_rows: ROUTER_GATE_LOW_LATENCY_MAX_ROWS, low_latency_kernel: ROUTER_GATE_LOW_LATENCY_KERNEL };
    record_gemm_fp32_output(name, hidden, weight, Some(math))
}

struct GemmFp32OutputOpDescription {
    config: GemmFp32OutputKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for GemmFp32OutputOpDescription {
    fn fold_key(&self) -> String {
        format!("gemm_fp32_output {:?} m={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "weight"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GemmFp32OutputSpec>(call_name, config.compute_dtype())?;
        let kernel = GemmFp32OutputKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGemmFp32OutputOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGemmFp32OutputOp {
    name: String,
    kernel: GemmFp32OutputKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGemmFp32OutputOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GemmFp32OutputKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// No memory beside the operands, measured on a B200 with vLLM 5629b2614 (Slurm job 33484, 512, 768 and 1024 rows): 0 bytes above
    /// the output in torch's allocator, no change outside it at the driver's 2 MiB steps. cuBLAS
    /// itself takes 71,303,168 bytes once per process, at its first call.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "torch_cublas").then(Vec::new)
    }
}

/// GEMM whose output accumulates into an existing fp32 tensor (`accumulated += input @ weight`) → `gemm_fp32_accumulate`.
/// input: [rows, k], weight: [n, k], accumulated: [rows, n], written in place.
pub fn gemm_fp32_accumulate(name: &str, input: Tensor, weight: Tensor, accumulated: Tensor) {
    let (input_info, weight_info) = (dsl::tensor_info(input), dsl::tensor_info(weight));
    let (n, k) = (weight_info.shape[0].fixed().clone(), input_info.last_fixed_dimension().clone());
    assert_eq!(weight_info.shape[1].fixed(), &k, "{name}: inner dimensions do not match");
    assert_eq!((accumulated.last_dim().get(), accumulated.dtype()), (n.get(), DType::Fp32), "{name}: the accumulated tensor should be [rows, n] fp32");
    let op_description = GemmFp32AccumulateOpDescription {
        config: GemmFp32AccumulateKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), n, k, input_dtype: input_info.dtype },
        row_count_source: input_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![input, weight, accumulated], vec![], vec![accumulated]);
}

struct GemmFp32AccumulateOpDescription {
    config: GemmFp32AccumulateKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for GemmFp32AccumulateOpDescription {
    fn fold_key(&self) -> String {
        format!("gemm_fp32_accumulate {:?} m={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GemmFp32AccumulateSpec>(call_name, config.compute_dtype())?;
        let kernel = GemmFp32AccumulateKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGemmFp32AccumulateOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGemmFp32AccumulateOp {
    name: String,
    kernel: GemmFp32AccumulateKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGemmFp32AccumulateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GemmFp32AccumulateKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// A gemm's output width: the right operand's n. Components use it to declare the parts of a packed output.
pub fn gemm_output_width(weight: Tensor) -> Dim {
    dsl::tensor_info(weight).shape[0].fixed().clone()
}

struct GemmOpDescription {
    config: SingleGemmKernelConfig,
    /// m: the iteration's row count.
    row_count_source: RowCountSource,
}

impl OpDescription for GemmOpDescription {
    fn fold_key(&self) -> String {
        format!("single_gemm {:?} m={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "weight"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SingleGemmSpec>(call_name, config.compute_dtype())?;
        let kernel = SingleGemmKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGemmOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGemmOp {
    name: String,
    kernel: SingleGemmKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGemmOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, SingleGemmKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// No memory beside the operands, measured on a B200 with vLLM 5629b2614 (Slurm job 33484, 512, 768 and 1024 rows): 0 bytes above
    /// the output in torch's allocator, no change outside it at the driver's 2 MiB steps. DeepGEMM
    /// has no allocator of its own to hide any: its library (`third_party/deep_gemm/_C_extension.abi3.so`) names no CUDA allocation call.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        matches!(query.backend, "torch_linear_vllm" | "deepgemm").then(Vec::new)
    }
}

struct GemmDgradOpDescription {
    config: GemmDgradKernelConfig,
    /// m: the iteration's row count.
    row_count_source: RowCountSource,
}

impl OpDescription for GemmDgradOpDescription {
    fn fold_key(&self) -> String {
        format!("gemm_dgrad {:?} m={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GemmDgradSpec>(call_name, config.compute_dtype())?;
        let kernel = GemmDgradKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGemmDgradOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGemmDgradOp {
    name: String,
    kernel: GemmDgradKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGemmDgradOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GemmDgradKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct GemmWgradOpDescription {
    config: GemmWgradKernelConfig,
    /// m: the inner dimension (tokens), which varies by iteration.
    row_count_source: RowCountSource,
}

impl OpDescription for GemmWgradOpDescription {
    fn fold_key(&self) -> String {
        format!("gemm_wgrad {:?} m={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GemmWgradSpec>(call_name, config.compute_dtype())?;
        let kernel = GemmWgradKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGemmWgradOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGemmWgradOp {
    name: String,
    kernel: GemmWgradKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGemmWgradOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GemmWgradKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// A linear whose kernel quantizes the activation itself: bf16 input [m, k], quantized weight [n, k] (e.g. MXFP8), activation quantized in
/// the same launch, bf16 output → L1 `single_gemm` with the weight's format as dtype. For linears with a separate quantize launch use
/// [`gemm`] instead.
pub fn gemm_quantizing_input(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let weight_info = dsl::tensor_info(weight);
    assert_eq!(weight_info.shape[1].fixed(), input_info.last_fixed_dimension(), "{name}: inner dimensions do not match");
    assert_ne!(input_info.dtype, weight_info.dtype, "{name}: both operands have the same dtype, use gemm");
    let op_description = GemmOpDescription {
        config: SingleGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: weight_info.shape[0].fixed().clone(),
            k: weight_info.shape[1].fixed().clone(),
            dtype: weight_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![input_info.shape[0].clone(), weight_info.shape[0].clone()], dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output], vec![])[0]
}
