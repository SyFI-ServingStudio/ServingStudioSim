//! gemm → L1 `single_gemm` (forward), `gemm_dgrad` / `gemm_wgrad` (training backward), chosen by operand layout;
//! the router's gemm with fp32 output → L1 `gemm_fp32_output`.

use kernel::bridge::DType;
use kernel::kernels::{
    GemmDgradKernelConfig, GemmDgradKernelInput, GemmWgradKernelConfig, GemmWgradKernelInput, GemmFp32OutputKernelConfig, GemmFp32OutputKernelInput, SingleGemmKernelConfig,
    SingleGemmKernelInput, GemmFp32AccumulateKernelConfig, GemmFp32AccumulateKernelInput, GemmFp32AccumulateSpec,
};
use kernel::kernels::{GemmDgradSpec, GemmFp32OutputSpec, GemmWgradSpec, SingleGemmSpec};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, GemmOperand, NewOutput, Tensor};
use language::math::{OpMath, ROUTER_GATE_LOW_LATENCY_KERNEL, ROUTER_GATE_LOW_LATENCY_MAX_ROWS};
use language::workspace::{Workspace, WorkspaceQuery};
use crate::{OperandNames, SingleKernelOp};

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
            let op_description = Gemm {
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
            let op_description = GemmDgrad {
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
            let op_description = GemmWgrad {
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
    let op_description = GemmWgrad {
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
    let op_description = GemmFp32Output {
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

#[derive(Clone, Debug)]
struct GemmFp32Output {
    config: GemmFp32OutputKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GemmFp32Output {
    type Spec = GemmFp32OutputSpec;

    fn config(&self) -> &GemmFp32OutputKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GemmFp32OutputKernelInput {
        GemmFp32OutputKernelInput { m: batch.resolve_row_count(self.row_count_source) }
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "weight"], writes: &["output"] }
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
    let op_description = GemmFp32Accumulate {
        config: GemmFp32AccumulateKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), n, k, input_dtype: input_info.dtype },
        row_count_source: input_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![input, weight, accumulated], vec![], vec![accumulated]);
}

#[derive(Clone, Debug)]
struct GemmFp32Accumulate {
    config: GemmFp32AccumulateKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GemmFp32Accumulate {
    type Spec = GemmFp32AccumulateSpec;

    fn config(&self) -> &GemmFp32AccumulateKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GemmFp32AccumulateKernelInput {
        GemmFp32AccumulateKernelInput { m: batch.resolve_row_count(self.row_count_source) }
    }
}

#[derive(Clone, Debug)]
struct Gemm {
    config: SingleGemmKernelConfig,
    /// m: the iteration's row count.
    row_count_source: RowCountSource,
}

impl SingleKernelOp for Gemm {
    type Spec = SingleGemmSpec;

    fn config(&self) -> &SingleGemmKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> SingleGemmKernelInput {
        SingleGemmKernelInput { m: batch.resolve_row_count(self.row_count_source) }
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "weight"], writes: &["output"] }
    }
    /// No memory beside the operands, measured on a B200 with vLLM 5629b2614 (Slurm job 33484, 512, 768 and 1024 rows): 0 bytes above
    /// the output in torch's allocator, no change outside it at the driver's 2 MiB steps. DeepGEMM
    /// has no allocator of its own to hide any: its library (`third_party/deep_gemm/_C_extension.abi3.so`) names no CUDA allocation call.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        matches!(query.backend, "torch_linear_vllm" | "deepgemm").then(Vec::new)
    }
}

#[derive(Clone, Debug)]
struct GemmDgrad {
    config: GemmDgradKernelConfig,
    /// m: the iteration's row count.
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GemmDgrad {
    type Spec = GemmDgradSpec;

    fn config(&self) -> &GemmDgradKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GemmDgradKernelInput {
        GemmDgradKernelInput { m: batch.resolve_row_count(self.row_count_source) }
    }
}

#[derive(Clone, Debug)]
struct GemmWgrad {
    config: GemmWgradKernelConfig,
    /// m: the inner dimension (tokens), which varies by iteration.
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GemmWgrad {
    type Spec = GemmWgradSpec;

    fn config(&self) -> &GemmWgradKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GemmWgradKernelInput {
        GemmWgradKernelInput { m: batch.resolve_row_count(self.row_count_source) }
    }
}

/// A linear whose kernel takes the bf16 activation [m, k] and a quantized weight [n, k], bf16 output → L1 `single_gemm` with the
/// weight's format as dtype. The kernel quantizes the activation in the same launch (MXFP8) or unpacks the weight to bf16 (NVFP4 on a
/// GPU without its arithmetic); the backend says which. For linears with a separate quantize launch use [`gemm`] instead.
pub fn gemm_with_quantized_weight(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let weight_info = dsl::tensor_info(weight);
    assert_eq!(weight_info.shape[1].fixed(), input_info.last_fixed_dimension(), "{name}: inner dimensions do not match");
    assert_ne!(input_info.dtype, weight_info.dtype, "{name}: both operands have the same dtype, use gemm");
    let op_description = Gemm {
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
