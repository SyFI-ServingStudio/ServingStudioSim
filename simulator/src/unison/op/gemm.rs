//! gemm → L1 `single_gemm`（forward）、`gemm_dgrad` / `gemm_wgrad`（训练 backward），按操作数布局分派；
//! router 的 fp32 输出 gemm → L1 `gemm_fp32_output`。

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

/// GEMM 的一个操作数：张量本身（直接传 Tensor），或它的转置（`value.transposed()`）。
#[derive(Clone, Copy)]
pub struct GemmOperand {
    value: Tensor,
    transposed: bool,
}

impl Tensor {
    /// 作为 GEMM 操作数时取转置。只是参数上的标记，不发射 kernel、不分配。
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
    /// 参与乘法时的 [行, 列]。
    fn dims(self) -> [Extent; 2] {
        let operand_info = dsl::tensor_info(self.value);
        let [rows, columns] = match operand_info.shape.as_slice() {
            [rows, columns] => [rows.clone(), columns.clone()],
            _ => panic!("{} 不是二维", operand_info.name),
        };
        if self.transposed { [columns, rows] } else { [rows, columns] }
    }
}

/// 输出写到哪里。
pub enum GemmOutput {
    /// 新分配一块输出：16 位输入时与输入同 dtype；量化（fp8 / nvfp4）输入时是 bf16（vLLM 量化 linear 输出 bf16）。
    New,
    /// 原地累加进已有的 fp32 缓冲（C += A·B，beta = 1）。训练的 wgrad（TN 布局）用。
    AccumulateInto(Tensor),
}

/// output[m, n] = left[m, k] · right[k, n]。m、n、k 和布局由操作数推出，按布局分派到不同的 L1 kind：
///
/// - NT + `New`：input[m, k] · weight[n, k]ᵀ（torch linear 的 forward）→ `single_gemm`，m 是每迭代的行数。
/// - NN + `New`：output_grad[m, n] · weight[n, k]（训练 linear 的 dgrad）→ `gemm_dgrad`，m 是每迭代的行数。
/// - TN + `AccumulateInto(fp32 梯度缓冲)`：output_gradᵀ[n, m] · input[m, k]（训练 linear 的 wgrad）→ `gemm_wgrad`，
///   m 是内维（随批次变），结果原地累加进缓冲（Megatron 的 gradient_accumulation_fusion），返回缓冲本身。
///
/// 其他组合没有对应的 L1 kind，panic。两个操作数 dtype 相同，它就是 L1 的 dtype；backend 按
/// `{kind}/{dtype}` 取部署的设定。每种布局写一个显式分支：它们的 config 和 Input 来自不同的维度。
pub fn gemm(name: &str, left: impl Into<GemmOperand>, right: impl Into<GemmOperand>, write: GemmOutput) -> Tensor {
    let (left, right) = (left.into(), right.into());
    let [output_rows, left_inner_dimension] = left.dims();
    let [right_inner_dimension, output_columns] = right.dims();
    let left_info = dsl::tensor_info(left.value);
    let right_info = dsl::tensor_info(right.value);
    assert_eq!(left_inner_dimension, right_inner_dimension, "{name}: 内维不匹配：{} 的 shape 是 {:?}，{} 的 shape 是 {:?}",
        left_info.name, left_info.shape, right_info.name, right_info.shape);
    assert_eq!(left_info.dtype, right_info.dtype, "{name}: {} 是 {:?}，{} 是 {:?}：先量化输入", left_info.name, left_info.dtype, right_info.name, right_info.dtype);
    let dtype = right_info.dtype;
    match (left.transposed, right.transposed, write) {
        // NT：forward linear。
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
        // NN：dgrad。L1 的 n 是 forward linear 的输出宽度（这里的内维，weight 的行数），k 是 forward 的输入宽度（这里的输出列）。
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
        // TN：wgrad。L1 的 n、k 是 weight 的 shape（这里的输出行、列），m 是内维（token 数）。
        (true, false, GemmOutput::AccumulateInto(gradient_buffer)) => {
            let buffer_info = dsl::tensor_info(gradient_buffer);
            dsl::expect_shape(name, gradient_buffer, &[output_rows.clone(), output_columns.clone()]);
            assert_eq!(buffer_info.dtype, DType::Fp32, "{name}: 梯度缓冲 {} 应是 fp32", buffer_info.name);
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
            // 读两个操作数和缓冲原来的值（beta = 1），原地写缓冲。
            dsl::record_op(name, Box::new(op_description), vec![left.value, right.value, gradient_buffer], vec![], vec![gradient_buffer]);
            gradient_buffer
        }
        (left_transposed, right_transposed, _) => panic!("{name}: 布局 {}{} 和这种输出写法没有对应的 L1 kind",
            if left_transposed { 'T' } else { 'N' }, if right_transposed { 'T' } else { 'N' }),
    }
}

/// 训练 linear 的 wgrad，写进新分配的 fp32 完整梯度（beta = 0）→ L1 `gemm_wgrad`：weight_grad[n, k] = output_grad[m, n]ᵀ · input[m, k]。
/// FSDP 下参数常驻的是分片，完整梯度是一个临时张量，之后 reduce-scatter 进分片的梯度缓冲（[`GemmOutput::AccumulateInto`]
/// 是 Megatron 原地累加进常驻 main_grad 的写法，这里没有常驻的完整缓冲可累加）。m 是内维（每迭代的行数）。
pub fn gemm_wgrad_new_gradient(name: &str, output_grad: Tensor, input: Tensor) -> Tensor {
    let gradient_info = dsl::tensor_info(output_grad);
    let input_info = dsl::tensor_info(input);
    let ([gradient_rows, output_columns], [input_rows, input_columns]) = (match gradient_info.shape.as_slice() {
        [rows, columns] => [rows.clone(), columns.clone()],
        _ => panic!("{name}: {} 不是二维", gradient_info.name),
    }, match input_info.shape.as_slice() {
        [rows, columns] => [rows.clone(), columns.clone()],
        _ => panic!("{name}: {} 不是二维", input_info.name),
    });
    assert_eq!(gradient_rows, input_rows, "{name}: 输出梯度和输入的行数不同");
    assert_eq!(gradient_info.dtype, input_info.dtype, "{name}: 两个操作数 dtype 不同");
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

/// router 的 gemm：bf16 输入、fp32 输出（logits）→ L1 `gemm_fp32_output`。input[m, k] · weight[n, k]ᵀ。
pub fn gemm_fp32_output(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    record_gemm_fp32_output(name, input, weight, None)
}

fn record_gemm_fp32_output(name: &str, input: Tensor, weight: Tensor, math: Option<OpMath>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let weight_info = dsl::tensor_info(weight);
    let inner_dimension = input_info.last_fixed_dimension().clone();
    assert_eq!(weight_info.shape[1].fixed(), &inner_dimension, "{name}: 内维不匹配");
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

/// vLLM 的 MoE router gate（`GateLinear`）。计价同 [`gemm_fp32_output`]；录制里另写明引擎在行数很少时换 kernel。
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

/// 输出累加到已有的 fp32 张量上的 GEMM（`accumulated += input @ weight`）→ `gemm_fp32_accumulate`。
/// input: [rows, k]，weight: [n, k]，accumulated: [rows, n]，原地写。
pub fn gemm_fp32_accumulate(name: &str, input: Tensor, weight: Tensor, accumulated: Tensor) {
    let (input_info, weight_info) = (dsl::tensor_info(input), dsl::tensor_info(weight));
    let (n, k) = (weight_info.shape[0].fixed().clone(), input_info.last_fixed_dimension().clone());
    assert_eq!(weight_info.shape[1].fixed(), &k, "{name}: 内维不匹配");
    assert_eq!((accumulated.last_dim().get(), accumulated.dtype()), (n.get(), DType::Fp32), "{name}: 累加的张量应为 [rows, n] fp32");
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

/// 一个 gemm 的宽度：右操作数的 n。给组件声明打包输出的各段用。
pub fn gemm_output_width(weight: Tensor) -> Dim {
    dsl::tensor_info(weight).shape[0].fixed().clone()
}

struct GemmOpDescription {
    config: SingleGemmKernelConfig,
    /// m：每迭代的行数。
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
    /// m：每迭代的行数。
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
    /// m：内维（token 数），每迭代变化。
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

/// kernel 自己量化激活的 linear：bf16 输入 [m, k]，weight [n, k] 是量化格式（例如 MXFP8），激活在同一次发射里量化，
/// 输出 bf16 → L1 `single_gemm`，dtype 是 weight 的格式。激活另外发射量化 kernel 的 linear 用 [`gemm`]。
pub fn gemm_quantizing_input(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let weight_info = dsl::tensor_info(weight);
    assert_eq!(weight_info.shape[1].fixed(), input_info.last_fixed_dimension(), "{name}: 内维不匹配");
    assert_ne!(input_info.dtype, weight_info.dtype, "{name}: 两边 dtype 相同，用 gemm");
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
