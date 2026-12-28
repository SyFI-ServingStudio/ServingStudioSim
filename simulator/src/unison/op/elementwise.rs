//! 按字节计价的逐行 kernel → L1 `elementwise`：embedding 查表、SwiGLU、通用的逐行 glue、请求状态搬运；
//! 训练里没有专门 L1 kind 的访存型 kernel（rope backward、embedding backward、cross entropy）。
//!
//! 每个签名各写各的：它们的建模（每行读多少、写多少字节）不同，写在签名里显式可读。

use crate::unison::op::compound::deepseek_v41_indexer::byte_rate_placeholder_shape;
use crate::timing::bridge::DType;
use crate::timing::kernels::{ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput};
use crate::timing::kernels::ElementwiseSpec;
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::{OpMath, GATHER_STATE_KERNEL, SCATTER_STATE_KERNEL};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// embedding 查表：每个 token 读 table 的一行、写一行。按 elementwise 的字节占位计价
/// （读 hidden·bytes、写 hidden·bytes），与现有 arch 的 embedding placeholder 相同。
pub fn embedding(name: &str, token_ids: Tensor, table: Tensor) -> Tensor {
    let table_info: dsl::TensorInfo = dsl::tensor_info(table);
    let hidden = table_info.last_fixed_dimension().clone();
    let bytes = Dim::param("bytes", table_info.dtype.size_bytes());
    let row_count_source = dsl::tensor_info(token_ids).row_count_source();
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: hidden.clone() * bytes.clone(),
            output_bytes_per_token: hidden.clone() * bytes,
        },
        row_count_source,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(row_count_source), Extent::Fixed(hidden)], dtype: table_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![token_ids, table], vec![output], vec![])[0].approximated(dsl::PRICED_BY_BYTES)
}

/// 同 [`embedding`]，另外计入读 token id 的字节：token_ids 是 [rows, id 宽]，每行读 id 和 table 的一行、写一行。
pub fn embedding_with_token_ids(name: &str, token_ids: Tensor, table: Tensor) -> Tensor {
    let (id_info, table_info) = (dsl::tensor_info(token_ids), dsl::tensor_info(table));
    let hidden = table_info.last_fixed_dimension().clone();
    let row_bytes = hidden.clone() * table_info.dtype.size_bytes();
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: id_info.last_fixed_dimension().clone() * id_info.dtype.size_bytes() + row_bytes.clone(),
            output_bytes_per_token: row_bytes,
        },
        row_count_source: id_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![id_info.shape[0].clone(), Extent::Fixed(hidden)], dtype: table_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![token_ids, table], vec![output], vec![])[0].approximated(dsl::PRICED_BY_BYTES)
}

/// 同 [`elementwise`]，但总字节数折成固定 (读, 写) 字节一份的若干份来计价：L1 没有测每行这么宽的 config 时，用一个测过的
/// 份大小代替，份数 = 总字节数 / 份大小，向上取整。
pub fn elementwise_in_units(name: &str, reads: &[Tensor], output_row: Vec<Dim>, output_dtype: DType, unit_bytes: (u32, u32)) -> Tensor {
    let rows = dsl::tensor_info(reads[0]).shape[0].clone();
    let read_bytes: u64 = reads.iter()
        .map(|&read| {
            let read_info = dsl::tensor_info(read);
            assert_eq!(read_info.shape[0], rows, "{name}: 读的张量行数不同");
            u64::from(row_elements(read_info.shape[1..].iter().map(|extent| extent.fixed().clone())).get()) * u64::from(read_info.dtype.size_bytes())
        })
        .sum();
    let written_bytes = u64::from(row_elements(output_row.iter().cloned()).get()) * u64::from(output_dtype.size_bytes());
    let op_description = ElementwiseInUnitsOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: Dim::lit(unit_bytes.0),
            output_bytes_per_token: Dim::lit(unit_bytes.1),
        },
        row_count_source: rows.row_count_source(),
        bytes_per_row: read_bytes + written_bytes,
        bytes_per_unit: u64::from(unit_bytes.0) + u64::from(unit_bytes.1),
    };
    let mut shape = vec![rows];
    shape.extend(output_row.into_iter().map(Extent::Fixed));
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), vec![NewOutput { name: format!("{name}.output"), shape, dtype: output_dtype }], vec![])[0]
}
struct ElementwiseInUnitsOpDescription {
    config: ElementwiseKernelConfig,
    row_count_source: RowCountSource,
    bytes_per_row: u64,
    bytes_per_unit: u64,
}

impl OpDescription for ElementwiseInUnitsOpDescription {
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
    fn fold_key(&self) -> String {
        format!("elementwise in_units {:?} row_count_source={:?} bytes_per_row={:?} bytes_per_unit={:?}", self.config, self.row_count_source, self.bytes_per_row, self.bytes_per_unit)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, config.compute_dtype())?;
        let kernel = ElementwiseKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltElementwiseInUnitsOp { name, kernel, row_count_source: self.row_count_source, bytes_per_row: self.bytes_per_row, bytes_per_unit: self.bytes_per_unit }))
    }
}

struct BuiltElementwiseInUnitsOp {
    name: String,
    kernel: ElementwiseKernel,
    row_count_source: RowCountSource,
    bytes_per_row: u64,
    bytes_per_unit: u64,
}

impl BuiltOp for BuiltElementwiseInUnitsOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let units = (u64::from(batch.resolve_row_count(self.row_count_source)) * self.bytes_per_row).div_ceil(self.bytes_per_unit);
        eval_atomic_op(&self.kernel, ElementwiseKernelInput { num_tokens: u32::try_from(units).unwrap_or(u32::MAX) }, active, evaluator);
    }
}

/// 每行从很宽的输入归约出很小的输出（argmax）：总字节数不变，读写各按一半计价。L1 的 `elementwise` 每个输出字节
/// 一条 lane，照实写窄输出量到的是循环延迟，不是带宽（见 `byte_rate_placeholder_shape`）。
pub fn row_reduction(name: &str, input: Tensor, output_width: Dim, output_dtype: DType) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let (input_bytes, output_bytes) = byte_rate_placeholder_shape(
        input_info.last_fixed_dimension().get() * input_info.dtype.size_bytes(), output_width.get() * output_dtype.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: Dim::lit(input_bytes),
            output_bytes_per_token: Dim::lit(output_bytes),
        },
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![input_info.shape[0].clone(), Extent::Fixed(output_width)], dtype: output_dtype };
    dsl::record_op(name, Box::new(op_description), vec![input], vec![output], vec![])[0]
}

/// SwiGLU：gate_up 是 [rows, 2·intermediate] 的打包输入，输出 [rows, intermediate]。
/// 每 token 读 2·intermediate·bytes、写 intermediate·bytes。
pub fn swiglu(name: &str, gate_up: Tensor, intermediate: Dim) -> Tensor {
    let gate_up_info = dsl::tensor_info(gate_up);
    assert_eq!(gate_up_info.last_fixed_dimension().get(), 2 * intermediate.get(), "{name}: {} 的宽度应为 2·intermediate", gate_up_info.name);
    let bytes = Dim::param("bytes", gate_up_info.dtype.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: 2 * intermediate.clone() * bytes.clone(),
            output_bytes_per_token: intermediate.clone() * bytes,
        },
        row_count_source: gate_up_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(gate_up_info.row_count_source()), Extent::Fixed(intermediate)], dtype: gate_up_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![gate_up], vec![output], vec![])[0].approximated(dsl::PRICED_BY_BYTES)
}

/// 逐行 glue（cast、mean、加和、sigmoid 这类没有专门 L1 kind 的小 kernel）：每行读 reads 各自的一行、写一行
/// output_row 形状的 output_dtype。字节数从 shape 推出（一行 = 第一维之外的全部元素）。reads 的行数必须相同。
pub fn elementwise(name: &str, reads: &[Tensor], output_row: Vec<Dim>, output_dtype: DType) -> Tensor {
    let (op_description, output) = describe_elementwise(name, reads, output_row, output_dtype);
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), vec![output], vec![])[0]
}

/// [`elementwise`] 的计价，另外写明它算的是什么。
fn elementwise_with_math(name: &str, math: OpMath, reads: &[Tensor], output_row: Vec<Dim>, output_dtype: DType) -> Tensor {
    let (op_description, output) = describe_elementwise(name, reads, output_row, output_dtype);
    dsl::record_op_with_math(name, Box::new(op_description), math, reads.to_vec(), vec![output], vec![])[0]
}

fn describe_elementwise(name: &str, reads: &[Tensor], output_row: Vec<Dim>, output_dtype: DType) -> (ElementwiseOpDescription, NewOutput) {
    let first_input_info = dsl::tensor_info(reads[0]);
    let mut input_bytes: Option<Dim> = None;
    for &read in reads {
        let read_info = dsl::tensor_info(read);
        assert_eq!(read_info.shape[0], first_input_info.shape[0], "{name}: {} 和 {} 的行数不同", first_input_info.name, read_info.name);
        let row_bytes = row_elements(read_info.shape[1..].iter().map(|extent| extent.fixed().clone())) * read_info.dtype.size_bytes();
        input_bytes = Some(match input_bytes { None => row_bytes, Some(sum) => sum + row_bytes });
    }
    let output_bytes = row_elements(output_row.iter().cloned()) * output_dtype.size_bytes();
    let mut output_shape = vec![first_input_info.shape[0].clone()];
    output_shape.extend(output_row.into_iter().map(Extent::Fixed));
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: input_bytes.expect("elementwise 至少读一个张量"),
            output_bytes_per_token: output_bytes,
        },
        row_count_source: first_input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: output_shape, dtype: output_dtype };
    (op_description, output)
}

/// 逐元素相加：形状和 dtype 相同的两个张量，结果 [rows, …] 同 dtype。按 [`elementwise`] 的字节计价。
pub fn add(name: &str, left: Tensor, right: Tensor) -> Tensor {
    dsl::expect_shape(name, right, &left.shape());
    assert_eq!(left.dtype(), right.dtype(), "{name}: 两个加数的 dtype 不同");
    let row = left.shape()[1..].iter().map(|extent| extent.fixed().clone()).collect();
    elementwise_with_math(name, OpMath::Add, &[left, right], row, left.dtype())
}

/// 残差流展开：[rows, hidden] 复制成 [rows, copies, hidden]（mHC 每行 copies 路流）。按 [`elementwise`] 的字节计价。
pub fn copy_streams(name: &str, input: Tensor, copies: Dim) -> Tensor {
    let row = std::iter::once(copies.clone()).chain(input.shape()[1..].iter().map(|extent| extent.fixed().clone())).collect();
    elementwise_with_math(name, OpMath::CopyStreams { copies: copies.get() }, &[input], row, input.dtype())
}

/// 残差流收缩：[rows, count, hidden] 沿第二维取平均成 [rows, hidden]。按 [`elementwise`] 的字节计价。
pub fn mean_of_streams(name: &str, streams: Tensor) -> Tensor {
    let shape = streams.shape();
    let row = shape[2..].iter().map(|extent| extent.fixed().clone()).collect();
    elementwise_with_math(name, OpMath::MeanOfStreams { count: shape[1].fixed().get() }, &[streams], row, streams.dtype())
}

/// 带截断的 SwiGLU（vLLM `SiluAndMulWithClamp`）：silu(clamp(gate, max = limit)) · clamp(up, −limit, limit)，limit 是模型 config 的 `swiglu_limit`（None：还没接进来），不影响计价。
/// gate_up 是 [rows, 2·intermediate] 的打包输入（前一半是 gate），输出 [rows, intermediate]。按 [`elementwise`] 的字节计价。
pub fn clamped_swiglu_by_bytes(name: &str, gate_up: Tensor, intermediate: Dim, limit: Option<f64>) -> Tensor {
    assert_eq!(gate_up.last_dim().get(), 2 * intermediate.get(), "{name}: 输入宽度应为 2·intermediate");
    elementwise_with_math(name, OpMath::ClampedSwiglu { limit }, &[gate_up], vec![intermediate], gate_up.dtype())
}

fn row_elements(dims: impl Iterator<Item = Dim>) -> Dim {
    dims.reduce(|product, dim| product * dim).expect("一行至少有一维")
}

/// [`copy_request_state`] 从状态池取出来，还是写回去；计价相同。
#[derive(Clone, Copy, Debug)]
pub enum StateCopy {
    Gather,
    Scatter,
}

/// 搬运这一迭代每个请求的状态（例如 chunk kernel 前后 gather / scatter KDA 递推状态）：按 unit_bytes 一段计价，
/// 每段读 unit_bytes、写 unit_bytes，段数 = 请求数 × 每请求状态字节 / unit_bytes。原地读写 state。
pub fn copy_request_state(name: &str, state: Tensor, direction: StateCopy, unit_bytes: u32) -> Tensor {
    let bytes_per_request = dsl::bytes_per_request(state);
    assert_eq!(bytes_per_request % u64::from(unit_bytes), 0, "{name}: 每请求状态 {bytes_per_request} 字节不是 {unit_bytes} 的整数倍");
    let op_description = CopyRequestStateOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: Dim::lit(unit_bytes),
            output_bytes_per_token: Dim::lit(unit_bytes),
        },
        units_per_request: (bytes_per_request / u64::from(unit_bytes)) as u32,
    };
    let math = match direction {
        StateCopy::Gather => OpMath::GatherRequestState { new_request_state: 0.0, kernel: GATHER_STATE_KERNEL },
        StateCopy::Scatter => OpMath::ScatterRequestState { kernel: SCATTER_STATE_KERNEL },
    };
    dsl::record_op_with_math(name, Box::new(op_description), math, vec![state], vec![], vec![state]);
    state
}

/// 训练的 rope backward：对打包梯度里的 rotated_parts 各段原地做反向旋转（Transformer Engine 的 fused rope 原地写）。
/// 每行读、写这些段各一次（段宽之和 × dtype）；cos/sin 表不计。返回打包梯度的别名（同一块存储）。
pub fn rope_backward(name: &str, packed_gradient: Tensor, rotated_parts: &[&str]) -> Tensor {
    let packed_info = dsl::tensor_info(packed_gradient);
    let rotated_width = rotated_parts.iter().map(|part| packed_info.part_width(part).clone()).reduce(|sum, width| sum + width)
        .expect("rope_backward 至少旋转一段");
    let bytes = Dim::param("bytes", packed_info.dtype.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: rotated_width.clone() * bytes.clone(),
            output_bytes_per_token: rotated_width * bytes,
        },
        row_count_source: packed_info.row_count_source(),
    };
    let reads: Vec<Tensor> = rotated_parts.iter().map(|part| dsl::part(packed_gradient, part)).collect();
    let output = dsl::alias(packed_gradient, &format!("{name}.output"));
    dsl::record_op(name, Box::new(op_description), reads, vec![], vec![output]);
    dsl::approximate_last_call(dsl::PRICED_BY_BYTES);
    output
}

/// 训练的 embedding backward：把输出梯度按 token id 散加进表的 fp32 梯度缓冲（原地）。
/// 每 token 读一行输出梯度（hidden·dtype）和梯度缓冲的一行（hidden·4，累加要读旧值），写回缓冲的一行（hidden·4）；
/// token id 不计（同 forward 的 embedding 占位）。
pub fn embedding_backward(name: &str, output_grad: Tensor, token_ids: Tensor, table_gradient: Tensor) {
    let gradient_info = dsl::tensor_info(output_grad);
    let table_info = dsl::tensor_info(table_gradient);
    let hidden = table_info.last_fixed_dimension().clone();
    assert_eq!(gradient_info.last_fixed_dimension(), &hidden, "{name}: 输出梯度宽度与表不符");
    assert_eq!(gradient_info.shape[0], dsl::tensor_info(token_ids).shape[0], "{name}: 输出梯度和 token id 的行数不同");
    let gradient_bytes = Dim::param("bytes", gradient_info.dtype.size_bytes());
    let buffer_bytes = Dim::param("buffer_bytes", table_info.dtype.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: hidden.clone() * gradient_bytes + hidden.clone() * buffer_bytes.clone(),
            output_bytes_per_token: hidden * buffer_bytes,
        },
        row_count_source: gradient_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![output_grad, token_ids, table_gradient], vec![], vec![table_gradient]);
    dsl::approximate_last_call(dsl::PRICED_BY_BYTES);
}

/// 训练的 embedding backward（FSDP：表是 all-gather 来的临时张量）：把输出梯度按 token id 散加进新分配的 fp32 完整表梯度
/// [vocab, hidden]，之后 reduce-scatter 进分片的梯度缓冲。计价同 [`embedding_backward`]（每 token 读一行梯度和一行
/// 表梯度、写一行表梯度）；完整表梯度的清零（vocab·hidden·4 字节，不随 token 数变）没有计价。返回完整表梯度。
pub fn embedding_backward_new_gradient(name: &str, output_grad: Tensor, token_ids: Tensor, table_shape: Vec<Dim>) -> Tensor {
    let gradient_info = dsl::tensor_info(output_grad);
    let hidden = table_shape.last().expect("表是二维").clone();
    assert_eq!(gradient_info.last_fixed_dimension(), &hidden, "{name}: 输出梯度宽度与表不符");
    assert_eq!(gradient_info.shape[0], dsl::tensor_info(token_ids).shape[0], "{name}: 输出梯度和 token id 的行数不同");
    let gradient_bytes = Dim::param("bytes", gradient_info.dtype.size_bytes());
    let buffer_bytes = Dim::param("buffer_bytes", DType::Fp32.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: hidden.clone() * gradient_bytes + hidden.clone() * buffer_bytes.clone(),
            output_bytes_per_token: hidden * buffer_bytes,
        },
        row_count_source: gradient_info.row_count_source(),
    };
    let table_gradient = NewOutput { name: format!("{name}.output"), shape: table_shape.into_iter().map(Extent::Fixed).collect(), dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![output_grad, token_ids], vec![table_gradient], vec![])[0].approximated(dsl::PRICED_BY_BYTES)
}

/// 训练的 cross entropy forward（每 rank 一段 vocab）：读 logits 和 labels，新输出每 token 的 loss（[rows] fp32）和
/// softmax（与 logits 同 shape，fp32，存给 backward）。每 token 读 vocab·dtype（logits）+ 4（label），
/// 写 vocab·4（softmax）+ 4（loss）。返回 (loss, softmax)。
pub fn cross_entropy(name: &str, logits: Tensor, labels: Tensor) -> (Tensor, Tensor) {
    let logits_info = dsl::tensor_info(logits);
    let labels_info = dsl::tensor_info(labels);
    assert_eq!(logits_info.shape[0], labels_info.shape[0], "{name}: logits 和 labels 的行数不同");
    let vocab = logits_info.last_fixed_dimension().clone();
    let logits_bytes = Dim::param("bytes", logits_info.dtype.size_bytes());
    let label_bytes = Dim::param("label_bytes", labels_info.dtype.size_bytes());
    let fp32_bytes = Dim::param("fp32_bytes", DType::Fp32.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: vocab.clone() * logits_bytes + label_bytes,
            output_bytes_per_token: vocab * fp32_bytes.clone() + fp32_bytes,
        },
        row_count_source: logits_info.row_count_source(),
    };
    let loss = NewOutput { name: format!("{name}.loss"), shape: vec![logits_info.shape[0].clone()], dtype: DType::Fp32 };
    let softmax = NewOutput { name: format!("{name}.softmax"), shape: logits_info.shape.clone(), dtype: DType::Fp32 };
    let outputs = dsl::record_op(name, Box::new(op_description), vec![logits, labels], vec![loss, softmax], vec![]);
    dsl::approximate_last_call(dsl::PRICED_BY_BYTES);
    (outputs[0], outputs[1])
}

/// cross entropy backward：读 loss 的梯度（[rows] fp32）、softmax 和 labels，新输出 logits 的梯度（bf16）。
/// 每 token 读 4（loss 梯度）+ vocab·4（softmax）+ 4（label），写 vocab·2。
pub fn cross_entropy_backward(name: &str, loss_grad: Tensor, softmax: Tensor, labels: Tensor) -> Tensor {
    let softmax_info = dsl::tensor_info(softmax);
    let loss_grad_info = dsl::tensor_info(loss_grad);
    let labels_info = dsl::tensor_info(labels);
    dsl::expect_shape(name, loss_grad, &[softmax_info.shape[0].clone()]);
    let vocab = softmax_info.last_fixed_dimension().clone();
    let softmax_bytes = Dim::param("fp32_bytes", softmax_info.dtype.size_bytes());
    let loss_grad_bytes = Dim::param("loss_grad_bytes", loss_grad_info.dtype.size_bytes());
    let label_bytes = Dim::param("label_bytes", labels_info.dtype.size_bytes());
    let logits_bytes = Dim::param("bytes", DType::Bf16.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: loss_grad_bytes + vocab.clone() * softmax_bytes + label_bytes,
            output_bytes_per_token: vocab * logits_bytes,
        },
        row_count_source: softmax_info.row_count_source(),
    };
    let logits_grad = NewOutput { name: format!("{name}.output"), shape: softmax_info.shape.clone(), dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(op_description), vec![loss_grad, softmax, labels], vec![logits_grad], vec![])[0].approximated(dsl::PRICED_BY_BYTES)
}

/// 分块 cross entropy 的一块 forward（Liger 的 fused linear cross entropy 那种：logits 一块一块算，不存 softmax）：读这一块的
/// logits（[chunk, vocab] bf16）和 labels，新输出每 token 的 loss 和 logsumexp（各 [chunk] fp32，logsumexp 存给 backward
/// 重算 softmax）。每 token 读 vocab·dtype + 4（label），写 4 + 4。返回 (loss, logsumexp)。
pub fn cross_entropy_chunk_forward(name: &str, logits: Tensor, labels: Tensor) -> (Tensor, Tensor) {
    let logits_info = dsl::tensor_info(logits);
    let labels_info = dsl::tensor_info(labels);
    assert_eq!(logits_info.shape[0], labels_info.shape[0], "{name}: logits 和 labels 的行数不同");
    let vocab = logits_info.last_fixed_dimension().clone();
    let logits_bytes = Dim::param("bytes", logits_info.dtype.size_bytes());
    let label_bytes = Dim::param("label_bytes", labels_info.dtype.size_bytes());
    let fp32_bytes = Dim::param("fp32_bytes", DType::Fp32.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: vocab * logits_bytes + label_bytes,
            output_bytes_per_token: 2 * fp32_bytes,
        },
        row_count_source: logits_info.row_count_source(),
    };
    let loss = NewOutput { name: format!("{name}.loss"), shape: vec![logits_info.shape[0].clone()], dtype: DType::Fp32 };
    let logsumexp = NewOutput { name: format!("{name}.logsumexp"), shape: vec![logits_info.shape[0].clone()], dtype: DType::Fp32 };
    let outputs = dsl::record_op(name, Box::new(op_description), vec![logits, labels], vec![loss, logsumexp], vec![]);
    dsl::approximate_last_call(dsl::PRICED_BY_BYTES);
    (outputs[0], outputs[1])
}

/// 分块 cross entropy 的一块 backward：读 loss 的梯度、重算的这一块 logits、forward 存的 logsumexp 和 labels，新输出 logits
/// 的梯度（bf16，softmax − onehot，乘 loss 梯度）。每 token 读 4 + vocab·dtype + 4 + 4，写 vocab·2。
pub fn cross_entropy_chunk_backward(name: &str, loss_grad: Tensor, logits: Tensor, logsumexp: Tensor, labels: Tensor) -> Tensor {
    let logits_info = dsl::tensor_info(logits);
    dsl::expect_shape(name, loss_grad, &[logits_info.shape[0].clone()]);
    dsl::expect_shape(name, logsumexp, &[logits_info.shape[0].clone()]);
    let vocab = logits_info.last_fixed_dimension().clone();
    let logits_bytes = Dim::param("bytes", logits_info.dtype.size_bytes());
    let fp32_bytes = Dim::param("fp32_bytes", DType::Fp32.size_bytes());
    let label_bytes = Dim::param("label_bytes", dsl::tensor_info(labels).dtype.size_bytes());
    let gradient_bytes = Dim::param("gradient_bytes", DType::Bf16.size_bytes());
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: 2 * fp32_bytes + vocab.clone() * logits_bytes + label_bytes,
            output_bytes_per_token: vocab * gradient_bytes,
        },
        row_count_source: logits_info.row_count_source(),
    };
    let logits_grad = NewOutput { name: format!("{name}.output"), shape: logits_info.shape.clone(), dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(op_description), vec![loss_grad, logits, logsumexp, labels], vec![logits_grad], vec![])[0].approximated(dsl::PRICED_BY_BYTES)
}

struct CopyRequestStateOpDescription {
    config: ElementwiseKernelConfig,
    units_per_request: u32,
}

impl OpDescription for CopyRequestStateOpDescription {
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
    fn fold_key(&self) -> String {
        format!("elementwise {:?} num_tokens=Requests×{}", self.config, self.units_per_request)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, config.compute_dtype())?;
        let kernel = ElementwiseKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltCopyRequestStateOp { name, kernel, units_per_request: self.units_per_request }))
    }
}

struct BuiltCopyRequestStateOp {
    name: String,
    kernel: ElementwiseKernel,
    units_per_request: u32,
}

impl BuiltOp for BuiltCopyRequestStateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.resolve_row_count(RowCountSource::Requests) * self.units_per_request;
        eval_atomic_op(&self.kernel, ElementwiseKernelInput { num_tokens }, active, evaluator);
    }
}

struct ElementwiseOpDescription {
    config: ElementwiseKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for ElementwiseOpDescription {
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
    fn fold_key(&self) -> String {
        format!("elementwise {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, config.compute_dtype())?;
        let kernel = ElementwiseKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltElementwiseOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltElementwiseOp {
    name: String,
    kernel: ElementwiseKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltElementwiseOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, ElementwiseKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 逐行 glue，读写字节都由调用方给（字节数不能从 shape 推出时用：先 cast 再拷贝、按固定单位搬状态、占位模型按别的 dtype 计）：
/// 输出 [rows, output_width] 的 output_dtype，计价按 input_bytes / output_bytes。
pub fn elementwise_with_bytes(name: &str, reads: &[Tensor], rows: RowCountSource, input_bytes: Dim, output_bytes: Dim, output_width: Dim, output_dtype: DType) -> Tensor {
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), input_bytes_per_token: input_bytes, output_bytes_per_token: output_bytes },
        row_count_source: rows,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(rows), Extent::Fixed(output_width)], dtype: output_dtype };
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), vec![output], vec![])[0]
}

/// 在 tensor 里原地改写一部分：每行读、写各 row_bytes 字节。
pub(super) fn record_in_place_elementwise(name: &str, tensor: Tensor, row_bytes: Dim) {
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), input_bytes_per_token: row_bytes.clone(), output_bytes_per_token: row_bytes },
        row_count_source: dsl::tensor_info(tensor).row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![tensor], vec![], vec![tensor]);
}

/// [`row_stream`] 的一个输出：名字、行之外的 shape、dtype。
pub type RowStreamOutput<'a> = (&'a str, Vec<Dim>, DType);

/// 逐行读几块、写几块的 glue，每行的读写字节都由张量的 shape 推出：读 = 各输入一行的字节之和（常驻的权重不计，只列出来说明读了谁），
/// 写 = 各输出一行的字节之和。读远多于写时按 [`byte_rate_placeholder_shape`] 折成等字节的配置。发射 rows 行：和输入的行数不同时表示
/// 只取其中 rows 行（gather）或把它们写回 rows 行里（scatter）。
pub fn row_stream(name: &str, rows: RowCountSource, reads: &[Tensor], outputs: &[RowStreamOutput]) -> Vec<Tensor> {
    let row_bytes = |shape: &mut dyn Iterator<Item = u32>, dtype: DType| shape.product::<u32>() * dtype.size_bytes();
    let read_bytes = reads.iter()
        .map(|&read| dsl::tensor_info(read))
        .filter(|info| !info.kind.is_resident())
        .map(|info| row_bytes(&mut info.shape[1..].iter().map(|extent| extent.fixed().get()), info.dtype))
        .sum();
    let written_bytes = outputs.iter().map(|(_, shape, dtype)| row_bytes(&mut shape.iter().map(Dim::get), *dtype)).sum();
    let (input_bytes, output_bytes) = byte_rate_placeholder_shape(read_bytes, written_bytes);
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: Dim::lit(input_bytes),
            output_bytes_per_token: Dim::lit(output_bytes),
        },
        row_count_source: rows,
    };
    let new_outputs = outputs.iter().map(|(local, shape, dtype)| NewOutput {
        name: format!("{name}.{local}"),
        shape: std::iter::once(Extent::BatchRows(rows)).chain(shape.iter().cloned().map(Extent::Fixed)).collect(),
        dtype: *dtype,
    }).collect();
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), new_outputs, vec![])
}
