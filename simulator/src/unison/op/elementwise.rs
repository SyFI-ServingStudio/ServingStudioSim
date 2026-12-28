//! Row-wise kernels priced by bytes → L1 `elementwise`: embedding lookup, SwiGLU, general row-wise glue, moving request state;
//! and training's memory-bound kernels without an L1 kind of their own (rope backward, embedding backward, cross entropy).
//!
//! Each signature is written out separately: how many bytes a row reads and writes differs, and should be visible in the signature.

use crate::unison::op::compound::deepseek_v41_indexer::byte_rate_placeholder_shape;
use crate::timing::bridge::DType;
use crate::timing::kernels::{ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput};
use crate::timing::kernels::ElementwiseSpec;
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::{OpMath, GATHER_STATE_KERNEL, SCATTER_STATE_KERNEL};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// Embedding lookup: each token reads one row of table and writes one. Priced as an elementwise byte placeholder
/// (reads hidden·bytes, writes hidden·bytes).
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

/// Like [`embedding`], also counting the token id bytes: token_ids is [rows, id width]; each row reads its id and a row of table, and
/// writes one.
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

/// Like [`elementwise`], but priced as a number of units of fixed (read, write) bytes: when L1 has not measured a config this wide per row,
/// a measured unit size is used instead, with units = total bytes / unit size, rounded up.
pub fn elementwise_in_units(name: &str, reads: &[Tensor], output_row: Vec<Dim>, output_dtype: DType, unit_bytes: (u32, u32)) -> Tensor {
    let rows = dsl::tensor_info(reads[0]).shape[0].clone();
    let read_bytes: u64 = reads.iter()
        .map(|&read| {
            let read_info = dsl::tensor_info(read);
            assert_eq!(read_info.shape[0], rows, "{name}: the tensors read have different row counts");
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

/// Reduces a very wide input row to a tiny output (argmax): same total bytes, priced as half read and half written. L1 `elementwise` has
/// one lane per output byte, so a true narrow output would measure loop latency, not bandwidth (see `byte_rate_placeholder_shape`).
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

/// SwiGLU: gate_up is the packed input [rows, 2·intermediate], the output is [rows, intermediate].
/// Each token reads 2·intermediate·bytes and writes intermediate·bytes.
pub fn swiglu(name: &str, gate_up: Tensor, intermediate: Dim) -> Tensor {
    let gate_up_info = dsl::tensor_info(gate_up);
    assert_eq!(gate_up_info.last_fixed_dimension().get(), 2 * intermediate.get(), "{name}: width of {} should be 2·intermediate", gate_up_info.name);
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

/// Row-wise glue (small kernels without an L1 kind, such as cast, mean, add, sigmoid): each row reads one row of every tensor in reads and
/// writes one of shape output_row in output_dtype. Bytes follow from the shapes (a row is everything past the first dimension). All reads
/// have equal row counts.
pub fn elementwise(name: &str, reads: &[Tensor], output_row: Vec<Dim>, output_dtype: DType) -> Tensor {
    let (op_description, output) = describe_elementwise(name, reads, output_row, output_dtype);
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), vec![output], vec![])[0]
}

/// Priced as [`elementwise`], and also states what it computes.
fn elementwise_with_math(name: &str, math: OpMath, reads: &[Tensor], output_row: Vec<Dim>, output_dtype: DType) -> Tensor {
    let (op_description, output) = describe_elementwise(name, reads, output_row, output_dtype);
    dsl::record_op_with_math(name, Box::new(op_description), math, reads.to_vec(), vec![output], vec![])[0]
}

fn describe_elementwise(name: &str, reads: &[Tensor], output_row: Vec<Dim>, output_dtype: DType) -> (ElementwiseOpDescription, NewOutput) {
    let first_input_info = dsl::tensor_info(reads[0]);
    let mut input_bytes: Option<Dim> = None;
    for &read in reads {
        let read_info = dsl::tensor_info(read);
        assert_eq!(read_info.shape[0], first_input_info.shape[0], "{name}: {} and {} have different row counts", first_input_info.name, read_info.name);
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
            input_bytes_per_token: input_bytes.expect("elementwise reads at least one tensor"),
            output_bytes_per_token: output_bytes,
        },
        row_count_source: first_input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: output_shape, dtype: output_dtype };
    (op_description, output)
}

/// Elementwise sum of two tensors of the same shape and dtype; the result [rows, …] keeps the dtype. Priced by bytes as [`elementwise`].
pub fn add(name: &str, left: Tensor, right: Tensor) -> Tensor {
    dsl::expect_shape(name, right, &left.shape());
    assert_eq!(left.dtype(), right.dtype(), "{name}: the addends have different dtypes");
    let row = left.shape()[1..].iter().map(|extent| extent.fixed().clone()).collect();
    elementwise_with_math(name, OpMath::Add, &[left, right], row, left.dtype())
}

/// Expands the residual stream: copies [rows, hidden] into [rows, copies, hidden] (mHC's streams). Priced as [`elementwise`].
pub fn copy_streams(name: &str, input: Tensor, copies: Dim) -> Tensor {
    let row = std::iter::once(copies.clone()).chain(input.shape()[1..].iter().map(|extent| extent.fixed().clone())).collect();
    elementwise_with_math(name, OpMath::CopyStreams { copies: copies.get() }, &[input], row, input.dtype())
}

/// Contracts the residual streams: the mean of [rows, count, hidden] over the second dimension, [rows, hidden]. Priced as [`elementwise`].
pub fn mean_of_streams(name: &str, streams: Tensor) -> Tensor {
    let shape = streams.shape();
    let row = shape[2..].iter().map(|extent| extent.fixed().clone()).collect();
    elementwise_with_math(name, OpMath::MeanOfStreams { count: shape[1].fixed().get() }, &[streams], row, streams.dtype())
}

/// Clamped SwiGLU (vLLM `SiluAndMulWithClamp`): silu(clamp(gate, max = limit)) · clamp(up, −limit, limit). limit is the model config's
/// `swiglu_limit` (None: not wired yet) and does not affect the price. gate_up is the packed input [rows, 2·intermediate] (gate first);
/// output [rows, intermediate]. Priced as [`elementwise`].
pub fn clamped_swiglu_by_bytes(name: &str, gate_up: Tensor, intermediate: Dim, limit: Option<f64>) -> Tensor {
    assert_eq!(gate_up.last_dim().get(), 2 * intermediate.get(), "{name}: input width should be 2·intermediate");
    elementwise_with_math(name, OpMath::ClampedSwiglu { limit }, &[gate_up], vec![intermediate], gate_up.dtype())
}

fn row_elements(dims: impl Iterator<Item = Dim>) -> Dim {
    dims.reduce(|product, dim| product * dim).expect("a row has at least one dimension")
}

/// Whether [`copy_request_state`] takes state out of the pool or writes it back; both have the same price.
#[derive(Clone, Copy, Debug)]
pub enum StateCopy {
    Gather,
    Scatter,
}

/// Moves the state of every request in this iteration (e.g. gather / scatter of KDA recurrent state around the chunk kernel), priced in
/// units that read and write unit_bytes each; units = requests × state bytes per request / unit_bytes. Reads and writes state in place.
pub fn copy_request_state(name: &str, state: Tensor, direction: StateCopy, unit_bytes: u32) -> Tensor {
    let bytes_per_request = dsl::bytes_per_request(state);
    assert_eq!(bytes_per_request % u64::from(unit_bytes), 0, "{name}: state of {bytes_per_request} bytes per request is not a multiple of {unit_bytes}");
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

/// Training rope backward: rotates the rotated_parts of the packed gradient back, in place (as Transformer Engine's fused rope does). Each
/// row reads and writes those parts once (sum of widths × dtype); the cos/sin tables are not counted. Returns an alias of the packed
/// gradient (same storage).
pub fn rope_backward(name: &str, packed_gradient: Tensor, rotated_parts: &[&str]) -> Tensor {
    let packed_info = dsl::tensor_info(packed_gradient);
    let rotated_width = rotated_parts.iter().map(|part| packed_info.part_width(part).clone()).reduce(|sum, width| sum + width)
        .expect("rope_backward rotates at least one part");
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

/// Training embedding backward: scatter-adds the output gradient by token id into the table's fp32 gradient buffer (in place). Each token
/// reads one row of the output gradient (hidden·dtype) and one of the buffer (hidden·4, the old value to add to), and writes one row back
/// (hidden·4); token ids are not counted, as in the forward embedding placeholder.
pub fn embedding_backward(name: &str, output_grad: Tensor, token_ids: Tensor, table_gradient: Tensor) {
    let gradient_info = dsl::tensor_info(output_grad);
    let table_info = dsl::tensor_info(table_gradient);
    let hidden = table_info.last_fixed_dimension().clone();
    assert_eq!(gradient_info.last_fixed_dimension(), &hidden, "{name}: output gradient width does not match the table");
    assert_eq!(gradient_info.shape[0], dsl::tensor_info(token_ids).shape[0], "{name}: output gradient and token ids have different row counts");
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

/// Training embedding backward under FSDP (the table is an all-gathered temporary): scatter-adds the output gradient by token id into a new
/// full fp32 table gradient [vocab, hidden], later reduce-scattered into the shard's gradient buffer. Priced as [`embedding_backward`]
/// (each token reads a gradient row and a table row, writes a table row); zeroing the full table gradient (vocab·hidden·4 bytes,
/// independent of token count) is not priced. Returns that gradient.
pub fn embedding_backward_new_gradient(name: &str, output_grad: Tensor, token_ids: Tensor, table_shape: Vec<Dim>) -> Tensor {
    let gradient_info = dsl::tensor_info(output_grad);
    let hidden = table_shape.last().expect("the table is 2-D").clone();
    assert_eq!(gradient_info.last_fixed_dimension(), &hidden, "{name}: output gradient width does not match the table");
    assert_eq!(gradient_info.shape[0], dsl::tensor_info(token_ids).shape[0], "{name}: output gradient and token ids have different row counts");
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

/// Training cross entropy forward (one vocab shard per rank): reads logits and labels, outputs the loss per token ([rows] fp32) and the
/// softmax (shape of logits, fp32, kept for backward). Each token reads vocab·dtype (logits) + 4 (label) and writes vocab·4 (softmax) + 4
/// (loss). Returns (loss, softmax).
pub fn cross_entropy(name: &str, logits: Tensor, labels: Tensor) -> (Tensor, Tensor) {
    let logits_info = dsl::tensor_info(logits);
    let labels_info = dsl::tensor_info(labels);
    assert_eq!(logits_info.shape[0], labels_info.shape[0], "{name}: logits and labels have different row counts");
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

/// Cross entropy backward: reads the loss gradient ([rows] fp32), softmax and labels, and outputs the logits gradient (bf16).
/// Each token reads 4 (loss gradient) + vocab·4 (softmax) + 4 (label) and writes vocab·2.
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

/// Forward of one cross entropy chunk (as in Liger's fused linear cross entropy: logits are computed chunk by chunk and softmax is not
/// stored). Reads the chunk's logits ([chunk, vocab] bf16) and labels, outputs loss and logsumexp per token ([chunk] fp32 each; backward
/// recomputes softmax from logsumexp). Each token reads vocab·dtype + 4 (label) and writes 4 + 4. Returns (loss, logsumexp).
pub fn cross_entropy_chunk_forward(name: &str, logits: Tensor, labels: Tensor) -> (Tensor, Tensor) {
    let logits_info = dsl::tensor_info(logits);
    let labels_info = dsl::tensor_info(labels);
    assert_eq!(logits_info.shape[0], labels_info.shape[0], "{name}: logits and labels have different row counts");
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

/// Backward of one cross entropy chunk: reads the loss gradient, the chunk's recomputed logits, forward's logsumexp and the labels; outputs
/// the logits gradient (bf16, softmax − onehot, times the loss gradient). Each token reads 4 + vocab·dtype + 4 + 4 and writes vocab·2.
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

/// Row-wise glue with read and write bytes given by the caller, for when shapes do not determine them (cast then copy, moving state in
/// fixed units, a placeholder model counting another dtype). Output [rows, output_width] in output_dtype; the caller's bytes set the price.
pub fn elementwise_with_bytes(name: &str, reads: &[Tensor], rows: RowCountSource, input_bytes: Dim, output_bytes: Dim, output_width: Dim, output_dtype: DType) -> Tensor {
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), input_bytes_per_token: input_bytes, output_bytes_per_token: output_bytes },
        row_count_source: rows,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(rows), Extent::Fixed(output_width)], dtype: output_dtype };
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), vec![output], vec![])[0]
}

/// Rewrites part of tensor in place: each row reads and writes row_bytes bytes.
pub(super) fn record_in_place_elementwise(name: &str, tensor: Tensor, row_bytes: Dim) {
    let op_description = ElementwiseOpDescription {
        config: ElementwiseKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), input_bytes_per_token: row_bytes.clone(), output_bytes_per_token: row_bytes },
        row_count_source: dsl::tensor_info(tensor).row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![tensor], vec![], vec![tensor]);
}

/// One output of [`row_stream`]: name, shape past the rows, dtype.
pub type RowStreamOutput<'a> = (&'a str, Vec<Dim>, DType);

/// Glue that reads and writes several tensors row by row, with bytes per row from their shapes: read = the sum of one row of each input
/// (resident weights are not counted, only listed as reads), write = the sum of one row of each output. When reads far exceed writes,
/// [`byte_rate_placeholder_shape`] folds it into a config of equal bytes. It launches `rows` rows: a count different from the inputs' means
/// it takes only that many of their rows (gather) or writes them back into that many (scatter).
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
