//! Op signatures for KDA training under context parallelism (CP). Forward uses the inference L1 kinds `gdn_causal_conv_prefill`
//! (short convolution) and `kda_chunk_prefill`; backward is `kda_chunk_train_backward`; the CP prefix correction is an
//! `elementwise` byte placeholder.
//!
//! The inference `op::short_conv` / `op::kda_chunk_prefill` derive their Input from the prefill list, which a training batch does not have
//! (CP shards one long sequence). These signatures derive it from the local token count and the segments per rank.
//!
//! CP segments: with zigzag sharding a rank holds blocks r and 2·cp−1−r, equally long, and runs chunk forward on each from a zero state.
//! The count is the build parameter `segments_per_rank`; a segment has local tokens / segments tokens.
//! Unverified: how KDA is implemented under CP (whether KCP / FLA have a context-parallel KDA, and whether the prefix correction is one
//! kernel or several).

use kernel::bridge::DType;
use kernel::kernels::{
    ElementwiseKernelConfig, ElementwiseKernelInput, ElementwiseSpec, GdnCausalConvPrefillKernelConfig,
    GdnCausalConvPrefillKernelInput, GdnCausalConvPrefillSpec, KdaChunkPrefillKernelConfig, KdaChunkPrefillKernelInput,
    KdaChunkPrefillSpec, KdaChunkTrainBackwardKernelConfig, KdaChunkTrainBackwardKernelInput, KdaChunkTrainBackwardSpec,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;
use crate::kda::{check_core_inputs, state_heads};

/// Tokens per segment: local tokens / segments (the two zigzag blocks are equally long).
fn segment_length(batch: &IterationBatch, row_count_source: RowCountSource, segments_per_rank: u32) -> u32 {
    let tokens = batch.resolve_row_count(row_count_source);
    assert_eq!(tokens % segments_per_rank, 0, "{tokens} local tokens cannot be split evenly into {segments_per_rank} segments");
    tokens / segments_per_rank
}

/// All segment-end states of one rank (or their gradients): [segments_per_rank, heads, head_dim, head_dim] fp32.
pub fn kda_segment_state_shape(segments_per_rank: u32, num_heads: &Dim, head_dim: &Dim) -> Vec<Extent> {
    vec![Extent::Fixed(Dim::param("segments_per_rank", segments_per_rank)), Extent::Fixed(num_heads.clone()),
        Extent::Fixed(head_dim.clone()), Extent::Fixed(head_dim.clone())]
}

// ───────────────────────── Short convolution ─────────────────────────

/// The training causal short convolution (forward): input [Tokens, channels], every segment starting from a zero window (under CP a
/// segment's start needs the neighbor rank's last kernel_size − 1 tokens; that small point-to-point exchange is not modeled). → L1
/// `gdn_causal_conv_prefill`, one varlen launch: batch_size = segments, sequence_length = tokens per segment. Returns [Tokens, channels].
pub fn short_conv_train(name: &str, input: Tensor, kernel_size: Dim, segments_per_rank: u32) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let op_description = ShortConvTrain {
        config: GdnCausalConvPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            channels: input_info.last_fixed_dimension().clone(),
            kernel_size,
            dtype: input_info.dtype,
            // Training has no convolution window across iterations; state_dtype is the activation dtype.
            state_dtype: input_info.dtype,
            weight_dtype: None,
        },
        row_count_source: input_info.row_count_source(),
        segments_per_rank,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct ShortConvTrain {
    config: GdnCausalConvPrefillKernelConfig,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl SingleKernelOp for ShortConvTrain {
    type Spec = GdnCausalConvPrefillSpec;

    fn config(&self) -> &GdnCausalConvPrefillKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GdnCausalConvPrefillKernelInput {
        GdnCausalConvPrefillKernelInput {
            sequence_lengths: vec![segment_length(batch, self.row_count_source, self.segments_per_rank); self.segments_per_rank as usize],
            decode_rows: 0,
        }
    }
}

// ───────────────────────── chunk forward ─────────────────────────

/// The training chunk KDA forward: every segment runs from a zero state (FLA `chunk_kda`, `initial_state = None`,
/// `output_final_state = True`). Reads query / key / value [Tokens, heads·head_dim], beta [Tokens, heads] and the per-channel gate
/// [Tokens, heads·head_dim]. Returns (output [Tokens, heads·head_dim], segment-end states [segments, heads, head_dim, head_dim] fp32).
///
/// → L1 `kda_chunk_prefill` (the callable inference uses): num_tokens = local tokens, max_sequence_length = tokens per segment, no
/// decode rows. Inference writes the end state into the request state in place; here it is a new output, exchanged in the CP group later.
#[allow(clippy::too_many_arguments)]
/// heads is beta's width and head_dim = query width / heads (there is no recurrent state to read them from).
pub fn kda_chunk_train_forward(name: &str, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gate: Tensor,
    segments_per_rank: u32) -> (Tensor, Tensor) {
    let query_info = dsl::tensor_info(query);
    let num_heads = beta.last_dim();
    let width = query.last_dim();
    assert_eq!(width.get() % num_heads.get(), 0, "{name}: query width {} is not a multiple of the head count {}", width.get(), num_heads.get());
    let head_dim = width / num_heads.clone();
    check_core_inputs(name, &[query, key, value, gate], beta, &num_heads, &head_dim);
    let op_description = KdaChunkTrainForward {
        config: KdaChunkPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: num_heads.clone(),
            head_dim: head_dim.clone(),
            dtype: query_info.dtype,
            many_decodes: false,
            strided_qkv: false,
        },
        row_count_source: query_info.row_count_source(),
        segments_per_rank,
    };
    let outputs = vec![
        NewOutput { name: format!("{name}.output"), shape: query_info.shape.clone(), dtype: query_info.dtype },
        NewOutput { name: format!("{name}.final_states"), shape: kda_segment_state_shape(segments_per_rank, &num_heads, &head_dim), dtype: DType::Fp32 },
    ];
    let written = dsl::record_op(name, Box::new(op_description), vec![query, key, value, beta, gate], outputs, vec![]);
    (written[0], written[1])
}

#[derive(Clone, Debug)]
struct KdaChunkTrainForward {
    config: KdaChunkPrefillKernelConfig,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl SingleKernelOp for KdaChunkTrainForward {
    type Spec = KdaChunkPrefillSpec;

    fn config(&self) -> &KdaChunkPrefillKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> KdaChunkPrefillKernelInput {
        KdaChunkPrefillKernelInput {
            num_tokens: batch.resolve_row_count(self.row_count_source),
            max_sequence_length: segment_length(batch, self.row_count_source, self.segments_per_rank),
            num_decode_sequences: 0,
        }
    }
}

// ───────────────────────── CP prefix correction (byte placeholder) ─────────────────────────

/// The CP prefix correction (forward): combines the all-gathered segment-end states by prefix (with decay) into each segment's true
/// initial state S₀, then adds q·S₀ to the segment. Elementwise byte placeholder: per token it reads query and the chunk output
/// (heads·head_dim·2 each) and writes the corrected output (heads·head_dim·2). Not priced: reading gathered_states (a few MiB per layer
/// and rank, independent of the token count) and computing the prefix decay. Returns the corrected output [Tokens, heads·head_dim].
pub fn kda_prefix_correction(name: &str, chunk_output: Tensor, query: Tensor, gathered_states: Tensor) -> Tensor {
    let output_info = dsl::tensor_info(chunk_output);
    let width = output_info.last_fixed_dimension().clone();
    let bytes = Dim::param("bytes", output_info.dtype.size_bytes());
    let op_description = KdaRowwise {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: 2 * width.clone() * bytes.clone(),
            output_bytes_per_token: width * bytes,
        },
        row_count_source: output_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: output_info.shape.clone(), dtype: output_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![chunk_output, query, gathered_states], vec![output], vec![])[0]
}

/// Backward of the prefix correction: o += q·S₀ gives dq += do·S₀ᵀ and each segment's dS₀ = qᵀ·do (exchanged in the CP group later as the
/// gradient of earlier ranks' segment-end states). Elementwise byte placeholder: per token, reads the output gradient and query and writes
/// dq's correction (heads·head_dim·2 each); writing dS₀ does not scale with tokens and is not priced. Returns (dq's correction
/// [Tokens, heads·head_dim], gradients of the segments' initial states [segments, heads, head_dim, head_dim] fp32).
pub fn kda_prefix_correction_backward(name: &str, output_grad: Tensor, query: Tensor, gathered_states: Tensor,
    segments_per_rank: u32) -> (Tensor, Tensor) {
    let (num_heads, head_dim) = state_heads(name, gathered_states);
    let gradient_info = dsl::tensor_info(output_grad);
    let width = gradient_info.last_fixed_dimension().clone();
    let bytes = Dim::param("bytes", gradient_info.dtype.size_bytes());
    let op_description = KdaRowwise {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: 2 * width.clone() * bytes.clone(),
            output_bytes_per_token: width * bytes,
        },
        row_count_source: gradient_info.row_count_source(),
    };
    let outputs = vec![
        NewOutput { name: format!("{name}.query_grad"), shape: gradient_info.shape.clone(), dtype: gradient_info.dtype },
        NewOutput { name: format!("{name}.initial_state_grads"), shape: kda_segment_state_shape(segments_per_rank, &num_heads, &head_dim), dtype: DType::Fp32 },
    ];
    let written = dsl::record_op(name, Box::new(op_description), vec![output_grad, query, gathered_states], outputs, vec![]);
    (written[0], written[1])
}

#[derive(Clone, Debug)]
struct KdaRowwise {
    config: ElementwiseKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for KdaRowwise {
    type Spec = ElementwiseSpec;

    fn config(&self) -> &ElementwiseKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> ElementwiseKernelInput {
        ElementwiseKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
}

// ───────────────────────── chunk backward ─────────────────────────

/// The training chunk KDA backward → L1 `kda_chunk_train_backward`. Reads forward's query / key / value / beta / gate, the corrected
/// output's gradient, and the segment-end states' gradients (dS exchanged in the CP group, FLA's `dht`; a rank uses its own segments'
/// part). Outputs one packed gradient [Tokens, 3·heads·head_dim + heads + heads·head_dim] with parts "query", "key", "value", "beta",
/// "gate". beta's gradient is counted in the activation dtype but is really fp32, a difference of heads·2 bytes per token.
#[allow(clippy::too_many_arguments)]
pub fn kda_chunk_train_backward(name: &str, output_grad: Tensor, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gate: Tensor,
    gathered_state_grads: Tensor, segments_per_rank: u32) -> Tensor {
    let query_info = dsl::tensor_info(query);
    dsl::expect_shape(name, output_grad, &query_info.shape);
    let (num_heads, head_dim) = state_heads(name, gathered_state_grads);
    check_core_inputs(name, &[query, key, value, gate], beta, &num_heads, &head_dim);
    let width = num_heads.clone() * head_dim.clone();
    let op_description = KdaChunkTrainBackward {
        config: KdaChunkTrainBackwardKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: num_heads.clone(),
            head_dim,
            dtype: query_info.dtype,
        },
        row_count_source: query_info.row_count_source(),
        segments_per_rank,
    };
    let packed_width = 3 * width.clone() + num_heads.clone() + width.clone();
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(packed_width)], dtype: query_info.dtype };
    let packed = dsl::record_op(name, Box::new(op_description), vec![output_grad, query, key, value, beta, gate, gathered_state_grads], vec![output], vec![])[0];
    dsl::define_parts(packed, &[("query", width.clone()), ("key", width.clone()), ("value", width.clone()), ("beta", num_heads), ("gate", width)]);
    packed
}

#[derive(Clone, Debug)]
struct KdaChunkTrainBackward {
    config: KdaChunkTrainBackwardKernelConfig,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl SingleKernelOp for KdaChunkTrainBackward {
    type Spec = KdaChunkTrainBackwardSpec;

    fn config(&self) -> &KdaChunkTrainBackwardKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> KdaChunkTrainBackwardKernelInput {
        KdaChunkTrainBackwardKernelInput {
            num_sequences: self.segments_per_rank,
            sequence_length: segment_length(batch, self.row_count_source, self.segments_per_rank),
        }
    }
}

