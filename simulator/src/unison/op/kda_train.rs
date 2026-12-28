//! KDA 训练（CP）的 op 签名：forward 复用推理的 L1 kind `gdn_causal_conv_prefill`（短卷积）和 `kda_chunk_prefill`
//! （chunk forward），backward 是新契约 kind `kda_chunk_train_backward`；CP 的前缀修正按 L1 `elementwise` 字节占位。
//!
//! 推理的 `op::short_conv` / `op::kda_chunk_prefill` 从批次的 prefill 列表推 Input，训练批次没有 prefill 列表（一条长序列
//! 按 CP 切到各 rank），所以这里另写签名：Input 从本地 token 数和每个 rank 的段数推出。
//!
//! CP 的段：zigzag 切分下每个 rank 持有两块等长的序列块（第 r 块和第 2·cp−1−r 块），各自从零状态跑 chunk forward，
//! 所以段数是 build 参数 `segments_per_rank`，每段 token 数 = 本地 token 数 / 段数。
//! KDA 的 CP 实现（KCP / FLA 是否有现成的 context-parallel KDA、前缀修正是一个还是几个 kernel）待 dev-explore-kernel 查证。

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, ElementwiseSpec, GdnCausalConvPrefillKernel, GdnCausalConvPrefillKernelConfig,
    GdnCausalConvPrefillKernelInput, GdnCausalConvPrefillSpec, KdaChunkPrefillKernel, KdaChunkPrefillKernelConfig, KdaChunkPrefillKernelInput,
    KdaChunkPrefillSpec, KdaChunkTrainBackwardKernel, KdaChunkTrainBackwardKernelConfig, KdaChunkTrainBackwardKernelInput, KdaChunkTrainBackwardSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};
use crate::unison::op::kda::{check_core_inputs, state_heads};

/// 每段 token 数：本地 token 数 / 段数（zigzag 两块等长）。
fn segment_length(batch: &IterationBatch, row_count_source: RowCountSource, segments_per_rank: u32) -> u32 {
    let tokens = batch.resolve_row_count(row_count_source);
    assert_eq!(tokens % segments_per_rank, 0, "本地 {tokens} 个 token 不能平分成 {segments_per_rank} 段");
    tokens / segments_per_rank
}

/// 一个 rank 的全部段末状态（或它们的梯度）：[segments_per_rank, heads, head_dim, head_dim] fp32。
pub fn kda_segment_state_shape(segments_per_rank: u32, num_heads: &Dim, head_dim: &Dim) -> Vec<Extent> {
    vec![Extent::Fixed(Dim::param("segments_per_rank", segments_per_rank)), Extent::Fixed(num_heads.clone()),
        Extent::Fixed(head_dim.clone()), Extent::Fixed(head_dim.clone())]
}

// ───────────────────────── 短卷积 ─────────────────────────

/// 训练的 causal 短卷积（forward）：input [Tokens, channels]，每段从零窗口开始（CP 下段首要邻居 rank 的最后
/// kernel_size − 1 个 token，这次很小的点对点交换没有建模）。→ L1 `gdn_causal_conv_prefill`，一次 varlen 发射：
/// batch_size = 段数，sequence_length = 每段 token 数。返回 [Tokens, channels]。
pub fn short_conv_train(name: &str, input: Tensor, kernel_size: Dim, segments_per_rank: u32) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let op_description = ShortConvTrainOpDescription {
        config: GdnCausalConvPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            channels: input_info.last_fixed_dimension().clone(),
            kernel_size,
            dtype: input_info.dtype,
            // 训练没有跨迭代的卷积窗口；state_dtype 取激活 dtype。
            state_dtype: input_info.dtype,
            weight_dtype: None,
        },
        row_count_source: input_info.row_count_source(),
        segments_per_rank,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input], vec![output], vec![])[0]
}

struct ShortConvTrainOpDescription {
    config: GdnCausalConvPrefillKernelConfig,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl OpDescription for ShortConvTrainOpDescription {
    fn fold_key(&self) -> String {
        format!("gdn_causal_conv_prefill {:?} rows={:?} segments={}", self.config, self.row_count_source, self.segments_per_rank)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GdnCausalConvPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = GdnCausalConvPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltShortConvTrainOp { name, kernel, row_count_source: self.row_count_source, segments_per_rank: self.segments_per_rank }))
    }
}

struct BuiltShortConvTrainOp {
    name: String,
    kernel: GdnCausalConvPrefillKernel,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl BuiltOp for BuiltShortConvTrainOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = GdnCausalConvPrefillKernelInput {
            batch_size: self.segments_per_rank,
            sequence_length: segment_length(batch, self.row_count_source, self.segments_per_rank),
        };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}

// ───────────────────────── chunk forward ─────────────────────────

/// 训练的 chunk KDA forward：每段从零状态跑（FLA `chunk_kda`，`initial_state = None`，`output_final_state = True`）。
/// 读 query / key / value [Tokens, heads·head_dim]、beta [Tokens, heads]、每通道 gate [Tokens, heads·head_dim]；
/// 返回 (输出 [Tokens, heads·head_dim]，各段末状态 [段数, heads, head_dim, head_dim] fp32)。
///
/// → L1 `kda_chunk_prefill`（推理的同一个 callable）：num_tokens = 本地 token 数，max_sequence_length = 每段 token 数，
/// 没有 decode 行。末状态在推理里原地写进请求状态，这里是新输出（之后在 CP 组内交换）。
#[allow(clippy::too_many_arguments)]
/// 头数取自 beta 的宽度，head_dim = query 宽度 / 头数（这里没有递推状态可读）。
pub fn kda_chunk_train_forward(name: &str, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gate: Tensor,
    segments_per_rank: u32) -> (Tensor, Tensor) {
    let query_info = dsl::tensor_info(query);
    let num_heads = beta.last_dim();
    let width = query.last_dim();
    assert_eq!(width.get() % num_heads.get(), 0, "{name}: query 宽度 {} 不是头数 {} 的整数倍", width.get(), num_heads.get());
    let head_dim = width / num_heads.clone();
    check_core_inputs(name, &[query, key, value, gate], beta, &num_heads, &head_dim);
    let op_description = KdaChunkTrainForwardOpDescription {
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

struct KdaChunkTrainForwardOpDescription {
    config: KdaChunkPrefillKernelConfig,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl OpDescription for KdaChunkTrainForwardOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_chunk_prefill {:?} rows={:?} segments={}", self.config, self.row_count_source, self.segments_per_rank)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaChunkPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = KdaChunkPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaChunkTrainForwardOp { name, kernel, row_count_source: self.row_count_source, segments_per_rank: self.segments_per_rank }))
    }
}

struct BuiltKdaChunkTrainForwardOp {
    name: String,
    kernel: KdaChunkPrefillKernel,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl BuiltOp for BuiltKdaChunkTrainForwardOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = KdaChunkPrefillKernelInput {
            num_tokens: batch.resolve_row_count(self.row_count_source),
            max_sequence_length: segment_length(batch, self.row_count_source, self.segments_per_rank),
            num_decode_sequences: 0,
        };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}

// ───────────────────────── CP 前缀修正（字节占位）─────────────────────────

/// CP 的前缀修正（forward）：用 all-gather 来的各段末状态按前缀（带衰减）合出每段真正的初始状态 S₀，再对本段加上
/// q·S₀ 的贡献。elementwise 字节占位：每 token 读 query 和 chunk 输出（各 heads·head_dim·2）、写修正后的输出
/// （heads·head_dim·2）；读 gathered_states（每层每 rank 几 MiB，不随 token 数变）和前缀衰减的计算没有计价。
/// 返回修正后的输出 [Tokens, heads·head_dim]。
pub fn kda_prefix_correction(name: &str, chunk_output: Tensor, query: Tensor, gathered_states: Tensor) -> Tensor {
    let output_info = dsl::tensor_info(chunk_output);
    let width = output_info.last_fixed_dimension().clone();
    let bytes = Dim::param("bytes", output_info.dtype.size_bytes());
    let op_description = KdaRowwiseOpDescription {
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

/// 前缀修正的反向：o += q·S₀ 给出 dq += do·S₀ᵀ，以及本 rank 各段对 S₀ 的梯度 dS₀ = qᵀ·do（之后在 CP 组内交换给前面的
/// rank，作为它们段末状态的梯度）。elementwise 字节占位：每 token 读输出梯度和 query（各 heads·head_dim·2）、
/// 写 dq 的修正项（heads·head_dim·2）；dS₀ 的写出不随 token 数变，没有计价。
/// 返回 (dq 的修正项 [Tokens, heads·head_dim]，各段初始状态的梯度 [段数, heads, head_dim, head_dim] fp32)。
pub fn kda_prefix_correction_backward(name: &str, output_grad: Tensor, query: Tensor, gathered_states: Tensor,
    segments_per_rank: u32) -> (Tensor, Tensor) {
    let (num_heads, head_dim) = state_heads(name, gathered_states);
    let gradient_info = dsl::tensor_info(output_grad);
    let width = gradient_info.last_fixed_dimension().clone();
    let bytes = Dim::param("bytes", gradient_info.dtype.size_bytes());
    let op_description = KdaRowwiseOpDescription {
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

struct KdaRowwiseOpDescription {
    config: ElementwiseKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for KdaRowwiseOpDescription {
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
        Ok(Box::new(BuiltKdaRowwiseOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltKdaRowwiseOp {
    name: String,
    kernel: ElementwiseKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltKdaRowwiseOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, ElementwiseKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

// ───────────────────────── chunk backward ─────────────────────────

/// 训练的 chunk KDA backward → 新契约 L1 `kda_chunk_train_backward`。读 forward 的 query / key / value / beta / gate、
/// 修正后输出的梯度、各段末状态的梯度（CP 组内交换来的 dS，FLA 的 `dht`；本 rank 用其中属于自己各段的那份）；
/// 新输出一块打包的梯度 [Tokens, 3·heads·head_dim + heads + heads·head_dim]，各段命名 "query"、"key"、"value"、
/// "beta"、"gate"（beta 的梯度按激活 dtype 记，真实是 fp32，差 heads·2 字节每 token）。
#[allow(clippy::too_many_arguments)]
pub fn kda_chunk_train_backward(name: &str, output_grad: Tensor, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gate: Tensor,
    gathered_state_grads: Tensor, segments_per_rank: u32) -> Tensor {
    let query_info = dsl::tensor_info(query);
    dsl::expect_shape(name, output_grad, &query_info.shape);
    let (num_heads, head_dim) = state_heads(name, gathered_state_grads);
    check_core_inputs(name, &[query, key, value, gate], beta, &num_heads, &head_dim);
    let width = num_heads.clone() * head_dim.clone();
    let op_description = KdaChunkTrainBackwardOpDescription {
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

struct KdaChunkTrainBackwardOpDescription {
    config: KdaChunkTrainBackwardKernelConfig,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl OpDescription for KdaChunkTrainBackwardOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_chunk_train_backward {:?} rows={:?} segments={}", self.config, self.row_count_source, self.segments_per_rank)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaChunkTrainBackwardSpec>(call_name, config.compute_dtype())?;
        let kernel = KdaChunkTrainBackwardKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaChunkTrainBackwardOp { name, kernel, row_count_source: self.row_count_source, segments_per_rank: self.segments_per_rank }))
    }
}

struct BuiltKdaChunkTrainBackwardOp {
    name: String,
    kernel: KdaChunkTrainBackwardKernel,
    row_count_source: RowCountSource,
    segments_per_rank: u32,
}

impl BuiltOp for BuiltKdaChunkTrainBackwardOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = KdaChunkTrainBackwardKernelInput {
            num_sequences: self.segments_per_rank,
            sequence_length: segment_length(batch, self.row_count_source, self.segments_per_rank),
        };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}
