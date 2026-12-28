//! 集合通信 → L1 `all_reduce` / `all_reduce_fusion`；以及 Megatron 的 f（forward 恒等，不发射 kernel）。
//! 训练的 FSDP / CP 通信 → L1 `all_gather`、`reduce_scatter`，以及 optimizer 里原地的梯度 all-reduce（`all_reduce`）。
//!
//! 训练里这些通信的消息大小都不随批次变（参数、梯度、全序列的 KV、KDA 段末状态都是常数 shape），所以 Input 是
//! 录制时定下的常数字节。

use crate::common::gpu::compute_capability;
use crate::common::Fabric;
use crate::timing::kernels::{
    AllReduceFusionKernel, AllReduceFusionKernelConfig, AllReduceFusionKernelInput, AllReduceFusionSpec, AllReduceKernel,
    AllReduceKernelConfig, AllReduceKernelInput,
};
use crate::timing::kernels::{
    AllGatherKernel, AllGatherKernelConfig, AllGatherKernelInput, AllGatherSpec, AllReduceSpec, ReduceScatterKernel, ReduceScatterKernelConfig,
    ReduceScatterKernelInput, ReduceScatterSpec,
};
use crate::timing::bridge::DType;
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Approximation, CallKind, Extent, NewOutput, Tensor};
use crate::unison::op::math::OpMath;
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::unison::op::workspace::{Workspace, WorkspaceKind, WorkspaceQuery};

/// 一个通信组：多少个 rank、走什么互联。部署决定。
#[derive(Clone, Copy, Debug)]
pub struct CommunicationGroup {
    pub rank_count: u32,
    pub fabric: Fabric,
}

/// 组内求和，每个 rank 得到完整的和。消息是 input 的全部字节（rows × 最后一维 × dtype）。
/// 组只有一个 rank 时直接返回 input，不发射 kernel（Megatron 在 world size 1 时同样直接返回）。
pub fn all_reduce(name: &str, input: Tensor, group: CommunicationGroup) -> Tensor {
    all_reduce_counted_as(name, input, dsl::tensor_info(input).dtype, group)
}

/// 同 [`all_reduce`]，但消息按 message_dtype 计字节（部署把 fp8 模型的激活按 1 字节传时用）。输出的 dtype 不变。
pub fn all_reduce_counted_as(name: &str, input: Tensor, message_dtype: DType, group: CommunicationGroup) -> Tensor {
    if group.rank_count == 1 {
        return input;
    }
    let input_info = dsl::tensor_info(input);
    let op_description = AllReduceOpDescription {
        config: AllReduceKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            fabric: group.fabric,
        },
        row_count_source: input_info.row_count_source(),
        bytes_per_row: u64::from(input_info.last_fixed_dimension().get()) * u64::from(message_dtype.size_bytes()),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input], vec![output], vec![])[0]
}

/// 各 rank 的 [rows, shard] 拼成 [rows, shard·rank_count]，用现有的 `all_reduce` 行近似：两者都是环，all-reduce 走两遍，
/// 所以消息取拼接后字节的一半。组只有一个 rank 时直接返回 input。
pub fn all_gather_as_all_reduce(name: &str, shard: Tensor, group: CommunicationGroup) -> Tensor {
    if group.rank_count == 1 {
        return shard;
    }
    let shard_info = dsl::tensor_info(shard);
    let full_width = shard_info.last_fixed_dimension().clone() * group.rank_count;
    let full_bytes_per_row = u64::from(full_width.get()) * u64::from(shard_info.dtype.size_bytes());
    assert!(full_bytes_per_row % 2 == 0, "{name}: 每行 {full_bytes_per_row} 字节不能平分");
    let op_description = AllReduceOpDescription {
        config: AllReduceKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        row_count_source: shard_info.row_count_source(),
        bytes_per_row: full_bytes_per_row / 2,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![shard_info.shape[0].clone(), Extent::Fixed(full_width)], dtype: shard_info.dtype };
    let math = OpMath::AllGatherColumns { rank_count: group.rank_count };
    dsl::record_op_with_math(name, Box::new(op_description), math, vec![shard], vec![output], vec![])[0]
        .approximated(Approximation::PriceOnly("an all-gather, priced as an all-reduce of half the gathered bytes"))
}

/// Megatron 的 f（`copy_to_tensor_parallel_region`）：forward 恒等，记一个恒等调用和一个别名，不发射 kernel、不分配。
/// 它的 backward 是一次 TP all-reduce，由组件的 backward 显式写（`all_reduce` 输入梯度）。
pub fn copy_to_tensor_parallel_region(name: &str, input: Tensor) -> Tensor {
    let output = dsl::alias(input, &format!("{name}.output"));
    dsl::record_call(CallKind::Identity, name, vec![input], vec![output], None);
    output
}

/// 组内求和，消息大小不随批次变：input 的 shape 全是常数（optimizer 的梯度范数标量）。消息是 input 的全部字节
/// （元素数 × dtype）。[`all_reduce`] 的消息按每迭代的行数算，表达不了常数 shape，所以单写一个。
/// 组只有一个 rank 时直接返回 input，不发射 kernel（同 [`all_reduce`]）。
pub fn all_reduce_fixed_shape(name: &str, input: Tensor, group: CommunicationGroup) -> Tensor {
    if group.rank_count == 1 {
        return input;
    }
    let input_info = dsl::tensor_info(input);
    let op_description = AllReduceFixedShapeOpDescription {
        config: AllReduceKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            fabric: group.fabric,
        },
        message_size_bytes: input_info.fixed_element_count() * u64::from(input_info.dtype.size_bytes()),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input], vec![output], vec![])[0]
}

struct AllReduceFixedShapeOpDescription {
    config: AllReduceKernelConfig,
    message_size_bytes: u64,
}

impl OpDescription for AllReduceFixedShapeOpDescription {
    fn fold_key(&self) -> String {
        format!("all_reduce {:?} message={}", self.config, self.message_size_bytes)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<AllReduceSpec>(call_name, config.compute_dtype())?;
        let kernel = AllReduceKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltAllReduceFixedShapeOp { name, kernel, message_size_bytes: self.message_size_bytes }))
    }
}

struct BuiltAllReduceFixedShapeOp {
    name: String,
    kernel: AllReduceKernel,
    message_size_bytes: u64,
}

impl BuiltOp for BuiltAllReduceFixedShapeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, _batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, AllReduceKernelInput { message_size_bytes: self.message_size_bytes }, active, evaluator);
    }
}

/// vLLM 的 TP all-reduce：消息放得进 FlashInfer workspace 时走 `all_reduce_fusion`（kAllReduce），超过时走另一条
/// all-reduce（`all_reduce`，NCCL 的实测曲线代替）。两个 slot 都铸出，不走的那个写零（名字 `{name}` 和 `{name}_large`）。
/// 照搬 GLM-5.3 arch：组只有一个 rank 时也照样发射这两个 slot。
pub fn fusion_or_nccl_all_reduce(name: &str, input: Tensor, group: CommunicationGroup) -> Tensor {
    fusion_or_nccl_all_reduce_up_to(name, input, group, u32::MAX)
}

/// 同 [`fusion_or_nccl_all_reduce`]，部署保证一次迭代不超过 max_rows 行：max_rows 都放得进 workspace 时另一条路径永远走不到，
/// 不铸它的 slot，也就不要求它的 profile 行。
pub fn fusion_or_nccl_all_reduce_up_to(name: &str, input: Tensor, group: CommunicationGroup, max_rows: u32) -> Tensor {
    fusion_or_nccl(name, input, group, max_rows, None)
}

/// 同 [`fusion_or_nccl_all_reduce`]，引擎自己定的一次融合发射的行数上限（SGLang 的 workspace 按行数开，不按消息字节）。
pub fn fusion_or_nccl_all_reduce_with_fused_limit(name: &str, input: Tensor, group: CommunicationGroup, fused_row_limit: u32) -> Tensor {
    fusion_or_nccl(name, input, group, u32::MAX, Some(fused_row_limit))
}

fn fusion_or_nccl(name: &str, input: Tensor, group: CommunicationGroup, max_rows: u32, fused_token_limit: Option<u32>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let row_count_source = input_info.row_count_source();
    let fused = AllReduceFusionKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        num_gpus: group.rank_count,
        hidden_dim: input_info.last_fixed_dimension().get(),
        dtype: input_info.dtype,
        fabric: group.fabric,
        fused_token_limit,
    };
    let max_fused_tokens = AllReduceFusionSpec::max_fused_tokens(&fused);
    if max_rows <= max_fused_tokens {
        let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
        return dsl::record_op(name, Box::new(AllReduceFusionOpDescription { config: fused, row_count_source }), vec![input], vec![output], vec![])[0];
    }
    let fits = BatchPredicate::row_count_at_most(row_count_source, max_fused_tokens);
    let small = dsl::when(&fits, || {
        let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
        dsl::record_op(name, Box::new(AllReduceFusionOpDescription { config: fused, row_count_source }), vec![input], vec![output], vec![])[0]
    });
    let large = dsl::when(&fits.negated(), || {
        let large_name = format!("{name}_large");
        let op_description = AllReduceOpDescription {
            config: AllReduceKernelConfig {
                backends: Vec::new(),
                gpu_name: dsl::gpu_name(),
                num_gpus: group.rank_count,
                fabric: group.fabric,
            },
            row_count_source,
            bytes_per_row: u64::from(input_info.last_fixed_dimension().get()) * u64::from(input_info.dtype.size_bytes()),
        };
        let output = NewOutput { name: format!("{large_name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
        dsl::record_op(&large_name, Box::new(op_description), vec![input], vec![output], vec![])[0]
            .approximated(Approximation::PriceOnly("the engine's other all-reduce, for messages that do not fit the FlashInfer workspace; priced on NCCL's curve"))
    });
    dsl::select(&fits, small, large, &format!("{name}.reduced"))
}

struct AllReduceFusionOpDescription {
    config: AllReduceFusionKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for AllReduceFusionOpDescription {
    fn fold_key(&self) -> String {
        format!("all_reduce_fusion {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<AllReduceFusionSpec>(call_name, config.compute_dtype())?;
        let kernel = AllReduceFusionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltAllReduceFusionOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

/// FlashInfer `comm/trtllm_mnnvl_ar.py`: three buffers used in turn, whose state is kept across calls, each with two stages of
/// the most tokens vLLM reduces through FlashInfer. vLLM sizes them once per process from the hidden width
/// (`distributed/device_communicators/flashinfer_all_reduce.py`). The allocation is rounded up to the GPU's own
/// granularity, which is not counted.
pub(super) fn mnnvl_all_reduce_workspace(config: &AllReduceFusionKernelConfig, backend: &str) -> Option<Vec<Workspace>> {
    // `FI_MNNVL_ALLREDUCE_MAX_SIZE_MB` has its own limit for these, larger than the one the kernel config knows.
    let has_tuned_limit = matches!((compute_capability(&config.gpu_name)?, config.num_gpus), ((10, 0) | (10, 3), 8) | ((10, 3), 4 | 16));
    if backend != "flashinfer_mnnvl" || has_tuned_limit || config.fused_token_limit.is_some() {
        return None;
    }
    let ranks = u64::from(config.num_gpus);
    let tokens = u64::from(AllReduceFusionSpec::max_fused_tokens(config));
    let buffer = 2 * tokens.next_multiple_of(ranks) * u64::from(config.hidden_dim) * u64::from(config.dtype.size_bytes());
    Some(vec![Workspace::shared("fi_allreduce", 3 * buffer.next_multiple_of(32), WorkspaceKind::Persistent)])
}

struct BuiltAllReduceFusionOp {
    name: String,
    kernel: AllReduceFusionKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltAllReduceFusionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, AllReduceFusionKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// See [`mnnvl_all_reduce_workspace`].
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        mnnvl_all_reduce_workspace(&self.kernel.config, query.backend)
    }
}

struct AllReduceOpDescription {
    config: AllReduceKernelConfig,
    row_count_source: RowCountSource,
    bytes_per_row: u64,
}

impl OpDescription for AllReduceOpDescription {
    fn fold_key(&self) -> String {
        format!("all_reduce {:?} message={:?}×{}", self.config, self.row_count_source, self.bytes_per_row)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<AllReduceSpec>(call_name, config.compute_dtype())?;
        let kernel = AllReduceKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltAllReduceOp { name, kernel, row_count_source: self.row_count_source, bytes_per_row: self.bytes_per_row }))
    }
}

struct BuiltAllReduceOp {
    name: String,
    kernel: AllReduceKernel,
    row_count_source: RowCountSource,
    bytes_per_row: u64,
}

impl BuiltOp for BuiltAllReduceOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let message_size_bytes = u64::from(batch.resolve_row_count(self.row_count_source)) * self.bytes_per_row;
        eval_atomic_op(&self.kernel, AllReduceKernelInput { message_size_bytes }, active, evaluator);
    }
}

// ───────────────────────── 训练：FSDP / CP 的 all-gather 与 reduce-scatter ─────────────────────────

/// 常数 shape 的字节数（每一维都必须是常数）。
fn fixed_bytes(name: &str, shape: &[Extent], dtype: DType) -> u64 {
    let elements: u64 = shape.iter().map(|extent| match extent {
        Extent::Fixed(dim) => u64::from(dim.get()),
        Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => panic!("{name}: 训练通信的消息应是常数 shape，这一维是每迭代的 {source:?}"),
    }).product();
    elements * u64::from(dtype.size_bytes())
}

fn element_count(shape: &[Extent]) -> Option<u64> {
    shape.iter().map(|extent| match extent {
        Extent::Fixed(dim) => Some(u64::from(dim.get())),
        Extent::BatchRows(_) | Extent::BatchRowsOn(..) => None,
    }).product()
}

/// CP 组内 all-gather 激活（DSA 的 latent KV 和 indexer key、KDA 的段末状态）：每个 rank 交出 local，所有 rank 得到
/// 拼起来的 full_shape（常数 shape，与 local 同 dtype）。消息是 full_shape 的全部字节（同 L1 `all_gather` 的约定）。
/// local 也是常数 shape 时检查元素数 × rank 数 = full_shape 的元素数；local 的行数随批次变时（本地 token）不检查。
pub fn all_gather(name: &str, local: Tensor, full_shape: Vec<Extent>, group: CommunicationGroup) -> Tensor {
    let local_info = dsl::tensor_info(local);
    if let (Some(local_elements), Some(full_elements)) = (element_count(&local_info.shape), element_count(&full_shape)) {
        assert_eq!(local_elements * u64::from(group.rank_count), full_elements, "{name}: {} 的元素数 × {} 个 rank 应等于完整的元素数", local_info.name, group.rank_count);
    }
    let op_description = AllGatherOpDescription {
        config: AllGatherKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        message_size_bytes: fixed_bytes(name, &full_shape, local_info.dtype),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: full_shape, dtype: local_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![local], vec![output], vec![])[0]
}

/// FSDP 的参数 all-gather（FSDP2 一个模块的全部参数一次 all-gather）：shards 里每个 (分片参数, 完整 shape) 的分片是
/// 一维的 [元素数 / rank 数]，输出各自的完整权重（新分配的临时张量，与分片同 dtype），按 shards 的顺序返回。
/// 消息是全部完整权重的字节之和；一次调用一个 kernel。分片的元素数 × rank 数必须等于完整 shape 的元素数（构建前已检查整除）。
pub fn all_gather_parameters(name: &str, shards: &[(Tensor, Vec<Dim>)], group: CommunicationGroup) -> Vec<Tensor> {
    assert!(!shards.is_empty(), "{name}: 至少一个分片");
    let mut message_size_bytes = 0;
    let mut outputs = Vec::new();
    for (shard, full_shape) in shards {
        let shard_info = dsl::tensor_info(*shard);
        let full_elements: u64 = full_shape.iter().map(|dim| u64::from(dim.get())).product();
        assert_eq!(shard_info.fixed_element_count() * u64::from(group.rank_count), full_elements,
            "{name}: {} 的元素数 × {} 个 rank 应等于完整 shape {:?} 的元素数", shard_info.name, group.rank_count, full_shape);
        message_size_bytes += full_elements * u64::from(shard_info.dtype.size_bytes());
        let local_name = dsl::strip_layer_prefix(&shard_info.name).trim_end_matches(".shard").to_string();
        outputs.push(NewOutput { name: format!("{name}.{local_name}"), shape: full_shape.iter().cloned().map(Extent::Fixed).collect(), dtype: shard_info.dtype });
    }
    let op_description = AllGatherOpDescription {
        config: AllGatherKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        message_size_bytes,
    };
    let reads = shards.iter().map(|(shard, _)| *shard).collect();
    dsl::record_op(name, Box::new(op_description), reads, outputs, vec![])
}

/// FSDP2 的 reshard（`reshard_after_forward`）：模块的 forward（或 backward）结束时释放 all-gather 来的完整权重。
/// 恒等调用，不发射 kernel、不分配：只读这些完整权重，让内存时间线把它们留到模块结束（否则每块权重在它最后一次被读
/// 之后就释放，比 FSDP 乐观）。
pub fn reshard_parameters(name: &str, gathered: &[Tensor]) {
    dsl::record_call(CallKind::Identity, name, gathered.to_vec(), vec![], None);
}

/// CP 组内 reduce-scatter 激活的梯度（DSA 全序列 latent KV 的梯度）：每个 rank 交出完整的 full（常数 shape），求和后
/// 每个 rank 得到自己那段 local_shape（与 full 同 dtype）。消息是 full 的全部字节（同 L1 `reduce_scatter` 的约定）。
pub fn reduce_scatter(name: &str, full: Tensor, local_shape: Vec<Extent>, group: CommunicationGroup) -> Tensor {
    let full_info = dsl::tensor_info(full);
    let op_description = ReduceScatterOpDescription {
        config: ReduceScatterKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        message_size_bytes: fixed_bytes(name, &full_info.shape, full_info.dtype),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: local_shape, dtype: full_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![full], vec![output], vec![])[0]
}

/// FSDP 的梯度 reduce-scatter（一个模块的全部梯度一次）：full_gradients[i] 是 shards[i] 的完整 fp32 梯度（临时张量），
/// 求和后本 rank 的一段累加进 shards[i] 的常驻 fp32 梯度缓冲（多个 micro-batch 之间累加，所以也读缓冲原来的值）。
/// 消息是全部完整梯度的字节之和。
pub fn reduce_scatter_gradients(name: &str, full_gradients: &[Tensor], shards: &[Tensor], group: CommunicationGroup) {
    assert_eq!(full_gradients.len(), shards.len(), "{name}: 每个分片一个完整梯度");
    assert!(!shards.is_empty(), "{name}: 至少一个分片");
    let mut message_size_bytes = 0;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for (full_gradient, shard) in full_gradients.iter().zip(shards) {
        let full_info = dsl::tensor_info(*full_gradient);
        let buffer = dsl::parameter_gradient_buffer(*shard);
        assert_eq!(full_info.dtype, DType::Fp32, "{name}: 完整梯度 {} 应是 fp32", full_info.name);
        assert_eq!(full_info.fixed_element_count(), dsl::tensor_info(buffer).fixed_element_count() * u64::from(group.rank_count),
            "{name}: {} 的元素数应是分片的 {} 倍", full_info.name, group.rank_count);
        message_size_bytes += fixed_bytes(name, &full_info.shape, full_info.dtype);
        reads.extend([*full_gradient, buffer]);
        writes.push(buffer);
    }
    let op_description = ReduceScatterOpDescription {
        config: ReduceScatterKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        message_size_bytes,
    };
    dsl::record_op(name, Box::new(op_description), reads, vec![], writes);
}

/// 跨副本的梯度 all-reduce（HSDP 的 replicate 维）：这些常驻 fp32 梯度缓冲原地求和，一次调用。消息是它们的字节之和。
/// 组只有一个 rank 时不发射 kernel。
pub fn all_reduce_gradients(name: &str, gradient_buffers: &[Tensor], group: CommunicationGroup) {
    if group.rank_count == 1 {
        return;
    }
    let message_size_bytes = gradient_buffers.iter().map(|buffer| {
        let buffer_info = dsl::tensor_info(*buffer);
        fixed_bytes(name, &buffer_info.shape, buffer_info.dtype)
    }).sum();
    let op_description = AllReduceFixedShapeOpDescription {
        config: AllReduceKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        message_size_bytes,
    };
    dsl::record_op(name, Box::new(op_description), gradient_buffers.to_vec(), vec![], gradient_buffers.to_vec());
}

/// 几个 fp32 标量（各段梯度的平方范数）拼成一个小张量，组内求和一次，输出全局的范数（[1] fp32）。消息是 标量数 × 4 字节。
pub fn all_reduce_scalars(name: &str, scalars: &[Tensor], group: CommunicationGroup) -> Tensor {
    for scalar in scalars {
        assert_eq!(dsl::tensor_info(*scalar).fixed_element_count(), 1, "{name}: {} 不是标量", dsl::tensor_info(*scalar).name);
    }
    let op_description = AllReduceFixedShapeOpDescription {
        config: AllReduceKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        message_size_bytes: scalars.len() as u64 * u64::from(DType::Fp32.size_bytes()),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::Fixed(Dim::lit(1))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), scalars.to_vec(), vec![output], vec![])[0]
}

struct AllGatherOpDescription {
    config: AllGatherKernelConfig,
    message_size_bytes: u64,
}

impl OpDescription for AllGatherOpDescription {
    fn fold_key(&self) -> String {
        format!("all_gather {:?} message={}", self.config, self.message_size_bytes)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<AllGatherSpec>(call_name, config.compute_dtype())?;
        let kernel = AllGatherKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltAllGatherOp { name, kernel, message_size_bytes: self.message_size_bytes }))
    }
}

struct BuiltAllGatherOp {
    name: String,
    kernel: AllGatherKernel,
    message_size_bytes: u64,
}

impl BuiltOp for BuiltAllGatherOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, _batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, AllGatherKernelInput { message_size_bytes: self.message_size_bytes }, active, evaluator);
    }
}

struct ReduceScatterOpDescription {
    config: ReduceScatterKernelConfig,
    message_size_bytes: u64,
}

impl OpDescription for ReduceScatterOpDescription {
    fn fold_key(&self) -> String {
        format!("reduce_scatter {:?} message={}", self.config, self.message_size_bytes)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ReduceScatterSpec>(call_name, config.compute_dtype())?;
        let kernel = ReduceScatterKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltReduceScatterOp { name, kernel, message_size_bytes: self.message_size_bytes }))
    }
}

struct BuiltReduceScatterOp {
    name: String,
    kernel: ReduceScatterKernel,
    message_size_bytes: u64,
}

impl BuiltOp for BuiltReduceScatterOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, _batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, ReduceScatterKernelInput { message_size_bytes: self.message_size_bytes }, active, evaluator);
    }
}
