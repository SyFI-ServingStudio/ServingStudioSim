//! Collectives → L1 `all_reduce` / `all_reduce_fusion`, and Megatron's f (identity in forward, launches no kernel). FSDP / CP communication
//! in training → L1 `all_gather`, `reduce_scatter`, and the optimizer's in-place gradient all-reduce (`all_reduce`).
//!
//! In training these message sizes do not vary by batch (parameters, gradients, full-sequence KV and KDA segment-end states all have
//! constant shapes), so the Input is a constant byte count fixed at recording.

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

/// A communication group: how many ranks, over which interconnect. Set by the deployment.
#[derive(Clone, Copy, Debug)]
pub struct CommunicationGroup {
    pub rank_count: u32,
    pub fabric: Fabric,
}

/// Sum within the group; every rank gets the full sum. The message is all of input's bytes (rows × last dimension × dtype).
/// With one rank it returns input and launches no kernel (Megatron also returns directly at world size 1).
pub fn all_reduce(name: &str, input: Tensor, group: CommunicationGroup) -> Tensor {
    all_reduce_counted_as(name, input, dsl::tensor_info(input).dtype, group)
}

/// Like [`all_reduce`], but the message counts message_dtype bytes (an fp8 model's activations sent as 1 byte). Output dtype is unchanged.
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

/// Concatenates the ranks' [rows, shard] into [rows, shard·rank_count], approximated with `all_reduce` rows: both are rings and all-reduce
/// goes around twice, so the message is half the concatenated bytes. With one rank it returns input.
pub fn all_gather_as_all_reduce(name: &str, shard: Tensor, group: CommunicationGroup) -> Tensor {
    if group.rank_count == 1 {
        return shard;
    }
    let shard_info = dsl::tensor_info(shard);
    let full_width = shard_info.last_fixed_dimension().clone() * group.rank_count;
    let full_bytes_per_row = u64::from(full_width.get()) * u64::from(shard_info.dtype.size_bytes());
    assert!(full_bytes_per_row % 2 == 0, "{name}: {full_bytes_per_row} bytes per row cannot be halved");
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

/// Megatron's f (`copy_to_tensor_parallel_region`): identity in forward, recorded as an identity call and an alias; no launch, no
/// allocation. Its backward is one TP all-reduce, which the component's backward writes explicitly (`all_reduce` on the input gradient).
pub fn copy_to_tensor_parallel_region(name: &str, input: Tensor) -> Tensor {
    let output = dsl::alias(input, &format!("{name}.output"));
    dsl::record_call(CallKind::Identity, name, vec![input], vec![output], None);
    output
}

/// Sum within the group for a constant-shape input (the optimizer's gradient-norm scalar). The message is all of input's bytes (elements ×
/// dtype). [`all_reduce`] sizes its message by the iteration's row count and cannot express a constant shape, hence this separate op.
/// With one rank it returns input and launches no kernel, like [`all_reduce`].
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

/// vLLM's TP all-reduce: `all_reduce_fusion` (kAllReduce) when the message fits the FlashInfer workspace, otherwise the other all-reduce
/// (`all_reduce`, using the measured NCCL curve). Both slots are created, named `{name}` and `{name}_large`; the one not taken writes zero.
/// A one-rank group launches them too.
pub fn fusion_or_nccl_all_reduce(name: &str, input: Tensor, group: CommunicationGroup) -> Tensor {
    fusion_or_nccl_all_reduce_up_to(name, input, group, u32::MAX)
}

/// Like [`fusion_or_nccl_all_reduce`], for deployments that guarantee at most max_rows rows per iteration: when max_rows fits the
/// workspace, the other path is unreachable, so its slot is not created and its profile rows are not required.
pub fn fusion_or_nccl_all_reduce_up_to(name: &str, input: Tensor, group: CommunicationGroup, max_rows: u32) -> Tensor {
    fusion_or_nccl(name, input, group, max_rows, None)
}

/// Like [`fusion_or_nccl_all_reduce`], with the engine's own row limit per fused launch (SGLang sizes its workspace by rows, not bytes).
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
    dsl::if_else(&fits, &format!("{name}.reduced"), || {
        let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
        dsl::record_op(name, Box::new(AllReduceFusionOpDescription { config: fused, row_count_source }), vec![input], vec![output], vec![])[0]
    }, || {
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
    })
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

// ───────────────────────── Training: FSDP / CP all-gather and reduce-scatter ─────────────────────────

/// Bytes of a constant shape (every dimension must be constant).
fn fixed_bytes(name: &str, shape: &[Extent], dtype: DType) -> u64 {
    let elements: u64 = shape.iter().map(|extent| match extent {
        Extent::Fixed(dim) => u64::from(dim.get()),
        Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => panic!("{name}: a training message should have a constant shape, but this dimension is the per-iteration {source:?}"),
    }).product();
    elements * u64::from(dtype.size_bytes())
}

fn element_count(shape: &[Extent]) -> Option<u64> {
    shape.iter().map(|extent| match extent {
        Extent::Fixed(dim) => Some(u64::from(dim.get())),
        Extent::BatchRows(_) | Extent::BatchRowsOn(..) => None,
    }).product()
}

/// All-gather of activations in the CP group (DSA latent KV and indexer keys, KDA segment-end states): each rank gives local, all ranks get
/// the concatenated full_shape (constant, same dtype as local). The message is all bytes of full_shape, as L1 `all_gather` defines it. If
/// local is also constant, its elements × rank count must equal full_shape's; if its rows vary by batch (local tokens) this is not checked.
pub fn all_gather(name: &str, local: Tensor, full_shape: Vec<Extent>, group: CommunicationGroup) -> Tensor {
    let local_info = dsl::tensor_info(local);
    if let (Some(local_elements), Some(full_elements)) = (element_count(&local_info.shape), element_count(&full_shape)) {
        assert_eq!(local_elements * u64::from(group.rank_count), full_elements, "{name}: elements of {} × {} ranks should equal the full element count", local_info.name, group.rank_count);
    }
    let op_description = AllGatherOpDescription {
        config: AllGatherKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        message_size_bytes: fixed_bytes(name, &full_shape, local_info.dtype),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: full_shape, dtype: local_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![local], vec![output], vec![])[0]
}

/// FSDP parameter all-gather (FSDP2: one for all of a module's parameters). shards holds (sharded parameter, full shape), each shard 1-D
/// [elements / rank count]; returns the full weights in order (new temporaries, the shard's dtype). One kernel per call; the message is the
/// sum of their bytes. Shard elements × rank count must equal the full shape's (divisibility is checked before build).
pub fn all_gather_parameters(name: &str, shards: &[(Tensor, Vec<Dim>)], group: CommunicationGroup) -> Vec<Tensor> {
    assert!(!shards.is_empty(), "{name}: needs at least one shard");
    let mut message_size_bytes = 0;
    let mut outputs = Vec::new();
    for (shard, full_shape) in shards {
        let shard_info = dsl::tensor_info(*shard);
        let full_elements: u64 = full_shape.iter().map(|dim| u64::from(dim.get())).product();
        assert_eq!(shard_info.fixed_element_count() * u64::from(group.rank_count), full_elements,
            "{name}: elements of {} × {} ranks should equal the elements of the full shape {:?}", shard_info.name, group.rank_count, full_shape);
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

/// FSDP2's reshard (`reshard_after_forward`): frees the all-gathered full weights when the module's forward (or backward) ends.
/// An identity call with no launch or allocation: reading the weights here keeps them in the memory timeline until the module ends
/// (otherwise each would be freed after its last read, which is more optimistic than FSDP).
pub fn reshard_parameters(name: &str, gathered: &[Tensor]) {
    dsl::record_call(CallKind::Identity, name, gathered.to_vec(), vec![], None);
}

/// Reduce-scatter of an activation's gradient in the CP group (DSA full-sequence latent KV): each rank gives full (constant shape) and gets
/// its own local_shape of the sum (same dtype). The message is all bytes of full, as L1 `reduce_scatter` defines it.
pub fn reduce_scatter(name: &str, full: Tensor, local_shape: Vec<Extent>, group: CommunicationGroup) -> Tensor {
    let full_info = dsl::tensor_info(full);
    let op_description = ReduceScatterOpDescription {
        config: ReduceScatterKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        message_size_bytes: fixed_bytes(name, &full_info.shape, full_info.dtype),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: local_shape, dtype: full_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![full], vec![output], vec![])[0]
}

/// FSDP gradient reduce-scatter (once for all of a module's gradients): full_gradients[i] is the full fp32 gradient (a temporary) of
/// shards[i]; this rank's part of the sum is added into shards[i]'s resident fp32 gradient buffer (accumulated over micro-batches, so the
/// old value is read too). The message is the sum of all full gradients' bytes.
pub fn reduce_scatter_gradients(name: &str, full_gradients: &[Tensor], shards: &[Tensor], group: CommunicationGroup) {
    assert_eq!(full_gradients.len(), shards.len(), "{name}: needs one full gradient per shard");
    assert!(!shards.is_empty(), "{name}: needs at least one shard");
    let mut message_size_bytes = 0;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for (full_gradient, shard) in full_gradients.iter().zip(shards) {
        let full_info = dsl::tensor_info(*full_gradient);
        let buffer = dsl::parameter_gradient_buffer(*shard);
        assert_eq!(full_info.dtype, DType::Fp32, "{name}: full gradient {} should be fp32", full_info.name);
        assert_eq!(full_info.fixed_element_count(), dsl::tensor_info(buffer).fixed_element_count() * u64::from(group.rank_count),
            "{name}: {} should have the shard's element count × {}", full_info.name, group.rank_count);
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

/// Gradient all-reduce across replicas (HSDP's replicate dimension): sums these resident fp32 gradient buffers in place in one call. The
/// message is the sum of their bytes. With one rank it launches no kernel.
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

/// Packs fp32 scalars (squared gradient norms) into one tensor and sums it in the group; returns the global norm ([1] fp32). The message is
/// scalars × 4 bytes.
pub fn all_reduce_scalars(name: &str, scalars: &[Tensor], group: CommunicationGroup) -> Tensor {
    for scalar in scalars {
        assert_eq!(dsl::tensor_info(*scalar).fixed_element_count(), 1, "{name}: {} is not a scalar", dsl::tensor_info(*scalar).name);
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
