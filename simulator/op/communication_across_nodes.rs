//! Cross-node collectives, priced in L2 from the measured curve of L1 `p2p_inter` (one send / recv between GPUs on two nodes, via the NIC).
//!
//! Why not L1 `all_gather` / `reduce_scatter` / `all_reduce` / `moe_alltoall`: the only cross-node (fabric infiniband) rows in profile.db
//! are `p2p_inter` (NVIDIA H200, nccl, 1 KB–256 MB, about 48.7 GB/s for large messages, i.e. a 400G NIC); there are none for collectives.
//! So collectives are broken into point-to-point steps here:
//! - ring all-gather / reduce-scatter, group size N: N−1 steps, each GPU sending message/N to the next while receiving message/N from the
//!   previous (the NIC is full duplex). Time = (N−1) × p2p(message/N). Reduce-scatter's adds are not priced (memory far outruns the NIC);
//! - ring all-reduce = reduce-scatter + all-gather: 2(N−1) steps, time = 2(N−1) × p2p(message/N);
//! - the cross-node part of EP all-to-all: see [`moe_alltoall_across_nodes`].
//!
//! Cost tree: a ring is `Scale{steps}` around one `p2p_inter` leaf (the leaf is the time of one step).
//!
//! Every GPU has its own NIC (DGX B200: 8 × 400G), and the 8 GPUs of a node each run their own ring without sharing bandwidth, so the
//! single-pair p2p curve applies.
//!
//! GPU model: the p2p_inter config's `gpu_name` is the deployment parameter `cross_node_profile_gpu` (default "NVIDIA H200"), not the
//! deployment's GPU. Cross-node time is NIC-bound, so the GPU does not matter; switch to the deployment's GPU once B200 is measured.

use kernel::bridge::DType;
use kernel::kernels::moe_alltoall::MoeAlltoallDirection;
use common::Fabric;
use kernel::kernels::{
    MoeAlltoallKernel, MoeAlltoallKernelConfig, MoeAlltoallKernelInput, MoeAlltoallSpec, P2pInterKernel, P2pInterKernelConfig, P2pInterKernelInput,
    P2pInterSpec,
};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Approximation, Extent, NewOutput, Tensor};
use crate::moe_train::ExpertParallelTraining;
use crate::{eval_atomic_op, BuiltOp, CommunicationGroup, OpDescription};

/// Which GPU's p2p_inter curve to use when the deployment gives none: only H200 has cross-node rows in profile.db.
pub const DEFAULT_CROSS_NODE_PROFILE_GPU: &str = "NVIDIA H200";

/// Bytes of a constant shape (every dimension must be constant). Same as `fixed_bytes` in communication.rs (repetition over abstraction).
fn fixed_bytes(name: &str, shape: &[Extent], dtype: DType) -> u64 {
    let elements: u64 = shape.iter().map(|extent| match extent {
        Extent::Fixed(dim) => u64::from(dim.get()),
        Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => panic!("{name}: a cross-node training message should have a constant shape, but this dimension is the per-iteration {source:?}"),
    }).product();
    elements * u64::from(dtype.size_bytes())
}

fn p2p_inter_config(group: CommunicationGroup, cross_node_profile_gpu: &str) -> P2pInterKernelConfig {
    assert_eq!(group.fabric, Fabric::Infiniband, "cross-node ops are only for groups across nodes (infiniband)");
    P2pInterKernelConfig { backends: Vec::new(), gpu_name: cross_node_profile_gpu.to_string(), fabric: group.fabric }
}

// ───────────────────────── ring: all-gather / reduce-scatter / all-reduce ─────────────────────────

/// FSDP parameter all-gather with the group across nodes. Values as in [`all_gather_parameters`](crate::all_gather_parameters)
/// (shards holds (sharded parameter, full shape); returns the full weights in shards order).
/// Priced as a ring: message = the sum of all full weights' bytes, time = (N−1) × p2p_inter(message / N).
pub fn all_gather_parameters_across_nodes(name: &str, shards: &[(Tensor, Vec<Dim>)], group: CommunicationGroup, cross_node_profile_gpu: &str)
    -> Vec<Tensor> {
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
    let op_description = RingOverP2pInterOpDescription {
        collective: "all_gather",
        config: p2p_inter_config(group, cross_node_profile_gpu),
        step_count: group.rank_count - 1,
        bytes_per_step: message_size_bytes / u64::from(group.rank_count),
    };
    let reads = shards.iter().map(|(shard, _)| *shard).collect();
    dsl::record_op(name, Box::new(op_description), reads, outputs, vec![])
}

/// FSDP gradient reduce-scatter, group across nodes. Values as in [`reduce_scatter_gradients`](crate::reduce_scatter_gradients)
/// (this rank's part of the summed full_gradients[i] is added into shards[i]'s resident fp32 gradient buffer).
/// Priced as a ring: message = the sum of all full fp32 gradients' bytes, time = (N−1) × p2p_inter(message / N); the adds are not priced.
pub fn reduce_scatter_gradients_across_nodes(name: &str, full_gradients: &[Tensor], shards: &[Tensor], group: CommunicationGroup,
    cross_node_profile_gpu: &str) {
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
    let op_description = RingOverP2pInterOpDescription {
        collective: "reduce_scatter",
        config: p2p_inter_config(group, cross_node_profile_gpu),
        step_count: group.rank_count - 1,
        bytes_per_step: message_size_bytes / u64::from(group.rank_count),
    };
    dsl::record_op(name, Box::new(op_description), reads, vec![], writes);
}

/// Gradient all-reduce across replicas (HSDP's replicate dimension) with the group across nodes. Values as in
/// [`all_reduce_gradients`](crate::all_reduce_gradients) (sums these resident fp32 gradient buffers in place). Priced as a ring
/// all-reduce (reduce-scatter + all-gather): message = the sum of the buffers' bytes, time = 2(N−1) × p2p_inter(message / N). With one rank
/// it launches no kernel.
pub fn all_reduce_gradients_across_nodes(name: &str, gradient_buffers: &[Tensor], group: CommunicationGroup, cross_node_profile_gpu: &str) {
    if group.rank_count == 1 {
        return;
    }
    let message_size_bytes: u64 = gradient_buffers.iter().map(|buffer| {
        let buffer_info = dsl::tensor_info(*buffer);
        fixed_bytes(name, &buffer_info.shape, buffer_info.dtype)
    }).sum();
    let op_description = RingOverP2pInterOpDescription {
        collective: "all_reduce",
        config: p2p_inter_config(group, cross_node_profile_gpu),
        step_count: 2 * (group.rank_count - 1),
        bytes_per_step: message_size_bytes / u64::from(group.rank_count),
    };
    dsl::record_op(name, Box::new(op_description), gradient_buffers.to_vec(), vec![], gradient_buffers.to_vec());
}

/// One collective on a ring: step_count steps, each one p2p_inter of bytes_per_step bytes.
struct RingOverP2pInterOpDescription {
    /// Used only in the fold key and the description: "all_gather", "reduce_scatter", "all_reduce".
    collective: &'static str,
    config: P2pInterKernelConfig,
    step_count: u32,
    bytes_per_step: u64,
}

impl OpDescription for RingOverP2pInterOpDescription {
    fn fold_key(&self) -> String {
        format!("{}_across_nodes {:?} steps={} bytes_per_step={}", self.collective, self.config, self.step_count, self.bytes_per_step)
    }
    fn approximation(&self) -> Option<Approximation> {
        Some(Approximation::PriceOnly("no cross-node collective is measured: a ring of sends, each at the measured rate of one send between two nodes"))
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<P2pInterSpec>(call_name, config.compute_dtype())?;
        let kernel = P2pInterKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRingOverP2pInterOp { name, kernel, step_count: self.step_count, bytes_per_step: self.bytes_per_step }))
    }
}

struct BuiltRingOverP2pInterOp {
    name: String,
    kernel: P2pInterKernel,
    step_count: u32,
    bytes_per_step: u64,
}

impl BuiltOp for BuiltRingOverP2pInterOp {
    /// One leaf (the p2p of one step) times the step count.
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let step = builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config());
        CostNode::Scale { n: self.step_count, child: Box::new(step) }
    }
    fn eval(&self, _batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, P2pInterKernelInput { message_size_bytes: self.bytes_per_step }, active, evaluator);
    }
}

// ───────────────────────── EP all-to-all with the group across nodes ─────────────────────────

/// All-to-all (dispatch / combine) when the EP group crosses nodes. Values as in
/// [`moe_alltoall`](crate::moe_train::moe_alltoall).
///
/// Two segments, as in DeepEP internode:
/// 1. across nodes (RDMA): each token sends one row to each remote node it needs (deduplicated by node), to the GPU with the same index
///    there, through this GPU's own NIC;
/// 2. within the node (NVLink): the same-index GPU forwards received rows to the GPUs holding the experts (local tokens start here).
///
/// Combine is the mirror: first merge the outputs of a node's experts into one row (NVLink), then send it back by node (RDMA); same bytes.
///
/// Bytes each GPU sends through its NIC in the cross-node segment (uniform routing, deduplicated by node; node count G = ep / GPUs per
/// node, experts per node E_node = experts E / G, top_k = k):
/// - probability that a token selects a given remote node: p = 1 − Π_{i=0}^{k−1} (E − E_node − i) / (E − i)
///   (complement of all k experts, drawn without replacement, missing that node);
/// - mean remote nodes per token = (G − 1) · p;
/// - bytes B = local tokens · (G − 1) · p · hidden · 2 (bf16).
///
/// Time = p2p_inter(B): rows to all G − 1 remote nodes go through the same NIC, so they count as one send of B bytes (NIC-bound).
///
/// The in-node segment uses L1 `moe_alltoall` (NVLink, ep_size = GPUs per node, slot_count = E_node). Rows each GPU forwards = local tokens
/// × distinct target GPUs per token in the whole EP group ([`ExpertParallelTraining::wire_rows`]: on each node a token reaches, the
/// same-index GPU forwards one row to every selected GPU; by symmetry each GPU forwards as many rows as its own tokens have targets).
/// Approximations: the row a GPU forwards to itself is not subtracted; `moe_alltoall` fan-out is measured at (top_k, E_node), larger than
/// the real in-node one.
///
/// The segments add up in series (Sum in the cost tree). DeepEP internode actually pipelines them (NVLink forwarding starts as soon as an
/// RDMA chunk arrives), so the real time is closer to the larger of the two; the serial sum is conservative.
#[allow(clippy::too_many_arguments)]
pub fn moe_alltoall_across_nodes(name: &str, input: Tensor, routing: Tensor, output_shape: Vec<Extent>, direction: MoeAlltoallDirection,
    expert_parallel: &ExpertParallelTraining, gpus_per_node: u32, cross_node_profile_gpu: &str) -> Tensor {
    let ep_size = expert_parallel.group.rank_count;
    assert!(gpus_per_node > 0 && ep_size > gpus_per_node && ep_size % gpus_per_node == 0, "{name}: EP {ep_size} should span a whole number of nodes, more than one ({gpus_per_node} GPUs per node)");
    let node_count = ep_size / gpus_per_node;
    assert!(expert_parallel.num_experts.is_multiple_of(node_count), "{name}: {} experts do not divide over {node_count} nodes", expert_parallel.num_experts);
    let experts_per_node = expert_parallel.num_experts / node_count;
    let input_info = dsl::tensor_info(input);
    assert_eq!(input_info.dtype, DType::Bf16, "{name}: the exchange is modeled for bf16");
    let hidden = input_info.last_fixed_dimension().clone();
    // Per forwarded row: combine's input is [rows, top_k, hidden], of which a rank forwards one row per target.
    let hidden_bytes = u64::from(hidden.get()) * u64::from(DType::Bf16.size_bytes());
    let op_description = MoeAlltoallAcrossNodesOpDescription {
        across_nodes: p2p_inter_config(expert_parallel.group, cross_node_profile_gpu),
        within_node: MoeAlltoallKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            ep_size: gpus_per_node,
            top_k: expert_parallel.top_k,
            slot_count: experts_per_node,
            hidden_bytes: hidden * DType::Bf16.size_bytes(),
            direction,
            fabric: Fabric::Nvlink,
            max_rows: Some(super::moe_train::TRAINING_MAX_ALLTOALL_ROWS),
        },
        row_count_source: input_info.row_count_source(),
        remote_nodes_per_token: remote_nodes_per_token(expert_parallel.num_experts, experts_per_node, expert_parallel.top_k, node_count),
        hidden_bytes,
        expert_parallel: expert_parallel.clone(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: output_shape, dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input, routing], vec![output], vec![])[0]
}

/// Mean remote nodes per token, (G − 1) · p; for p see [`moe_alltoall_across_nodes`].
pub fn remote_nodes_per_token(num_experts: u32, experts_per_node: u32, top_k: u32, node_count: u32) -> f64 {
    let mut none_on_node = 1.0_f64;
    for selection in 0..top_k {
        let outside = i64::from(num_experts) - i64::from(experts_per_node) - i64::from(selection);
        if outside <= 0 {
            none_on_node = 0.0;
            break;
        }
        none_on_node *= outside as f64 / f64::from(num_experts - selection);
    }
    f64::from(node_count - 1) * (1.0 - none_on_node)
}

struct MoeAlltoallAcrossNodesOpDescription {
    across_nodes: P2pInterKernelConfig,
    within_node: MoeAlltoallKernelConfig,
    row_count_source: RowCountSource,
    remote_nodes_per_token: f64,
    hidden_bytes: u64,
    expert_parallel: ExpertParallelTraining,
}

impl OpDescription for MoeAlltoallAcrossNodesOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_alltoall_across_nodes {:?} {:?} rows={:?} remote_nodes_per_token={} hidden_bytes={} destinations_per_token={}", self.across_nodes,
            self.within_node, self.row_count_source, self.remote_nodes_per_token, self.hidden_bytes, self.expert_parallel.destinations_per_token())
    }
    fn approximation(&self) -> Option<Approximation> {
        Some(Approximation::PriceOnly("no cross-node all-to-all is measured: one send between two nodes, then an all-to-all in the node, one after the other though the engine overlaps them"))
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut across_nodes_config = self.across_nodes.clone();
        across_nodes_config.backends = backend_defaults.backends_for::<P2pInterSpec>(call_name, across_nodes_config.compute_dtype())?;
        let across_nodes = P2pInterKernel::build(format!("{name}.across_nodes"), across_nodes_config, bridge)?;
        let mut within_node_config = self.within_node.clone();
        within_node_config.backends = backend_defaults.backends_for::<MoeAlltoallSpec>(call_name, within_node_config.compute_dtype())?;
        let within_node = MoeAlltoallKernel::build(format!("{name}.within_node"), within_node_config, bridge)?;
        Ok(Box::new(BuiltMoeAlltoallAcrossNodesOp {
            name,
            across_nodes,
            within_node,
            row_count_source: self.row_count_source,
            remote_nodes_per_token: self.remote_nodes_per_token,
            hidden_bytes: self.hidden_bytes,
            expert_parallel: self.expert_parallel.clone(),
        }))
    }
}

struct BuiltMoeAlltoallAcrossNodesOp {
    name: String,
    across_nodes: P2pInterKernel,
    within_node: MoeAlltoallKernel,
    row_count_source: RowCountSource,
    remote_nodes_per_token: f64,
    hidden_bytes: u64,
    expert_parallel: ExpertParallelTraining,
}

impl BuiltOp for BuiltMoeAlltoallAcrossNodesOp {
    /// Two leaves in series: across nodes (p2p_inter), within the node (moe_alltoall).
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            builder.leaf(format!("{}.across_nodes", self.name), self.across_nodes.kind(), self.across_nodes.describe_config()),
            builder.leaf(format!("{}.within_node", self.name), self.within_node.kind(), self.within_node.describe_config()),
        ])
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let tokens = batch.resolve_row_count(self.row_count_source);
        let nic_bytes = (f64::from(tokens) * self.remote_nodes_per_token).round() as u64 * self.hidden_bytes;
        eval_atomic_op(&self.across_nodes, P2pInterKernelInput { message_size_bytes: nic_bytes }, active, evaluator);
        let rows = self.expert_parallel.wire_rows(tokens);
        eval_atomic_op(&self.within_node, MoeAlltoallKernelInput { max_send_rows: rows, max_recv_rows: rows }, active, evaluator);
    }
}
