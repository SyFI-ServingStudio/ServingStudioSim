//! 跨节点的集合通信：都用 L1 `p2p_inter`（两块不同节点的 GPU 之间一次 send / recv，经网卡）的实测曲线，在 L2 组合计价。
//!
//! 为什么不用 L1 `all_gather` / `reduce_scatter` / `all_reduce` / `moe_alltoall`：profile.db 里跨节点（fabric infiniband）
//! 只有 `p2p_inter` 的行（NVIDIA H200，nccl，1 KB–256 MB，大消息约 48.7 GB/s，即 400G 网卡），没有跨节点的集合通信行。
//! 所以这里把集合通信拆成点对点的步数：
//! - ring all-gather / reduce-scatter，组大小 N：N−1 步，每步每块 GPU 向下一块发 消息/N、从上一块收 消息/N（同时进行，
//!   网卡全双工）。时间 = (N−1) × p2p(消息/N)。reduce-scatter 每步的加法不计（显存带宽上远快于网卡）；
//! - ring all-reduce = reduce-scatter + all-gather：2(N−1) 步，时间 = 2(N−1) × p2p(消息/N)；
//! - EP 的 all-to-all 跨节点部分：见 [`moe_alltoall_across_nodes`]。
//!
//! cost tree 的形状：ring 是 `Scale{步数}` 包一个 `p2p_inter` leaf（leaf 是一步的时间）。
//!
//! 每块 GPU 有自己的网卡（DGX B200：8 × 400G），同一节点的 8 块 GPU 各跑各的 ring，互不分带宽，所以用单对 GPU 的
//! p2p 曲线。
//!
//! GPU 型号：p2p_inter 的 config 的 `gpu_name` 取部署参数 `cross_node_profile_gpu`（默认 "NVIDIA H200"），不是部署的
//! GPU。跨节点的时间受网卡限制，GPU 型号不影响；B200 上实测之后改回部署的 GPU。

use crate::timing::bridge::DType;
use crate::timing::kernels::moe_alltoall::MoeAlltoallDirection;
use crate::common::Fabric;
use crate::timing::kernels::{
    MoeAlltoallKernel, MoeAlltoallKernelConfig, MoeAlltoallKernelInput, MoeAlltoallSpec, P2pInterKernel, P2pInterKernelConfig, P2pInterKernelInput,
    P2pInterSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::moe_train::ExpertParallelTraining;
use crate::unison::op::{eval_atomic_op, BuiltOp, CommunicationGroup, OpDescription};

/// 部署没给时 p2p_inter 查哪块 GPU 的曲线：profile.db 里只有 H200 的跨节点行。
pub const DEFAULT_CROSS_NODE_PROFILE_GPU: &str = "NVIDIA H200";

/// 常数 shape 的字节数（每一维都必须是常数）。同 communication.rs 的 `fixed_bytes`（重复优于抽象）。
fn fixed_bytes(name: &str, shape: &[Extent], dtype: DType) -> u64 {
    let elements: u64 = shape.iter().map(|extent| match extent {
        Extent::Fixed(dim) => u64::from(dim.get()),
        Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => panic!("{name}: 跨节点训练通信的消息应是常数 shape，这一维是每迭代的 {source:?}"),
    }).product();
    elements * u64::from(dtype.size_bytes())
}

fn p2p_inter_config(group: CommunicationGroup, cross_node_profile_gpu: &str) -> P2pInterKernelConfig {
    assert_eq!(group.fabric, Fabric::Infiniband, "跨节点的 op 只用于跨节点（infiniband）的组");
    P2pInterKernelConfig { backends: Vec::new(), gpu_name: cross_node_profile_gpu.to_string(), fabric: group.fabric }
}

// ───────────────────────── ring：all-gather / reduce-scatter / all-reduce ─────────────────────────

/// FSDP 的参数 all-gather，组跨节点：值的语义同 [`all_gather_parameters`](crate::unison::op::all_gather_parameters)
/// （shards 里每个 (分片参数, 完整 shape)，输出各自的完整权重，按 shards 的顺序返回）。
/// 计价：ring，消息 = 全部完整权重的字节之和，时间 = (N−1) × p2p_inter(消息 / N)。
pub fn all_gather_parameters_across_nodes(name: &str, shards: &[(Tensor, Vec<Dim>)], group: CommunicationGroup, cross_node_profile_gpu: &str)
    -> Vec<Tensor> {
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
    let op_description = RingOverP2pInterOpDescription {
        collective: "all_gather",
        config: p2p_inter_config(group, cross_node_profile_gpu),
        step_count: group.rank_count - 1,
        bytes_per_step: message_size_bytes / u64::from(group.rank_count),
    };
    let reads = shards.iter().map(|(shard, _)| *shard).collect();
    dsl::record_op(name, Box::new(op_description), reads, outputs, vec![])
}

/// FSDP 的梯度 reduce-scatter，组跨节点：值的语义同 [`reduce_scatter_gradients`](crate::unison::op::reduce_scatter_gradients)
/// （full_gradients[i] 求和后本 rank 的一段累加进 shards[i] 的常驻 fp32 梯度缓冲）。
/// 计价：ring，消息 = 全部完整 fp32 梯度的字节之和，时间 = (N−1) × p2p_inter(消息 / N)；每步的加法不计。
pub fn reduce_scatter_gradients_across_nodes(name: &str, full_gradients: &[Tensor], shards: &[Tensor], group: CommunicationGroup,
    cross_node_profile_gpu: &str) {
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
    let op_description = RingOverP2pInterOpDescription {
        collective: "reduce_scatter",
        config: p2p_inter_config(group, cross_node_profile_gpu),
        step_count: group.rank_count - 1,
        bytes_per_step: message_size_bytes / u64::from(group.rank_count),
    };
    dsl::record_op(name, Box::new(op_description), reads, vec![], writes);
}

/// 跨副本的梯度 all-reduce（HSDP 的 replicate 维），组跨节点：值的语义同
/// [`all_reduce_gradients`](crate::unison::op::all_reduce_gradients)（这些常驻 fp32 梯度缓冲原地求和）。
/// 计价：ring all-reduce（reduce-scatter + all-gather），消息 = 缓冲的字节之和，时间 = 2(N−1) × p2p_inter(消息 / N)。
/// 组只有一个 rank 时不发射 kernel。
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

/// ring 上的一个集合通信：step_count 步，每步一次 bytes_per_step 字节的 p2p_inter。
struct RingOverP2pInterOpDescription {
    /// 只用于折叠键和描述："all_gather"、"reduce_scatter"、"all_reduce"。
    collective: &'static str,
    config: P2pInterKernelConfig,
    step_count: u32,
    bytes_per_step: u64,
}

impl OpDescription for RingOverP2pInterOpDescription {
    fn fold_key(&self) -> String {
        format!("{}_across_nodes {:?} steps={} bytes_per_step={}", self.collective, self.config, self.step_count, self.bytes_per_step)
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
    /// 一个 leaf（一步的 p2p），外面乘步数。
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let step = builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config());
        CostNode::Scale { n: self.step_count, child: Box::new(step) }
    }
    fn eval(&self, _batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, P2pInterKernelInput { message_size_bytes: self.bytes_per_step }, active, evaluator);
    }
}

// ───────────────────────── EP 的 all-to-all，组跨节点 ─────────────────────────

/// EP 组跨节点时的 all-to-all（dispatch / combine）。值的语义同 [`moe_alltoall`](crate::unison::op::moe_train::moe_alltoall)。
///
/// 按 DeepEP internode 的做法分两段：
/// 1. 跨节点（RDMA）：每个 token 对每个它要去的远端节点只发一行（按节点去重），发给远端节点上同号的 GPU，走本 GPU
///    自己的网卡；
/// 2. 节点内（NVLink）：收到的行由同号 GPU 转发给本节点里真正持有专家的 GPU（本节点的 token 直接走这一段）。
///
/// combine 是镜像：先在节点内把同一节点上几个专家的输出归成一行（NVLink），再按节点发回（RDMA），字节相同。
///
/// 跨节点那段每块 GPU 经网卡发出的字节（均匀路由，按节点去重；节点数 G = ep / 每节点 GPU 数，每节点专家数
/// E_node = 专家数 E / G，top_k = k）：
///   一个 token 选中某个远端节点的概率 p = 1 − Π_{i=0}^{k−1} (E − E_node − i) / (E − i)（k 个专家无放回地都不在那个节点上
///   的概率取补），
///   每 token 平均去的远端节点数 = (G − 1) · p，
///   字节 B = 本地 token 数 · (G − 1) · p · hidden · 2（bf16）。
/// 时间 = p2p_inter(B)：发往 G − 1 个远端节点的行都经同一块网卡，按一次发 B 字节算（网卡受限）。
///
/// 节点内那段用现有 L1 `moe_alltoall`（NVLink，ep_size = 每节点 GPU 数，slot_count = E_node）：每块 GPU 转发的行数 =
/// 本地 token 数 × 每 token 在整个 EP 组里的不同目标 GPU 数（[`ExpertParallelTraining::wire_rows`]：每个 token 到达的每个
/// 节点上，由同号 GPU 转发给那个节点里被选中的每块 GPU 一行；按对称，每块 GPU 转发的行数等于它自己 token 的全部目标数）。
/// 近似：转发给自己的那行没有扣掉；`moe_alltoall` 的 fan-out 按 (top_k, E_node) 测，比真实的节点内 fan-out 偏大。
///
/// 两段串行相加（cost tree 是 Sum）。DeepEP internode 实际上两段流水（RDMA 收到一块就开始 NVLink 转发），时间更接近
/// 两段的较大者；先按串行算，偏保守。
#[allow(clippy::too_many_arguments)]
pub fn moe_alltoall_across_nodes(name: &str, input: Tensor, routing: Tensor, output_shape: Vec<Extent>, direction: MoeAlltoallDirection,
    expert_parallel: &ExpertParallelTraining, gpus_per_node: u32, cross_node_profile_gpu: &str) -> Tensor {
    let ep_size = expert_parallel.group.rank_count;
    assert!(ep_size > gpus_per_node && ep_size % gpus_per_node == 0, "{name}: EP {ep_size} 应跨整数个节点（每节点 {gpus_per_node} 块 GPU）");
    let node_count = ep_size / gpus_per_node;
    let experts_per_node = expert_parallel.num_experts / node_count;
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension().clone();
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

/// 每 token 平均去的远端节点数 (G − 1) · p，p 见 [`moe_alltoall_across_nodes`]。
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
    /// 两个 leaf 串行：跨节点（p2p_inter）、节点内（moe_alltoall）。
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
