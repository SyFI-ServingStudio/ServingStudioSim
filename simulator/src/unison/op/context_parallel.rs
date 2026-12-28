//! 一个长 prefill 请求拆成几段、各段放到不同 rank 上算（context parallel）时多出来的通信。
//!
//! 一次迭代可以有几个这样的请求，属于不同的 rank（root）。各 root 的收发一个接一个，所以每种通信一个 slot，记各次之和，
//! Input 记最后一次。

use crate::contract::kv_layout::KvCachePart;
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    KdaCpStateExchangeKernel, KdaCpStateExchangeKernelConfig, KdaCpStateExchangeKernelInput, KdaCpStateExchangeSpec, NcclBroadcastKernel,
    NcclBroadcastKernelConfig, NcclBroadcastKernelInput, NcclBroadcastSpec, P2pIntraKernel, P2pIntraKernelConfig, P2pIntraKernelInput, P2pIntraSpec,
    RowScatterGatherDirection, RowScatterGatherKernel, RowScatterGatherKernelConfig, RowScatterGatherKernelInput, RowScatterGatherSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe, SlotInput};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::kda::state_heads;
use crate::unison::op::{BuiltOp, CommunicationGroup, ExpertParallelGroup, OpDescription};

/// 按顺序跑几次同一个 kernel，记成一个 slot。没有调用时写零，Input 是 idle。
fn eval_sequence<K: Probe>(kernel: &K, inputs: impl Iterator<Item = K::Input>, idle: K::Input, active: bool, evaluator: &mut Evaluator)
where
    K::Input: Into<SlotInput>,
{
    let (mut total, mut last) = (LeafMetrics::ZERO, idle);
    for input in inputs {
        if active {
            total.add_fanin(kernel.eval(&input));
        }
        last = input;
    }
    evaluator.push(total, || last.into());
}

// ───────────────────────── 行的分发和收回 ─────────────────────────

/// root 把请求各段的 hidden 行发给算这些段的 rank → L1 `row_scatter_gather`（NCCL 成组点对点）。
///
/// 在各 root 的批次上调用：`rank_batches[i]` 是第 i 个 root，它的 `rank_batches` 是其余 rank 按编号排列，`token_count` 是发给
/// 它的行数。rank_rows 是每个 rank 自己的行；返回每个 rank 要算的行 [output_rows, width]（自己留下的加收到的）。
pub fn scatter_rows(name: &str, rank_rows: &[Tensor], output_rows: RowCountSource, group: &ExpertParallelGroup) -> Vec<Tensor> {
    record_scatter_gather(name, rank_rows, output_rows, group, RowScatterGatherDirection::Scatter)
}

/// [`scatter_rows`] 的反向：各 rank 把算完的行还给 root。
pub fn gather_rows(name: &str, rank_rows: &[Tensor], output_rows: RowCountSource, group: &ExpertParallelGroup) -> Vec<Tensor> {
    record_scatter_gather(name, rank_rows, output_rows, group, RowScatterGatherDirection::Gather)
}

fn record_scatter_gather(name: &str, rank_rows: &[Tensor], output_rows: RowCountSource, group: &ExpertParallelGroup, direction: RowScatterGatherDirection) -> Vec<Tensor> {
    assert_eq!(rank_rows.len(), group.rank_count as usize, "{name}: 每个 rank 一个张量");
    let info = dsl::tensor_info(rank_rows[0]);
    let config = RowScatterGatherKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        num_gpus: group.rank_count,
        hidden_size: info.last_fixed_dimension().clone(),
        dtype: info.dtype,
        direction,
        fabric: group.fabric,
        max_total_tokens: group.max_total_tokens,
    };
    let outputs = (0..group.rank_count)
        .map(|rank| NewOutput {
            name: format!("{name}.output.rank{rank}"),
            shape: vec![Extent::BatchRows(output_rows), Extent::Fixed(info.last_fixed_dimension().clone())],
            dtype: info.dtype,
        })
        .collect();
    dsl::record_op(name, Box::new(RowScatterGatherOpDescription { config }), rank_rows.to_vec(), outputs, vec![])
}

struct RowScatterGatherOpDescription {
    config: RowScatterGatherKernelConfig,
}

impl OpDescription for RowScatterGatherOpDescription {
    fn fold_key(&self) -> String {
        format!("row_scatter_gather {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<RowScatterGatherSpec>(call_name, config.compute_dtype())?;
        let kernel = RowScatterGatherKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRowScatterGatherOp { name, kernel }))
    }
}

struct BuiltRowScatterGatherOp {
    name: String,
    kernel: RowScatterGatherKernel,
}

impl BuiltOp for BuiltRowScatterGatherOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let calls = batch.rank_batches.iter()
            .map(|root| RowScatterGatherKernelInput { peer_tokens: root.rank_batches.iter().map(|peer| peer.token_count).collect() })
            // 全部段都留在 root 上时不发射。
            .filter(|input| input.peer_tokens.iter().any(|&rows| rows > 0));
        eval_sequence(&self.kernel, calls, RowScatterGatherKernelInput { peer_tokens: Vec::new() }, active, evaluator);
    }
}

// ───────────────────────── 已有前缀的 cache ─────────────────────────

/// 每个 root 把请求已有前缀的 cache 广播给其余 rank → L1 `nccl_broadcast`。parts 是要广播的 cache（所有层合成一个 buffer）。
///
/// 在各 root 的批次上调用：`rank_batches[i].prefill_chunk_pairs` 是第 i 个 root 的各请求，第一项是其余 rank 还没有的前缀长度
/// （0 表示都有了）。cache 不在录制里，所以没有读写的张量。
///
/// [`broadcast_prefixes`](crate::unison::op::broadcast_prefixes) 是同样的事按另一个 L1 kind（`fixed_collective`）计价，每个请求一次广播；
/// 这里一个 root 的请求合成一个 buffer。
pub fn nccl_broadcast_prefixes(name: &str, parts: &[KvCachePart], group: CommunicationGroup) {
    let description = NcclBroadcastPrefixesOpDescription {
        config: NcclBroadcastKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group.rank_count, fabric: group.fabric },
        parts: parts.to_vec(),
    };
    dsl::record_op(name, Box::new(description), vec![], vec![], vec![]);
}

struct NcclBroadcastPrefixesOpDescription {
    config: NcclBroadcastKernelConfig,
    parts: Vec<KvCachePart>,
}

impl OpDescription for NcclBroadcastPrefixesOpDescription {
    fn fold_key(&self) -> String {
        format!("nccl_broadcast_prefixes {:?} parts={:?}", self.config, self.parts)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<NcclBroadcastSpec>(call_name, config.compute_dtype())?;
        let kernel = NcclBroadcastKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltNcclBroadcastPrefixesOp { name, kernel, parts: self.parts.clone() }))
    }
}

struct BuiltNcclBroadcastPrefixesOp {
    name: String,
    kernel: NcclBroadcastKernel,
    parts: Vec<KvCachePart>,
}

impl BuiltOp for BuiltNcclBroadcastPrefixesOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let calls = batch.rank_batches.iter()
            .map(|root| NcclBroadcastKernelInput {
                message_size_bytes: root.prefill_chunk_pairs.iter().filter(|&&(prefix, _)| prefix > 0)
                    .map(|&(prefix, _)| self.parts.iter().map(|part| part.one_copy_bytes_at(u64::from(prefix))).sum::<u64>())
                    .sum(),
            })
            .filter(|input| input.message_size_bytes > 0);
        eval_sequence(&self.kernel, calls, NcclBroadcastKernelInput { message_size_bytes: 0 }, active, evaluator);
    }
}

// ───────────────────────── KDA 递推状态 ─────────────────────────

/// 各段从零状态算完之后，按段的先后做一次树形扫描，每个 rank 得到自己那段的起始状态 → L1 `kda_cp_state_exchange`。
/// state 是每请求的递推状态（全部头），exchanges 是这一迭代有几个拆开的请求，每个一次。交换的映射是 fp32。
pub fn kda_state_scan(name: &str, state: Tensor, exchanges: RowCountSource, group_size: u32) {
    let (num_heads, head_dim) = state_heads(name, state);
    let description = KdaStateScanOpDescription {
        config: KdaCpStateExchangeKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_gpus: group_size, head_dim, dtype: DType::Fp32 },
        num_heads: num_heads.get(),
        exchanges,
    };
    dsl::record_op(name, Box::new(description), vec![state], vec![], vec![state]);
}

struct KdaStateScanOpDescription {
    config: KdaCpStateExchangeKernelConfig,
    num_heads: u32,
    exchanges: RowCountSource,
}

impl OpDescription for KdaStateScanOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_cp_state_exchange {:?} num_heads={} exchanges={:?}", self.config, self.num_heads, self.exchanges)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaCpStateExchangeSpec>(call_name, config.compute_dtype())?;
        let kernel = KdaCpStateExchangeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaStateScanOp { name, kernel, num_heads: self.num_heads, exchanges: self.exchanges }))
    }
}

struct BuiltKdaStateScanOp {
    name: String,
    kernel: KdaCpStateExchangeKernel,
    num_heads: u32,
    exchanges: RowCountSource,
}

impl BuiltOp for BuiltKdaStateScanOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = || KdaCpStateExchangeKernelInput { num_heads: self.num_heads };
        eval_sequence(&self.kernel, (0..batch.resolve_row_count(self.exchanges)).map(|_| input()), input(), active, evaluator);
    }
}

/// 请求的状态从一个 rank 点对点发给另一个 rank → L1 `p2p_intra`，一次一个请求，共 sends 次。
pub fn send_request_state(name: &str, state: Tensor, sends: RowCountSource, fabric: Fabric) {
    let description = SendRequestStateOpDescription {
        config: P2pIntraKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), fabric, max_message_bytes: None },
        bytes_per_request: dsl::bytes_per_request(state),
        sends,
    };
    dsl::record_op(name, Box::new(description), vec![state], vec![], vec![state]);
}

struct SendRequestStateOpDescription {
    config: P2pIntraKernelConfig,
    bytes_per_request: u64,
    sends: RowCountSource,
}

impl OpDescription for SendRequestStateOpDescription {
    fn fold_key(&self) -> String {
        format!("send_request_state {:?} bytes_per_request={} sends={:?}", self.config, self.bytes_per_request, self.sends)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<P2pIntraSpec>(call_name, config.compute_dtype())?;
        let kernel = P2pIntraKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSendRequestStateOp { name, kernel, bytes_per_request: self.bytes_per_request, sends: self.sends }))
    }
}

struct BuiltSendRequestStateOp {
    name: String,
    kernel: P2pIntraKernel,
    bytes_per_request: u64,
    sends: RowCountSource,
}

impl BuiltOp for BuiltSendRequestStateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = || P2pIntraKernelInput { message_size_bytes: self.bytes_per_request };
        eval_sequence(&self.kernel, (0..batch.resolve_row_count(self.sends)).map(|_| input()), input(), active, evaluator);
    }
}
