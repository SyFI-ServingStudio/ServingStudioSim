//! Extra communication when one long prefill request is split into segments computed on different ranks (context parallel).
//!
//! One iteration can have several such requests, owned by different ranks (roots). The roots send and receive one after another, so each
//! kind of communication is one slot holding the sum; its Input records the last one.

use contract::kv_layout::KvCachePart;
use common::Fabric;
use kernel::bridge::DType;
use kernel::kernels::{
    KdaCpStateExchangeKernel, KdaCpStateExchangeKernelConfig, KdaCpStateExchangeKernelInput, KdaCpStateExchangeSpec, NcclBroadcastKernel,
    NcclBroadcastKernelConfig, NcclBroadcastKernelInput, NcclBroadcastSpec, P2pIntraKernel, P2pIntraKernelConfig, P2pIntraKernelInput, P2pIntraSpec,
    RowScatterGatherDirection, RowScatterGatherKernel, RowScatterGatherKernelConfig, RowScatterGatherKernelInput, RowScatterGatherSpec,
};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe, SlotInput};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::kda::state_heads;
use crate::{sum_launches, BuiltOp, CommunicationGroup, ExpertParallelGroup, OpDescription, OpLaunches};

/// Runs the same kernel several times in order, recorded as one slot. Without calls it writes zero and the Input is idle.
fn eval_sequence<K: Probe>(kernel: &K, inputs: impl Iterator<Item = K::Input> + Clone, idle: K::Input, active: bool, evaluator: &mut Evaluator)
where
    K::Input: Into<SlotInput>,
{
    let total = if active { sum_launches(kernel, inputs.clone()) } else { LeafMetrics::ZERO };
    evaluator.push(total, || inputs.last().unwrap_or(idle).into());
}

// ───────────────────────── Scattering and gathering rows ─────────────────────────

/// The root sends the hidden rows of a request's segments to the ranks that compute them → L1 `row_scatter_gather` (grouped NCCL p2p).
///
/// Call it on the roots' batches: `rank_batches[i]` is the i-th root, whose own `rank_batches` are the other ranks in index order, with
/// `token_count` the rows sent to each (it keeps the rest). rank_rows is each rank's own rows; returns the rows each computes [output_rows,
/// width].
pub fn scatter_rows(name: &str, rank_rows: &[Tensor], output_rows: RowCountSource, group: &ExpertParallelGroup) -> Vec<Tensor> {
    record_scatter_gather(name, rank_rows, output_rows, group, RowScatterGatherDirection::Scatter)
}

/// The reverse of [`scatter_rows`]: each rank returns its finished rows to the root.
pub fn gather_rows(name: &str, rank_rows: &[Tensor], output_rows: RowCountSource, group: &ExpertParallelGroup) -> Vec<Tensor> {
    record_scatter_gather(name, rank_rows, output_rows, group, RowScatterGatherDirection::Gather)
}

fn record_scatter_gather(name: &str, rank_rows: &[Tensor], output_rows: RowCountSource, group: &ExpertParallelGroup, direction: RowScatterGatherDirection) -> Vec<Tensor> {
    assert_eq!(rank_rows.len(), group.rank_count as usize, "{name}: needs one tensor per rank");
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

impl BuiltRowScatterGatherOp {
    fn launches<'a>(&'a self, batch: &'a IterationBatch) -> impl Iterator<Item = RowScatterGatherKernelInput> + Clone + 'a {
        batch.rank_batches.iter()
            .map(|root| RowScatterGatherKernelInput { peer_tokens: root.rank_batches.iter().map(|peer| peer.token_count).collect() })
            // No launch when every segment stays on the root.
            .filter(|input| input.peer_tokens.iter().any(|&rows| rows > 0))
    }
}

impl BuiltOp for BuiltRowScatterGatherOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_sequence(&self.kernel, self.launches(batch), RowScatterGatherKernelInput { peer_tokens: Vec::new() }, active, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.launches(batch).next().is_some()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch)))
    }
}

// ───────────────────────── Cache of an existing prefix ─────────────────────────

/// Each root broadcasts the cache of its requests' existing prefix to the other ranks → L1 `nccl_broadcast`. parts is the cache to send
/// (all layers in one buffer).
///
/// Call it on the roots' batches: `rank_batches[i].prefill_chunk_pairs` holds the i-th root's requests, the first item being the prefix
/// length the other ranks lack (0: they have it all). The cache is not in the recording, so no tensors are read or written.
///
/// [`broadcast_prefixes`](crate::broadcast_prefixes) does the same priced by another L1 kind (`fixed_collective`), with one
/// broadcast per request; here a root's requests share one buffer.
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

impl BuiltNcclBroadcastPrefixesOp {
    fn launches<'a>(&'a self, batch: &'a IterationBatch) -> impl Iterator<Item = NcclBroadcastKernelInput> + Clone + 'a {
        batch.rank_batches.iter()
            .map(|root| NcclBroadcastKernelInput {
                message_size_bytes: root.prefill_chunk_pairs.iter().filter(|&&(prefix, _)| prefix > 0)
                    .map(|&(prefix, _)| self.parts.iter().map(|part| part.one_copy_bytes_at(u64::from(prefix))).sum::<u64>())
                    .sum(),
            })
            .filter(|input| input.message_size_bytes > 0)
    }
}

impl BuiltOp for BuiltNcclBroadcastPrefixesOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_sequence(&self.kernel, self.launches(batch), NcclBroadcastKernelInput { message_size_bytes: 0 }, active, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.launches(batch).next().is_some()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch)))
    }
}

// ───────────────────────── KDA recurrent state ─────────────────────────

/// After the segments are computed from a zero state, a tree scan in segment order gives each rank its segment's starting state → L1
/// `kda_cp_state_exchange`. state is the per-request recurrent state (all heads); exchanges is the number of split requests in this
/// iteration, one exchange each. The exchanged maps are fp32.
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

impl BuiltKdaStateScanOp {
    fn launches<'a>(&'a self, batch: &'a IterationBatch) -> impl Iterator<Item = KdaCpStateExchangeKernelInput> + Clone + 'a {
        (0..batch.resolve_row_count(self.exchanges)).map(|_| KdaCpStateExchangeKernelInput { num_heads: self.num_heads })
    }
}

impl BuiltOp for BuiltKdaStateScanOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_sequence(&self.kernel, self.launches(batch), KdaCpStateExchangeKernelInput { num_heads: self.num_heads }, active, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.launches(batch).next().is_some()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch)))
    }
}

/// Sends a request's state point to point from one rank to another → L1 `p2p_intra`, one request at a time, sends times.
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

impl BuiltSendRequestStateOp {
    fn launches<'a>(&'a self, batch: &'a IterationBatch) -> impl Iterator<Item = P2pIntraKernelInput> + Clone + 'a {
        (0..batch.resolve_row_count(self.sends)).map(|_| P2pIntraKernelInput { message_size_bytes: self.bytes_per_request })
    }
}

impl BuiltOp for BuiltSendRequestStateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_sequence(&self.kernel, self.launches(batch), P2pIntraKernelInput { message_size_bytes: self.bytes_per_request }, active, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.launches(batch).next().is_some()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch)))
    }
}
