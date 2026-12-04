//! The fixed-pattern MNNVL exchange: collectives whose every rank stores into,
//! or reads from, its peers' fabric-mapped rows with Lamport-style arrival
//! (`profiling/runners/comm/csrc/mnnvl_fixed_exchange.cuh`). No engine ships
//! it; it is a design measured kernel by kernel, and both users here read
//! those measured rows at each rank's own row count.
//!
//! * [`FixedExpertExchange`]: the expert-parallel dispatch and combine around
//!   one MoE layer's routed experts, in place of vLLM's pynccl all-gatherv /
//!   reduce-scatterv. The dispatch gathers the already-quantized NVFP4 rows
//!   (the dispatch quantization stays its own launch in the caller); the
//!   combine pushes every rank's bf16 partial sums to the owners and sums them
//!   inside the kernel, so no separate sum follows.
//! * [`GroupGatherScatter`]: the pair a row-parallel group runs around a
//!   sharded sublayer (the KDA attention-TP group): an all-gather of the
//!   members' bf16 inputs before it and a reduce-scatter of the partial
//!   outputs after it. Each leg has a pushed (`mnnvl_lamport`) and an
//!   owner-read (`mnnvl_pull`) variant, both measured, and an NCCL variant:
//!   one `nccl_broadcast` (input) or `nccl_reduce` (output) rooted at each
//!   member that holds rows, issued as one NCCL group. Every rank of
//!   the one-shot MNNVL kernels writes or reads every peer, so a single owner
//!   moves `b - 1` copies over its own links, while NCCL's ring moves about
//!   one. Each leg is billed at the fastest variant for the call's rows.

use std::sync::Arc;

use crate::op::Op;
use crate::timing::bridge::DType;
use crate::common::Fabric;
use crate::timing::kernels::{
    MoeEpCollectiveKernelInput, MoeEpQuantizedAllGatherKernel, MoeEpQuantizedAllGatherKernelConfig,
    MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig, NcclBroadcastKernel,
    NcclBroadcastKernelConfig, NcclBroadcastKernelInput, NcclReduceKernel, NcclReduceKernelConfig,
    NcclReduceKernelInput, RowAllGatherKernel, RowAllGatherKernelConfig,
};
use crate::timing::cache::interp::CoverageFlags;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe, SlotInput,
};

/// Every rank stores its rows into its peers' landing rows.
const PUSH_BACKENDS: &[&str] = &["mnnvl_lamport"];
/// Push, or each owner reading its peers' fabric-mapped buffers.
const PUSH_OR_PULL_BACKENDS: &[&str] = &["mnnvl_lamport", "mnnvl_pull"];
const NCCL_BACKENDS: &[&str] = &["nccl"];
const FABRIC: &str = "nvlink";
/// The largest per-rank row count the fixed-pattern MNNVL rows are measured at
/// (the collective grid's last per-rank point). A member past it is priced as
/// `k` launches of at most this many rows each (the one-shot kernels' landing
/// rows are sized per launch), never read off the grid edge: an owner-only
/// call past it has no measured corner on the total axis either, and the
/// table then holds its last value (the flat TP2 cost past 8192 rows).
pub(crate) const MNNVL_MAX_RANK_ROWS: u32 = 8192;
/// bf16 bytes per hidden value.
const BF16_BYTES: u64 = 2;

/// The expert exchange's two kernels for one EP group.
#[derive(Clone, Debug)]
pub struct FixedExpertExchangeConfig {
    /// NVFP4 activations, block scales, top-k ids and weights, gathered.
    pub dispatch: MoeEpQuantizedAllGatherKernelConfig,
    /// bf16 partial sums back to the owners.
    pub combine: MoeEpReduceScatterKernelConfig,
}

impl FixedExpertExchangeConfig {
    /// `max_total_tokens` is the largest row count summed over the group (the
    /// measured grids' total axis). Both kernels are keyed by `ep_size`; a
    /// group without measured rows fails at the row lookup.
    pub fn new(
        gpu_name: &str,
        ep_size: u32,
        hidden: u32,
        top_k: u32,
        max_total_tokens: u32,
    ) -> Self {
        Self {
            dispatch: MoeEpQuantizedAllGatherKernelConfig {
                backends: PUSH_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                num_gpus: ep_size,
                hidden_size: hidden.into(),
                top_k: top_k.into(),
                activation_dtype: DType::Nvfp4E2m1,
                fabric: FABRIC.into(),
                max_total_tokens,
                extra_total_tokens: Vec::new(),
            },
            combine: MoeEpReduceScatterKernelConfig {
                backends: PUSH_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                num_gpus: ep_size,
                hidden_size: hidden.into(),
                dtype: DType::Bf16,
                fabric: FABRIC.into(),
                max_total_tokens,
                extra_total_tokens: Vec::new(),
            },
        }
    }
}

/// One MoE layer's expert exchange. The dispatch and the combine are compiled
/// and evaluated separately because the routed experts sit between them.
pub struct FixedExpertExchange {
    dispatch: Op<MoeEpQuantizedAllGatherKernel>,
    combine: Op<MoeEpReduceScatterKernel>,
}

impl FixedExpertExchange {
    /// The path, for the caller's cost-tree label.
    pub const LABEL: &'static str =
        "measured fixed-pattern MNNVL all-gather + reduce-scatter (mnnvl_lamport rows at the EP size)";

    /// `prefix` is the MoE layer's name; the leaves are
    /// `<prefix>.dispatch_fast_all_gather` and
    /// `<prefix>.combine_fast_reduce_scatter`.
    pub fn build(
        prefix: &str,
        config: FixedExpertExchangeConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Ok(Self {
            dispatch: atomic(
                format!("{prefix}.dispatch_fast_all_gather"),
                config.dispatch,
                MoeEpQuantizedAllGatherKernel::build,
                bridge,
            )?,
            combine: atomic(
                format!("{prefix}.combine_fast_reduce_scatter"),
                config.combine,
                MoeEpReduceScatterKernel::build,
                bridge,
            )?,
        })
    }

    pub fn compile_dispatch(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.dispatch.compile(builder)
    }

    pub fn compile_combine(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.combine.compile(builder)
    }

    /// `tokens` are each EP rank's rows in the exchange (all zero when no rank
    /// has work: nothing is launched).
    pub fn eval_dispatch(&self, tokens: &[u32], ev: &mut Evaluator) {
        push_unless_idle(&self.dispatch, tokens, ev);
    }

    /// Same `tokens` as [`Self::eval_dispatch`].
    pub fn eval_combine(&self, tokens: &[u32], ev: &mut Evaluator) {
        push_unless_idle(&self.combine, tokens, ev);
    }
}

/// The group pair's kernels: per leg the fixed-pattern MNNVL rows and, when
/// set, the NCCL one-root alternative.
#[derive(Clone, Debug)]
pub struct GroupGatherScatterConfig {
    pub gather: RowAllGatherKernelConfig,
    pub scatter: MoeEpReduceScatterKernelConfig,
    /// The input leg as one NCCL broadcast per member with rows.
    pub broadcast: Option<NcclBroadcastKernelConfig>,
    /// The output leg as one NCCL sum-reduce per member with rows.
    pub reduce: Option<NcclReduceKernelConfig>,
}

impl GroupGatherScatterConfig {
    /// Both legs move `hidden` bf16 values per row among `group_gpus` ranks;
    /// `max_total_tokens` is the largest row count summed over the group.
    /// Both NCCL alternatives are on; [`Self::without_nccl`] drops them.
    pub fn new(gpu_name: &str, group_gpus: u32, hidden: u32, max_total_tokens: u32) -> Self {
        Self {
            broadcast: Some(NcclBroadcastKernelConfig {
                backends: NCCL_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                num_gpus: group_gpus,
                fabric: Fabric::Nvlink,
            }),
            reduce: Some(NcclReduceKernelConfig {
                backends: NCCL_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                num_gpus: group_gpus,
                fabric: Fabric::Nvlink,
            }),
            gather: RowAllGatherKernelConfig {
                backends: PUSH_OR_PULL_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                num_gpus: group_gpus,
                hidden_size: hidden.into(),
                dtype: DType::Bf16,
                fabric: FABRIC.into(),
                max_total_tokens,
            },
            scatter: MoeEpReduceScatterKernelConfig {
                backends: PUSH_OR_PULL_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                num_gpus: group_gpus,
                hidden_size: hidden.into(),
                dtype: DType::Bf16,
                fabric: FABRIC.into(),
                max_total_tokens,
                extra_total_tokens: Vec::new(),
            },
        }
    }

    /// Only the fixed-pattern MNNVL rows (the pricing before the NCCL legs).
    pub fn without_nccl(mut self) -> Self {
        self.broadcast = None;
        self.reduce = None;
        self
    }
}

/// A row-parallel group's input all-gather and output reduce-scatter, each
/// its own launch. With the NCCL alternatives each leg has two slots, the
/// MNNVL one and the NCCL one; the slower of the two is filled with zero, so
/// the leg's time lands on the kernel that runs.
pub struct GroupGatherScatter {
    gather: Op<RowAllGatherKernel>,
    broadcast: Option<Op<NcclBroadcastKernel>>,
    scatter: Op<MoeEpReduceScatterKernel>,
    reduce: Option<Op<NcclReduceKernel>>,
    /// bf16 bytes of one row.
    row_bytes: u64,
}

impl GroupGatherScatter {
    /// The pricing note, for the caller's cost-tree label.
    pub const PRICING: &'static str =
        "input all-gather + output reduce-scatter at the group size, each leg the fastest of the \
         fixed-pattern MNNVL rows (push or pull) and grouped NCCL one-root broadcasts / reduces \
         over the members' rows";

    /// The leaves are `<prefix>.attn_tp_input_all_gather`,
    /// `<prefix>.attn_tp_input_broadcast`, `<prefix>.attn_tp_output_reduce_scatter`
    /// and `<prefix>.attn_tp_output_reduce` (the NCCL ones only when configured).
    pub fn build(
        prefix: &str,
        config: GroupGatherScatterConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let row_bytes = u64::from(config.gather.hidden_size.get()) * BF16_BYTES;
        Ok(Self {
            gather: atomic(
                format!("{prefix}.attn_tp_input_all_gather"),
                config.gather,
                RowAllGatherKernel::build,
                bridge,
            )?,
            broadcast: config
                .broadcast
                .map(|broadcast| {
                    atomic(
                        format!("{prefix}.attn_tp_input_broadcast"),
                        broadcast,
                        NcclBroadcastKernel::build,
                        bridge,
                    )
                })
                .transpose()?,
            scatter: atomic(
                format!("{prefix}.attn_tp_output_reduce_scatter"),
                config.scatter,
                MoeEpReduceScatterKernel::build,
                bridge,
            )?,
            reduce: config
                .reduce
                .map(|reduce| {
                    atomic(
                        format!("{prefix}.attn_tp_output_reduce"),
                        reduce,
                        NcclReduceKernel::build,
                        bridge,
                    )
                })
                .transpose()?,
            row_bytes,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut legs = vec![self.gather.compile(builder)];
        legs.extend(self.broadcast.as_ref().map(|op| op.compile(builder)));
        legs.push(self.scatter.compile(builder));
        legs.extend(self.reduce.as_ref().map(|op| op.compile(builder)));
        CostNode::Sum(legs)
    }

    /// `member_rows` are each group rank's own rows.
    pub fn eval(&self, member_rows: &[u32], ev: &mut Evaluator) {
        let input = MoeEpCollectiveKernelInput {
            per_rank_tokens: member_rows.to_vec(),
        };
        let gather = mnnvl_launches(&self.gather, member_rows);
        let scatter = mnnvl_launches(&self.scatter, member_rows);
        match &self.broadcast {
            Some(op) => {
                let nccl = grouped_roots(
                    member_rows,
                    self.row_bytes,
                    |message_size_bytes| NcclBroadcastKernelInput { message_size_bytes },
                    |input| op.kernel.eval(input),
                );
                push_faster(gather, &input, nccl, ev);
            }
            None => ev.push(gather, || input.clone().into()),
        }
        match &self.reduce {
            Some(op) => {
                let nccl = grouped_roots(
                    member_rows,
                    self.row_bytes,
                    |message_size_bytes| NcclReduceKernelInput { message_size_bytes },
                    |input| op.kernel.eval(input),
                );
                push_faster(scatter, &input, nccl, ev);
            }
            None => ev.push(scatter, || input.clone().into()),
        }
    }
}

/// A fixed-pattern MNNVL collective at `member_rows`. A member past
/// [`MNNVL_MAX_RANK_ROWS`] splits the call into `k` launches of
/// `ceil(rows / k)` rows per member, billed `k` times.
fn mnnvl_launches<K>(op: &Op<K>, member_rows: &[u32]) -> LeafMetrics
where
    K: Probe<Input = MoeEpCollectiveKernelInput>,
{
    let largest = member_rows.iter().copied().max().unwrap_or(0);
    let launches = largest.div_ceil(MNNVL_MAX_RANK_ROWS).max(1);
    if launches == 1 {
        return op.kernel.eval(&MoeEpCollectiveKernelInput {
            per_rank_tokens: member_rows.to_vec(),
        });
    }
    let mut metrics = op.kernel.eval(&MoeEpCollectiveKernelInput {
        per_rank_tokens: member_rows
            .iter()
            .map(|&rows| rows.div_ceil(launches))
            .collect(),
    });
    metrics.scale(launches as f32);
    metrics
}

/// The NCCL leg: one one-root call per member with rows, issued as one NCCL
/// group (as vLLM's `all_gatherv` / `reduce_scatterv` issue theirs), priced as
/// a single call over the group's total bytes. Exact for one owner, which is
/// the case this leg exists for; with several roots the calls share the ring
/// and each byte still crosses it once, so the total-bytes call is the
/// estimate (summing per-root calls would bill a ~25 us launch floor for each
/// member's few padding rows). `None` when no member has rows: nothing would
/// launch, and the MNNVL slot keeps its idle price.
fn grouped_roots<I>(
    member_rows: &[u32],
    row_bytes: u64,
    make_input: impl Fn(u64) -> I,
    eval: impl Fn(&I) -> LeafMetrics,
) -> (Option<LeafMetrics>, I) {
    let rows: u64 = member_rows.iter().map(|&rows| u64::from(rows)).sum();
    let input = make_input(rows * row_bytes);
    let metrics = (rows > 0).then(|| eval(&input));
    (metrics, input)
}

/// Fill the MNNVL slot and then the NCCL slot: the faster one carries its
/// time, the other zero. A tie, or an NCCL price without coverage, keeps the
/// MNNVL kernel.
fn push_faster<I: Into<SlotInput>>(
    mnnvl: LeafMetrics,
    mnnvl_input: &MoeEpCollectiveKernelInput,
    (nccl, nccl_input): (Option<LeafMetrics>, I),
    ev: &mut Evaluator,
) {
    match nccl {
        Some(nccl)
            if nccl.m.time_ms < mnnvl.m.time_ms
                && !nccl.coverage.contains(CoverageFlags::NO_COVERAGE) =>
        {
            ev.push(LeafMetrics::ZERO, || mnnvl_input.clone().into());
            ev.push(nccl, || nccl_input.into());
        }
        _ => {
            ev.push(mnnvl, || mnnvl_input.clone().into());
            ev.push(LeafMetrics::ZERO, || nccl_input.into());
        }
    }
}

fn atomic<K, C, F>(
    name: String,
    config: C,
    build_kernel: F,
    bridge: &PerfApiBridge,
) -> Result<Op<K>, BuildError>
where
    K: Probe,
    F: FnOnce(String, C, &PerfApiBridge) -> Result<K, BuildError>,
{
    let kernel = build_kernel(name.clone(), config, bridge)?;
    Ok(Op::new(name, Arc::new(kernel)))
}

/// Push the collective at `tokens`, or zero when every rank is idle. The slot
/// exists either way.
fn push_unless_idle<K>(op: &Op<K>, tokens: &[u32], ev: &mut Evaluator)
where
    K: Probe<Input = MoeEpCollectiveKernelInput>,
    MoeEpCollectiveKernelInput: Into<SlotInput>,
{
    let input = MoeEpCollectiveKernelInput {
        per_rank_tokens: tokens.to_vec(),
    };
    let metrics = if tokens.iter().all(|&rows| rows == 0) {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input)
    };
    ev.push(metrics, || input.into());
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;

    const GPU: &str = "NVIDIA B200";

    fn bridge() -> PerfApiBridge {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        bridge
    }

    fn dim(value: u32) -> Value {
        json!({"bindings": {}, "expression": null, "value": value})
    }

    fn leaves(tree: &crate::timing::CostTree) -> Vec<(&str, &str, &Value)> {
        tree.slots
            .iter()
            .map(|slot| (slot.name.as_str(), slot.kind.as_str(), &slot.kernel_config))
            .collect()
    }

    /// The leaf names (presets key backend overrides by them), kinds and
    /// kernel identities of GLM-5.3-Flash at EP8: hidden 4096, top-8, 8192
    /// rows per rank.
    #[test]
    fn expert_exchange_is_a_pushed_gather_and_reduce_scatter() {
        let config = FixedExpertExchangeConfig::new(GPU, 8, 4096, 8, 65536);
        let exchange = FixedExpertExchange::build("l0.moe", config, &bridge()).unwrap();
        let mut builder = CostTreeBuilder::new();
        let root = CostNode::Sum(vec![
            exchange.compile_dispatch(&mut builder),
            exchange.compile_combine(&mut builder),
        ]);
        let tree = builder.finish(root);
        let dispatch = json!({
            "activation_dtype": "nvfp4_e2m1",
            "backends": ["mnnvl_lamport"],
            "fabric": "nvlink",
            "gpu_name": GPU,
            "hidden_size": dim(4096),
            "max_total_tokens": 65536,
            "num_gpus": 8,
            "top_k": dim(8),
        });
        let combine = json!({
            "backends": ["mnnvl_lamport"],
            "dtype": "bf16",
            "fabric": "nvlink",
            "gpu_name": GPU,
            "hidden_size": dim(4096),
            "max_total_tokens": 65536,
            "num_gpus": 8,
        });
        assert_eq!(
            leaves(&tree),
            [
                (
                    "l0.moe.dispatch_fast_all_gather",
                    "moe_ep_quantized_all_gather",
                    &dispatch
                ),
                (
                    "l0.moe.combine_fast_reduce_scatter",
                    "moe_ep_reduce_scatter",
                    &combine
                ),
            ]
        );
    }

    /// The EP size keys both kernels: an EP4 group reads 4-GPU rows, never the
    /// 8-GPU ones.
    #[test]
    fn expert_exchange_keys_both_kernels_by_the_ep_size() {
        let config = FixedExpertExchangeConfig::new(GPU, 4, 4096, 8, 32768);
        assert_eq!(config.dispatch.num_gpus, 4);
        assert_eq!(config.combine.num_gpus, 4);
    }

    /// A step in which no rank has rows launches nothing, but both slots are
    /// still filled so the layout does not depend on the batch.
    #[test]
    fn idle_expert_exchange_fills_both_slots_with_zero() {
        let config = FixedExpertExchangeConfig::new(GPU, 8, 4096, 8, 65536);
        let exchange = FixedExpertExchange::build("l0.moe", config, &bridge()).unwrap();
        let mut buf = [LeafMetrics::MISS; 2];
        let mut inputs = Vec::new();
        let mut ev = Evaluator::with_inputs(&mut buf, &mut inputs);
        exchange.eval_dispatch(&[0; 8], &mut ev);
        exchange.eval_combine(&[0; 8], &mut ev);
        assert_eq!(ev.filled(), 2);
        assert_eq!(inputs.len(), 2);
        for slot in buf {
            assert_eq!(slot.m.time_ms, 0.0);
            assert!(slot.coverage == LeafMetrics::ZERO.coverage);
        }
    }

    /// Each group leg offers push and pull at the group's own size and the
    /// NCCL one-root alternative after it: a two-rank KDA group of the same
    /// model.
    #[test]
    fn group_pair_offers_push_pull_and_nccl_on_both_legs() {
        let config = GroupGatherScatterConfig::new(GPU, 2, 4096, 16384);
        let pair = GroupGatherScatter::build("l0", config, &bridge()).unwrap();
        let mut builder = CostTreeBuilder::new();
        let root = pair.compile(&mut builder);
        assert!(matches!(&root, CostNode::Sum(children) if children.len() == 4));
        let tree = builder.finish(root);
        let leg = json!({
            "backends": ["mnnvl_lamport", "mnnvl_pull"],
            "dtype": "bf16",
            "fabric": "nvlink",
            "gpu_name": GPU,
            "hidden_size": dim(4096),
            "max_total_tokens": 16384,
            "num_gpus": 2,
        });
        let nccl = json!({
            "backends": ["nccl"],
            "fabric": "nvlink",
            "gpu_name": GPU,
            "num_gpus": 2,
        });
        assert_eq!(
            leaves(&tree),
            [
                ("l0.attn_tp_input_all_gather", "row_all_gather", &leg),
                ("l0.attn_tp_input_broadcast", "nccl_broadcast", &nccl),
                (
                    "l0.attn_tp_output_reduce_scatter",
                    "moe_ep_reduce_scatter",
                    &leg
                ),
                ("l0.attn_tp_output_reduce", "nccl_reduce", &nccl),
            ]
        );
    }

    /// Without the NCCL alternatives the pair is the two MNNVL leaves.
    #[test]
    fn group_pair_without_nccl_is_the_two_mnnvl_legs() {
        let config = GroupGatherScatterConfig::new(GPU, 4, 4096, 32768).without_nccl();
        let pair = GroupGatherScatter::build("l0", config, &bridge()).unwrap();
        let mut builder = CostTreeBuilder::new();
        let root = pair.compile(&mut builder);
        let tree = builder.finish(root);
        let kinds: Vec<&str> = leaves(&tree).iter().map(|leaf| leaf.1).collect();
        assert_eq!(kinds, ["row_all_gather", "moe_ep_reduce_scatter"]);
    }

    /// A collective whose time is 0.001 ms per row summed over the members and
    /// that records every input it is asked for.
    struct RowCost {
        seen: std::sync::Mutex<Vec<Vec<u32>>>,
    }

    impl Probe for RowCost {
        type Input = MoeEpCollectiveKernelInput;
        fn eval(&self, input: &MoeEpCollectiveKernelInput) -> LeafMetrics {
            self.seen.lock().unwrap().push(input.per_rank_tokens.clone());
            leaf(input.per_rank_tokens.iter().sum::<u32>() as f32 * 0.001)
        }
        fn kind(&self) -> &'static str {
            "row_all_gather"
        }
        fn describe_config(&self) -> Value {
            json!({})
        }
    }

    fn leaf(time_ms: f32) -> LeafMetrics {
        LeafMetrics {
            m: crate::timing::Metrics4 {
                time_ms,
                flops: 0.0,
                bytes: 0.0,
                energy_j: 0.0,
            },
            coverage: CoverageFlags::EMPTY,
            backend_index: 0,
        }
    }

    fn row_cost() -> Op<RowCost> {
        Op::new(
            "l0.attn_tp_input_all_gather".into(),
            Arc::new(RowCost {
                seen: std::sync::Mutex::new(Vec::new()),
            }),
        )
    }

    /// Within the measured per-rank rows the call is read once as is.
    #[test]
    fn mnnvl_leg_within_the_measured_rows_is_one_launch() {
        let op = row_cost();
        let metrics = mnnvl_launches(&op, &[8192, 0]);
        assert_eq!(*op.kernel.seen.lock().unwrap(), [vec![8192, 0]]);
        assert!((metrics.m.time_ms - 8.192).abs() < 1e-4);
    }

    /// A member past the measured rows is split into launches of at most 8192
    /// rows per member (ceil), each billed: 20000 rows -> 3 x 6667.
    #[test]
    fn mnnvl_leg_past_the_measured_rows_is_several_launches() {
        let op = row_cost();
        let metrics = mnnvl_launches(&op, &[20000, 100, 0]);
        assert_eq!(*op.kernel.seen.lock().unwrap(), [vec![6667, 34, 0]]);
        assert!((metrics.m.time_ms - 3.0 * 6.701).abs() < 1e-3);
    }

    /// The members' calls are one NCCL group, priced as one call over the
    /// group's total bytes. A group with no rows launches nothing.
    #[test]
    fn nccl_leg_is_one_grouped_call_over_the_total_bytes() {
        let (total, input) = grouped_roots(
            &[3, 0, 5],
            8192,
            |message_size_bytes| NcclBroadcastKernelInput { message_size_bytes },
            |input| leaf(input.message_size_bytes as f32 / 8192.0),
        );
        assert_eq!(total.unwrap().m.time_ms, 8.0);
        assert_eq!(input.message_size_bytes, 8 * 8192);
        let (idle, _) = grouped_roots(
            &[0, 0],
            8192,
            |message_size_bytes| NcclReduceKernelInput { message_size_bytes },
            |_| leaf(1.0),
        );
        assert!(idle.is_none());
    }

    fn slot_times(mnnvl: f32, nccl: Option<LeafMetrics>) -> Vec<f32> {
        let mut buf = [LeafMetrics::MISS; 2];
        let mut inputs = Vec::new();
        let mut ev = Evaluator::with_inputs(&mut buf, &mut inputs);
        let input = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![1, 0],
        };
        let nccl_input = NcclBroadcastKernelInput {
            message_size_bytes: 8192,
        };
        push_faster(leaf(mnnvl), &input, (nccl, nccl_input), &mut ev);
        assert_eq!(ev.filled(), 2);
        buf.iter().map(|slot| slot.m.time_ms).collect()
    }

    /// The faster kernel carries the leg; the other slot is zero. A tie, an
    /// idle group and an NCCL price without coverage keep the MNNVL kernel.
    #[test]
    fn the_faster_leg_carries_the_time() {
        assert_eq!(slot_times(2.0, Some(leaf(1.0))), [0.0, 1.0]);
        assert_eq!(slot_times(1.0, Some(leaf(2.0))), [1.0, 0.0]);
        assert_eq!(slot_times(1.0, Some(leaf(1.0))), [1.0, 0.0]);
        assert_eq!(slot_times(1.0, None), [1.0, 0.0]);
        assert_eq!(slot_times(1.0, Some(LeafMetrics::MISS)), [1.0, 0.0]);
    }
}
