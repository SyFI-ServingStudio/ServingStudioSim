//! MegaMoE: dispatch, routed experts and combine in one launch across the EP group → L1 `mega_moe`; its gate → L1 `mega_gate`. With ReLU²
//! and an RMSNorm on each expert output → L1 `mega_moe_relu2_postnorm`; top-k from router logits → L1 `moe_fused_topk`.

use crate::compound::mega_moe_balanced::MegaMoeBalancedReference;
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::expert_placement::SlotPlacement;
use kernel::kernels::mega_moe::profiled_ep_size;
use kernel::kernels::{
    MegaGateKernelConfig, MegaGateKernelInput, MegaGateSpec, MegaMoeKernel, MegaMoeKernelConfig, MegaMoeKernelInput, MegaMoeSpec,
    MegaMoeRelu2PostnormKernel, MegaMoeRelu2PostnormKernelConfig, MegaMoeRelu2PostnormKernelInput, MegaMoeRelu2PostnormSpec, MoeFusedTopkKernelConfig, MoeFusedTopkKernelInput, MoeFusedTopkSpec,
};
use kernel::LeafMetrics;
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use language::math::OpMath;
use crate::{sum_launches, BuiltOp, OpDescription, OpLaunches, SingleKernelOp};

/// A MoE layer on one EP group: how experts are placed and selected, and the requests' expert distribution.
#[derive(Clone, Debug)]
pub struct ExpertGroup {
    pub rank_count: u32,
    /// Logical experts; placement sets the physical slot count (EPLB adds redundant slots).
    pub num_experts: u32,
    pub experts_per_token: u32,
    pub intermediate: Dim,
    pub scoring: String,
    pub demand: ExpertDemand,
    pub placement: SlotPlacement,
    /// The expert distribution the imbalanced part is measured with (L1's `skew_demand`); None uses `demand`.
    pub skew_demand: Option<ExpertDemand>,
    /// The most rows one rank can have (the upper bound of the profile grid).
    pub max_rows_per_rank: u32,
    /// The clamp of the experts' SwiGLU, only written into the recording. None: not wired yet.
    pub swiglu_limit: Option<f64>,
}

impl ExpertGroup {
    pub fn physical_slots(&self) -> u32 {
        self.placement.num_slots(self.num_experts as usize) as u32
    }
}

/// Selects experts: hidden [rows, hidden] bf16 → experts_per_token (physical slot, weight) pairs per row. weight is [num_experts, hidden].
pub fn mega_gate(name: &str, hidden: Tensor, weight: Tensor, experts: &ExpertGroup) -> Tensor {
    let hidden_info = dsl::tensor_info(hidden);
    dsl::expect_shape(name, weight, &[Extent::Fixed(Dim::lit(experts.num_experts)), Extent::Fixed(hidden_info.last_fixed_dimension().clone())]);
    let description = MegaGate {
        config: MegaGateKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: hidden_info.last_fixed_dimension().clone(),
            num_experts: experts.num_experts,
            num_physical_experts: experts.physical_slots(),
            top_k: experts.experts_per_token,
            scoring_func: experts.scoring.clone(),
            dtype: hidden_info.dtype,
            max_tokens_per_rank: experts.max_rows_per_rank,
        },
        row_count_source: hidden_info.row_count_source(),
    };
    // One fp32 weight and one int32 slot index per selected expert; the Sim's DType has no int32, so Fp32 stands for its 4 bytes.
    let output = NewOutput { name: format!("{name}.selected"), shape: vec![hidden_info.shape[0].clone(), Extent::Fixed(Dim::lit(2 * experts.experts_per_token))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![hidden, weight], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct MegaGate {
    config: MegaGateKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MegaGate {
    type Spec = MegaGateSpec;

    fn config(&self) -> &MegaGateKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MegaGateKernelInput {
        MegaGateKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Shared experts that the same launch computes in addition.
pub struct FusedSharedExperts {
    pub count: u32,
    pub weights: Vec<Tensor>,
}

/// What one EP rank passes to [`mega_moe`].
#[derive(Clone, Copy)]
pub struct MegaMoeRankInputs<'a> {
    /// Quantized activations [rows, hidden].
    pub activations: Tensor,
    /// The selected experts: the output of [`mega_gate`], or separate top-k weights and indices.
    pub selected: &'a [Tensor],
    pub experts: &'a [Tensor],
}

/// One MegaMoE launch for the whole EP group. Every rank enters with its own rows (from the batch's `rank_batches`), of which routed_rows
/// go to experts (padding and an empty rank's dummy rows may be left out). `ranks` has one entry per rank, or only the rank with the most
/// rows when all ranks do the same and the program is written once. Returns one bf16 output per entry, with the activations' rows.
///
/// report_routing_imbalance: record the time above perfectly balanced routing as the slot's `routing_imbalance_ms`, and the balanced case's
/// flops and bytes (see [`MegaMoeBalancedReference`]); the time is unchanged. When false, everything is as L1 measured it.
#[allow(clippy::too_many_arguments)]
pub fn mega_moe(name: &str, ranks: &[MegaMoeRankInputs<'_>], routed_rows: RowCountSource, shared: Option<FusedSharedExperts>, shared_dtype: DType,
    experts: &ExpertGroup, report_routing_imbalance: bool) -> Vec<Tensor> {
    let activation_info = dsl::tensor_info(ranks[0].activations);
    assert!(ranks.len() == 1 || ranks.len() == experts.rank_count as usize, "{name}: pass one rank's inputs, or one set per rank of the group");
    ranks.iter().for_each(|rank| dsl::expect_shape(name, rank.activations, &activation_info.shape));
    let description = MegaMoeOpDescription {
        config: MegaMoeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            ep_size: experts.rank_count,
            hidden_size: activation_info.last_fixed_dimension().clone(),
            intermediate_size: experts.intermediate.clone(),
            num_experts: experts.physical_slots(),
            num_shared_experts: shared.as_ref().map_or(0, |shared| shared.count),
            top_k: experts.experts_per_token,
            activation_dtype: activation_info.dtype,
            weight_dtype: ranks[0].experts[0].dtype(),
            shared_dtype,
            max_tokens_per_rank: experts.max_rows_per_rank,
            profiled_ep_size: profiled_ep_size(experts.rank_count),
            expert_demand: experts.demand.clone(),
            placement: experts.placement,
            skew_demand: experts.skew_demand.clone(),
        },
        entered_rows: activation_info.row_count_source(),
        routed_rows,
        report_routing_imbalance,
    };
    let rank_reads: Vec<Vec<Tensor>> = ranks.iter().map(|rank| [rank.activations].into_iter().chain(rank.selected.iter().copied()).chain(rank.experts.iter().copied()).collect()).collect();
    let mut reads = rank_reads.concat();
    reads.extend(shared.into_iter().flat_map(|shared| shared.weights));
    let output_name = |rank: usize| if ranks.len() == 1 { format!("{name}.output") } else { format!("{name}.output.dp_rank{rank}") };
    let outputs = ranks.iter().enumerate().map(|(rank, inputs)| NewOutput { name: output_name(rank), shape: inputs.activations.shape(), dtype: DType::Bf16 }).collect();
    let outputs = dsl::record_op_with_math(name, Box::new(description), OpMath::MegaMoe { swiglu_limit: experts.swiglu_limit }, reads, outputs, vec![]);
    if ranks.len() > 1 {
        dsl::set_rank_reads(rank_reads);
    }
    outputs
}

struct MegaMoeOpDescription {
    config: MegaMoeKernelConfig,
    entered_rows: RowCountSource,
    routed_rows: RowCountSource,
    report_routing_imbalance: bool,
}

impl OpDescription for MegaMoeOpDescription {
    fn fold_key(&self) -> String {
        format!("mega_moe {:?} entered={:?} routed={:?} report_imbalance={}", self.config, self.entered_rows, self.routed_rows, self.report_routing_imbalance)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MegaMoeSpec>(call_name, config.compute_dtype())?;
        let balanced = self.report_routing_imbalance.then(|| MegaMoeBalancedReference::build(&name, [&config], bridge)).transpose()?;
        let rank_count = config.ep_size;
        let kernel = MegaMoeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMegaMoeOp { name, kernel, balanced, rank_count, entered_rows: self.entered_rows, routed_rows: self.routed_rows }))
    }
}

struct BuiltMegaMoeOp {
    name: String,
    kernel: MegaMoeKernel,
    balanced: Option<MegaMoeBalancedReference>,
    rank_count: u32,
    entered_rows: RowCountSource,
    routed_rows: RowCountSource,
}

impl BuiltOp for BuiltMegaMoeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        assert_eq!(batch.rank_batches.len().max(1), self.rank_count as usize, "MegaMoE must be evaluated in an iteration that has every EP rank's batch");
        // With one GPU in the EP group the batch may have no ranks: its rows are the group's rows.
        let ranks = if batch.rank_batches.is_empty() { std::slice::from_ref(batch) } else { &batch.rank_batches[..] };
        let rows = |source| ranks.iter().map(|rank_batch| rank_batch.resolve_row_count(source)).collect::<Vec<u32>>();
        let input = MegaMoeKernelInput::from_rank_rows(&rows(self.entered_rows), &rows(self.routed_rows));
        let mut metrics = LeafMetrics::ZERO;
        if active {
            metrics = self.kernel.eval(&input);
            if let Some(balanced) = &self.balanced {
                balanced.apply(&mut metrics, &input);
            }
        }
        evaluator.push(metrics, || input.into());
    }
}

/// Selects experts_per_token (weight, expert index) pairs per row from router logits [rows, experts]; the parts are "weights" and
/// "expert_ids". profiled_dtype is the logits dtype the L1 rows were measured with.
pub fn moe_fused_topk(name: &str, router_logits: Tensor, experts_per_token: u32, profiled_dtype: DType) -> Tensor {
    let logits_info = dsl::tensor_info(router_logits);
    let description = MoeFusedTopk {
        config: MoeFusedTopkKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_experts: logits_info.last_fixed_dimension().clone(),
            top_k: experts_per_token,
            dtype: profiled_dtype,
        },
        row_count_source: logits_info.row_count_source(),
    };
    // One fp32 weight and one int32 index per selected expert; the Sim's DType has no int32, so Fp32 stands for its 4 bytes.
    let output = NewOutput { name: format!("{name}.selected"), shape: vec![logits_info.shape[0].clone(), Extent::Fixed(Dim::lit(2 * experts_per_token))], dtype: DType::Fp32 };
    let selected = dsl::record_op(name, Box::new(description), vec![router_logits], vec![output], vec![])[0];
    dsl::define_parts(selected, &[("weights", Dim::lit(experts_per_token)), ("expert_ids", Dim::lit(experts_per_token))]);
    selected
}

#[derive(Clone, Debug)]
struct MoeFusedTopk {
    config: MoeFusedTopkKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MoeFusedTopk {
    type Spec = MoeFusedTopkSpec;

    fn config(&self) -> &MoeFusedTopkKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeFusedTopkKernelInput {
        MoeFusedTopkKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// The shared experts fused into the [`mega_moe_relu2_postnorm`] launch: their count, the width of each, and the weight.
pub struct Relu2SharedExperts {
    pub count: u32,
    pub intermediate: Dim,
    pub weight: Tensor,
}

/// One ReLU² MegaMoE launch for the whole EP group, all ranks entering with equally many rows: dispatch, experts, each expert output's
/// RMSNorm, the fused shared experts and combine. activations are quantized; shared_activations are the same rows unquantized, for the
/// shared experts. selected comes from [`moe_fused_topk`]. The output has shared_activations' dtype.
///
/// It is priced at routed_rows, the rows that go to experts: L1 measured it only with every row routed. B300 capture of Ergo, launches of 6,
/// 7 and 8 requests on graphs of 6, 8 and 8: 175.6, 184.4 and 190.4 us, so a padding row costs next to nothing.
#[allow(clippy::too_many_arguments)]
pub fn mega_moe_relu2_postnorm(name: &str, activations: Tensor, shared_activations: Tensor, selected: Tensor, experts_weight: Tensor, output_norm: Tensor,
    routed_rows: RowCountSource, shared: &Relu2SharedExperts, experts: &ExpertGroup) -> Tensor {
    let (activation_info, shared_info) = (dsl::tensor_info(activations), dsl::tensor_info(shared_activations));
    dsl::expect_shape(name, shared_activations, &activation_info.shape);
    let description = MegaMoeRelu2Postnorm { config: relu2_postnorm_config(activations, experts_weight, Some(shared), experts), routed_rows };
    let output = NewOutput { name: format!("{name}.output"), shape: activation_info.shape.clone(), dtype: shared_info.dtype };
    let reads = vec![activations, shared_activations, selected, experts_weight, output_norm, shared.weight];
    dsl::record_op(name, Box::new(description), reads, vec![output], vec![])[0]
}

/// [`mega_moe_relu2_postnorm`] without a shared expert, and every rank gets the output of all ranks' rows: the combine writes to all of
/// them, so no all-gather or all-reduce follows. activations are this rank's rows, routed_rows of them real; the output has gathered_rows rows.
///
/// The engine's buffer holds experts.max_rows_per_rank rows per rank. More rows run as several launches one after another, each of that
/// many rows and the last with the rest.
#[allow(clippy::too_many_arguments)]
pub fn mega_moe_relu2_postnorm_gathered(name: &str, activations: Tensor, selected: Tensor, experts_weight: Tensor, output_norm: Tensor,
    routed_rows: RowCountSource, gathered_rows: RowCountSource, experts: &ExpertGroup) -> Tensor {
    let activation_info = dsl::tensor_info(activations);
    let description = GatheredMegaMoeRelu2Postnorm {
        config: relu2_postnorm_config(activations, experts_weight, None, experts),
        own_rows: routed_rows,
    };
    let mut shape = activation_info.shape;
    shape[0] = Extent::BatchRows(gathered_rows);
    let output = NewOutput { name: format!("{name}.output"), shape, dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(description), vec![activations, selected, experts_weight, output_norm], vec![output], vec![])[0]
}

fn relu2_postnorm_config(activations: Tensor, experts_weight: Tensor, shared: Option<&Relu2SharedExperts>, experts: &ExpertGroup) -> MegaMoeRelu2PostnormKernelConfig {
    let activation_info = dsl::tensor_info(activations);
    MegaMoeRelu2PostnormKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        ep_size: experts.rank_count,
        hidden_size: activation_info.last_fixed_dimension().clone(),
        intermediate_size: experts.intermediate.clone(),
        shared_intermediate_size: shared.map_or(Dim::lit(0), |shared| shared.intermediate.clone()),
        num_experts: experts.physical_slots(),
        num_shared_experts: shared.map_or(0, |shared| shared.count),
        top_k: experts.experts_per_token,
        activation_dtype: activation_info.dtype,
        weight_dtype: experts_weight.dtype(),
        shared_weight_dtype: shared.map_or(DType::Bf16, |shared| shared.weight.dtype()),
        max_tokens_per_rank: experts.max_rows_per_rank,
        expert_demand: experts.demand.clone(),
        placement: experts.placement,
    }
}

#[derive(Clone, Debug)]
struct GatheredMegaMoeRelu2Postnorm {
    config: MegaMoeRelu2PostnormKernelConfig,
    own_rows: RowCountSource,
}

impl OpDescription for GatheredMegaMoeRelu2Postnorm {
    fn fold_key(&self) -> String {
        format!("{self:?}")
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MegaMoeRelu2PostnormSpec>(call_name, config.compute_dtype())?;
        let max_rows_per_launch = config.max_tokens_per_rank;
        let kernel = MegaMoeRelu2PostnormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGatheredMegaMoe { name, kernel, own_rows: self.own_rows, max_rows_per_launch }))
    }
}

struct BuiltGatheredMegaMoe {
    name: String,
    kernel: MegaMoeRelu2PostnormKernel,
    own_rows: RowCountSource,
    max_rows_per_launch: u32,
}

impl BuiltGatheredMegaMoe {
    fn launches(&self, batch: &IterationBatch) -> impl Iterator<Item = MegaMoeRelu2PostnormKernelInput> {
        let (rows, limit) = (batch.resolve_row_count(self.own_rows), self.max_rows_per_launch);
        (0..rows.div_ceil(limit)).map(move |index| MegaMoeRelu2PostnormKernelInput { num_tokens: limit.min(rows - index * limit) })
    }
}

impl BuiltOp for BuiltGatheredMegaMoe {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    /// The Input records the rows before splitting.
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let metrics = if active { sum_launches(&self.kernel, self.launches(batch)) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || MegaMoeRelu2PostnormKernelInput { num_tokens: batch.resolve_row_count(self.own_rows) }.into());
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch)))
    }
}

#[derive(Clone, Debug)]
struct MegaMoeRelu2Postnorm {
    config: MegaMoeRelu2PostnormKernelConfig,
    routed_rows: RowCountSource,
}

impl SingleKernelOp for MegaMoeRelu2Postnorm {
    type Spec = MegaMoeRelu2PostnormSpec;

    fn config(&self) -> &MegaMoeRelu2PostnormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MegaMoeRelu2PostnormKernelInput {
        MegaMoeRelu2PostnormKernelInput { num_tokens: batch.resolve_row_count(self.routed_rows) }
    }
}

