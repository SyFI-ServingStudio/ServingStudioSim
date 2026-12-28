//! 把 dispatch、routed experts 和 combine 合成一次跨 EP 组发射的 MegaMoE → L1 `mega_moe`；配它的 gate → L1 `mega_gate`。
//! ReLU²、每个专家输出再做 RMSNorm 的那种 → L1 `mega_moe_relu2_postnorm`；从 router logits 选 top-k → L1 `moe_fused_topk`。

use crate::unison::op::compound::mega_moe_balanced::MegaMoeBalancedReference;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::mega_moe::profiled_ep_size;
use crate::timing::kernels::{
    MegaGateKernel, MegaGateKernelConfig, MegaGateKernelInput, MegaGateSpec, MegaMoeKernel, MegaMoeKernelConfig, MegaMoeKernelInput, MegaMoeSpec,
    MegaMoeRelu2PostnormKernel, MegaMoeRelu2PostnormKernelConfig, MegaMoeRelu2PostnormKernelInput, MegaMoeRelu2PostnormSpec, MoeFusedTopkKernel,
    MoeFusedTopkKernelConfig, MoeFusedTopkKernelInput, MoeFusedTopkSpec,
};
use crate::timing::LeafMetrics;
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::OpMath;
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// 一个 EP 组上的 MoE 层：专家怎么放、怎么选、请求的专家分布。
#[derive(Clone, Debug)]
pub struct ExpertGroup {
    pub rank_count: u32,
    /// 逻辑专家数；物理槽位数由 placement 定（EPLB 会多出冗余槽位）。
    pub num_experts: u32,
    pub experts_per_token: u32,
    pub intermediate: Dim,
    pub scoring: String,
    pub demand: ExpertDemand,
    pub placement: SlotPlacement,
    /// 不均衡那部分按哪份专家分布测（L1 的 `skew_demand`）；None 时用 demand 自己。
    pub skew_demand: Option<ExpertDemand>,
    /// 一个 rank 最多多少行（profile 网格的上限）。
    pub max_rows_per_rank: u32,
    /// 专家 SwiGLU 的截断，只写进录制。None：还没接进来。
    pub swiglu_limit: Option<f64>,
}

impl ExpertGroup {
    pub fn physical_slots(&self) -> u32 {
        self.placement.num_slots(self.num_experts as usize) as u32
    }
}

/// 选专家：hidden [rows, hidden] bf16 → 每行 experts_per_token 个 (物理槽位, 权重)。weight 是 [num_experts, hidden]。
pub fn mega_gate(name: &str, hidden: Tensor, weight: Tensor, experts: &ExpertGroup) -> Tensor {
    let hidden_info = dsl::tensor_info(hidden);
    dsl::expect_shape(name, weight, &[Extent::Fixed(Dim::lit(experts.num_experts)), Extent::Fixed(hidden_info.last_fixed_dimension().clone())]);
    let description = MegaGateOpDescription {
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
    // 每个选中的专家一个 fp32 权重和一个 int32 槽位号；Sim 的 DType 没有 int32，借 Fp32 表示 4 字节。
    let output = NewOutput { name: format!("{name}.selected"), shape: vec![hidden_info.shape[0].clone(), Extent::Fixed(Dim::lit(2 * experts.experts_per_token))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![hidden, weight], vec![output], vec![])[0]
}

struct MegaGateOpDescription {
    config: MegaGateKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MegaGateOpDescription {
    fn fold_key(&self) -> String {
        format!("mega_gate {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MegaGateSpec>(call_name, config.compute_dtype())?;
        let kernel = MegaGateKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMegaGateOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMegaGateOp {
    name: String,
    kernel: MegaGateKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMegaGateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MegaGateKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 这次发射里另外算的共享专家。
pub struct FusedSharedExperts {
    pub count: u32,
    pub weights: Vec<Tensor>,
}

/// 一个 EP rank 带进 [`mega_moe`] 的东西。
#[derive(Clone, Copy)]
pub struct MegaMoeRankInputs<'a> {
    /// 量化后的激活 [rows, hidden]。
    pub activations: Tensor,
    /// 选好的专家：[`mega_gate`] 的输出，或分开的 top-k 权重和编号。
    pub selected: &'a [Tensor],
    pub experts: &'a [Tensor],
}

/// 整个 EP 组的一次 MegaMoE：每个 rank 带自己的行（当前批次的 `rank_batches` 各自的行数）进来，其中 routed_rows 行分给专家（补齐的行、
/// 空 rank 的 dummy 行可以不算），组内同步，一次发射里完成 dispatch、专家和 combine。ranks 是组里每个 rank 的一份；各 rank 做同样的事、
/// 程序只写一份时就给行最多的那个 rank。返回和 ranks 一一对应的输出，bf16，行同激活。
///
/// report_routing_imbalance：把时间里高出“路由完全均衡”的部分记在 slot 的 `routing_imbalance_ms`，flops 和 bytes 改记均衡时的（见
/// [`MegaMoeBalancedReference`]），时间本身不变。为假时照 L1 测的记。
#[allow(clippy::too_many_arguments)]
pub fn mega_moe(name: &str, ranks: &[MegaMoeRankInputs<'_>], routed_rows: RowCountSource, shared: Option<FusedSharedExperts>, shared_dtype: DType,
    experts: &ExpertGroup, report_routing_imbalance: bool) -> Vec<Tensor> {
    let activation_info = dsl::tensor_info(ranks[0].activations);
    assert!(ranks.len() == 1 || ranks.len() == experts.rank_count as usize, "{name}: 给一个 rank 的输入，或组里每个 rank 各一份");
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
    let mut reads: Vec<Tensor> = ranks.iter().flat_map(|rank| [rank.activations].into_iter().chain(rank.selected.iter().copied()).chain(rank.experts.iter().copied())).collect();
    reads.extend(shared.into_iter().flat_map(|shared| shared.weights));
    let output_name = |rank: usize| if ranks.len() == 1 { format!("{name}.output") } else { format!("{name}.output.dp_rank{rank}") };
    let outputs = ranks.iter().enumerate().map(|(rank, inputs)| NewOutput { name: output_name(rank), shape: inputs.activations.shape(), dtype: DType::Bf16 }).collect();
    dsl::record_op_with_math(name, Box::new(description), OpMath::MegaMoe { swiglu_limit: experts.swiglu_limit }, reads, outputs, vec![])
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
        assert_eq!(batch.rank_batches.len().max(1), self.rank_count as usize, "MegaMoE 要在带各 EP rank 批次的迭代里求值");
        // EP 组只有一块 GPU 时批次可以不分 rank：它的行就是整组的行。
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

/// 从 router logits [rows, 专家数] 选每行 experts_per_token 个 (权重, 专家号)，两段叫 "weights"、"expert_ids"。profiled_dtype 是
/// L1 行按哪种 logits 测的。
pub fn moe_fused_topk(name: &str, router_logits: Tensor, experts_per_token: u32, profiled_dtype: DType) -> Tensor {
    let logits_info = dsl::tensor_info(router_logits);
    let description = MoeFusedTopkOpDescription {
        config: MoeFusedTopkKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_experts: logits_info.last_fixed_dimension().clone(),
            top_k: experts_per_token,
            dtype: profiled_dtype,
        },
        row_count_source: logits_info.row_count_source(),
    };
    // 每个选中的专家一个 fp32 权重和一个 int32 编号；Sim 的 DType 没有 int32，借 Fp32 表示 4 字节。
    let output = NewOutput { name: format!("{name}.selected"), shape: vec![logits_info.shape[0].clone(), Extent::Fixed(Dim::lit(2 * experts_per_token))], dtype: DType::Fp32 };
    let selected = dsl::record_op(name, Box::new(description), vec![router_logits], vec![output], vec![])[0];
    dsl::define_parts(selected, &[("weights", Dim::lit(experts_per_token)), ("expert_ids", Dim::lit(experts_per_token))]);
    selected
}

struct MoeFusedTopkOpDescription {
    config: MoeFusedTopkKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MoeFusedTopkOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_fused_topk {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeFusedTopkSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeFusedTopkKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeFusedTopkOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMoeFusedTopkOp {
    name: String,
    kernel: MoeFusedTopkKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMoeFusedTopkOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MoeFusedTopkKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// [`mega_moe_relu2_postnorm`] 融合进同一次发射的共享专家：个数、每个的宽度和权重。
pub struct Relu2SharedExperts {
    pub count: u32,
    pub intermediate: Dim,
    pub weight: Tensor,
}

/// 整个 EP 组的一次 ReLU² MegaMoE：每个 rank 带同样多的行进来，组内同步，一次发射里完成 dispatch、专家、每个专家输出的 RMSNorm、
/// 融合的共享专家和 combine。activations 是量化后的激活，shared_activations 是共享专家读的那份没量化的激活（行相同），
/// selected 来自 [`moe_fused_topk`]。输出 dtype 同 shared_activations。
pub fn mega_moe_relu2_postnorm(name: &str, activations: Tensor, shared_activations: Tensor, selected: Tensor, experts_weight: Tensor, output_norm: Tensor,
    shared: &Relu2SharedExperts, experts: &ExpertGroup) -> Tensor {
    let (activation_info, shared_info) = (dsl::tensor_info(activations), dsl::tensor_info(shared_activations));
    dsl::expect_shape(name, shared_activations, &activation_info.shape);
    let description = MegaMoeRelu2PostnormOpDescription {
        config: MegaMoeRelu2PostnormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            ep_size: experts.rank_count,
            hidden_size: activation_info.last_fixed_dimension().clone(),
            intermediate_size: experts.intermediate.clone(),
            shared_intermediate_size: shared.intermediate.clone(),
            num_experts: experts.physical_slots(),
            num_shared_experts: shared.count,
            top_k: experts.experts_per_token,
            activation_dtype: activation_info.dtype,
            weight_dtype: experts_weight.dtype(),
            shared_weight_dtype: shared.weight.dtype(),
            max_tokens_per_rank: experts.max_rows_per_rank,
            expert_demand: experts.demand.clone(),
            placement: experts.placement,
        },
        row_count_source: activation_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: activation_info.shape.clone(), dtype: shared_info.dtype };
    let reads = vec![activations, shared_activations, selected, experts_weight, output_norm, shared.weight];
    dsl::record_op(name, Box::new(description), reads, vec![output], vec![])[0]
}

struct MegaMoeRelu2PostnormOpDescription {
    config: MegaMoeRelu2PostnormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MegaMoeRelu2PostnormOpDescription {
    fn fold_key(&self) -> String {
        format!("mega_moe_relu2_postnorm {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MegaMoeRelu2PostnormSpec>(call_name, config.compute_dtype())?;
        let kernel = MegaMoeRelu2PostnormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMegaMoeRelu2PostnormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMegaMoeRelu2PostnormOp {
    name: String,
    kernel: MegaMoeRelu2PostnormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMegaMoeRelu2PostnormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MegaMoeRelu2PostnormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
