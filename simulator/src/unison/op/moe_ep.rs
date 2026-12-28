//! DP attention + EP MoE 的跨 rank 段：dispatch → L1 `moe_ep_all_gather`（FP8）或 `moe_ep_quantized_all_gather`（NVFP4），
//! combine → L1 `moe_ep_reduce_scatter`，收齐 token 之后一个 EP rank 的 routed experts → L1 `nvfp4_fused_moe`，
//! NVFP4 dispatch 之前每个 DP rank 的 grouped top-k → L1 `elementwise`。
//!
//! vLLM 的 `allgather_reducescatter` 后端（`prepare_finalize/naive_dp_ep.py`）：每个 DP rank 量化自己的 token，
//! all_gatherv 把各 rank 的激活（FP8 连同 router logits，NVFP4 连同选好的 top-k）收到每个 rank，每个 EP rank 对
//! 收齐的全部 token 跑 fused MoE，reduce_scatterv 把 bf16 输出求和、按 rank 还回去。
//!
//! 通信按各 rank 的 token 数计价（ragged）：Input 是 `IterationBatch::rank_batches` 里每个 rank 的行数，所以这些签名
//! 要在 `dsl::per_rank_with_local_batch` 之外调用（在整个迭代的批次上求值）。

use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, MoeEpAllGatherKernel, MoeEpAllGatherKernelConfig,
    MoeEpCollectiveKernelInput, MoeEpQuantizedAllGatherKernel, MoeEpQuantizedAllGatherKernelConfig,
    MoeEpReduceScatterKernelConfig, Nvfp4FusedMoeKernel, Nvfp4FusedMoeKernelConfig, Nvfp4FusedMoeKernelInput,
};
use crate::timing::kernels::{ElementwiseSpec, MoeEpAllGatherSpec, MoeEpQuantizedAllGatherSpec, Nvfp4FusedMoeSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::tensor_parallel::{RowReduceScatterOpDescription, RowsPerRank};
use crate::unison::op::math::OpMath;
use crate::unison::op::quant::record_scale;
use crate::unison::op::moe::trtllm_moe_workspace;
use crate::unison::op::{ExpertRouting, ExpertWeights};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};

/// 各自持有不同行的一组 rank（EP 的 DP rank，或者按行切开残差流的 TP rank）：rank 数、互联、profile 的 token 网格上限
/// （所有 rank 合计）。部署决定。
#[derive(Clone, Debug)]
pub struct ExpertParallelGroup {
    pub rank_count: u32,
    pub fabric: Fabric,
    pub max_total_tokens: u32,
    /// 网格之外另测的合计行数（例如每个 CUDA graph 捕获尺寸对应的合计），等分到各 rank。没有就留空。
    pub extra_total_tokens: Vec<u32>,
    /// 一次发射里一个 rank 最多多少行；超过就分几次发，每次各 rank 均分（见 [`RowsPerRank`](crate::unison::op::RowsPerRank)）。
    /// None 不分。只有按行收发的 op 看它。
    pub max_rank_tokens_per_launch: Option<u32>,
}

impl ExpertParallelGroup {
    /// 只用标准网格、每次通信一次发射。
    pub fn new(rank_count: u32, fabric: Fabric, max_total_tokens: u32) -> Self {
        ExpertParallelGroup { rank_count, fabric, max_total_tokens, extra_total_tokens: Vec::new(), max_rank_tokens_per_launch: None }
    }
}

/// 各 rank 的 Input 行数必须是同一个符号（每个 rank 一份张量，形状相同）。
fn rank_rows(name: &str, per_rank: &[Tensor], group: &ExpertParallelGroup) -> RowCountSource {
    assert_eq!(per_rank.len(), group.rank_count as usize, "{name}: 每个 DP rank 一个张量");
    let row_count_source = dsl::tensor_info(per_rank[0]).row_count_source();
    for &value in per_rank {
        assert_eq!(dsl::tensor_info(value).shape, dsl::tensor_info(per_rank[0]).shape, "{name}: 各 rank 的张量形状不同");
    }
    row_count_source
}

fn per_rank_tokens(batch: &IterationBatch, row_count_source: RowCountSource) -> MoeEpCollectiveKernelInput {
    assert!(!batch.rank_batches.is_empty(), "EP 通信要在带各 rank 批次的迭代里求值");
    MoeEpCollectiveKernelInput {
        per_rank_tokens: batch.rank_batches.iter().map(|rank_batch| rank_batch.resolve_row_count(row_count_source)).collect(),
    }
}

/// 收齐后的张量：[GatheredTokens, 宽]。
fn gathered_output(name: String, like: Tensor) -> NewOutput {
    let like_info = dsl::tensor_info(like);
    let mut shape = like_info.shape.clone();
    shape[0] = Extent::BatchRows(RowCountSource::GatheredTokens);
    NewOutput { name, shape, dtype: like_info.dtype }
}

// ───────────────────────── dispatch：FP8 ─────────────────────────

/// FP8 dispatch：每个 rank 的 FP8 激活 [rows, hidden]（每 128 个元素一个 fp32 scale，L1 kind 自己计入）和 fp32 router
/// logits [rows, experts] 收到每个 rank。返回 (收齐的激活, 收齐的 logits)，都是 [GatheredTokens, …]。
pub fn moe_ep_all_gather(name: &str, activations: &[Tensor], router_logits: &[Tensor], group: &ExpertParallelGroup) -> (Tensor, Tensor) {
    let row_count_source = rank_rows(name, activations, group);
    assert_eq!(rank_rows(name, router_logits, group), row_count_source, "{name}: 激活和 logits 的行数不同");
    let (activation_info, logits_info) = (dsl::tensor_info(activations[0]), dsl::tensor_info(router_logits[0]));
    let op_description = MoeEpAllGatherOpDescription {
        config: MoeEpAllGatherKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            hidden_size: activation_info.last_fixed_dimension().clone(),
            num_experts: logits_info.last_fixed_dimension().clone(),
            hidden_dtype: activation_info.dtype,
            router_dtype: logits_info.dtype,
            fabric: group.fabric.as_str().to_string(),
            max_total_tokens: group.max_total_tokens,
        },
        row_count_source,
    };
    let mut reads = activations.to_vec();
    reads.extend_from_slice(router_logits);
    let outputs = vec![gathered_output(format!("{name}.activations"), activations[0]), gathered_output(format!("{name}.router_logits"), router_logits[0])];
    let gathered = dsl::record_op(name, Box::new(op_description), reads, outputs, vec![]);
    record_scale(gathered[0], 128, "ue8m0_row_major");
    (gathered[0], gathered[1])
}

struct MoeEpAllGatherOpDescription {
    config: MoeEpAllGatherKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MoeEpAllGatherOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_ep_all_gather {:?} per_rank_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeEpAllGatherSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeEpAllGatherKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeEpAllGatherOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMoeEpAllGatherOp {
    name: String,
    kernel: MoeEpAllGatherKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMoeEpAllGatherOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, per_rank_tokens(batch, self.row_count_source), active, evaluator);
    }
}

// ───────────────────────── dispatch：NVFP4 ─────────────────────────

/// NVFP4 dispatch：每个 rank 的 packed NVFP4 激活 [rows, hidden]（E4M3 group scale 由 L1 kind 计入）和预先选好的
/// top-k 权重、ID [rows, top_k] 收到每个 rank。返回 (收齐的激活, 收齐的 top-k 权重, 收齐的 top-k ID)。
pub fn moe_ep_quantized_all_gather(name: &str, activations: &[Tensor], topk_weights: &[Tensor], topk_ids: &[Tensor],
    group: &ExpertParallelGroup) -> (Tensor, Tensor, Tensor) {
    let row_count_source = rank_rows(name, activations, group);
    assert_eq!(rank_rows(name, topk_weights, group), row_count_source, "{name}: 激活和 top-k 权重的行数不同");
    assert_eq!(rank_rows(name, topk_ids, group), row_count_source, "{name}: 激活和 top-k ID 的行数不同");
    let activation_info = dsl::tensor_info(activations[0]);
    let top_k = dsl::tensor_info(topk_weights[0]).last_fixed_dimension().clone();
    assert_eq!(dsl::tensor_info(topk_ids[0]).last_fixed_dimension(), &top_k, "{name}: top-k 权重和 ID 的宽度不同");
    let op_description = MoeEpQuantizedAllGatherOpDescription {
        config: MoeEpQuantizedAllGatherKernelConfig {
            backends: Vec::new(),
            extra_total_tokens: group.extra_total_tokens.clone(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            hidden_size: activation_info.last_fixed_dimension().clone(),
            top_k,
            activation_dtype: activation_info.dtype,
            fabric: group.fabric.as_str().to_string(),
            max_total_tokens: group.max_total_tokens,
        },
        row_count_source,
    };
    let mut reads = activations.to_vec();
    reads.extend_from_slice(topk_weights);
    reads.extend_from_slice(topk_ids);
    let outputs = vec![
        gathered_output(format!("{name}.activations"), activations[0]),
        gathered_output(format!("{name}.topk_weights"), topk_weights[0]),
        gathered_output(format!("{name}.topk_ids"), topk_ids[0]),
    ];
    let gathered = dsl::record_op(name, Box::new(op_description), reads, outputs, vec![]);
    (gathered[0], gathered[1], gathered[2])
}

struct MoeEpQuantizedAllGatherOpDescription {
    config: MoeEpQuantizedAllGatherKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MoeEpQuantizedAllGatherOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_ep_quantized_all_gather {:?} per_rank_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeEpQuantizedAllGatherSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeEpQuantizedAllGatherKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeEpQuantizedAllGatherOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMoeEpQuantizedAllGatherOp {
    name: String,
    kernel: MoeEpQuantizedAllGatherKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMoeEpQuantizedAllGatherOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, per_rank_tokens(batch, self.row_count_source), active, evaluator);
    }
}

// ───────────────────────── combine ─────────────────────────

/// combine：每个 EP rank 对收齐 token 的部分输出 [GatheredTokens, hidden] 求和，按 DP rank 切回去。
/// 返回每个 DP rank 的输出 [rank_row_count_source, hidden]（rank_row_count_source 是 dispatch 前各 rank 的行数符号，各取自己批次上的）。
/// 和 [`row_reduce_scatter`](crate::unison::op::row_reduce_scatter) 是同一次发射，那边只写出一个 rank 的行。
pub fn moe_ep_reduce_scatter(name: &str, partial_outputs: &[Tensor], rank_row_count_source: RowCountSource, group: &ExpertParallelGroup) -> Vec<Tensor> {
    let partial_info = dsl::tensor_info(partial_outputs[0]);
    assert_eq!(partial_info.row_count_source(), RowCountSource::GatheredTokens, "{name}: 部分输出应为收齐的行");
    let op_description = RowReduceScatterOpDescription {
        config: MoeEpReduceScatterKernelConfig {
            backends: Vec::new(),
            extra_total_tokens: group.extra_total_tokens.clone(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            hidden_size: partial_info.last_fixed_dimension().clone(),
            dtype: partial_info.dtype,
            fabric: group.fabric.as_str().to_string(),
            max_total_tokens: group.max_total_tokens,
        },
        rows_per_rank: RowsPerRank::RankBatches(rank_row_count_source),
        max_rank_tokens_per_launch: group.max_rank_tokens_per_launch,
    };
    let outputs = (0..group.rank_count)
        .map(|rank| NewOutput {
            name: format!("{name}.output.dp_rank{rank}"),
            shape: vec![dsl::rank_rows(rank_row_count_source, rank), Extent::Fixed(partial_info.last_fixed_dimension().clone())],
            dtype: partial_info.dtype,
        })
        .collect();
    dsl::record_op(name, Box::new(op_description), partial_outputs.to_vec(), outputs, vec![])
}

// ───────────────────────── 收齐之后的 routed experts ─────────────────────────

/// 一个 EP rank 对收齐的全部 token 跑 fused MoE。quantized 是收齐的量化激活 [GatheredTokens, hidden]
/// （group_size 是它的量化组宽），activation_dtype 是量化前激活的 dtype（L1 config 的 input_dtype），
/// routing_inputs 是收齐的路由：FP8 是 router logits [GatheredTokens, experts]（kernel 里做路由），NVFP4 是
/// 预先选好的 top-k 权重和 ID，各 [GatheredTokens, top_k]（backend 是吃现成路由的 `*_routed_*`）。输出 [GatheredTokens, hidden]。
///
/// 和 [`fused_moe`](crate::unison::op::fused_moe) 同一个 L1 kind；不同在于输入是收齐的行、input_dtype 显式给出。
pub fn gathered_fused_moe(name: &str, quantized: Tensor, activation_dtype: DType, group_size: u32, routing_inputs: &[Tensor],
    weights: ExpertWeights, routing: &ExpertRouting, rank_by_load: u32) -> Tensor {
    let quantized_info = dsl::tensor_info(quantized);
    // 收齐的行里只有一部分真的路由（补齐的行 ID 为 −1）时，调用方用 `dsl::view_with_rows` 换成那个行数。
    let row_count_source = quantized_info.row_count_source();
    let hidden = quantized_info.last_fixed_dimension().clone();
    let gate_up_info = dsl::tensor_info(weights.gate_up);
    let down_info = dsl::tensor_info(weights.down);
    let [local_experts, double_intermediate, weight_hidden] = gate_up_info.shape.as_slice() else { panic!("{name}: gate_up 应为三维") };
    assert_eq!(weight_hidden.fixed(), &hidden, "{name}: gate_up 的 hidden 与输入不符");
    let intermediate = down_info.shape[2].fixed().clone();
    assert_eq!(double_intermediate.fixed().get(), 2 * intermediate.get(), "{name}: gate_up 宽度应为 2·intermediate");
    for &routing_input in routing_inputs {
        let routing_info = dsl::tensor_info(routing_input);
        assert_eq!(routing_info.row_count_source(), row_count_source, "{name}: 路由输入的行数与激活不同");
        let width = routing_info.last_fixed_dimension().get();
        assert!(width == routing.num_experts.get() || width == routing.top_k, "{name}: 路由输入宽度应为专家数（logits）或 top_k（预选）");
    }
    let op_description = GatheredFusedMoeOpDescription {
        config: Nvfp4FusedMoeKernelConfig {
            backends: Vec::new(),
            extra_token_points: routing.extra_token_points.clone(),
            gated_activation: routing.gated_activation.clone(),
            gpu_name: dsl::gpu_name(),
            hidden_size: hidden.clone(),
            intermediate_size: intermediate,
            num_experts: routing.num_experts.clone(),
            num_local_experts: local_experts.fixed().clone(),
            top_k: routing.top_k,
            input_dtype: activation_dtype,
            weight_format: gate_up_info.dtype,
            activation_format: None,
            group_size,
            routing_method: routing.method.clone(),
            n_group: routing.n_group,
            topk_group: routing.topk_group,
            routed_scaling_numerator: routing.scaling_numerator,
            routed_scaling_denominator: routing.scaling_denominator,
            expert_demand: routing.demand.clone(),
            folded_rank_position: rank_by_load,
        },
        row_count_source,
    };
    let output = NewOutput {
        name: format!("{name}.output"),
        shape: vec![Extent::BatchRows(row_count_source), Extent::Fixed(hidden)],
        dtype: activation_dtype,
    };
    let mut reads = vec![quantized];
    reads.extend_from_slice(routing_inputs);
    reads.extend(weights.operands());
    dsl::record_op_with_math(name, Box::new(op_description), routing.math(), reads, vec![output], vec![])[0]
}

struct GatheredFusedMoeOpDescription {
    config: Nvfp4FusedMoeKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for GatheredFusedMoeOpDescription {
    fn fold_key(&self) -> String {
        format!("nvfp4_fused_moe {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Nvfp4FusedMoeSpec>(call_name, config.compute_dtype())?;
        let kernel = Nvfp4FusedMoeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGatheredFusedMoeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGatheredFusedMoeOp {
    name: String,
    kernel: Nvfp4FusedMoeKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGatheredFusedMoeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, Nvfp4FusedMoeKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// See [`trtllm_moe_workspace`].
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        trtllm_moe_workspace(&self.kernel.config, query, query.batch.resolve_row_count(self.row_count_source))
    }
}

// ───────────────────────── NVFP4 dispatch 前的 top-k ─────────────────────────

/// vLLM 的 grouped top-k（`moe_runner.py`）：每 token 读 fp32 router logits 和 fp32 的 e_score_correction bias
/// （triton kernel 每个 token 读一遍 bias，按每 token 计），写 top_k 个 fp32 权重和 int32 ID。
/// 返回 (top-k 权重, top-k ID)，都是 [rows, top_k]；ID 借 Fp32 表示每个 4 字节（Sim 的 DType 没有 int32）。
pub fn grouped_topk_select(name: &str, router_logits: Tensor, score_bias: Tensor, routing: &ExpertRouting) -> (Tensor, Tensor) {
    let top_k = Dim::param("top_k", routing.top_k);
    let logits_info = dsl::tensor_info(router_logits);
    let bias_info = dsl::tensor_info(score_bias);
    assert_eq!(bias_info.shape.as_slice(), &[Extent::Fixed(logits_info.last_fixed_dimension().clone())], "{name}: bias 应为 [experts]");
    let logits_row_bytes = logits_info.last_fixed_dimension().clone() * logits_info.dtype.size_bytes();
    let bias_row_bytes = bias_info.shape[0].fixed().clone() * bias_info.dtype.size_bytes();
    let (weight_bytes, id_bytes) = (DType::Fp32.size_bytes(), 4);
    let op_description = GroupedTopkSelectOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: logits_row_bytes + bias_row_bytes,
            output_bytes_per_token: top_k.clone() * (weight_bytes + id_bytes),
        },
        row_count_source: logits_info.row_count_source(),
    };
    let shape = vec![logits_info.shape[0].clone(), Extent::Fixed(top_k)];
    let outputs = vec![
        NewOutput { name: format!("{name}.topk_weights"), shape: shape.clone(), dtype: DType::Fp32 },
        NewOutput { name: format!("{name}.topk_ids"), shape, dtype: DType::Fp32 },
    ];
    let selected = dsl::record_op_with_math(name, Box::new(op_description), OpMath::SelectExperts(routing.router_math()), vec![router_logits, score_bias], outputs, vec![]);
    (selected[0], selected[1])
}

struct GroupedTopkSelectOpDescription {
    config: ElementwiseKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for GroupedTopkSelectOpDescription {
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
    fn fold_key(&self) -> String {
        format!("elementwise {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["router_logits", "score_bias"], writes: &["topk_weights", "topk_ids"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, config.compute_dtype())?;
        let kernel = ElementwiseKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGroupedTopkSelectOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGroupedTopkSelectOp {
    name: String,
    kernel: ElementwiseKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGroupedTopkSelectOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, ElementwiseKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unison::dsl::program;

    #[program("combine")]
    fn combine() -> Vec<Tensor> {
        let row = vec![Extent::BatchRows(RowCountSource::GatheredTokens), Extent::Fixed(Dim::lit(64))];
        let partial = dsl::uninitialized_activation("partial", row, DType::Bf16, false);
        moe_ep_reduce_scatter("combine", &[partial; 2], RowCountSource::PaddedTokens, &ExpertParallelGroup::new(2, Fabric::Nvlink, 256))
    }

    /// The launch covers every rank's rows; each output holds only its own rank's.
    #[test]
    fn each_output_has_its_own_ranks_rows() {
        let rank = |rows: u32| IterationBatch { token_count: rows, padded_token_count: rows, ..IterationBatch::default() };
        let batch = IterationBatch::from_rank_batches(vec![rank(100), rank(30)]);
        dsl::record("NVIDIA H200", || {
            let rows: Vec<_> = combine().iter().map(|output| output.shape()[0].resolve(&batch)).collect();
            assert_eq!(rows, [Some(100), Some(30)]);
        });
    }
}
