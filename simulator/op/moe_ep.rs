//! The cross-rank part of DP attention + EP MoE: dispatch → L1 `moe_ep_all_gather` (FP8) or `moe_ep_quantized_all_gather`
//! (NVFP4); combine → L1 `moe_ep_reduce_scatter`; one EP rank's routed experts on the gathered tokens → L1 `nvfp4_fused_moe`;
//! each DP rank's grouped top-k before an NVFP4 dispatch → L1 `elementwise`.
//!
//! This is vLLM's `allgather_reducescatter` backend (`prepare_finalize/naive_dp_ep.py`): each DP rank quantizes its own tokens; all_gatherv
//! brings all ranks' activations (with router logits for FP8, with the selected top-k for NVFP4) to every rank; each EP rank runs the fused
//! MoE on all gathered tokens; reduce_scatterv sums the bf16 outputs and returns them by rank.
//!
//! Communication is priced by each rank's token count (ragged): the Input is every rank's row count in `IterationBatch::rank_batches`,
//! so call these signatures outside `dsl::per_rank_with_local_batch` (they are evaluated on the whole iteration's batch).

use common::Fabric;
use kernel::bridge::DType;
use kernel::kernels::{MoeGroupedTopkKernelConfig, MoeGroupedTopkKernelInput, MoeGroupedTopkSpec};
use kernel::kernels::{
    ElementwiseKernelConfig, ElementwiseKernelInput, MoeEpAllGatherKernelConfig,
    MoeEpCollectiveKernelInput, MoeEpQuantizedAllGatherKernelConfig,
    MoeEpReduceScatterKernelConfig, selects_experts_itself, Nvfp4FusedMoeKernelConfig, Nvfp4FusedMoeKernelInput,
};
use kernel::kernels::{ElementwiseSpec, MoeEpAllGatherSpec, MoeEpQuantizedAllGatherSpec, Nvfp4FusedMoeSpec};
use kernel::kernels::Nvfp4FusedMoeKernel;
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::tensor_parallel::{RowReduceScatterOpDescription, RowsPerRank};
use language::math::OpMath;
use crate::quant::record_scale;
use crate::moe::trtllm_moe_workspace;
use crate::{sum_launches, BuiltOp, ExpertRouting, ExpertWeights, OpDescription, OpLaunches, OperandNames, SingleKernelOp};
use language::workspace::{Workspace, WorkspaceQuery};

/// Ranks that hold different rows (EP's DP ranks, or TP ranks that split the residual stream by row): rank count, fabric, and the
/// upper bound of the profile's token grid (summed over ranks). Set by the deployment.
#[derive(Clone, Debug)]
pub struct ExpertParallelGroup {
    pub rank_count: u32,
    pub fabric: Fabric,
    pub max_total_tokens: u32,
    /// Total row counts measured in addition to the grid (such as the total for each CUDA graph capture size), split evenly over
    /// ranks; empty if none.
    pub extra_total_tokens: Vec<u32>,
    /// The most rows one rank can have in a launch; above it there are several launches, each rank's rows split evenly over them (see
    /// [`RowsPerRank`](crate::RowsPerRank)). None does not split. Only ops that send and receive by row read it.
    pub max_rank_tokens_per_launch: Option<u32>,
}

impl ExpertParallelGroup {
    /// Only the standard grid, with one launch per communication.
    pub fn new(rank_count: u32, fabric: Fabric, max_total_tokens: u32) -> Self {
        ExpertParallelGroup { rank_count, fabric, max_total_tokens, extra_total_tokens: Vec::new(), max_rank_tokens_per_launch: None }
    }
}

/// All ranks' row counts must be the same symbol (one tensor per rank, with equal shapes).
fn rank_rows(name: &str, per_rank: &[Tensor], group: &ExpertParallelGroup) -> RowCountSource {
    assert_eq!(per_rank.len(), group.rank_count as usize, "{name}: pass one tensor per DP rank");
    let row_count_source = dsl::tensor_info(per_rank[0]).row_count_source();
    for &value in per_rank {
        assert_eq!(dsl::tensor_info(value).shape, dsl::tensor_info(per_rank[0]).shape, "{name}: the ranks' tensors have different shapes");
    }
    row_count_source
}

fn per_rank_tokens(batch: &IterationBatch, row_count_source: RowCountSource) -> MoeEpCollectiveKernelInput {
    assert!(!batch.rank_batches.is_empty(), "EP communication must be evaluated in an iteration that has every rank's batch");
    MoeEpCollectiveKernelInput {
        per_rank_tokens: batch.rank_batches.iter().map(|rank_batch| rank_batch.resolve_row_count(row_count_source)).collect(),
    }
}

/// A gathered tensor: [GatheredTokens, width].
fn gathered_output(name: String, like: Tensor) -> NewOutput {
    let like_info = dsl::tensor_info(like);
    let mut shape = like_info.shape.clone();
    shape[0] = Extent::BatchRows(RowCountSource::GatheredTokens);
    NewOutput { name, shape, dtype: like_info.dtype }
}

// ───────────────────────── Dispatch: FP8 ─────────────────────────

/// FP8 dispatch: brings every rank's FP8 activations [rows, hidden] (one fp32 scale per 128 elements, counted by the L1 kind) and
/// fp32 router logits [rows, experts] to every rank. Returns (gathered activations, gathered logits), both [GatheredTokens, …].
pub fn moe_ep_all_gather(name: &str, activations: &[Tensor], router_logits: &[Tensor], group: &ExpertParallelGroup) -> (Tensor, Tensor) {
    let row_count_source = rank_rows(name, activations, group);
    assert_eq!(rank_rows(name, router_logits, group), row_count_source, "{name}: activations and logits have different row counts");
    let (activation_info, logits_info) = (dsl::tensor_info(activations[0]), dsl::tensor_info(router_logits[0]));
    let op_description = MoeEpAllGather {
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

#[derive(Clone, Debug)]
struct MoeEpAllGather {
    config: MoeEpAllGatherKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MoeEpAllGather {
    type Spec = MoeEpAllGatherSpec;

    fn config(&self) -> &MoeEpAllGatherKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeEpCollectiveKernelInput {
        per_rank_tokens(batch, self.row_count_source)
    }
}

// ───────────────────────── Dispatch: NVFP4 ─────────────────────────

/// NVFP4 dispatch: brings every rank's packed NVFP4 activations [rows, hidden] (E4M3 group scales are counted by the L1 kind) and selected
/// top-k weights and IDs [rows, top_k] to every rank. Returns (gathered activations, gathered top-k weights, gathered top-k IDs).
pub fn moe_ep_quantized_all_gather(name: &str, activations: &[Tensor], topk_weights: &[Tensor], topk_ids: &[Tensor],
    group: &ExpertParallelGroup) -> (Tensor, Tensor, Tensor) {
    let row_count_source = rank_rows(name, activations, group);
    assert_eq!(rank_rows(name, topk_weights, group), row_count_source, "{name}: activations and top-k weights have different row counts");
    assert_eq!(rank_rows(name, topk_ids, group), row_count_source, "{name}: activations and top-k IDs have different row counts");
    let activation_info = dsl::tensor_info(activations[0]);
    let top_k = dsl::tensor_info(topk_weights[0]).last_fixed_dimension().clone();
    assert_eq!(dsl::tensor_info(topk_ids[0]).last_fixed_dimension(), &top_k, "{name}: top-k weights and IDs have different widths");
    let op_description = MoeEpQuantizedAllGather {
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
    record_scale(gathered[0], 16, "linear_e4m3");
    (gathered[0], gathered[1], gathered[2])
}

#[derive(Clone, Debug)]
struct MoeEpQuantizedAllGather {
    config: MoeEpQuantizedAllGatherKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MoeEpQuantizedAllGather {
    type Spec = MoeEpQuantizedAllGatherSpec;

    fn config(&self) -> &MoeEpQuantizedAllGatherKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeEpCollectiveKernelInput {
        per_rank_tokens(batch, self.row_count_source)
    }
}

// ───────────────────────── combine ─────────────────────────

/// Combine: sums the EP ranks' partial outputs on the gathered tokens [GatheredTokens, hidden] and splits them back by DP rank.
/// Returns each DP rank's output [rank_row_count_source, hidden] (the ranks' row count symbol before dispatch, resolved on each rank's
/// own batch). The same launch as [`row_reduce_scatter`](crate::row_reduce_scatter), which returns only one rank's rows.
pub fn moe_ep_reduce_scatter(name: &str, partial_outputs: &[Tensor], rank_row_count_source: RowCountSource, group: &ExpertParallelGroup) -> Vec<Tensor> {
    let partial_info = dsl::tensor_info(partial_outputs[0]);
    assert_eq!(partial_info.row_count_source(), RowCountSource::GatheredTokens, "{name}: the partial outputs must have the gathered rows");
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

// ───────────────────────── Routed experts on the gathered tokens ─────────────────────────

/// One EP rank's fused MoE on all gathered tokens. quantized is the gathered quantized activation [GatheredTokens, hidden] with group
/// width group_size; activation_dtype is the dtype before quantization (the L1 config's input_dtype). routing_inputs is the gathered
/// routing: router logits [GatheredTokens, experts] for FP8 (the kernel routes), or the selected top-k weights and IDs, each
/// [GatheredTokens, top_k], for NVFP4 (the `*_routed_*` backends, which take finished routing). Output [GatheredTokens, hidden].
///
/// routed_rows: the rows whose ids name experts, on the batch the call runs on; a CUDA graph's padding rows and an idle rank's dummy rows
/// have id -1. The backend decides whether the kernel runs these or all gathered rows
/// ([`selects_experts_itself`]): only a kernel that is given the ids can skip a row.
///
/// max_rows_per_launch is the engine's rule: more rows run as several launches one after another, each of that many rows and the last
/// of the rest; None when the engine always launches once.
///
/// The same L1 kind as [`fused_moe`](crate::fused_moe), but on gathered rows and with an explicit input_dtype.
#[allow(clippy::too_many_arguments)]
pub fn gathered_fused_moe(name: &str, quantized: Tensor, activation_dtype: DType, group_size: u32, routing_inputs: &[Tensor],
    weights: ExpertWeights, routing: &ExpertRouting, routed_rows: RowCountSource, rank_by_load: u32, max_rows_per_launch: Option<u32>) -> Tensor {
    let quantized_info = dsl::tensor_info(quantized);
    let row_count_source = quantized_info.row_count_source();
    let hidden = quantized_info.last_fixed_dimension().clone();
    let gate_up_info = dsl::tensor_info(weights.gate_up);
    let down_info = dsl::tensor_info(weights.down);
    let [local_experts, double_intermediate, weight_hidden] = gate_up_info.shape.as_slice() else { panic!("{name}: gate_up must have three dimensions") };
    assert_eq!(weight_hidden.fixed(), &hidden, "{name}: gate_up's hidden differs from the input's");
    let intermediate = down_info.shape[2].fixed().clone();
    assert_eq!(double_intermediate.fixed().get(), 2 * intermediate.get(), "{name}: gate_up must be 2·intermediate wide");
    for &routing_input in routing_inputs {
        let routing_info = dsl::tensor_info(routing_input);
        assert_eq!(routing_info.row_count_source(), row_count_source, "{name}: the routing input's row count differs from the activation's");
        let width = routing_info.last_fixed_dimension().get();
        assert!(width == routing.num_experts.get() || width == routing.top_k, "{name}: the routing input must be as wide as the expert count (logits) or top_k (already selected)");
    }
    let op_description = GatheredFusedMoe {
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
        routed_rows,
        max_rows_per_launch,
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

struct GatheredFusedMoe {
    config: Nvfp4FusedMoeKernelConfig,
    row_count_source: RowCountSource,
    routed_rows: RowCountSource,
    max_rows_per_launch: Option<u32>,
}

impl OpDescription for GatheredFusedMoe {
    fn fold_key(&self) -> String {
        format!("gathered_fused_moe {:?} row_count_source={:?} routed_rows={:?} per_launch={:?}", self.config, self.row_count_source, self.routed_rows, self.max_rows_per_launch)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Nvfp4FusedMoeSpec>(call_name, config.compute_dtype())?;
        let row_count_source = match selects_experts_itself(&config.backends) {
            Some(true) => self.row_count_source,
            Some(false) => self.routed_rows,
            None => return Err(BuildError::InvalidProgram { program: name, reason: format!("{:?} mixes backends that select the experts with backends that are given them: they run different rows", config.backends) }),
        };
        let kernel = Nvfp4FusedMoeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGatheredFusedMoe { name, kernel, row_count_source, max_rows_per_launch: self.max_rows_per_launch }))
    }
}

struct BuiltGatheredFusedMoe {
    name: String,
    kernel: Nvfp4FusedMoeKernel,
    row_count_source: RowCountSource,
    max_rows_per_launch: Option<u32>,
}

impl BuiltGatheredFusedMoe {
    fn launches(&self, batch: &IterationBatch) -> impl Iterator<Item = Nvfp4FusedMoeKernelInput> {
        let rows = batch.resolve_row_count(self.row_count_source);
        let limit = self.max_rows_per_launch.unwrap_or(rows).max(1);
        (0..rows.div_ceil(limit).max(1)).map(move |index| Nvfp4FusedMoeKernelInput { num_tokens: limit.min(rows - index * limit) })
    }
}

impl BuiltOp for BuiltGatheredFusedMoe {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    /// The Input records the rows before splitting.
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let metrics = if active { sum_launches(&self.kernel, self.launches(batch)) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || Nvfp4FusedMoeKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }.into());
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch)))
    }
    /// See [`trtllm_moe_workspace`].
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        let largest = self.launches(query.batch).next().expect("at least one launch");
        trtllm_moe_workspace(&self.kernel.config, query, largest.num_tokens)
    }
}

// ───────────────────────── Top-k before NVFP4 dispatch ─────────────────────────

/// vLLM's grouped top-k (`moe_runner.py`), priced by its bytes; [`sigmoid_topk_select`] prices the same step from measured rows. Per token it reads fp32 router logits and the fp32 e_score_correction bias (the triton
/// kernel reads the bias once per token, so it is counted per token) and writes top_k fp32 weights and int32 IDs. Returns (top-k
/// weights, top-k IDs), both [rows, top_k]; IDs are held as Fp32 for their 4 bytes (the Sim's DType has no int32).
pub fn grouped_topk_select(name: &str, router_logits: Tensor, score_bias: Tensor, routing: &ExpertRouting) -> (Tensor, Tensor) {
    let top_k = Dim::param("top_k", routing.top_k);
    let logits_info = dsl::tensor_info(router_logits);
    let bias_info = dsl::tensor_info(score_bias);
    assert_eq!(bias_info.shape.as_slice(), &[Extent::Fixed(logits_info.last_fixed_dimension().clone())], "{name}: bias must be [experts]");
    let logits_row_bytes = logits_info.last_fixed_dimension().clone() * logits_info.dtype.size_bytes();
    let bias_row_bytes = bias_info.shape[0].fixed().clone() * bias_info.dtype.size_bytes();
    let (weight_bytes, id_bytes) = (DType::Fp32.size_bytes(), 4);
    let op_description = GroupedTopkSelect {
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

#[derive(Clone, Debug)]
struct GroupedTopkSelect {
    config: ElementwiseKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GroupedTopkSelect {
    type Spec = ElementwiseSpec;

    fn config(&self) -> &ElementwiseKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> ElementwiseKernelInput {
        ElementwiseKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["router_logits", "score_bias"], writes: &["topk_weights", "topk_ids"] }
    }
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
}

/// The step of [`grouped_topk_select`], router selection by sigmoid score plus bias, in one launch → L1 `moe_grouped_topk`: router_logits [rows, experts] fp32, score_bias
/// [experts]. Returns (weights, ids), both [rows, top_k]; the ids are held as Fp32 for their 4 bytes.
pub fn sigmoid_topk_select(name: &str, router_logits: Tensor, score_bias: Tensor, routing: &ExpertRouting) -> (Tensor, Tensor) {
    let top_k = Dim::param("top_k", routing.top_k);
    let logits_info = dsl::tensor_info(router_logits);
    assert_eq!(dsl::tensor_info(score_bias).shape.as_slice(), &[Extent::Fixed(logits_info.last_fixed_dimension().clone())], "{name}: bias must be [experts]");
    let op_description = SigmoidTopkSelect {
        config: MoeGroupedTopkKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_experts: logits_info.last_fixed_dimension().clone(),
            top_k: top_k.clone(),
            dtype: logits_info.dtype,
        },
        row_count_source: logits_info.row_count_source(),
    };
    let output = |part: &str| NewOutput { name: format!("{name}.{part}"), shape: vec![logits_info.shape[0].clone(), Extent::Fixed(top_k.clone())], dtype: DType::Fp32 };
    let selected = dsl::record_op_with_math(name, Box::new(op_description), OpMath::SelectExperts(routing.router_math()), vec![router_logits, score_bias],
        vec![output("topk_weights"), output("topk_ids")], vec![]);
    (selected[0], selected[1])
}

#[derive(Clone, Debug)]
struct SigmoidTopkSelect {
    config: MoeGroupedTopkKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for SigmoidTopkSelect {
    type Spec = MoeGroupedTopkSpec;

    fn config(&self) -> &MoeGroupedTopkKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeGroupedTopkKernelInput {
        MoeGroupedTopkKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["router_logits", "score_bias"], writes: &["topk_weights", "topk_ids"] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use language::dsl::program;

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
