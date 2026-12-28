//! Routed experts → L1 `nvfp4_fused_moe` (one launch for routing, gate_up, activation, down and the weighted merge; shared by FP8
//! block, NVFP4 and MXFP4), or L1 `bf16_fused_moe` when the weights are not quantized.

use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{Nvfp4FusedMoeKernel, Nvfp4FusedMoeKernelConfig, Nvfp4FusedMoeKernelInput};
use crate::timing::kernels::{Bf16FusedMoeKernel, Bf16FusedMoeKernelConfig, Bf16FusedMoeKernelInput, Bf16FusedMoeSpec, Nvfp4FusedMoeSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, NewOutput, Stash, Tensor};
use crate::unison::op::math::{FusedMoeMath, OpMath, RouterMath, RoutingRule};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};

/// Routing: the model's top-k rule and the deployment's expert load distribution.
///
/// The distribution is the config's (`ExpertDemand`), not each iteration's real routing; L1 samples it by token count with a fixed seed.
#[derive(Clone, Debug)]
pub struct ExpertRouting {
    pub num_experts: Dim,
    pub top_k: u32,
    pub n_group: u32,
    pub topk_group: u32,
    pub scaling_numerator: u32,
    pub scaling_denominator: u32,
    pub method: String,
    pub demand: ExpertDemand,
    /// The fused MoE's expert activation, spelled as the profiler's `gated_activation` (such as SiTU with beta); None is SwiGLU.
    pub gated_activation: Option<String>,
    /// Row counts measured in addition to the grid (such as CUDA graph capture sizes); empty if none.
    pub extra_token_points: Vec<u32>,
    /// Only written into the recording; does not affect the price.
    pub rule: RoutingRule,
    /// The clamp of the experts' SwiGLU, also only written into the recording.
    pub swiglu_limit: Option<f64>,
}

impl ExpertRouting {
    pub(super) fn router_math(&self) -> RouterMath {
        RouterMath {
            top_k: self.top_k,
            n_group: self.n_group,
            topk_group: self.topk_group,
            routed_scaling_factor: f64::from(self.scaling_numerator) / f64::from(self.scaling_denominator),
            rule: self.rule.clone(),
        }
    }

    pub(super) fn math(&self) -> OpMath {
        OpMath::FusedMoe(FusedMoeMath { router: self.router_math(), swiglu_limit: self.swiglu_limit })
    }
}

/// The two outputs an MoE block adds up.
#[derive(Clone, Copy, Debug, Stash)]
pub struct MoeOutputs {
    pub shared: Tensor,
    pub routed: Tensor,
}

/// The expert weights on one rank. gate_up: [local_experts, 2·intermediate, hidden], down: [local_experts, hidden, intermediate].
#[derive(Clone, Copy, Debug)]
pub struct ExpertWeights {
    pub gate_up: Tensor,
    pub down: Tensor,
    /// e_score_correction_bias [num_experts] fp32, read when the kernel does the routing. None: the kernel takes finished
    /// routing, or the model has no bias / does not declare it yet.
    pub score_bias: Option<Tensor>,
}

impl ExpertWeights {
    /// The weights the kernel reads, in the order gate_up, down, score_bias.
    pub(super) fn operands(&self) -> impl Iterator<Item = Tensor> {
        [self.gate_up, self.down].into_iter().chain(self.score_bias)
    }
}

/// This rank's routed experts. hidden is the activation before quantization and sets input_dtype. quantized is the quantized
/// input, with group width group_size (a kernel that quantizes only the weights gets hidden here). routing_input is the router's
/// logits, or an already selected top-k for the `*_routed_*` backends, which take finished routing.
///
/// rank_by_load is the position by load (0 = busiest), not a specific GPU: routing is only a distribution, without real values
/// per iteration.
pub fn fused_moe(name: &str, hidden: Tensor, quantized: Tensor, group_size: u32, routing_input: Tensor,
    weights: ExpertWeights, routing: &ExpertRouting, rank_by_load: u32) -> Tensor {
    let hidden_info = dsl::tensor_info(hidden);
    let gate_up_info = dsl::tensor_info(weights.gate_up);
    let down_info = dsl::tensor_info(weights.down);
    let [local_experts, double_intermediate, weight_hidden] = gate_up_info.shape.as_slice() else { panic!("{name}: gate_up must have three dimensions") };
    assert_eq!(weight_hidden.fixed(), hidden_info.last_fixed_dimension(), "{name}: gate_up's hidden differs from the input's");
    let intermediate = down_info.shape[2].fixed().clone();
    assert_eq!(double_intermediate.fixed().get(), 2 * intermediate.get(), "{name}: gate_up must be 2·intermediate wide");
    let routing_width = routing_input.last_dim().get();
    assert!(routing_width == routing.num_experts.get() || routing_width == routing.top_k, "{name}: the routing input must be as wide as the expert count (logits) or top_k (already selected)");
    let quantized_info = dsl::tensor_info(quantized);
    let op_description = FusedMoeOpDescription {
        config: Nvfp4FusedMoeKernelConfig {
            backends: Vec::new(),
            extra_token_points: routing.extra_token_points.clone(),
            gated_activation: routing.gated_activation.clone(),
            gpu_name: dsl::gpu_name(),
            hidden_size: hidden_info.last_fixed_dimension().clone(),
            intermediate_size: intermediate,
            num_experts: routing.num_experts.clone(),
            num_local_experts: local_experts.fixed().clone(),
            top_k: routing.top_k,
            input_dtype: hidden_info.dtype,
            weight_format: gate_up_info.dtype,
            activation_format: (quantized_info.dtype == hidden_info.dtype).then_some(hidden_info.dtype),
            group_size,
            routing_method: routing.method.clone(),
            n_group: routing.n_group,
            topk_group: routing.topk_group,
            routed_scaling_numerator: routing.scaling_numerator,
            routed_scaling_denominator: routing.scaling_denominator,
            expert_demand: routing.demand.clone(),
            folded_rank_position: rank_by_load,
        },
        row_count_source: quantized_info.row_count_source(),
        has_score_bias: weights.score_bias.is_some(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: hidden_info.shape.clone(), dtype: hidden_info.dtype };
    let reads = [quantized, routing_input].into_iter().chain(weights.operands()).collect();
    dsl::record_op_with_math(name, Box::new(op_description), routing.math(), reads, vec![output], vec![])[0]
}

struct FusedMoeOpDescription {
    config: Nvfp4FusedMoeKernelConfig,
    row_count_source: RowCountSource,
    /// Only affects operand names.
    has_score_bias: bool,
}

impl OpDescription for FusedMoeOpDescription {
    fn fold_key(&self) -> String {
        format!("nvfp4_fused_moe {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        let reads: &[&str] = if self.has_score_bias { &["quantized", "router_logits", "gate_up", "down", "score_bias"] } else { &["quantized", "router_logits", "gate_up", "down"] };
        OperandNames { reads, writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Nvfp4FusedMoeSpec>(call_name, config.compute_dtype())?;
        let kernel = Nvfp4FusedMoeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFusedMoeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

/// The tensors one launch of FlashInfer's FP8 fused MoE allocates (`trtllm_fused_moe_kernel_launcher.cu`,
/// `Fp8BlockScaleLauncher`; `fused_moe/runner.h` for the padded row counts), each from a 256-byte boundary on. Its rows are
/// padded to whole tiles per expert, so without the tile the size is unknown.
///
/// A buffer given as `workspace_buffer=` that is too small is not an error: the engine silently allocates its own. Measured with
/// 1 MiB less than this at 512 rows (Slurm job 33484, FlashInfer 0.7.3): it allocated again, with the same output.
pub(super) fn trtllm_moe_workspace(config: &Nvfp4FusedMoeKernelConfig, query: &WorkspaceQuery, tokens: u32) -> Option<Vec<Workspace>> {
    if query.backend != "flashinfer_trtllm_fp8_block_sm100" {
        return None;
    }
    let tile = u64::from(query.params.moe_tile_tokens?);
    let [hidden, intermediate, experts] = [&config.hidden_size, &config.intermediate_size, &config.num_experts].map(|dim| u64::from(dim.get()));
    let expanded = u64::from(tokens) * u64::from(config.top_k);
    let filled_experts = experts.min(expanded);
    let tiles = filled_experts + (expanded - filled_experts) / tile;
    let padded = tiles * tile;
    // Each GEMM's output holds at least 128 KiB.
    let rows_of = |width: u64, bits: u64| padded.max((128 * 1024 * 8_u64).div_ceil(width * bits));
    let (gate_up_rows, down_rows) = (rows_of(intermediate, 8), rows_of(hidden, 16));
    let tensors = [
        experts * 4,                               // num_tokens_per_expert
        4,                                         // total_num_padded_tokens
        expanded * 4,                              // expanded_idx_to_permuted_idx
        (padded + 1) * 4,                          // permuted_idx_to_token_idx
        expanded * 4,                              // expert_indexes
        (2 * experts).max(512) * 4,                // expert_count_histogram
        tiles * 4,                                 // cta_idx_xy_to_batch_idx
        tiles * 4,                                 // cta_idx_xy_to_mn_limit
        4,                                         // num_non_exiting_ctas
        expanded * 2,                              // expert_weights
        gate_up_rows * 2 * intermediate,           // gemm1_output
        2 * intermediate / 128 * padded * 4,       // gemm1_output_scale
        gate_up_rows * intermediate,               // activation_output
        intermediate / 128 * gate_up_rows * 4,     // activation_output_scale
        down_rows * hidden * 2,                    // gemm2_output
    ];
    let bytes = tensors.into_iter().fold(0_u64, |used, tensor| used.next_multiple_of(256) + tensor);
    Some(vec![Workspace::during_launch("trtllm_moe", bytes)])
}

struct BuiltFusedMoeOp {
    name: String,
    kernel: Nvfp4FusedMoeKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltFusedMoeOp {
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

/// Routed experts with bf16 weights and activations; otherwise as [`fused_moe`].
pub fn bf16_fused_moe(name: &str, hidden: Tensor, routing_input: Tensor, weights: ExpertWeights, routing: &ExpertRouting, rank_by_load: u32) -> Tensor {
    let hidden_info = dsl::tensor_info(hidden);
    let gate_up_info = dsl::tensor_info(weights.gate_up);
    let intermediate = dsl::tensor_info(weights.down).shape[2].fixed().clone();
    assert_eq!((gate_up_info.dtype, gate_up_info.shape[1].fixed().get()), (hidden_info.dtype, 2 * intermediate.get()), "{name}: gate_up must have the activation's dtype and be 2·intermediate wide");
    assert!(routing.gated_activation.is_none() && routing.extra_token_points.is_empty(), "{name}: this kernel only has SwiGLU and the common grid");
    let op_description = Bf16FusedMoeOpDescription {
        config: Bf16FusedMoeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: hidden_info.last_fixed_dimension().clone(),
            intermediate_size: intermediate,
            num_experts: routing.num_experts.clone(),
            num_local_experts: gate_up_info.shape[0].fixed().clone(),
            top_k: routing.top_k,
            dtype: hidden_info.dtype,
            routing_method: routing.method.clone(),
            n_group: routing.n_group,
            topk_group: routing.topk_group,
            routed_scaling_numerator: routing.scaling_numerator,
            routed_scaling_denominator: routing.scaling_denominator,
            expert_demand: routing.demand.clone(),
            folded_rank_position: rank_by_load,
        },
        row_count_source: hidden_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: hidden_info.shape.clone(), dtype: hidden_info.dtype };
    let reads = [hidden, routing_input].into_iter().chain(weights.operands()).collect();
    dsl::record_op_with_math(name, Box::new(op_description), routing.math(), reads, vec![output], vec![])[0]
}

struct Bf16FusedMoeOpDescription {
    config: Bf16FusedMoeKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for Bf16FusedMoeOpDescription {
    fn fold_key(&self) -> String {
        format!("bf16_fused_moe {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Bf16FusedMoeSpec>(call_name, config.compute_dtype())?;
        let kernel = Bf16FusedMoeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltBf16FusedMoeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltBf16FusedMoeOp {
    name: String,
    kernel: Bf16FusedMoeKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltBf16FusedMoeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, Bf16FusedMoeKernelInput { num_tokens: rows }, active, evaluator);
    }
}
