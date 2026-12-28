//! routed experts → L1 `nvfp4_fused_moe`（一次发射完成路由、gate_up、激活、down、加权合并；FP8 block、NVFP4、MXFP4 共用），
//! 权重不量化时 → L1 `bf16_fused_moe`。

use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{Nvfp4FusedMoeKernel, Nvfp4FusedMoeKernelConfig, Nvfp4FusedMoeKernelInput};
use crate::timing::kernels::{Bf16FusedMoeKernel, Bf16FusedMoeKernelConfig, Bf16FusedMoeKernelInput, Bf16FusedMoeSpec, Nvfp4FusedMoeSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, NewOutput, Tensor};
use crate::unison::op::math::{FusedMoeMath, OpMath, RouterMath, RoutingRule};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};

/// 路由：模型给的 top-k 规则和部署给的专家负载分布。
///
/// 负载分布不是每迭代的真实路由，是 config 里的分布（`ExpertDemand`）；L1 按 token 数做固定种子采样。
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
    /// fused MoE 的专家激活，写法照 profiler 的 `gated_activation`（例如 SiTU 带 beta）；None 是 SwiGLU。
    pub gated_activation: Option<String>,
    /// 网格之外另测的行数（例如 CUDA graph 的捕获尺寸）。没有就留空。
    pub extra_token_points: Vec<u32>,
    /// 只写进录制，不影响计价。
    pub rule: RoutingRule,
    /// 专家 SwiGLU 的截断，同上。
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

/// 一个 rank 上的专家权重。gate_up: [local_experts, 2·intermediate, hidden]，down: [local_experts, hidden, intermediate]。
#[derive(Clone, Copy, Debug)]
pub struct ExpertWeights {
    pub gate_up: Tensor,
    pub down: Tensor,
    /// 路由在 kernel 里做时读的 e_score_correction_bias [num_experts] fp32。None：吃现成路由，或模型没有 / 还没声明它。
    pub score_bias: Option<Tensor>,
}

impl ExpertWeights {
    /// kernel 读的权重，按 gate_up、down、score_bias 的次序。
    pub(super) fn operands(&self) -> impl Iterator<Item = Tensor> {
        [self.gate_up, self.down].into_iter().chain(self.score_bias)
    }
}

/// 这个 rank 的 routed experts。hidden 是量化前的激活（决定 input_dtype），quantized 是量化后的输入
/// （group_size 是它的量化组宽；激活不量化、只有权重量化的 kernel 直接传 hidden），routing_input 是 router 的 logits，或预先选好的 top-k 专家
/// （backend 是吃现成路由的 `*_routed_*`）。
///
/// rank_by_load 是按负载排名的位置（0 = 最忙），不对应具体 GPU：路由只有分布，没有每迭代的真实值。
pub fn fused_moe(name: &str, hidden: Tensor, quantized: Tensor, group_size: u32, routing_input: Tensor,
    weights: ExpertWeights, routing: &ExpertRouting, rank_by_load: u32) -> Tensor {
    let hidden_info = dsl::tensor_info(hidden);
    let gate_up_info = dsl::tensor_info(weights.gate_up);
    let down_info = dsl::tensor_info(weights.down);
    let [local_experts, double_intermediate, weight_hidden] = gate_up_info.shape.as_slice() else { panic!("{name}: gate_up 应为三维") };
    assert_eq!(weight_hidden.fixed(), hidden_info.last_fixed_dimension(), "{name}: gate_up 的 hidden 与输入不符");
    let intermediate = down_info.shape[2].fixed().clone();
    assert_eq!(double_intermediate.fixed().get(), 2 * intermediate.get(), "{name}: gate_up 宽度应为 2·intermediate");
    let routing_width = routing_input.last_dim().get();
    assert!(routing_width == routing.num_experts.get() || routing_width == routing.top_k, "{name}: 路由输入宽度应为专家数（logits）或 top_k（预选）");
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
    /// 只影响操作数名。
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

/// 权重和激活都是 bf16 的 routed experts，其余同 [`fused_moe`]。
pub fn bf16_fused_moe(name: &str, hidden: Tensor, routing_input: Tensor, weights: ExpertWeights, routing: &ExpertRouting, rank_by_load: u32) -> Tensor {
    let hidden_info = dsl::tensor_info(hidden);
    let gate_up_info = dsl::tensor_info(weights.gate_up);
    let intermediate = dsl::tensor_info(weights.down).shape[2].fixed().clone();
    assert_eq!((gate_up_info.dtype, gate_up_info.shape[1].fixed().get()), (hidden_info.dtype, 2 * intermediate.get()), "{name}: gate_up 应与激活同 dtype，宽 2·intermediate");
    assert!(routing.gated_activation.is_none() && routing.extra_token_points.is_empty(), "{name}: 这个 kernel 只有 SwiGLU 和公共网格");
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
