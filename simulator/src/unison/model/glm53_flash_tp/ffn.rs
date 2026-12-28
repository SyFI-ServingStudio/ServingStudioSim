//! FFN 子层：dense MLP（`worklet/glm53_mlp_local.rs`）和 MoE（router + 共享专家 + 按 EP rank 的 routed experts，
//! `worklet/glm53_moe_local.rs` 与 arch 里的 `MoeBlock`）的 DSL 版本，一个 TP rank 的视角。

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::dsl::{self, AsyncStream, Tensor};
use crate::unison::op::math::BlockScaleLayout;
use crate::unison::op::{self, ExpertRouting, ExpertWeights, GemmOutput};

/// 权重精度：决定激活要不要先量化、量化成什么。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightPrecision {
    Bf16,
    /// 128×128 block FP8。
    Fp8Block,
    /// NVFP4 W4A4。
    Nvfp4,
}

impl WeightPrecision {
    pub fn weight_dtype(self) -> DType {
        match self {
            WeightPrecision::Bf16 => DType::Bf16,
            WeightPrecision::Fp8Block => DType::Fp8E4m3,
            WeightPrecision::Nvfp4 => DType::Nvfp4E2m1,
        }
    }
}

/// gate‖up → SiLU·mul → down，gemm 前按精度量化激活。
pub struct MlpBlock {
    name_prefix: String,
    gate_up: Tensor,
    down: Tensor,
    intermediate: Dim,
    precision: WeightPrecision,
    swiglu_limit: Option<f64>,
}

impl MlpBlock {
    /// name_prefix 是 slot 路径前缀（"dense_ffn"、"moe.shared_expert"）；intermediate 是这个 rank 的宽度。
    pub fn new(layer: usize, name_prefix: &str, hidden: &Dim, intermediate: Dim, precision: WeightPrecision, swiglu_limit: Option<f64>) -> Self {
        let weight = |name: &str, shape: Vec<Dim>| {
            let weight = dsl::parameter(&format!("layers.{layer}.{name_prefix}.{name}.weight"), shape, precision.weight_dtype());
            if precision == WeightPrecision::Fp8Block {
                op::attach_packed_weight_scale(weight);
            }
            weight
        };
        MlpBlock {
            name_prefix: name_prefix.to_string(),
            gate_up: weight("gate_up", vec![2 * intermediate.clone(), hidden.clone()]),
            down: weight("down", vec![hidden.clone(), intermediate.clone()]),
            intermediate,
            precision,
            swiglu_limit,
        }
    }

    /// (gate_up, down)。
    pub fn weights(&self) -> [Tensor; 2] {
        [self.gate_up, self.down]
    }

    pub fn forward(&self, hidden: Tensor) -> Tensor {
        let name_prefix = &self.name_prefix;
        // vLLM 的 FP8 linear 要 packed ue8m0 scale；NVFP4 linear 要 swizzled e4m3 scale。
        let quantize = |suffix: &str, input: Tensor| match self.precision {
            WeightPrecision::Bf16 => input,
            WeightPrecision::Fp8Block => op::fp8_quant_with_scale_layout(&format!("{name_prefix}.{suffix}"), input, 128, "ue8m0_packed_int32", BlockScaleLayout::PackedUe8m0),
            WeightPrecision::Nvfp4 => op::nvfp4_quant(&format!("{name_prefix}.{suffix}"), input, 16, "swizzled_e4m3"),
        };
        let gate_up = op::gemm(&format!("{name_prefix}.gate_up"), quantize("gate_up_input_quant", hidden), self.gate_up.transposed(), GemmOutput::New);
        let activated = op::clamped_swiglu_by_bytes(&format!("{name_prefix}.act_and_mul"), gate_up, self.intermediate.clone(), self.swiglu_limit);
        op::gemm(&format!("{name_prefix}.down"), quantize("down_input_quant", activated), self.down.transposed(), GemmOutput::New)
    }
}

/// 专家权重 [专家, 输出, 输入]；FP8 的另带 block scale。
pub fn expert_weight(name: &str, shape: Vec<Dim>, precision: WeightPrecision) -> Tensor {
    let weight = dsl::parameter(name, shape, precision.weight_dtype());
    if precision == WeightPrecision::Fp8Block {
        op::attach_expert_weight_scale(weight);
    }
    weight
}

/// 一个 EP rank 的 routed experts：量化激活，然后一次 fused MoE。
pub struct RoutedExpertsBlock {
    name_prefix: String,
    weights: ExpertWeights,
    precision: WeightPrecision,
    rank_by_load: u32,
}

impl RoutedExpertsBlock {
    /// transpose_scale：见 [`MoeKernelPath::input_copy`]。
    fn forward(&self, hidden: Tensor, router_logits: Tensor, routing: &ExpertRouting, transpose_scale: bool) -> Tensor {
        let name_prefix = &self.name_prefix;
        // trtllm fused MoE 要 [groups, rows] 的 fp32 scale（FP8；计价查的是 row-major 那组行）或 linear e4m3 scale（NVFP4）。
        let (quantized, group_size) = match self.precision {
            WeightPrecision::Fp8Block => {
                let layout = if transpose_scale { BlockScaleLayout::RowsByGroups } else { BlockScaleLayout::GroupsByRows };
                let quantized = op::fp8_quant_with_scale_layout(&format!("{name_prefix}.input_quant"), hidden, 128, "ue8m0_row_major", layout);
                if transpose_scale {
                    op::transpose_block_scale(SCALE_TRANSPOSE_CALL, quantized, 128);
                }
                (quantized, 128)
            }
            WeightPrecision::Nvfp4 => (op::nvfp4_quant(&format!("{name_prefix}.input_quant"), hidden, 16, "linear_e4m3"), 16),
            WeightPrecision::Bf16 => panic!("GLM-5.3-Flash 的 routed experts 是 FP8 block 或 NVFP4"),
        };
        op::fused_moe(&format!("{name_prefix}.fused_moe"), hidden, quantized, group_size, router_logits, self.weights, routing, self.rank_by_load)
    }
}

/// 共享专家在 aux stream 上和 routed experts 重叠的 token 上限（vLLM `shared_experts.py`）。
pub const SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: u32 = 256;
/// 共享专家的 aux stream；overlap 照搬原 arch 的测量值。
pub const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream { name: "shared_experts", overlap: 0.9 };

/// 部署怎么跑 MoE 层的那几次小发射。`Default` 是对齐过的 vLLM TP4 capture（`presets/alignment/glm53_flash_fp8_b200_tp4_ep4`）。
#[derive(Clone, Copy, Debug)]
pub struct MoeKernelPath {
    /// router gate 每层只算一次。capture 用的 fork 算两次（一次给路由，一次给 fused MoE 的 logits；见它的 label_rules/gen_rules.py），
    /// 之后的版本（fork 提交 1768273c13）只算一次。
    pub router_gate_once: bool,
    /// FP8 的 fused MoE 之前把量化的 scale 转置一次（`moe.routed_scale_transpose`）：3f667d7eb 有，5629b2614 直接写成转置好的。NVFP4 没有这一步。
    pub input_copy: bool,
}

impl Default for MoeKernelPath {
    fn default() -> Self {
        MoeKernelPath { router_gate_once: false, input_copy: true }
    }
}

/// FP8 的 fused MoE 之前那次 scale 转置的调用名。
pub const SCALE_TRANSPOSE_CALL: &str = "moe.routed_scale_transpose";

pub struct MoeBlock {
    router: Tensor,
    shared_expert: MlpBlock,
    /// 每个 EP rank 一份，按负载排名（0 = 最忙）。
    routed_experts_per_rank: Vec<RoutedExpertsBlock>,
    routing: ExpertRouting,
    path: MoeKernelPath,
}

/// MoE 的切分：EP 开时每个 rank 拿 num_experts/ep 个完整专家；关时每个 rank 拿全部专家、intermediate/tp 宽。
pub struct MoePartition {
    pub ep_size: u32,
    pub local_expert_count: Dim,
    pub routed_intermediate_width: Dim,
    pub shared_intermediate_width: Dim,
}

/// 路由 bias [num_experts] fp32：选专家时加在分数上。
pub fn declare_score_bias(layer: usize, routing: &ExpertRouting) -> Tensor {
    dsl::parameter(&format!("layers.{layer}.moe.router.e_score_correction_bias"), vec![routing.num_experts.clone()], DType::Fp32)
}

impl MoeBlock {
    pub fn new(layer: usize, hidden: &Dim, partition: &MoePartition, routing: ExpertRouting, routed_precision: WeightPrecision, shared_precision: WeightPrecision,
        path: MoeKernelPath) -> Self {
        let score_bias = declare_score_bias(layer, &routing);
        let routed_experts_per_rank = (0..partition.ep_size)
            .map(|rank| {
                let name_prefix = format!("moe.routed_rank{rank}");
                RoutedExpertsBlock {
                    weights: ExpertWeights {
                        gate_up: expert_weight(&format!("layers.{layer}.{name_prefix}.gate_up.weight"),
                            vec![partition.local_expert_count.clone(), 2 * partition.routed_intermediate_width.clone(), hidden.clone()], routed_precision),
                        down: expert_weight(&format!("layers.{layer}.{name_prefix}.down.weight"),
                            vec![partition.local_expert_count.clone(), hidden.clone(), partition.routed_intermediate_width.clone()], routed_precision),
                        score_bias: Some(score_bias),
                    },
                    name_prefix,
                    precision: routed_precision,
                    rank_by_load: rank,
                }
            })
            .collect();
        MoeBlock {
            router: dsl::parameter(&format!("layers.{layer}.moe.router.weight"), vec![routing.num_experts.clone(), hidden.clone()], DType::Bf16),
            shared_expert: MlpBlock::new(layer, "moe.shared_expert", hidden, partition.shared_intermediate_width.clone(), shared_precision, routing.swiglu_limit),
            routed_experts_per_rank,
            routing,
            path,
        }
    }

    /// hidden: [PaddedTokens, hidden]。返回共享专家与 routed experts 的和（TP all-reduce 由调用方做）。
    pub fn forward(&self, hidden: Tensor) -> Tensor {
        // 只算一次 gate 的版本先发出共享专家再算 gate；算两次的版本先算 gate（给路由用），第二次在 fused MoE 之前。
        let gate = || op::router_gate("moe.router.gate", hidden, self.router);
        let first_logits = (!self.path.router_gate_once).then(gate);
        let routed_logits = || match first_logits {
            None => gate(),
            Some(logits) => {
                // 和第一次的值相同：结果只有一份有用。
                op::router_gate("moe.router.gate_recompute", hidden, self.router);
                logits
            }
        };

        // 每个 EP rank：批次不超过阈值时共享专家在 aux stream 上和 routed 重叠，否则两者串行。两种都铸 slot，不走的写零。
        let overlapped = BatchPredicate::row_count_at_most(RowCountSource::PaddedTokens, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD);
        let rank_outputs = dsl::per_rank(self.routed_experts_per_rank.len() as u32, |rank| {
            let routed_experts = |logits| self.routed_experts_per_rank[rank as usize].forward(hidden, logits, &self.routing, self.path.input_copy);
            let (concurrent_shared, concurrent_routed) = dsl::when(&overlapped, || {
                let (shared_done, shared) = dsl::start_async(SHARED_EXPERTS_STREAM, || self.shared_expert.forward(hidden));
                let routed = routed_experts(routed_logits());
                dsl::wait(shared_done);
                (shared, routed)
            });
            let (serial_shared, serial_routed) = dsl::when(&overlapped.negated(), || {
                if self.path.router_gate_once {
                    let logits = gate();
                    return (self.shared_expert.forward(hidden), routed_experts(logits));
                }
                let shared = self.shared_expert.forward(hidden);
                (shared, routed_experts(routed_logits()))
            });
            (dsl::select(&overlapped, concurrent_shared, serial_shared, "moe.shared_output"),
             dsl::select(&overlapped, concurrent_routed, serial_routed, "moe.routed_output"))
        });
        // rank 按负载排名，不对应具体 GPU；合并读这个 rank 的输出，取最忙的位置代表。
        let (shared_output, routed_output) = dsl::own_rank("moe.ranks", rank_outputs);
        op::add("moe.combine_glue", shared_output, routed_output)
    }
}
