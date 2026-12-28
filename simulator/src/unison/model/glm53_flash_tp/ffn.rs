//! FFN sublayers seen from one TP rank: the dense MLP (`Glm5NextMLP`, `glm5next/nvidia/model.py`), and the MoE with its router, shared
//! expert and the routed experts of each EP rank.

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::dsl::{self, AsyncStream, Tensor};
use crate::unison::op::math::BlockScaleLayout;
use crate::unison::op::{self, ExpertRouting, ExpertWeights, GemmOutput};

/// Weight precision: decides whether and how the activations are quantized first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightPrecision {
    Bf16,
    /// 128×128 block FP8.
    Fp8Block,
    /// NVFP4 W4A4.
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

/// gate‖up → SiLU·mul → down, with the activations quantized for the precision before each gemm.
pub struct MlpBlock {
    name_prefix: String,
    gate_up: Tensor,
    down: Tensor,
    intermediate: Dim,
    precision: WeightPrecision,
    swiglu_limit: Option<f64>,
}

impl MlpBlock {
    /// name_prefix starts the slot paths ("dense_ffn", "moe.shared_expert"); intermediate is this rank's width.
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

    /// (gate_up, down).
    pub fn weights(&self) -> [Tensor; 2] {
        [self.gate_up, self.down]
    }

    pub fn forward(&self, hidden: Tensor) -> Tensor {
        let name_prefix = &self.name_prefix;
        // vLLM's FP8 linear takes packed ue8m0 scales, its NVFP4 linear swizzled e4m3 scales.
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

/// Expert weights [experts, output, input]; FP8 ones also have block scales.
pub fn expert_weight(name: &str, shape: Vec<Dim>, precision: WeightPrecision) -> Tensor {
    let weight = dsl::parameter(name, shape, precision.weight_dtype());
    if precision == WeightPrecision::Fp8Block {
        op::attach_expert_weight_scale(weight);
    }
    weight
}

/// One EP rank's routed experts: quantize the activations, then one fused MoE.
pub struct RoutedExpertsBlock {
    name_prefix: String,
    weights: ExpertWeights,
    precision: WeightPrecision,
    rank_by_load: u32,
}

impl RoutedExpertsBlock {
    /// transpose_scale: see [`MoeKernelPath::input_copy`].
    fn forward(&self, hidden: Tensor, router_logits: Tensor, routing: &ExpertRouting, transpose_scale: bool) -> Tensor {
        let name_prefix = &self.name_prefix;
        // The trtllm fused MoE takes [groups, rows] fp32 scales (FP8; priced from the row-major rows) or linear e4m3 scales (NVFP4).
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

/// Most tokens for which the shared expert overlaps the routed experts on the aux stream (vLLM `shared_experts.py`).
pub const SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: u32 = 256;
/// The shared expert's aux stream. Overlap: measured decode union / isolated max 1.091 (20260924_0, bs 32) and 1.129 (20260925_0, bs
/// 1-24) → 1/0.9.
pub const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream { name: "shared_experts", overlap: 0.9 };

/// How the deployment runs the MoE layer's small launches. `Default` is the aligned vLLM TP4 capture
/// (`presets/alignment/glm53_flash_fp8_b200_tp4_ep4`).
#[derive(Clone, Copy, Debug)]
pub struct MoeKernelPath {
    /// Compute the router gate once per layer. The captured fork computes it twice (for routing, and for the fused MoE's logits; see its
    /// label_rules/gen_rules.py); later versions (fork commit 1768273c13) compute it once.
    pub router_gate_once: bool,
    /// Transpose the quantization scales once before the FP8 fused MoE (`moe.routed_scale_transpose`): 3f667d7eb does, 5629b2614 writes
    /// them transposed. NVFP4 has no such step.
    pub input_copy: bool,
}

impl Default for MoeKernelPath {
    fn default() -> Self {
        MoeKernelPath { router_gate_once: false, input_copy: true }
    }
}

/// Call name of the scale transpose before the FP8 fused MoE.
pub const SCALE_TRANSPOSE_CALL: &str = "moe.routed_scale_transpose";

pub struct MoeBlock {
    router: Tensor,
    shared_expert: MlpBlock,
    /// One per EP rank, ranked by load (0 = busiest).
    routed_experts_per_rank: Vec<RoutedExpertsBlock>,
    routing: ExpertRouting,
    path: MoeKernelPath,
}

/// The MoE's split: with EP each rank has num_experts/ep whole experts; without it, all experts at width intermediate/tp.
pub struct MoePartition {
    pub ep_size: u32,
    pub local_expert_count: Dim,
    pub routed_intermediate_width: Dim,
    pub shared_intermediate_width: Dim,
}

/// Router bias [num_experts] fp32, added to the scores when experts are selected.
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

    /// hidden: [PaddedTokens, hidden]. Returns shared expert + routed experts (the caller does the TP all-reduce).
    pub fn forward(&self, hidden: Tensor) -> Tensor {
        // One gate: the shared expert starts before it. Two: the first gate (for routing) comes first, the second right before the fused
        // MoE.
        let gate = || op::router_gate("moe.router.gate", hidden, self.router);
        let first_logits = (!self.path.router_gate_once).then(gate);
        let routed_logits = || match first_logits {
            None => gate(),
            Some(logits) => {
                // Same values as the first time: only one result is used.
                op::router_gate("moe.router.gate_recompute", hidden, self.router);
                logits
            }
        };

        // Per EP rank: up to the threshold the shared expert overlaps the routed experts on the aux stream, beyond it they run in series.
        // Both have slots; the path not taken writes zero.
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
        // Ranks are ordered by load, not tied to a GPU; the merge reads this rank's output, represented by the busiest position.
        let (shared_output, routed_output) = dsl::own_rank("moe.ranks", rank_outputs);
        op::add("moe.combine_glue", shared_output, routed_output)
    }
}
