//! The MoE sublayer seen from one TP rank: the router, the shared expert and the routed experts of each EP rank.

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, Tensor};
use language::math::BlockScaleLayout;
use op::{self, ExpertRouting, ExpertWeights, MoeOutputs};

use crate::layers::ffn::{declare_score_bias, expert_weight, MlpBlock, WeightPrecision, SCALE_TRANSPOSE_CALL, SHARED_EXPERTS_STREAM, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD};

/// One EP rank's routed experts: quantize the activations, then one fused MoE.
pub struct RoutedExpertsBlock {
    name_prefix: String,
    weights: ExpertWeights,
    precision: WeightPrecision,
    rank_by_load: u32,
}

impl RoutedExpertsBlock {
    /// Runs the graph's padded rows: with one DP rank the kernel selects the experts itself, in the captured fork (3f667d7) and in vLLM
    /// 0.36.0 alike.
    ///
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
            WeightPrecision::Bf16 => panic!("GLM-5.3-Flash's routed experts are FP8 block or NVFP4"),
        };
        op::fused_moe(&format!("{name_prefix}.fused_moe"), hidden, quantized, group_size, router_logits, self.weights, routing, self.rank_by_load)
    }
}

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
            dsl::if_else(&overlapped, "moe", || {
                let (shared_done, shared) = dsl::start_async(SHARED_EXPERTS_STREAM, || self.shared_expert.forward(hidden));
                let routed = routed_experts(routed_logits());
                dsl::wait(shared_done);
                MoeOutputs { shared, routed }
            }, || {
                if self.path.router_gate_once {
                    let logits = gate();
                    return MoeOutputs { shared: self.shared_expert.forward(hidden), routed: routed_experts(logits) };
                }
                let shared = self.shared_expert.forward(hidden);
                MoeOutputs { shared, routed: routed_experts(routed_logits()) }
            })
        });
        // Ranks are ordered by load, not tied to a GPU; the merge reads this rank's output, represented by the busiest position.
        let MoeOutputs { shared, routed } = dsl::own_rank("moe.ranks", rank_outputs);
        op::add("moe.combine_glue", shared, routed)
    }
}
