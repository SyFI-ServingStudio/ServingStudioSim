//! FFN parts seen from one TP rank: the MLP (`Glm5NextMLP`, `glm5next/nvidia/model.py`) of the dense layers and the shared expert, and
//! what the programs' MoE sublayers have in common.

use engine::timing::bridge::DType;
use engine::timing::Dim;
use engine::unison::dsl::{self, AsyncStream, Tensor};
use crate::config::SHARED_EXPERTS_CONTENTION_TP;
use engine::op::math::BlockScaleLayout;
use engine::op::{self, ExpertRouting, GemmOutput};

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

/// Most tokens for which the shared expert overlaps the routed experts on the aux stream (vLLM `shared_experts.py`).
pub const SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: u32 = 256;
/// The shared expert's aux stream.
pub const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream::contended("shared_experts", &SHARED_EXPERTS_CONTENTION_TP);

/// Call name of the scale transpose before the FP8 fused MoE.
pub const SCALE_TRANSPOSE_CALL: &str = "moe.routed_scale_transpose";

/// Router bias [num_experts] fp32, added to the scores when experts are selected.
pub fn declare_score_bias(layer: usize, routing: &ExpertRouting) -> Tensor {
    dsl::parameter(&format!("layers.{layer}.moe.router.e_score_correction_bias"), vec![routing.num_experts.clone()], DType::Fp32)
}
