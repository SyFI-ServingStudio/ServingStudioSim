//! MoE block: a router and routed experts, plus a bf16 shared expert with a sigmoid gate. With few rows the shared expert runs in
//! parallel with the routed path on another stream.

use crate::config::Qwen4ExpModelCfg;
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::Dim;
use model_shared::cuda_graphs::PADDING_PRICED_AS_ROUTED;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, AsyncStream, Tensor};
use language::math::RoutingRule;
use op::{self, ExpertRouting, ExpertWeights, GemmOutput};

use super::{linear_weight, ACTIVATION};

const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream::new("shared_experts");
/// vLLM's default: the shared experts overlap the routed ones up to this many rows.
const SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: u32 = 256;
/// `RoutingMethodType.Renormalize`: the weights are renormalized within the top-k.
const ROUTING_METHOD: &str = "renormalize_naive";

/// Weight precision of the routed experts. The activation is quantized to the same format before the kernel.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExpertPrecision {
    /// The target model's layers: NVFP4, one scale per 16 elements.
    Nvfp4,
    /// The MTP layer: FP8 in blocks of 128. The quantize writes its scales by row, so they are transposed once before the kernel.
    Fp8Block,
}

impl ExpertPrecision {
    fn weight_dtype(self) -> DType {
        match self {
            ExpertPrecision::Nvfp4 => DType::Nvfp4E2m1,
            ExpertPrecision::Fp8Block => DType::Fp8E4m3,
        }
    }

    fn group_size(self) -> u32 {
        match self {
            ExpertPrecision::Nvfp4 => 16,
            ExpertPrecision::Fp8Block => 128,
        }
    }
}

pub struct MoeBlock {
    router: Tensor,
    experts: ExpertWeights,
    precision: ExpertPrecision,
    num_experts: Dim,
    top_k: u32,
    shared: GatedSharedExpert,
}

impl MoeBlock {
    pub fn new(weights: &str, model: &Qwen4ExpModelCfg, precision: ExpertPrecision) -> Self {
        let (hidden, num_experts) = (Dim::param("hidden", model.hidden), Dim::param("num_experts", model.num_experts));
        let intermediate = Dim::param("moe_intermediate", model.moe_intermediate);
        let expert_weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("{weights}.moe.experts.{name}.weight"), shape, precision.weight_dtype());
        MoeBlock {
            router: linear_weight(&format!("{weights}.moe.router"), num_experts.clone(), hidden.clone()),
            experts: ExpertWeights {
                gate_up: expert_weight("gate_up", vec![num_experts.clone(), 2 * intermediate.clone(), hidden.clone()]),
                down: expert_weight("down", vec![num_experts.clone(), hidden, intermediate]),
                score_bias: None,
            },
            precision,
            num_experts,
            top_k: model.experts_per_token,
            shared: GatedSharedExpert::new(weights, model),
        }
    }

    /// demand is the expert load of this forward pass (the MTP layer has one distribution for its first pass, another for later ones).
    pub fn forward(&self, input: Tensor, demand: &ExpertDemand) -> Tensor {
        let on_aux_stream = BatchPredicate::row_count_at_most(RowCountSource::PaddedTokens, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD);
        let (shared_done, concurrent_shared) = dsl::start_async(SHARED_EXPERTS_STREAM, || dsl::when(&on_aux_stream, || self.shared.forward(input)));
        let routed = self.routed(input, demand);
        dsl::wait(shared_done);
        let serial_shared = dsl::when(&on_aux_stream.negated(), || self.shared.forward(input));
        let shared = dsl::select(&on_aux_stream, concurrent_shared, serial_shared, "moe.shared_output");
        // Priced by the one copy it writes.
        let row_bytes = input.last_dim() * ACTIVATION.size_bytes();
        op::elementwise_with_bytes("moe.add", &[shared, routed], RowCountSource::PaddedTokens, row_bytes.clone(), row_bytes, input.last_dim(), ACTIVATION)
    }

    fn routed(&self, input: Tensor, demand: &ExpertDemand) -> Tensor {
        let group_size = self.precision.group_size();
        let router_logits = op::gemm("moe.router", input, self.router.transposed(), GemmOutput::New);
        let quantized = match self.precision {
            ExpertPrecision::Nvfp4 => op::nvfp4_quant("moe.input_quant", input, group_size, "linear_e4m3"),
            ExpertPrecision::Fp8Block => {
                let quantized = op::fp8_per_token_group_quant("moe.input_quant", input, group_size, "ue8m0_row_major");
                let scales_per_row = input.last_dim() / group_size;
                let scale_bytes = scales_per_row.clone() * DType::Fp32.size_bytes();
                op::elementwise_with_bytes("moe.scale_transpose", &[quantized], RowCountSource::PaddedTokens, scale_bytes.clone(), scale_bytes, scales_per_row, DType::Fp32);
                quantized
            }
        };
        let routing = ExpertRouting {
            num_experts: self.num_experts.clone(),
            top_k: self.top_k,
            n_group: 0,
            topk_group: 0,
            scaling_numerator: 1,
            scaling_denominator: 1,
            method: ROUTING_METHOD.to_string(),
            demand: demand.clone(),
            gated_activation: None,
            extra_token_points: Vec::new(),
            rule: RoutingRule::default(),
            swiglu_limit: None,
        };
        let output = op::fused_moe("moe.routed", input, quantized, group_size, router_logits, self.experts, &routing, 0);
        dsl::approximate_last_call(PADDING_PRICED_AS_ROUTED);
        output
    }
}

/// bf16 SwiGLU whose output is multiplied by a sigmoid gate, one number per token.
struct GatedSharedExpert {
    gate_up: Tensor,
    down: Tensor,
    output_gate: Tensor,
    intermediate: Dim,
}

impl GatedSharedExpert {
    fn new(weights: &str, model: &Qwen4ExpModelCfg) -> Self {
        let (hidden, intermediate) = (Dim::param("hidden", model.hidden), Dim::param("shared_expert_intermediate", model.shared_expert_intermediate));
        let weight = |name: &str, output_width: Dim, input_width: Dim| linear_weight(&format!("{weights}.moe.shared.{name}"), output_width, input_width);
        GatedSharedExpert {
            gate_up: weight("gate_up", 2 * intermediate.clone(), hidden.clone()),
            down: weight("down", hidden.clone(), intermediate.clone()),
            output_gate: weight("gate", 1.into(), hidden),
            intermediate,
        }
    }

    fn forward(&self, input: Tensor) -> Tensor {
        let hidden = input.last_dim();
        let gate_up = op::gemm("moe.shared.gate_up", input, self.gate_up.transposed(), GemmOutput::New);
        let activated = op::silu_and_mul("moe.shared.silu_and_mul", gate_up, self.intermediate.clone());
        let output = op::gemm("moe.shared.down", activated, self.down.transposed(), GemmOutput::New);
        let gate = op::gemm("moe.shared.gate", input, self.output_gate.transposed(), GemmOutput::New);
        let gate = op::elementwise("moe.shared.gate_sigmoid", &[gate], vec![1.into()], ACTIVATION);
        // Priced by the one copy it writes.
        let row_bytes = hidden.clone() * ACTIVATION.size_bytes();
        op::elementwise_with_bytes("moe.shared.gate_mul", &[output, gate], RowCountSource::PaddedTokens, row_bytes.clone(), row_bytes, hidden, ACTIVATION)
    }
}
