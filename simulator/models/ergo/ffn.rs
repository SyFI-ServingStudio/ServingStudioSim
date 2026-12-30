//! The dense ReLU² MLP, router and fused expert computation shared by both layouts.

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Approximation, Tensor};
use op::{self, ExpertGroup, GemmOutput, Relu2SharedExperts};

use super::model::{Deployment, SandwichNorm};

pub struct DenseMlpBlock {
    intermediate: Dim,
    up: Tensor,
    down: Tensor,
    pub(super) norm: SandwichNorm,
}

impl DenseMlpBlock {
    pub fn new(layer: usize, deployment: &Deployment) -> Self {
        let hidden = deployment.hidden.clone();
        let intermediate = Dim::param("dense_intermediate", deployment.model.first_dense_intermediate_size) / Dim::param("tp", deployment.tensor_parallel_size);
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("layers.{layer}.mlp.{name}.weight"), shape, DType::Bf16);
        DenseMlpBlock {
            up: weight("up", vec![intermediate.clone(), hidden.clone()]),
            down: weight("down", vec![hidden, intermediate.clone()]),
            norm: SandwichNorm::new(&format!("layers.{layer}.post_ffn_norm"), deployment),
            intermediate,
        }
    }

    pub(super) fn project(&self, rows: Tensor) -> Tensor {
        let widened = op::gemm("up_proj", rows, self.up.transposed(), GemmOutput::New);
        let activated = op::elementwise("relu2", &[widened], vec![self.intermediate.clone()], DType::Bf16);
        op::gemm("down_proj", activated, self.down.transposed(), GemmOutput::New)
    }
}

pub(super) fn slots_per_rank(experts: &ExpertGroup) -> Dim {
    Dim::param("expert_slots", experts.physical_slots()) / experts.rank_count
}

/// Routed experts in MXFP4 (activations MXFP8) and a BF16 shared expert in one launch.
pub struct MegaMoeBlock {
    experts: ExpertGroup,
    router: Tensor,
    /// This rank's experts: [slots · 2 · intermediate, hidden], and the scale of each expert's output norm.
    experts_weight: Tensor,
    output_norm: Tensor,
    shared: Relu2SharedExperts,
    pub(super) norm: SandwichNorm,
}

impl MegaMoeBlock {
    pub fn new(layer: usize, deployment: &Deployment, experts: &ExpertGroup, norm_count: Dim) -> Self {
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("layers.{layer}.moe.{name}.weight"), shape, dtype);
        let hidden = deployment.hidden.clone();
        let slots_per_rank = slots_per_rank(experts);
        let shared_intermediate = Dim::param("shared_intermediate", deployment.model.shared_intermediate_size);
        MegaMoeBlock {
            router: weight("router", vec![Dim::param("experts", experts.num_experts), hidden.clone()], DType::Bf16),
            experts_weight: weight("experts", vec![slots_per_rank.clone() * experts.intermediate.clone() * 2, hidden.clone()], DType::Mxfp4E2m1),
            output_norm: weight("output_norm", vec![norm_count, hidden.clone()], DType::Fp32),
            shared: Relu2SharedExperts {
                count: 1,
                weight: weight("shared", vec![shared_intermediate.clone() * 2, hidden], DType::Bf16),
                intermediate: shared_intermediate,
            },
            norm: SandwichNorm::new(&format!("layers.{layer}.post_ffn_norm"), deployment),
            experts: experts.clone(),
        }
    }

    pub(super) fn expert_output(&self, hidden: Tensor, expert_rows: RowCountSource) -> Tensor {
        let logits = op::gemm_fp32_output("router", hidden, self.router);
        // The logits are fp32; L1 measured the top-k only on bf16, so it is priced as that.
        let selected = op::moe_fused_topk("topk", logits, self.experts.experts_per_token, DType::Bf16);
        dsl::approximate_last_call(Approximation::PriceOnly("the logits are fp32; the top-k is only measured on bf16, about 0.35% of a decode step too low (a B300 capture against B200 rows)"));
        // vLLM's `_prepare_megamoe_inputs_kernel` (`fused_moe/prepare_megamoe.py`) quantizes the input and repacks the top-k; the shared
        // expert reads the unquantized rows.
        let quantized = op::elementwise(
            "moe_input_mxfp8",
            &[hidden],
            vec![hidden.last_dim()],
            DType::Mxfp8E4m3,
        );
        op::mega_moe_relu2_postnorm(
            "mega_moe",
            quantized,
            hidden,
            selected,
            self.experts_weight,
            self.output_norm,
            expert_rows,
            &self.shared,
            &self.experts,
        )
    }
}
