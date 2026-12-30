//! The dense ReLU² MLP, router and fused expert computation shared by both layouts.

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Approximation, Tensor};
use op::{self, ExpertGroup, GemmOutput, Relu2SharedExperts};

use super::model::{Deployment, SandwichNorm};

/// A ReLU² MLP split over the TP ranks by its inner width. The output is this rank's part of a sum.
pub struct ReluSquaredMlp {
    /// The names of its three calls: up, activation, down.
    calls: [&'static str; 3],
    intermediate: Dim,
    up: Tensor,
    down: Tensor,
}

impl ReluSquaredMlp {
    /// weights: the prefix of its two weights in the layer. intermediate: the width over all ranks.
    pub fn new(layer: usize, deployment: &Deployment, weights: &str, calls: [&'static str; 3], intermediate: Dim) -> Self {
        let hidden = deployment.hidden.clone();
        let intermediate = intermediate / Dim::param("tp", deployment.tensor_parallel_size);
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("layers.{layer}.{weights}{name}.weight"), shape, DType::Bf16);
        ReluSquaredMlp {
            calls,
            up: weight("up", vec![intermediate.clone(), hidden.clone()]),
            down: weight("down", vec![hidden, intermediate.clone()]),
            intermediate,
        }
    }

    pub(super) fn project(&self, rows: Tensor) -> Tensor {
        let [up, activation, down] = self.calls;
        let widened = op::gemm(up, rows, self.up.transposed(), GemmOutput::New);
        let activated = op::elementwise(activation, &[widened], vec![self.intermediate.clone()], DType::Bf16);
        op::gemm(down, activated, self.down.transposed(), GemmOutput::New)
    }
}

pub struct DenseMlpBlock {
    mlp: ReluSquaredMlp,
    pub(super) norm: SandwichNorm,
}

impl DenseMlpBlock {
    pub fn new(layer: usize, deployment: &Deployment) -> Self {
        let intermediate = Dim::param("dense_intermediate", deployment.model.first_dense_intermediate_size);
        DenseMlpBlock {
            mlp: ReluSquaredMlp::new(layer, deployment, "mlp.", ["up_proj", "relu2", "down_proj"], intermediate),
            norm: SandwichNorm::new(&format!("layers.{layer}.post_ffn_norm"), deployment),
        }
    }

    pub(super) fn project(&self, rows: Tensor) -> Tensor {
        self.mlp.project(rows)
    }
}

pub(super) fn slots_per_rank(experts: &ExpertGroup) -> Dim {
    Dim::param("expert_slots", experts.physical_slots()) / experts.rank_count
}

/// The router and one rank's routed experts, in MXFP4 (activations MXFP8).
pub struct RoutedExperts {
    experts: ExpertGroup,
    router: Tensor,
    /// This rank's experts: [slots · 2 · intermediate, hidden], and the scale of each expert's output norm.
    experts_weight: Tensor,
    output_norm: Tensor,
}

/// What the expert kernel reads: the selected experts and the rows in MXFP8.
struct RoutedRows {
    selected: Tensor,
    quantized: Tensor,
}

impl RoutedExperts {
    pub fn new(layer: usize, deployment: &Deployment, experts: &ExpertGroup, norm_count: Dim) -> Self {
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("layers.{layer}.moe.{name}.weight"), shape, dtype);
        let hidden = deployment.hidden.clone();
        RoutedExperts {
            router: weight("router", vec![Dim::param("experts", experts.num_experts), hidden.clone()], DType::Bf16),
            experts_weight: weight("experts", vec![slots_per_rank(experts) * experts.intermediate.clone() * 2, hidden.clone()], DType::Mxfp4E2m1),
            output_norm: weight("output_norm", vec![norm_count, hidden], DType::Fp32),
            experts: experts.clone(),
        }
    }

    fn route(&self, hidden: Tensor) -> RoutedRows {
        let logits = op::gemm_fp32_output("router", hidden, self.router);
        // The logits are fp32; L1 measured the top-k only on bf16, so it is priced as that.
        let selected = op::moe_fused_topk("topk", logits, self.experts.experts_per_token, DType::Bf16);
        dsl::approximate_last_call(Approximation::PriceOnly("the logits are fp32; the top-k is only measured on bf16, about 0.35% of a decode step too low (a B300 capture against B200 rows)"));
        // vLLM's `_prepare_megamoe_inputs_kernel` (`fused_moe/prepare_megamoe.py`) quantizes the input and repacks the top-k; the shared
        // expert reads the unquantized rows. SGLang's `mega_moe_pre_dispatch` does the same.
        let quantized = op::elementwise(
            "moe_input_mxfp8",
            &[hidden],
            vec![hidden.last_dim()],
            DType::Mxfp8E4m3,
        );
        RoutedRows { selected, quantized }
    }

    /// hidden: this rank's rows, routed_rows of them real. Returns gathered_rows rows, those of every rank.
    pub(super) fn gathered_output(&self, hidden: Tensor, routed_rows: RowCountSource, gathered_rows: RowCountSource) -> Tensor {
        let RoutedRows { selected, quantized } = self.route(hidden);
        op::mega_moe_relu2_postnorm_gathered("mega_moe", quantized, selected, self.experts_weight, self.output_norm, routed_rows, gathered_rows, &self.experts)
    }
}

/// Routed experts and a BF16 shared expert in one launch.
pub struct MegaMoeBlock {
    routed: RoutedExperts,
    shared: Relu2SharedExperts,
    pub(super) norm: SandwichNorm,
}

impl MegaMoeBlock {
    pub fn new(layer: usize, deployment: &Deployment, experts: &ExpertGroup, norm_count: Dim) -> Self {
        let shared_intermediate = Dim::param("shared_intermediate", deployment.model.shared_intermediate_size);
        MegaMoeBlock {
            routed: RoutedExperts::new(layer, deployment, experts, norm_count),
            shared: Relu2SharedExperts {
                count: 1,
                weight: dsl::parameter(&format!("layers.{layer}.moe.shared.weight"), vec![shared_intermediate.clone() * 2, deployment.hidden.clone()], DType::Bf16),
                intermediate: shared_intermediate,
            },
            norm: SandwichNorm::new(&format!("layers.{layer}.post_ffn_norm"), deployment),
        }
    }

    pub(super) fn expert_output(&self, hidden: Tensor, expert_rows: RowCountSource) -> Tensor {
        let RoutedRows { selected, quantized } = self.routed.route(hidden);
        op::mega_moe_relu2_postnorm(
            "mega_moe",
            quantized,
            hidden,
            selected,
            self.routed.experts_weight,
            self.routed.output_norm,
            expert_rows,
            &self.shared,
            &self.routed.experts,
        )
    }
}
