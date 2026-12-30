//! The FFN sublayer: layer 0 is a dense ReLU² MLP split over the projection group, the other layers are MegaMoE over all EP ranks. The
//! sandwich norm after the sublayer is here too; it also writes the next layer's attention input (the last layer's: the LM head input).

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Approximation, Tensor};
use op::{self, ExpertGroup, GemmOutput, Relu2SharedExperts, RowsPerRank};

use super::batch::{EXPERT_RANK, ROUTED_ROWS, SHARD_ROWS};
use super::model::{Deployment, GroupStream, SandwichNorm};

pub struct DenseMlpBlock {
    deployment: Deployment,
    intermediate: Dim,
    up: Tensor,
    down: Tensor,
    norm: SandwichNorm,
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
            deployment: deployment.clone(),
        }
    }

    /// One projection group's MLP. Its collectives have no fused path.
    pub fn forward(&self, stream: GroupStream) -> GroupStream {
        let group = &self.deployment.row_group;
        let each_shard = RowsPerRank::Even(SHARD_ROWS);
        let rows = if self.deployment.replicated {
            stream.hidden
        } else if group.rank_count == 1 {
            dsl::view_with_rows(stream.hidden, RowCountSource::PaddedTokens, "mlp_input")
        } else {
            op::row_all_gather("up_ag", &[stream.hidden], each_shard, RowCountSource::PaddedTokens, group)
        };
        let widened = op::gemm("up_proj", rows, self.up.transposed(), GemmOutput::New);
        let activated = op::elementwise("relu2", &[widened], vec![self.intermediate.clone()], DType::Bf16);
        let narrowed = op::gemm("down_proj", activated, self.down.transposed(), GemmOutput::New);
        let output = if self.deployment.replicated {
            super::replicated::reduce("down_ar", narrowed, self.deployment.group())
        } else if group.rank_count == 1 {
            dsl::view_with_rows(narrowed, SHARD_ROWS, "mlp_output")
        } else {
            op::row_reduce_scatter("down_rs", narrowed, each_shard, SHARD_ROWS, group)
        };
        self.norm.forward("post_ffn_norm", GroupStream { hidden: output, ..stream })
    }
}

/// The MoE layer: routed experts in MXFP4 (activations MXFP8) and a bf16 shared expert, fused in one launch.
///
/// Every EP rank brings its own residual rows, MegaMoE synchronizes the group and all ranks are padded to the same rows, so the layer is
/// written once, outside any rank region.
pub struct MegaMoeBlock {
    experts: ExpertGroup,
    /// Only replicated TP needs a separate norm for the reduced shared expert.
    replicated: Option<(op::CommunicationGroup, Tensor)>,
    router: Tensor,
    /// This rank's experts: [slots · 2 · intermediate, hidden], and the scale of each expert's output norm.
    experts_weight: Tensor,
    output_norm: Tensor,
    shared: Relu2SharedExperts,
    norm: SandwichNorm,
}

impl MegaMoeBlock {
    pub fn new(layer: usize, deployment: &Deployment, experts: &ExpertGroup) -> Self {
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("layers.{layer}.moe.{name}.weight"), shape, dtype);
        let hidden = deployment.hidden.clone();
        let slots_per_rank = Dim::param("expert_slots", experts.physical_slots()) / experts.rank_count;
        let shared_intermediate = Dim::param("shared_intermediate", deployment.model.shared_intermediate_size);
        MegaMoeBlock {
            replicated: deployment.replicated.then(|| (deployment.group(), weight("shared_norm", vec![hidden.clone()], DType::Fp32))),
            router: weight("router", vec![Dim::param("experts", experts.num_experts), hidden.clone()], DType::Bf16),
            experts_weight: weight("experts", vec![slots_per_rank.clone() * experts.intermediate.clone() * 2, hidden.clone()], DType::Mxfp4E2m1),
            output_norm: weight("output_norm", vec![slots_per_rank + u32::from(!deployment.replicated), hidden.clone()], DType::Fp32),
            shared: Relu2SharedExperts {
                count: 1,
                weight: weight("shared", vec![shared_intermediate.clone() * 2, hidden], DType::Bf16),
                intermediate: shared_intermediate,
            },
            norm: SandwichNorm::new(&format!("layers.{layer}.post_ffn_norm"), deployment),
            experts: experts.clone(),
        }
    }

    pub fn forward(&self, streams: &[GroupStream]) -> Vec<GroupStream> {
        if let Some((group, weight)) = self.replicated {
            // DP1. The router sees the full batch. L1 quotes the fused expert
            // cost per EP shard, so use the shard count only for that launch.
            return dsl::per_rank_with_local_batch(1, |_| {
                let stream = streams[0];
                let partial = self.expert_output(stream.hidden, ROUTED_ROWS);
                let hidden = super::replicated::combine(partial, weight, group);
                self.norm
                    .forward("post_ffn_norm", GroupStream { hidden, ..stream })
            });
        }
        let output = dsl::on_batch(EXPERT_RANK, || {
            let stream = streams[0];
            dsl::one_rank_for_all("moe_rank", stream.hidden, Approximation::PriceOnly("every EP rank runs this on its own rows; one rank is priced"));
            let own_rows = |tensor: Tensor, local: &str| dsl::view_with_rows(tensor, RowCountSource::PaddedTokens, local);
            self.moe(GroupStream { residual: own_rows(stream.residual, "moe_residual"), hidden: own_rows(stream.hidden, "moe_input") })
        });
        streams.iter()
            .map(|_| GroupStream {
                residual: dsl::view_with_rows(output.residual, SHARD_ROWS, "residual"),
                hidden: dsl::view_with_rows(output.hidden, SHARD_ROWS, "next_input"),
            })
            .collect()
    }

    fn moe(&self, stream: GroupStream) -> GroupStream {
        let hidden = self.expert_output(stream.hidden, RowCountSource::Tokens);
        self.norm
            .forward("post_ffn_norm", GroupStream { hidden, ..stream })
    }

    fn expert_output(&self, hidden: Tensor, expert_rows: RowCountSource) -> Tensor {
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
