//! FFN sublayers: dense SwiGLU in the first layers (split over the projection group), then NVFP4 MegaMoE (split over all EP ranks).

use kernel::bridge::DType;
use kernel::kernels::{MegaMoeSpec, RmsNormMxfp8Spec};
use kernel::{BackendDefaults, Dim};
use language::batch::RowCountSource;
use language::dsl::{self, Approximation, Tensor};
use op::{self, Candidate, ExpertGroup, FusedSharedExperts, GemmOutput, MegaMoeRankInputs, NormCastOutputs, RowsPerRank};

use super::attention::{at_least, QUANTIZATION_NOT_PRICED};
use super::batch::{has_rows, EVEN_GROUP_ROWS, EXPERT_RANKS, SHARD_ROWS};
use super::model::{Deployment, GroupStream};

/// The dense FFN; the norm before it is in the attention sublayer.
pub struct DenseMlpBlock {
    deployment: Deployment,
    intermediate: Dim,
    gate_up: Tensor,
    down: Tensor,
}

impl DenseMlpBlock {
    pub fn new(layer: usize, deployment: &Deployment) -> Self {
        let name = |local: &str| format!("layers.{layer}.mlp.{local}");
        let hidden = deployment.hidden.clone();
        let intermediate = Dim::param("intermediate", deployment.model.intermediate_size) / Dim::param("tp", deployment.tensor_parallel_size);
        DenseMlpBlock {
            gate_up: dsl::parameter(&name("gate_up.weight"), vec![intermediate.clone() * 2, hidden.clone()], DType::Mxfp8E4m3),
            down: dsl::parameter(&name("down.weight"), vec![hidden, intermediate.clone()], DType::Mxfp8E4m3),
            intermediate,
            deployment: deployment.clone(),
        }
    }

    /// normed: each group's normalized rows [SHARD_ROWS, hidden]; returns each group's FFN output in the same shape.
    pub fn forward(&self, normed: &[Tensor]) -> Vec<Tensor> {
        dsl::per_rank_with_local_batch(normed.len() as u32, |group| dsl::when(&has_rows(RowCountSource::PaddedTokens), || self.mlp(normed[group as usize])))
    }

    fn mlp(&self, normed: Tensor) -> Tensor {
        let deployment = &self.deployment;
        let (parallel, group) = (&deployment.parallel, &deployment.row_group);
        let gate_up_weight = self.gate_up.transposed();
        let quantized = |rows: Tensor| op::approximate_dtype("mlp_rows_mxfp8", rows, DType::Mxfp8E4m3, QUANTIZATION_NOT_PRICED);
        // The communication here pads every rank to the busiest rank's rows, even when the ranks' rows differ.
        let even = RowsPerRank::Even(SHARD_ROWS);
        let gather = || {
            let gathered = op::row_all_gather("mlp_ag", &[normed], even, RowCountSource::PaddedTokens, group);
            op::gemm("gate_up", quantized(gathered), gate_up_weight, GemmOutput::New)
        };
        let gate_up = if deployment.tensor_parallel_size == 1 {
            let rows = dsl::view_with_rows(quantized(normed), RowCountSource::PaddedTokens, "mlp_rows");
            op::gemm("gate_up", rows, gate_up_weight, GemmOutput::New)
        } else if parallel.fused_ag_min_rows == u32::MAX {
            gather()
        } else {
            op::fastest("mlp_in_projection", vec![
                Candidate::new(|| vec![gather()]),
                Candidate::new(|| vec![op::fused_all_gather_gemm("mlp_fused_ag", normed, self.gate_up, EVEN_GROUP_ROWS, RowCountSource::PaddedTokens, group)])
                    .only_if(at_least(EVEN_GROUP_ROWS, parallel.fused_ag_min_rows)),
            ])[0]
        };
        let activated = op::approximate_dtype("activated_mxfp8", op::silu_and_mul("silu_and_mul", gate_up, self.intermediate.clone()), DType::Mxfp8E4m3, QUANTIZATION_NOT_PRICED);
        let down = || op::gemm("down", activated, self.down.transposed(), GemmOutput::New);
        if deployment.tensor_parallel_size == 1 {
            return dsl::view_with_rows(down(), SHARD_ROWS, "mlp_output");
        }
        let scatter = || op::row_reduce_scatter("mlp_rs", down(), even, SHARD_ROWS, group);
        if parallel.fused_rs_min_rows == u32::MAX {
            return scatter();
        }
        op::fastest("mlp_out_projection", vec![
            Candidate::new(|| vec![scatter()]),
            Candidate::new(|| vec![op::fused_gemm_reduce_scatter("mlp_fused_rs", activated, self.down, EVEN_GROUP_ROWS, SHARD_ROWS, group)])
                .only_if(at_least(EVEN_GROUP_ROWS, parallel.fused_rs_min_rows)),
        ])[0]
    }
}

/// The only score DeepGEMM's mega gate supports. A checkpoint's other score is recorded as this one and marked.
pub const MEASURED_GATE_SCORING: &str = "sqrtsoftplus";

/// MoE layer: NVFP4 experts (W4A4), MXFP8 shared experts.
///
/// Each EP rank brings its own residual rows and MegaMoE synchronizes inside the group, so the layer is recorded once and priced for the
/// rank with the most rows. The shared experts run as three kernels of their own or inside the MegaMoE launch, whichever is faster in the
/// iteration.
pub struct MegaMoeBlock {
    experts: ExpertGroup,
    max_rows: u32,
    fused_backends: BackendDefaults,
    norm: Tensor,
    gate: Tensor,
    /// The checkpoint's gate score is not [`MEASURED_GATE_SCORING`].
    gate_score_differs: bool,
    /// This rank's experts: [slots · 3 · intermediate, hidden].
    experts_weight: Tensor,
    shared_count: u32,
    shared_intermediate: Dim,
    shared_gate_up: Tensor,
    shared_down: Tensor,
}

impl MegaMoeBlock {
    pub fn new(layer: usize, deployment: &Deployment, experts: &ExpertGroup) -> Self {
        let name = |local: &str| format!("layers.{layer}.moe.{local}");
        let hidden = deployment.hidden.clone();
        let backends = &deployment.parallel.backends;
        let slots_per_rank = Dim::param("expert_slots", experts.physical_slots()) / experts.rank_count;
        let shared_count = deployment.model.n_shared_experts;
        let shared_intermediate = experts.intermediate.clone() * shared_count;
        MegaMoeBlock {
            max_rows: experts.max_rows_per_rank,
            fused_backends: BackendDefaults::new()
                .kind::<RmsNormMxfp8Spec>(&backends.post_norm_nvfp4)
                .kind::<MegaMoeSpec>(&backends.mega_moe_nvfp4_fused_shared),
            norm: dsl::parameter(&name("norm.weight"), vec![hidden.clone()], DType::Bf16),
            gate: dsl::parameter(&name("gate.weight"), vec![Dim::lit(experts.num_experts), hidden.clone()], DType::Bf16),
            experts_weight: dsl::parameter(&name("experts.weight"), vec![slots_per_rank * experts.intermediate.clone() * 3, hidden.clone()], DType::Nvfp4E2m1),
            shared_gate_up: dsl::parameter(&name("shared.gate_up.weight"), vec![shared_intermediate.clone() * 2, hidden.clone()], DType::Mxfp8E4m3),
            shared_down: dsl::parameter(&name("shared.down.weight"), vec![hidden, shared_intermediate.clone()], DType::Mxfp8E4m3),
            gate_score_differs: deployment.model.scoring_func != MEASURED_GATE_SCORING,
            shared_count,
            shared_intermediate,
            experts: experts.clone(),
        }
    }

    /// Takes each group's attention output, returns each group's MoE output [SHARD_ROWS, hidden].
    pub fn forward(&self, streams: &[GroupStream]) -> Vec<Tensor> {
        let output = dsl::on_batch(EXPERT_RANKS, || {
            dsl::when(&has_rows(RowCountSource::PaddedTokens), || {
                let stream = streams[0];
                for value in [stream.sublayer_output, stream.residual] {
                    dsl::one_rank_for_all("moe_rank", value, Approximation::PriceOnly("every EP rank runs this on its own rows; the one with the most rows is priced"));
                }
                let busiest = |tensor: Tensor, local: &str| dsl::view_with_rows(tensor, RowCountSource::PaddedTokens, local);
                self.moe(busiest(stream.sublayer_output, "moe_attention_output"), busiest(stream.residual, "moe_residual"))
            })
        });
        streams.iter().map(|_| dsl::view_with_rows(output, SHARD_ROWS, "moe_output")).collect()
    }

    /// activations are those of the rank with the most rows; all rows go to the experts.
    fn routed(&self, name: &str, activations: Tensor, selected: Tensor, shared: Option<FusedSharedExperts>) -> Tensor {
        let busiest = MegaMoeRankInputs { activations, selected: &[selected], experts: &[self.experts_weight] };
        op::mega_moe(name, &[busiest], RowCountSource::PaddedTokens, shared, DType::Mxfp8E4m3, &self.experts, true)[0]
    }

    fn moe(&self, attention_output: Tensor, residual: Tensor) -> Tensor {
        // The gate reads the norm's bf16 output. The norm belongs to the two paths below, which write different formats; both need the
        // gate, so it is recorded outside them.
        let selected = op::mega_gate("gate", residual, self.gate, &self.experts);
        if self.gate_score_differs {
            selected.approximated(Approximation::Undefined("the checkpoint scores the logits with its own function (scoring_func in its config); recorded and priced as sqrtsoftplus, the only score the measured gate supports"));
        }
        let norm = |name: &str, extra_scale_layout: Option<&str>| {
            let outputs = NormCastOutputs { bf16: true, nvfp4: true, extra_scale_layout: extra_scale_layout.map(str::to_string), max_rows: self.max_rows };
            op::residual_rms_norm_cast(name, attention_output, residual, self.norm, &outputs)
        };
        op::fastest("moe", vec![
            Candidate::new(|| {
                let normed = norm("post_norm", None);
                let routed = self.routed("mega_moe", normed.nvfp4.expect("NVFP4 was requested"), selected, None);
                let gate_up = op::gemm("shared_gate_up", normed.mxfp8, self.shared_gate_up.transposed(), GemmOutput::New);
                let activated = op::silu_and_mul("shared_silu_and_mul", gate_up, self.shared_intermediate.clone());
                let activated = op::approximate_dtype("shared_activated_mxfp8", activated, DType::Mxfp8E4m3, QUANTIZATION_NOT_PRICED);
                let shared = op::gemm("shared_down", activated, self.shared_down.transposed(), GemmOutput::New);
                dsl::omitted_launch("add_shared", &[routed, shared], "the engine adds the shared experts' output to the routed output; the addition is not recorded");
                vec![routed]
            }),
            Candidate::new(|| {
                let normed = norm("post_norm_fused_shared", Some("mega_moe"));
                let shared = FusedSharedExperts { count: self.shared_count, weights: vec![self.shared_gate_up, self.shared_down] };
                let activations = normed.nvfp4.expect("NVFP4 was requested");
                vec![self.routed("mega_moe_fused_shared", activations, selected, Some(shared))]
            })
            .with_backends(self.fused_backends.clone()),
        ])[0]
    }
}
