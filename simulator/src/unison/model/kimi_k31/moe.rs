//! Latent MoE: routed experts at the latent width (down → experts → norm → up), shared experts at the full width, then the sum.

use crate::unison::model::kimi_k31::config::KimiK31ModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, AsyncStream, Tensor};
use crate::unison::op::{self, ExpertParallelGroup, ExpertRouting, ExpertWeights, GemmOutput};

use super::batch::{shared_experts_on_aux_stream, EXPERT_RANKS};
use super::model::TensorParallelGroup;

/// Contention between the two streams is not modeled.
const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream::new("shared_experts");
const NVFP4_GROUP: u32 = 16;
const NVFP4_SCALE_FORMAT: &str = "linear_e4m3";

/// SiTU-GLU MLP: bf16 in the dense layer, MXFP8 for the shared experts (the gemm quantizes the activation).
pub struct GatedMlp {
    name: String,
    gate_up: Tensor,
    down: Tensor,
    intermediate: Dim,
}

impl GatedMlp {
    pub fn new(layer: usize, name: &str, hidden: &Dim, intermediate: Dim, weight_dtype: DType) -> Self {
        GatedMlp {
            name: name.to_string(),
            gate_up: dsl::parameter(&format!("layers.{layer}.{name}.gate_up.weight"), vec![2 * intermediate.clone(), hidden.clone()], weight_dtype),
            down: dsl::parameter(&format!("layers.{layer}.{name}.down.weight"), vec![hidden.clone(), intermediate.clone()], weight_dtype),
            intermediate,
        }
    }

    pub fn forward(&self, input: Tensor) -> Tensor {
        let linear = |suffix: &str, input: Tensor, weight: Tensor| {
            let name = format!("{}.{suffix}", self.name);
            if weight.dtype() == input.dtype() { op::gemm(&name, input, weight.transposed(), GemmOutput::New) } else { op::gemm_quantizing_input(&name, input, weight) }
        };
        let gate_up = linear("gate_up", input, self.gate_up);
        let activated = op::silu_and_mul(&format!("{}.situ_and_mul", self.name), gate_up, self.intermediate.clone());
        linear("down", activated, self.down)
    }
}

/// How the experts are split over the GPUs and how the GPUs communicate.
pub enum MoeExchange {
    /// TP only: every GPU has all the rows and runs its own experts; the output is all-reduced.
    TensorParallel(TensorParallelGroup),
    /// Sequence parallel: every GPU has only its own rows; the dispatch gathers them and the combine splits them back.
    ExpertParallel(ExpertParallelGroup),
}

pub struct LatentMoeBlock {
    router: Tensor,
    latent_down: Tensor,
    latent_norm: Tensor,
    latent_up: Tensor,
    shared_experts: GatedMlp,
    /// One per EP rank, ordered by load (0 = busiest).
    experts: Vec<ExpertWeights>,
    routing: ExpertRouting,
    rms_norm_eps: Option<f64>,
    exchange: MoeExchange,
}

impl LatentMoeBlock {
    pub fn new(layer: usize, model: &KimiK31ModelCfg, routing: ExpertRouting, expert_rank_count: u32, shared_intermediate: Dim, exchange: MoeExchange, rms_norm_eps: Option<f64>) -> Self {
        let (hidden, latent) = (Dim::param("hidden", model.hidden), Dim::param("latent_size", model.latent_size));
        let intermediate = Dim::param("moe_intermediate", model.moe_intermediate_size);
        let local_experts = routing.num_experts.clone() / expert_rank_count;
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("layers.{layer}.moe.{name}.weight"), shape, dtype);
        // With TP only, the fused MoE routes and reads the bias; the EP single-group top-k is a byte placeholder and does not list it.
        let score_bias = matches!(exchange, MoeExchange::TensorParallel(_))
            .then(|| dsl::parameter(&format!("layers.{layer}.moe.router.e_score_correction_bias"), vec![routing.num_experts.clone()], DType::Fp32));
        LatentMoeBlock {
            router: weight("router", vec![routing.num_experts.clone(), hidden.clone()], DType::Bf16),
            latent_down: weight("latent_down", vec![latent.clone(), hidden.clone()], DType::Bf16),
            latent_norm: weight("latent_norm", vec![latent.clone()], DType::Bf16),
            latent_up: weight("latent_up", vec![hidden.clone(), latent.clone()], DType::Bf16),
            shared_experts: GatedMlp::new(layer, "moe.shared_experts", &hidden, shared_intermediate, DType::Mxfp8E4m3),
            experts: (0..expert_rank_count).map(|rank| ExpertWeights {
                gate_up: weight(&format!("routed_rank{rank}.gate_up"), vec![local_experts.clone(), 2 * intermediate.clone(), latent.clone()], DType::Nvfp4E2m1),
                down: weight(&format!("routed_rank{rank}.down"), vec![local_experts.clone(), latent.clone(), intermediate.clone()], DType::Nvfp4E2m1),
                score_bias,
            }).collect(),
            routing,
            rms_norm_eps,
            exchange,
        }
    }

    /// input: [PaddedTokens, hidden].
    pub fn forward(&self, input: Tensor) -> Tensor {
        let on_aux_stream = shared_experts_on_aux_stream();
        let (concurrent_shared, concurrent_routed) = dsl::when(&on_aux_stream, || {
            let (shared_done, shared) = dsl::start_async(SHARED_EXPERTS_STREAM, || self.shared_experts.forward(input));
            let routed = self.routed_experts(input);
            dsl::wait(shared_done);
            (shared, routed)
        });
        let (serial_shared, serial_routed) = dsl::when(&on_aux_stream.negated(), || (self.shared_experts.forward(input), self.routed_experts(input)));
        let shared = dsl::select(&on_aux_stream, concurrent_shared, serial_shared, "moe.shared_output");
        let routed = dsl::select(&on_aux_stream, concurrent_routed, serial_routed, "moe.routed_output");

        let reduce = |name: &str, value: Tensor| match &self.exchange {
            MoeExchange::TensorParallel(group) => group.all_reduce(name, value),
            MoeExchange::ExpertParallel(_) => value,
        };
        let routed = reduce("moe.latent_all_reduce", routed);
        let routed = op::rms_norm("moe.latent_norm", routed, self.latent_norm, self.rms_norm_eps);
        let routed = op::gemm("moe.latent_up", routed, self.latent_up.transposed(), GemmOutput::New);
        let shared = reduce("moe.shared_all_reduce", shared);
        op::elementwise("moe.combine_add", &[shared, routed], vec![input.last_dim()], input.dtype())
    }

    /// Router, down to latent, quantize, experts. Returns this GPU's rows [PaddedTokens, latent] (TP only: not yet summed over GPUs).
    fn routed_experts(&self, input: Tensor) -> Tensor {
        // The gate is computed once: vLLM's `FusedMoEFactory` is not given the gate, so it does not recompute the logits.
        let router_logits = op::router_gate("moe.router.gate", input, self.router);
        let rank_count = self.experts.len() as u32;
        match &self.exchange {
            MoeExchange::TensorParallel(_) => {
                let (latent, quantized) = self.quantized_latent(input);
                // The all-reduce below sums the ranks' partial outputs; wall time is the slowest rank's.
                dsl::own_rank("moe.ranks", dsl::per_rank(rank_count, |rank| {
                    op::fused_moe(&format!("moe.routed_rank{rank}"), latent, quantized, NVFP4_GROUP, router_logits, self.experts[rank as usize], &self.routing, rank)
                }))
            }
            MoeExchange::ExpertParallel(group) => {
                // Single-group top-k: reads one row of logits, writes top_k fp32 weights and int32 ids (Fp32 stands for their 4 bytes).
                let top_k = Dim::param("top_k", self.routing.top_k);
                let selected = op::elementwise("moe.single_group_topk", &[router_logits], vec![2 * top_k.clone()], DType::Fp32);
                dsl::define_parts(selected, &[("weights", top_k.clone()), ("ids", top_k)]);
                let (latent, quantized) = self.quantized_latent(input);
                // All EP ranks have the same rows and program, so this GPU's tensors stand for every rank's.
                let from_every_rank = |value: Tensor| vec![value; rank_count as usize];
                dsl::on_batch(EXPERT_RANKS, || {
                    let (gathered, weights, ids) = op::moe_ep_quantized_all_gather("moe.ep_all_gather", &from_every_rank(quantized),
                        &from_every_rank(dsl::part(selected, "weights")), &from_every_rank(dsl::part(selected, "ids")), group);
                    let partial_outputs = dsl::per_rank(rank_count, |rank| {
                        op::gathered_fused_moe(&format!("moe.routed_rank{rank}"), gathered, latent.dtype(), NVFP4_GROUP, &[weights, ids],
                            self.experts[rank as usize], &self.routing, rank)
                    });
                    op::moe_ep_reduce_scatter("moe.ep_reduce_scatter", &partial_outputs, RowCountSource::PaddedTokens, group)[0]
                })
            }
        }
    }

    fn quantized_latent(&self, input: Tensor) -> (Tensor, Tensor) {
        let latent = op::gemm("moe.latent_down", input, self.latent_down.transposed(), GemmOutput::New);
        (latent, op::nvfp4_quant("moe.latent_quant", latent, NVFP4_GROUP, NVFP4_SCALE_FORMAT))
    }
}
