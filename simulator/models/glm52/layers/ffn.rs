//! The FFN sublayer from one rank's view: dense MLP, and the pieces of the MoE (router, shared experts, one EP rank's routed experts).

use crate::config::Glm52ModelCfg;
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::Dim;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, Approximation, AsyncStream, Tensor};
use language::math::RoutingRule;
use op::{self, ExpertRouting, ExpertWeights, GemmOutput};

/// Why no call adds the shared experts to the routed ones.
/// Most rows for which the shared experts overlap the routed ones on the aux stream (vLLM `shared_experts.py`).
const SHARED_EXPERTS_STREAM_MAX_ROWS: u32 = 256;
/// Contention between the two streams is not modeled.
pub const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream::new("shared_experts");
pub const NVFP4_GROUP: u32 = 16;

/// SwiGLU MLP: gate‖up → SiLU·mul → down. With fp8 weights the activation is quantized before each gemm.
#[derive(Clone)]
pub struct SwigluMlp {
    name: String,
    gate_up: Tensor,
    down: Tensor,
    intermediate: Dim,
}

impl SwigluMlp {
    /// intermediate is this rank's width.
    pub fn new(layer: usize, name: &str, hidden: &Dim, intermediate: Dim, weight_dtype: DType) -> Self {
        SwigluMlp {
            name: name.to_string(),
            gate_up: dsl::parameter(&format!("layers.{layer}.{name}.gate_up.weight"), vec![2 * intermediate.clone(), hidden.clone()], weight_dtype),
            down: dsl::parameter(&format!("layers.{layer}.{name}.down.weight"), vec![hidden.clone(), intermediate.clone()], weight_dtype),
            intermediate,
        }
    }

    pub fn weights(&self) -> [Tensor; 2] {
        [self.gate_up, self.down]
    }

    fn linear(&self, suffix: &str, input: Tensor, weight: Tensor) -> Tensor {
        let name = format!("{}.{suffix}", self.name);
        let input = if weight.dtype() == input.dtype() { input } else { op::fp8_per_token_group_quant(&format!("{name}_input_quant"), input, 128, "ue8m0_column_major") };
        op::gemm(&name, input, weight.transposed(), GemmOutput::New)
    }

    pub fn forward(&self, input: Tensor) -> Tensor {
        let gate_up = self.linear("gate_up", input, self.gate_up);
        let activated = op::silu_and_mul(&format!("{}.act_and_mul", self.name), gate_up, self.intermediate.clone());
        self.linear("down", activated, self.down)
    }
}

/// Routing shared by the 78 body layers and the MTP layer (the checkpoint's sigmoid scores, one group, top-8, output scaled by 5/2).
pub fn routing(model: &Glm52ModelCfg, demand: &ExpertDemand) -> ExpertRouting {
    ExpertRouting {
        num_experts: model.num_experts.clone(),
        top_k: model.router_top_k,
        n_group: 1,
        topk_group: 1,
        scaling_numerator: 5,
        scaling_denominator: 2,
        method: "minimax2".to_string(),
        demand: demand.clone(),
        gated_activation: None,
        extra_token_points: Vec::new(),
        rule: RoutingRule::default(),
        swiglu_limit: None,
    }
}

/// How the routed experts are split over the GPUs.
#[derive(Clone, Copy, Debug)]
pub enum ExpertSplit {
    /// Each rank has some of the experts, each of them whole (EP).
    ByExpert { rank_count: u32 },
    /// Every rank has a slice of the width of every expert (TP); the ranks are identical, so only one is recorded.
    ByWidth { rank_count: u32 },
}

#[derive(Clone)]
pub struct MoeWeights {
    pub router: Tensor,
    pub shared_experts: SwigluMlp,
    pub shared_expert_count: u32,
    /// One set of whole experts per EP rank, ordered by load (0 = busiest).
    pub experts: Vec<ExpertWeights>,
    pub routing: ExpertRouting,
}

impl MoeWeights {
    /// shared_tensor_parallel_size is the number of ranks that split the shared experts' width.
    pub fn new(layer: usize, model: &Glm52ModelCfg, routing: ExpertRouting, split: ExpertSplit, shared_tensor_parallel_size: u32, expert_dtype: DType, linear_dtype: DType) -> Self {
        let (hidden, intermediate) = (model.hidden_dim.clone(), model.moe_intermediate_dim.clone());
        let (expert_rank_count, local_experts, expert_width) = match split {
            ExpertSplit::ByExpert { rank_count } => (rank_count, model.num_experts.clone() / Dim::param("ep", rank_count), intermediate.clone()),
            ExpertSplit::ByWidth { rank_count } => (1, model.num_experts.clone(), intermediate.clone() / Dim::param("tp", rank_count)),
        };
        let expert = |rank: u32, name: &str, shape: Vec<Dim>| dsl::parameter(&format!("layers.{layer}.moe.routed_rank{rank}.{name}.weight"), shape, expert_dtype);
        MoeWeights {
            router: dsl::parameter(&format!("layers.{layer}.moe.router.weight"), vec![model.num_experts.clone(), hidden.clone()], DType::Bf16),
            shared_experts: SwigluMlp::new(layer, "moe.shared_experts", &hidden,
                intermediate.clone() * model.num_shared_experts / Dim::param("shared_tp", shared_tensor_parallel_size), linear_dtype),
            shared_expert_count: model.num_shared_experts,
            experts: (0..expert_rank_count).map(|rank| ExpertWeights {
                gate_up: expert(rank, "gate_up", vec![local_experts.clone(), 2 * expert_width.clone(), hidden.clone()]),
                down: expert(rank, "down", vec![local_experts.clone(), hidden.clone(), expert_width.clone()]),
                score_bias: None,
            }).collect(),
            routing,
        }
    }

    /// Router scores. In vLLM every rank has the whole router, unquantized.
    pub fn router_logits(&self, input: Tensor) -> Tensor {
        let logits = op::gemm("moe.router", input, self.router.transposed(), GemmOutput::New);
        dsl::approximate_last_call(Approximation::PriceOnly("vLLM's GateLinear writes fp32 scores; it is priced as a bf16 gemm, about 1% of a TP decode step too high (an estimate from other shapes)"));
        logits
    }

    /// Iterations in which the shared experts overlap the routed experts.
    pub fn shared_experts_overlap(row_count_source: RowCountSource) -> BatchPredicate {
        BatchPredicate::row_count_at_most(row_count_source, SHARED_EXPERTS_STREAM_MAX_ROWS)
    }

    /// The experts of an EP rank that has all the rows: the shared experts (on the aux stream, overlapping the routed ones, when there
    /// are few rows; otherwise after them), its routed experts, and their sum (vLLM `fused_moe/runner/moe_runner.py`, one bf16 add per MoE
    /// layer in the GLM-5.3 capture).
    pub fn shared_and_routed(&self, input: Tensor, router_logits: Tensor, rank: u32) -> Tensor {
        let overlap = Self::shared_experts_overlap(RowCountSource::PaddedTokens);
        let (shared_done, overlapped) = dsl::start_async(SHARED_EXPERTS_STREAM, || dsl::when(&overlap, || self.shared_experts.forward(input)));
        let experts = self.experts[rank as usize];
        let routed = if experts.down.dtype() == input.dtype() {
            op::bf16_fused_moe("moe.routed_experts", input, router_logits, experts, &self.routing, rank)
        } else {
            let quantized = op::nvfp4_quant("moe.routed_input_quant", input, NVFP4_GROUP, "linear_e4m3");
            op::fused_moe("moe.routed_experts", input, quantized, NVFP4_GROUP, router_logits, experts, &self.routing, rank)
        };
        dsl::wait(shared_done);
        let serial = dsl::when(&overlap.negated(), || self.shared_experts.forward(input));
        op::add("moe.add_shared", dsl::select(&overlap, overlapped, serial, "moe.shared_output"), routed)
    }
}
