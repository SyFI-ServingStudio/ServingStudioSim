//! The weights of the FFN sublayer: the dense MLP, and a MoE layer's router, shared expert and routed experts.

use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::Dim;
use language::dsl::{self, Tensor};
use language::math::RoutingRule;
use op::{self, ExpertRouting, ExpertWeights, GemmOutput};

use crate::config::Glm54ModelCfg;
use crate::quantize_linear_input;

/// A SwiGLU's FP8 weights, gate‖up and down.
fn swiglu_weights(layer: usize, name: &str, hidden: &Dim, intermediate: &Dim) -> [Tensor; 2] {
    let weight = |part: &str, shape: Vec<Dim>| dsl::parameter(&format!("layers.{layer}.{name}.{part}.weight"), shape, DType::Fp8E4m3);
    [weight("gate_up", vec![2 * intermediate.clone(), hidden.clone()]), weight("down", vec![hidden.clone(), intermediate.clone()])]
}

/// The dense MLP: two gemms, each on an input quantized just before it.
pub struct DenseMlp {
    weights: [Tensor; 2],
    intermediate: Dim,
}

impl DenseMlp {
    pub fn new(layer: usize, model: &Glm54ModelCfg) -> Self {
        let intermediate = model.dense_intermediate_dim.clone();
        DenseMlp { weights: swiglu_weights(layer, "dense_ffn", &model.hidden_dim, &intermediate), intermediate }
    }

    pub fn forward(&self, normed: Tensor) -> Tensor {
        let linear = |name: &str, input: Tensor, weight: Tensor| {
            let quantized = quantize_linear_input(&format!("{name}_input_quant"), input);
            op::gemm(name, quantized, weight.transposed(), GemmOutput::New)
        };
        let [gate_up, down] = self.weights;
        let gate_up = linear("dense_ffn.gate_up", normed, gate_up);
        linear("dense_ffn.down", op::silu_and_mul("dense_ffn.act_and_mul", gate_up, self.intermediate.clone()), down)
    }
}

/// The checkpoint's routing: sigmoid scores, one group, output scaled by 5/2 ([`Glm54ModelCfg::from_json`] refuses another).
fn routing(model: &Glm54ModelCfg, demand: &ExpertDemand) -> ExpertRouting {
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

pub struct MoeWeights {
    pub router: Tensor,
    pub shared_experts: [Tensor; 2],
    pub shared_expert_count: u32,
    /// Each rank's NVFP4 experts, by rank.
    pub experts: Vec<ExpertWeights>,
    pub routing: ExpertRouting,
}

impl MoeWeights {
    pub fn new(layer: usize, model: &Glm54ModelCfg, demand: &ExpertDemand, rank_count: u32) -> Self {
        let (hidden, intermediate) = (model.hidden_dim.clone(), model.moe_intermediate_dim.clone());
        let local_experts = model.num_experts.clone() / Dim::param("ep", rank_count);
        let expert = |rank: u32, name: &str, shape: Vec<Dim>| dsl::parameter(&format!("layers.{layer}.moe.routed_rank{rank}.{name}.weight"), shape, DType::Nvfp4E2m1);
        MoeWeights {
            router: dsl::parameter(&format!("layers.{layer}.moe.router.weight"), vec![model.num_experts.clone(), hidden.clone()], DType::Bf16),
            shared_experts: swiglu_weights(layer, "moe.shared_experts", &hidden, &(intermediate.clone() * model.num_shared_experts)),
            shared_expert_count: model.num_shared_experts,
            experts: (0..rank_count).map(|rank| ExpertWeights {
                gate_up: expert(rank, "gate_up", vec![local_experts.clone(), 2 * intermediate.clone(), hidden.clone()]),
                down: expert(rank, "down", vec![local_experts.clone(), hidden.clone(), intermediate.clone()]),
                score_bias: None,
            }).collect(),
            routing: routing(model, demand),
        }
    }
}
