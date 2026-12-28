//! Training of the FFN sublayer, as one rank sees it: dense MLP (the first 3 layers) and MoE (router + shared expert + routed experts
//! under EP).
//!
//! - Dense MLP and shared expert: plain gemms; backward is dgrad + wgrad (wgrad writes a new full fp32 gradient, reduce-scattered later).
//! - MoE: router gemm with fp32 output → top-8 → EP dispatch (`moe_alltoall`) → grouped_gemm(gate‖up) → SwiGLU → grouped_gemm(down) →
//!   combine. In backward the dgrad reuses `grouped_gemm` and the wgrad is `grouped_gemm_wgrad`. mega_moe (dispatch, both expert gemms
//!   and combine fused into one kernel) is not modeled.
//!
//! Approximations (each one is a modeling decision):
//! - routing is uniform (each local expert carries 1e6 / 288 ppm) and balanced across EP ranks;
//! - the router weight is a bf16 parameter and only its output is fp32 (the config's `moe_router_dtype: float32` says the router computes
//!   in fp32); the router's score bias (noaux_tc) is not a parameter;
//! - top-k, SwiGLU, their backwards and the gradient sums are elementwise byte placeholders; the shared expert and the routed experts run
//!   serially (no overlap on another stream); when the EP group spans nodes (EP16) the all-to-all is `op::moe_alltoall_across_nodes`
//!   (DeepEP internode style: RDMA segment priced by `p2p_inter`, then NVLink forwarding by the intra-node `moe_alltoall`, in series).

use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_alltoall::MoeAlltoallDirection;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{Extent, Tensor};
use crate::unison::op::moe_train::{self, ExpertParallelTraining};
use crate::unison::op::{self, GemmOutput};

use super::sharding::{ShardedParameter, ShardingPlan};

const ACTIVATION_DTYPE: DType = DType::Bf16;

// ───────────────────────── Dense MLP / shared expert ─────────────────────────

pub struct MlpTrainBlock {
    name_prefix: String,
    gate_up: ShardedParameter,
    down: ShardedParameter,
    intermediate: Dim,
}

pub struct MlpWeights {
    gate_up: Tensor,
    down: Tensor,
}

impl MlpWeights {
    pub fn all(&self) -> Vec<Tensor> {
        vec![self.gate_up, self.down]
    }
}

pub struct MlpSaved {
    input: Tensor,
    gate_up: Tensor,
    activated: Tensor,
}

impl MlpTrainBlock {
    /// name_prefix is the prefix of the slot path ("dense_ffn", "moe.shared_expert").
    pub fn new(layer: usize, name_prefix: &str, hidden: &Dim, intermediate: Dim, plan: &ShardingPlan) -> Self {
        MlpTrainBlock {
            name_prefix: name_prefix.to_string(),
            gate_up: plan.dense_parameter(&format!("layers.{layer}.{name_prefix}.gate_up.weight"), vec![2 * intermediate.clone(), hidden.clone()]),
            down: plan.dense_parameter(&format!("layers.{layer}.{name_prefix}.down.weight"), vec![hidden.clone(), intermediate.clone()]),
            intermediate,
        }
    }

    pub fn shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.gate_up, &self.down]
    }

    pub fn weights_from(&self, gathered: &mut impl Iterator<Item = Tensor>) -> MlpWeights {
        let mut next = || gathered.next().expect("all-gather returned fewer tensors than there are shards");
        MlpWeights { gate_up: next(), down: next() }
    }

    pub fn forward(&self, weights: &MlpWeights, hidden: Tensor) -> (Tensor, MlpSaved) {
        let name_prefix = &self.name_prefix;
        let gate_up = op::gemm(&format!("{name_prefix}.gate_up"), hidden, weights.gate_up.transposed(), GemmOutput::New);
        // SwiGLU, byte placeholder: per token reads 2·intermediate·2, writes intermediate·2 (op::swiglu).
        let activated = op::swiglu(&format!("{name_prefix}.activation"), gate_up, self.intermediate.clone());
        let output = op::gemm(&format!("{name_prefix}.down"), activated, weights.down.transposed(), GemmOutput::New);
        (output, MlpSaved { input: hidden, gate_up, activated })
    }

    /// Returns (input gradient, full fp32 gradients [gate_up, down]).
    pub fn backward(&self, weights: &MlpWeights, saved: &MlpSaved, output_grad: Tensor) -> (Tensor, Vec<Tensor>) {
        let name_prefix = &self.name_prefix;
        let activated_grad = op::gemm(&format!("{name_prefix}.down.dgrad"), output_grad, weights.down, GemmOutput::New);
        let down_grad = op::gemm_wgrad_new_gradient(&format!("{name_prefix}.down.wgrad"), output_grad, saved.activated);
        // SwiGLU backward, byte placeholder: per token reads the gradient of activated (intermediate·2) and gate_up (2·intermediate·2),
        // writes the gradient of gate_up (2·intermediate·2).
        let gate_up_grad = op::elementwise(&format!("{name_prefix}.activation.backward"), &[activated_grad, saved.gate_up],
            vec![2 * self.intermediate.clone()], ACTIVATION_DTYPE);
        let input_grad = op::gemm(&format!("{name_prefix}.gate_up.dgrad"), gate_up_grad, weights.gate_up, GemmOutput::New);
        let gate_up_weight_grad = op::gemm_wgrad_new_gradient(&format!("{name_prefix}.gate_up.wgrad"), gate_up_grad, saved.input);
        (input_grad, vec![gate_up_weight_grad, down_grad])
    }
}

// ───────────────────────── MoE ─────────────────────────

pub struct MoeTrainBlock {
    router: ShardedParameter,
    shared_expert: MlpTrainBlock,
    /// This EP rank's local experts [local experts, 2·moe_intermediate, hidden], sharded in the expert group.
    experts_gate_up: ShardedParameter,
    /// [local experts, hidden, moe_intermediate].
    experts_down: ShardedParameter,
    num_experts: Dim,
    top_k: Dim,
    intermediate: Dim,
    hidden: Dim,
    expert_parallel: ExpertParallelTraining,
    /// Used when the EP group spans nodes and the all-to-all has two segments.
    gpus_per_node: u32,
    cross_node_profile_gpu: String,
}

pub struct MoeWeights {
    router: Tensor,
    shared_expert: MlpWeights,
    experts_gate_up: Tensor,
    experts_down: Tensor,
}

impl MoeWeights {
    pub fn all(&self) -> Vec<Tensor> {
        let mut all = vec![self.router];
        all.extend(self.shared_expert.all());
        all.extend([self.experts_gate_up, self.experts_down]);
        all
    }
}

pub struct MoeSaved {
    input: Tensor,
    router_logits: Tensor,
    routing: Tensor,
    dispatched: Tensor,
    gate_up: Tensor,
    activated: Tensor,
    shared_expert: MlpSaved,
}

impl MoeTrainBlock {
    pub fn new(layer: usize, model: &Glm53FlashModelCfg, plan: &ShardingPlan, expert_parallel: ExpertParallelTraining, gpus_per_node: u32) -> Self {
        let hidden = Dim::param("hidden", model.hidden);
        let num_experts = Dim::param("routed_experts", model.n_routed_experts);
        let intermediate = Dim::param("moe_intermediate", model.moe_intermediate_size);
        let local_experts = num_experts.clone() / Dim::param("ep", expert_parallel.group.rank_count);
        let prefix = format!("layers.{layer}.moe");
        MoeTrainBlock {
            router: plan.dense_parameter(&format!("{prefix}.router.weight"), vec![num_experts.clone(), hidden.clone()]),
            shared_expert: MlpTrainBlock::new(layer, "moe.shared_expert", &hidden, intermediate.clone() * model.n_shared_experts, plan),
            experts_gate_up: plan.expert_parameter(&format!("{prefix}.experts.gate_up.weight"),
                vec![local_experts.clone(), 2 * intermediate.clone(), hidden.clone()]),
            experts_down: plan.expert_parameter(&format!("{prefix}.experts.down.weight"), vec![local_experts, hidden.clone(), intermediate.clone()]),
            num_experts,
            top_k: Dim::param("top_k", model.num_experts_per_tok),
            intermediate,
            hidden,
            expert_parallel,
            gpus_per_node,
            cross_node_profile_gpu: plan.cross_node_profile_gpu.clone(),
        }
    }

    /// EP all-to-all: the two-segment `moe_alltoall_across_nodes` when the EP group spans nodes, `moe_alltoall` within a node.
    fn alltoall(&self, name: &str, input: Tensor, routing: Tensor, output_shape: Vec<Extent>, direction: MoeAlltoallDirection) -> Tensor {
        match self.expert_parallel.group.fabric {
            Fabric::Infiniband => op::moe_alltoall_across_nodes(name, input, routing, output_shape, direction, &self.expert_parallel, self.gpus_per_node,
                &self.cross_node_profile_gpu),
            _ => moe_train::moe_alltoall(name, input, routing, output_shape, direction, &self.expert_parallel),
        }
    }

    /// Shards of the dense group (router, shared expert), in the order of [`weights_from`](Self::weights_from) and of backward's gradients.
    pub fn dense_shards(&self) -> Vec<&ShardedParameter> {
        let mut shards = vec![&self.router];
        shards.extend(self.shared_expert.shards());
        shards
    }

    /// Shards of the expert group.
    pub fn expert_shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.experts_gate_up, &self.experts_down]
    }

    pub fn weights_from(&self, dense: &mut impl Iterator<Item = Tensor>, experts: &mut impl Iterator<Item = Tensor>) -> MoeWeights {
        let router = dense.next().expect("all-gather returned fewer tensors than there are shards");
        let shared_expert = self.shared_expert.weights_from(dense);
        let mut next_expert = || experts.next().expect("expert all-gather returned fewer tensors than there are shards");
        MoeWeights { router, shared_expert, experts_gate_up: next_expert(), experts_down: next_expert() }
    }

    /// Expert-side shape [Tokens, top_k, width].
    fn expert_rows(&self, width: Dim) -> Vec<Extent> {
        vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.top_k.clone()), Extent::Fixed(width)]
    }

    fn token_rows(&self) -> Vec<Extent> {
        vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.hidden.clone())]
    }

    pub fn forward(&self, weights: &MoeWeights, hidden: Tensor) -> (Tensor, MoeSaved) {
        let router_logits = op::gemm_fp32_output("moe.router", hidden, weights.router);
        // top-k, byte placeholder: per token reads num_experts·4, writes top_k weights and top_k indices (4 bytes each).
        let routing = op::elementwise("moe.router_topk", &[router_logits], vec![2 * self.top_k.clone()], DType::Fp32);
        let dispatched = self.alltoall("moe.dispatch", hidden, routing, self.expert_rows(self.hidden.clone()), MoeAlltoallDirection::Dispatch);
        let gate_up = moe_train::grouped_gemm("moe.experts.gate_up", dispatched, weights.experts_gate_up, &self.expert_parallel);
        // Expert-side SwiGLU, byte placeholder: per token reads top_k·2·intermediate·2, writes top_k·intermediate·2.
        let activated = op::elementwise("moe.experts.activation", &[gate_up], vec![self.top_k.clone(), self.intermediate.clone()], ACTIVATION_DTYPE);
        let expert_output = moe_train::grouped_gemm("moe.experts.down", activated, weights.experts_down, &self.expert_parallel);
        let combined = self.alltoall("moe.combine", expert_output, routing, self.token_rows(), MoeAlltoallDirection::Combine);
        let (shared_output, shared_expert) = self.shared_expert.forward(&weights.shared_expert, hidden);
        // Sum of shared and routed outputs, byte placeholder: per token reads 2·hidden·2, writes hidden·2.
        let output = op::elementwise("moe.output_add", &[combined, shared_output], vec![self.hidden.clone()], ACTIVATION_DTYPE);
        (output, MoeSaved { input: hidden, router_logits, routing, dispatched, gate_up, activated, shared_expert })
    }

    /// Returns (input gradient, full fp32 gradients of the dense group ordered as [`dense_shards`](Self::dense_shards), of the experts).
    pub fn backward(&self, weights: &MoeWeights, saved: &MoeSaved, output_grad: Tensor) -> (Tensor, Vec<Tensor>, Vec<Tensor>) {
        let (shared_input_grad, shared_grads) = self.shared_expert.backward(&weights.shared_expert, &saved.shared_expert, output_grad);
        // Backward of combine: the output gradient goes to the experts in the dispatch direction.
        let expert_output_grad = self.alltoall("moe.combine.backward", output_grad, saved.routing, self.expert_rows(self.hidden.clone()),
            MoeAlltoallDirection::Dispatch);
        let activated_grad = moe_train::grouped_gemm_dgrad("moe.experts.down.dgrad", expert_output_grad, weights.experts_down, &self.expert_parallel);
        let down_grad = moe_train::grouped_gemm_wgrad("moe.experts.down.wgrad", expert_output_grad, saved.activated, &self.expert_parallel);
        // Expert-side SwiGLU backward, byte placeholder: per token reads the gradient of activated (top_k·intermediate·2) and gate_up
        // (top_k·2·intermediate·2), writes the gradient of gate_up (top_k·2·intermediate·2).
        let gate_up_grad = op::elementwise("moe.experts.activation.backward", &[activated_grad, saved.gate_up],
            vec![self.top_k.clone(), 2 * self.intermediate.clone()], ACTIVATION_DTYPE);
        let dispatched_grad = moe_train::grouped_gemm_dgrad("moe.experts.gate_up.dgrad", gate_up_grad, weights.experts_gate_up, &self.expert_parallel);
        let gate_up_weight_grad = moe_train::grouped_gemm_wgrad("moe.experts.gate_up.wgrad", gate_up_grad, saved.dispatched, &self.expert_parallel);
        // Backward of dispatch: the expert-side input gradients return in the combine direction and are summed per token locally.
        let routed_input_grad = self.alltoall("moe.dispatch.backward", dispatched_grad, saved.routing, self.token_rows(), MoeAlltoallDirection::Combine);
        // Gradients of top-k weights and logits, byte placeholder: per token reads the output gradient (hidden·2, dotted with each expert
        // output; not reading those is top_k·hidden·2 too few), top-k (2·top_k·4), logits (num_experts·4); writes num_experts·2.
        let logits_grad = op::elementwise("moe.router_topk.backward", &[output_grad, saved.routing, saved.router_logits], vec![self.num_experts.clone()],
            ACTIVATION_DTYPE);
        let router_input_grad = op::gemm("moe.router.dgrad", logits_grad, weights.router, GemmOutput::New);
        let router_grad = op::gemm_wgrad_new_gradient("moe.router.wgrad", logits_grad, saved.input);
        // Sum of the three input gradients, byte placeholder: per token reads 3·hidden·2, writes hidden·2.
        let input_grad = op::elementwise("moe.input_grad_add", &[routed_input_grad, shared_input_grad, router_input_grad], vec![self.hidden.clone()],
            ACTIVATION_DTYPE);
        let mut dense_grads = vec![router_grad];
        dense_grads.extend(shared_grads);
        (input_grad, dense_grads, vec![gate_up_weight_grad, down_grad])
    }
}
