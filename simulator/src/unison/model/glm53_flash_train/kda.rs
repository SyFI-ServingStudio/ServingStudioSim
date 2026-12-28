//! Training of the KDA sublayer (CP), as one rank sees it. Forward has the shapes and ops of inference in `glm53_flash_tp/kda.rs` (heads
//! are not split, CP splits only tokens), except the ops that depend on the batch's prefill list and request state (`op::kda_train`).
//!
//! CP: the local tokens are two zigzag segments, each running the chunk forward from a zero state. The segments' final states are
//! all-gathered in the CP group and the prefix correction folds in the states of all earlier segments (byte placeholder). Backward mirrors
//! this: the correction's backward gives the gradient of each segment's initial state, all-gathered in the CP group and passed to the
//! chunk backward as the final-state gradient. How real frameworks do CP for KDA (KCP / FLA) is unverified.
//!
//! Approximations (modeling decisions): the small parameters (short convolution weight, A_log, dt_bias, gated norm weight; tens of KiB per
//! layer) are not modeled and have no gradient; the last 3 tokens a segment's short convolution needs from the neighbor rank are not
//! exchanged; the beta sigmoid, gated norm, short convolution backward and gradient concat are elementwise byte placeholders.

use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::kda_train;
use crate::unison::op::{self, CommunicationGroup, GemmOutput};

use super::sharding::{ShardedParameter, ShardingPlan};

/// CP zigzag: each rank holds two sequence segments of equal length.
pub const SEGMENTS_PER_RANK: u32 = 2;

pub struct KdaTrainBlock {
    in_proj: ShardedParameter,
    f_b_proj: ShardedParameter,
    g_b_proj: ShardedParameter,
    o_proj: ShardedParameter,
    num_heads: Dim,
    value_width: Dim,
    gate_rank: Dim,
    conv_kernel_size: Dim,
    context_parallel: CommunicationGroup,
}

/// Full weights after the all-gather.
pub struct KdaWeights {
    in_proj: Tensor,
    f_b_proj: Tensor,
    g_b_proj: Tensor,
    o_proj: Tensor,
}

impl KdaWeights {
    pub fn all(&self) -> Vec<Tensor> {
        vec![self.in_proj, self.f_b_proj, self.g_b_proj, self.o_proj]
    }
}

/// Forward tensors that backward reads after the in-layer recompute.
pub struct KdaSaved {
    input: Tensor,
    projected: Tensor,
    output_gate: Tensor,
    convolved: Tensor,
    beta: Tensor,
    forget_gate: Tensor,
    gathered_states: Tensor,
    corrected: Tensor,
    gated: Tensor,
}

impl KdaTrainBlock {
    pub fn new(layer: usize, model: &Glm53FlashModelCfg, plan: &ShardingPlan, context_parallel: CommunicationGroup) -> Self {
        let hidden = Dim::param("hidden", model.hidden);
        let num_heads = Dim::param("kda_heads", model.kda_num_heads);
        let head_dim = Dim::param("kda_head_dim", model.kda_head_dim);
        let gate_rank = Dim::param("kda_gate_rank", model.kda_head_dim);
        let value_width = num_heads.clone() * head_dim.clone();
        // One in_proj gemm computes q‖k‖v, the per-head beta and the low-rank inputs of the two gates.
        let in_proj_width = 3 * value_width.clone() + num_heads.clone() + 2 * gate_rank.clone();
        let prefix = format!("layers.{layer}.kda");
        KdaTrainBlock {
            in_proj: plan.dense_parameter(&format!("{prefix}.in_proj.weight"), vec![in_proj_width, hidden.clone()]),
            f_b_proj: plan.dense_parameter(&format!("{prefix}.f_b_proj.weight"), vec![value_width.clone(), gate_rank.clone()]),
            g_b_proj: plan.dense_parameter(&format!("{prefix}.g_b_proj.weight"), vec![value_width.clone(), gate_rank.clone()]),
            o_proj: plan.dense_parameter(&format!("{prefix}.o_proj.weight"), vec![hidden, value_width.clone()]),
            num_heads,
            value_width,
            gate_rank,
            conv_kernel_size: Dim::param("short_conv_kernel_size", model.short_conv_kernel_size),
            context_parallel,
        }
    }

    /// Shards of the dense group, in the order of [`weights_from`](Self::weights_from) and of backward's gradients. All have a gradient.
    pub fn shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.in_proj, &self.f_b_proj, &self.g_b_proj, &self.o_proj]
    }

    pub fn weights_from(&self, gathered: &mut impl Iterator<Item = Tensor>) -> KdaWeights {
        let mut next = || gathered.next().expect("all-gather returned fewer tensors than there are shards");
        KdaWeights { in_proj: next(), f_b_proj: next(), g_b_proj: next(), o_proj: next() }
    }

    /// Shape of the all-gathered final states: this rank's [segments, heads, head_dim, head_dim] with cp·segments as the first dimension.
    fn gathered_state_shape(&self, local_states: Tensor) -> Vec<Extent> {
        let mut shape = local_states.shape();
        shape[0] = Extent::Fixed(Dim::param("cp", self.context_parallel.rank_count) * SEGMENTS_PER_RANK);
        shape
    }

    /// hidden: [Tokens, hidden] (local tokens). Returns the o_proj output [Tokens, hidden].
    pub fn forward(&self, weights: &KdaWeights, hidden: Tensor) -> (Tensor, KdaSaved) {
        let width = self.value_width.clone();
        let projected = op::gemm("kda.in_proj", hidden, weights.in_proj.transposed(), GemmOutput::New);
        dsl::define_parts(projected, &[
            ("qkv", 3 * width.clone()),
            ("beta", self.num_heads.clone()),
            ("f_a", self.gate_rank.clone()),
            ("g_a", self.gate_rank.clone()),
        ]);
        let forget_gate = op::gemm("kda.f_b_proj", dsl::part(projected, "f_a"), weights.f_b_proj.transposed(), GemmOutput::New);
        let output_gate = op::gemm("kda.g_b_proj", dsl::part(projected, "g_a"), weights.g_b_proj.transposed(), GemmOutput::New);
        let convolved = kda_train::short_conv_train("kda.short_conv", dsl::part(projected, "qkv"), self.conv_kernel_size.clone(), SEGMENTS_PER_RANK);
        dsl::define_parts(convolved, &[("query", width.clone()), ("key", width.clone()), ("value", width.clone())]);
        let (query, key, value) = (dsl::part(convolved, "query"), dsl::part(convolved, "key"), dsl::part(convolved, "value"));
        // beta sigmoid, byte placeholder: per token reads heads·2, writes heads·4 (fp32).
        let beta = op::elementwise("kda.beta_sigmoid", &[dsl::part(projected, "beta")], vec![self.num_heads.clone()], DType::Fp32);
        let (chunk_output, final_states) = kda_train::kda_chunk_train_forward("kda.chunk", query, key, value, beta, forget_gate, SEGMENTS_PER_RANK);
        // Exchange final states over CP: per rank segments × heads × head_dim × head_dim × fp32 (2 × 64 × 128 × 128 × 4 = 8 MiB).
        let gathered_states = op::all_gather("kda.state_all_gather", final_states, self.gathered_state_shape(final_states), self.context_parallel);
        let corrected = kda_train::kda_prefix_correction("kda.prefix_correction", chunk_output, query, gathered_states);
        // gated norm, byte placeholder: per token reads the corrected output and the output gate (width·2 each), writes width·2.
        let gated = op::elementwise("kda.gated_norm", &[corrected, output_gate], vec![width], DType::Bf16);
        let output = op::gemm("kda.o_proj", gated, weights.o_proj.transposed(), GemmOutput::New);
        (output, KdaSaved { input: hidden, projected, output_gate, convolved, beta, forget_gate, gathered_states, corrected, gated })
    }

    /// Returns (gradient of hidden, full fp32 gradients in the order of [`shards`](Self::shards)).
    pub fn backward(&self, weights: &KdaWeights, saved: &KdaSaved, output_grad: Tensor) -> (Tensor, Vec<Tensor>) {
        let width = self.value_width.clone();
        let gated_grad = op::gemm("kda.o_proj.dgrad", output_grad, weights.o_proj, GemmOutput::New);
        let o_proj_grad = op::gemm_wgrad_new_gradient("kda.o_proj.wgrad", output_grad, saved.gated);
        // gated norm backward, byte placeholder: per token reads gated's gradient, corrected, output gate (width·2 each), writes 2·width·2.
        let gated_norm_grad = op::elementwise("kda.gated_norm.backward", &[gated_grad, saved.corrected, saved.output_gate], vec![2 * width.clone()], DType::Bf16);
        dsl::define_parts(gated_norm_grad, &[("corrected", width.clone()), ("output_gate", width.clone())]);
        let corrected_grad = dsl::part(gated_norm_grad, "corrected");
        let query = dsl::part(saved.convolved, "query");
        let (query_correction_grad, initial_state_grads) = kda_train::kda_prefix_correction_backward("kda.prefix_correction.backward", corrected_grad, query,
            saved.gathered_states, SEGMENTS_PER_RANK);
        // Exchange the initial-state gradients over CP: they are the final-state gradients of earlier segments (same size as in forward).
        let gathered_state_grads = op::all_gather("kda.state_grad_all_gather", initial_state_grads, self.gathered_state_shape(initial_state_grads), self.context_parallel);
        let core_grads = kda_train::kda_chunk_train_backward("kda.chunk.backward", corrected_grad, query, dsl::part(saved.convolved, "key"),
            dsl::part(saved.convolved, "value"), saved.beta, saved.forget_gate, gathered_state_grads, SEGMENTS_PER_RANK);
        // Sum of the two parts of dq: per token reads two of width·2, writes width·2.
        let query_grad = op::elementwise("kda.query_grad_add", &[dsl::part(core_grads, "query"), query_correction_grad], vec![width.clone()], DType::Bf16);
        // Short convolution backward, byte placeholder: per token reads q/k/v gradients and input (3·width·2 each), writes 3·width·2.
        let qkv_grad = op::elementwise("kda.short_conv.backward",
            &[query_grad, dsl::part(core_grads, "key"), dsl::part(core_grads, "value"), dsl::part(saved.projected, "qkv")], vec![3 * width.clone()], DType::Bf16);
        // beta sigmoid backward, byte placeholder: per token reads beta's gradient (heads·2) and beta (heads·4), writes heads·2.
        let beta_logits_grad = op::elementwise("kda.beta_sigmoid.backward", &[dsl::part(core_grads, "beta"), saved.beta], vec![self.num_heads.clone()], DType::Bf16);
        let forget_gate_grad = dsl::part(core_grads, "gate");
        let f_a_grad = op::gemm("kda.f_b_proj.dgrad", forget_gate_grad, weights.f_b_proj, GemmOutput::New);
        let f_b_proj_grad = op::gemm_wgrad_new_gradient("kda.f_b_proj.wgrad", forget_gate_grad, dsl::part(saved.projected, "f_a"));
        let output_gate_grad = dsl::part(gated_norm_grad, "output_gate");
        let g_a_grad = op::gemm("kda.g_b_proj.dgrad", output_gate_grad, weights.g_b_proj, GemmOutput::New);
        let g_b_proj_grad = op::gemm_wgrad_new_gradient("kda.g_b_proj.wgrad", output_gate_grad, dsl::part(saved.projected, "g_a"));
        // Concat of the in_proj output gradient (qkv ‖ beta ‖ f_a ‖ g_a): real frameworks write the parts into one preallocated buffer;
        // this is a byte placeholder for one copy (per token reads and writes the in_proj width·2 each).
        let projected_grad = op::elementwise("kda.in_proj_grad_concat", &[qkv_grad, beta_logits_grad, f_a_grad, g_a_grad],
            vec![saved.projected.last_dim()], DType::Bf16);
        let input_grad = op::gemm("kda.in_proj.dgrad", projected_grad, weights.in_proj, GemmOutput::New);
        let in_proj_grad = op::gemm_wgrad_new_gradient("kda.in_proj.wgrad", projected_grad, saved.input);
        (input_grad, vec![in_proj_grad, f_b_proj_grad, g_b_proj_grad, o_proj_grad])
    }
}
