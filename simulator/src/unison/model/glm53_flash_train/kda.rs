//! KDA 子层的训练（CP）：一个 rank 的视角。forward 的形状和 op 照推理的 `glm53_flash_tp/kda.rs`（不切头，CP 只切 token），
//! 只换掉依赖批次 prefill 列表和请求状态的那几个 op（`op::kda_train`）。
//!
//! CP：本地 token 是 zigzag 的两段，每段从零状态跑 chunk forward；各段末状态在 CP 组内 all-gather，前缀修正把前面各段
//! 的状态折进来（字节占位）。backward 对称：前缀修正的反向给出各段初始状态的梯度，CP 组内 all-gather 后作为段末状态的
//! 梯度交给 chunk backward。KDA 的 CP 实现（KCP / FLA）待 dev-explore-kernel 查证。
//!
//! 近似（注释即建模决策）：
//! - 短卷积 weight、A_log、dt_bias、gated norm weight 这几个小参数没有建成参数（每层几十 KiB），也没有梯度；
//! - 段首的短卷积要邻居 rank 的最后 3 个 token，这次点对点交换没有建模；
//! - beta 的 sigmoid、gated norm、短卷积 backward、梯度拼接按 elementwise 字节占位，每处注释读写。

use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::kda_train;
use crate::unison::op::{self, CommunicationGroup, GemmOutput};

use super::sharding::{ShardedParameter, ShardingPlan};

/// CP zigzag：每个 rank 持有两段等长的序列块。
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

/// all-gather 之后的完整权重。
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

/// 层内重算之后 backward 要读的 forward 张量。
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
        // in_proj 一次算出 q‖k‖v、每头的 beta 和两个门的低秩输入（同推理）。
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

    /// 稠密组的分片，顺序同 [`weights_from`](Self::weights_from) 和 backward 返回的梯度。都有梯度。
    pub fn shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.in_proj, &self.f_b_proj, &self.g_b_proj, &self.o_proj]
    }

    pub fn weights_from(&self, gathered: &mut impl Iterator<Item = Tensor>) -> KdaWeights {
        let mut next = || gathered.next().expect("all-gather 的输出少于分片数");
        KdaWeights { in_proj: next(), f_b_proj: next(), g_b_proj: next(), o_proj: next() }
    }

    /// 段末状态 all-gather 之后的 shape：本 rank 的 [段数, heads, head_dim, head_dim] 第一维换成 cp·段数。
    fn gathered_state_shape(&self, local_states: Tensor) -> Vec<Extent> {
        let mut shape = local_states.shape();
        shape[0] = Extent::Fixed(Dim::param("cp", self.context_parallel.rank_count) * SEGMENTS_PER_RANK);
        shape
    }

    /// hidden: [Tokens, hidden]（本地 token）。返回 o_proj 的输出 [Tokens, hidden]。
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
        // beta sigmoid 字节占位：每 token 读 heads·2、写 heads·4（fp32）。
        let beta = op::elementwise("kda.beta_sigmoid", &[dsl::part(projected, "beta")], vec![self.num_heads.clone()], DType::Fp32);
        let (chunk_output, final_states) = kda_train::kda_chunk_train_forward("kda.chunk", query, key, value, beta, forget_gate, SEGMENTS_PER_RANK);
        // CP 组内交换各段末状态：每 rank 段数 × heads × head_dim × head_dim × fp32（2 × 64 × 128 × 128 × 4 = 8 MiB）。
        let gathered_states = op::all_gather("kda.state_all_gather", final_states, self.gathered_state_shape(final_states), self.context_parallel);
        let corrected = kda_train::kda_prefix_correction("kda.prefix_correction", chunk_output, query, gathered_states);
        // gated norm 字节占位：每 token 读修正后的输出和输出门（各 width·2）、写 width·2。
        let gated = op::elementwise("kda.gated_norm", &[corrected, output_gate], vec![width], DType::Bf16);
        let output = op::gemm("kda.o_proj", gated, weights.o_proj.transposed(), GemmOutput::New);
        (output, KdaSaved { input: hidden, projected, output_gate, convolved, beta, forget_gate, gathered_states, corrected, gated })
    }

    /// 返回 (hidden 的梯度，完整 fp32 梯度：顺序同 [`shards`](Self::shards))。
    pub fn backward(&self, weights: &KdaWeights, saved: &KdaSaved, output_grad: Tensor) -> (Tensor, Vec<Tensor>) {
        let width = self.value_width.clone();
        let gated_grad = op::gemm("kda.o_proj.dgrad", output_grad, weights.o_proj, GemmOutput::New);
        let o_proj_grad = op::gemm_wgrad_new_gradient("kda.o_proj.wgrad", output_grad, saved.gated);
        // gated norm backward 字节占位：每 token 读 gated 的梯度、修正后的输出、输出门（各 width·2），写两者的梯度（2·width·2）。
        let gated_norm_grad = op::elementwise("kda.gated_norm.backward", &[gated_grad, saved.corrected, saved.output_gate], vec![2 * width.clone()], DType::Bf16);
        dsl::define_parts(gated_norm_grad, &[("corrected", width.clone()), ("output_gate", width.clone())]);
        let corrected_grad = dsl::part(gated_norm_grad, "corrected");
        let query = dsl::part(saved.convolved, "query");
        let (query_correction_grad, initial_state_grads) = kda_train::kda_prefix_correction_backward("kda.prefix_correction.backward", corrected_grad, query,
            saved.gathered_states, SEGMENTS_PER_RANK);
        // 各段初始状态的梯度在 CP 组内交换，成为前面各段末状态的梯度（与 forward 的状态交换同样大小）。
        let gathered_state_grads = op::all_gather("kda.state_grad_all_gather", initial_state_grads, self.gathered_state_shape(initial_state_grads), self.context_parallel);
        let core_grads = kda_train::kda_chunk_train_backward("kda.chunk.backward", corrected_grad, query, dsl::part(saved.convolved, "key"),
            dsl::part(saved.convolved, "value"), saved.beta, saved.forget_gate, gathered_state_grads, SEGMENTS_PER_RANK);
        // dq 两部分相加：每 token 读两份 width·2、写 width·2。
        let query_grad = op::elementwise("kda.query_grad_add", &[dsl::part(core_grads, "query"), query_correction_grad], vec![width.clone()], DType::Bf16);
        // 短卷积 backward 字节占位：每 token 读 q/k/v 的梯度和卷积输入（各 3·width·2），写卷积输入的梯度（3·width·2）。
        let qkv_grad = op::elementwise("kda.short_conv.backward",
            &[query_grad, dsl::part(core_grads, "key"), dsl::part(core_grads, "value"), dsl::part(saved.projected, "qkv")], vec![3 * width.clone()], DType::Bf16);
        // beta sigmoid backward 字节占位：每 token 读 beta 的梯度（heads·2）和 beta（heads·4），写 beta logits 的梯度（heads·2）。
        let beta_logits_grad = op::elementwise("kda.beta_sigmoid.backward", &[dsl::part(core_grads, "beta"), saved.beta], vec![self.num_heads.clone()], DType::Bf16);
        let forget_gate_grad = dsl::part(core_grads, "gate");
        let f_a_grad = op::gemm("kda.f_b_proj.dgrad", forget_gate_grad, weights.f_b_proj, GemmOutput::New);
        let f_b_proj_grad = op::gemm_wgrad_new_gradient("kda.f_b_proj.wgrad", forget_gate_grad, dsl::part(saved.projected, "f_a"));
        let output_gate_grad = dsl::part(gated_norm_grad, "output_gate");
        let g_a_grad = op::gemm("kda.g_b_proj.dgrad", output_gate_grad, weights.g_b_proj, GemmOutput::New);
        let g_b_proj_grad = op::gemm_wgrad_new_gradient("kda.g_b_proj.wgrad", output_gate_grad, dsl::part(saved.projected, "g_a"));
        // in_proj 输出梯度的拼接（qkv ‖ beta ‖ f_a ‖ g_a）：真实框架让各段直接写进一块预分配的缓冲；这里按一次拷贝的字节占位
        // （每 token 读写各 in_proj 宽度·2）。
        let projected_grad = op::elementwise("kda.in_proj_grad_concat", &[qkv_grad, beta_logits_grad, f_a_grad, g_a_grad],
            vec![saved.projected.last_dim()], DType::Bf16);
        let input_grad = op::gemm("kda.in_proj.dgrad", projected_grad, weights.in_proj, GemmOutput::New);
        let in_proj_grad = op::gemm_wgrad_new_gradient("kda.in_proj.wgrad", projected_grad, saved.input);
        (input_grad, vec![in_proj_grad, f_b_proj_grad, g_b_proj_grad, o_proj_grad])
    }
}
