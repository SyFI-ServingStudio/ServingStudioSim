//! FFN 子层的训练：dense MLP（前 3 层）、MoE（router + 共享专家 + EP 的 routed experts），一个 rank 的视角。
//!
//! - dense MLP 和共享专家：普通 gemm，backward 是 dgrad + wgrad（wgrad 写新的 fp32 完整梯度，之后 reduce-scatter）。
//! - MoE：fp32 输出的 router gemm → top-8 → EP dispatch（`moe_alltoall`）→ grouped_gemm(gate‖up) → SwiGLU →
//!   grouped_gemm(down) → combine。backward 的 dgrad 复用 `grouped_gemm`，wgrad 是新契约 `grouped_gemm_wgrad`。
//!   以后的另一种写法：mega_moe（dispatch、两个专家 gemm、combine 融合成一个 kernel），这一版不做。
//!
//! 近似（注释即建模决策）：
//! - 路由按均匀分布（每个本地专家的负载 1e6 / 288 ppm），EP rank 间均衡；
//! - router 的 weight 是 bf16 参数（配置 `moe_router_dtype: float32` 说 router 在 fp32 里算，这里只让输出是 fp32）；
//!   router 的 score bias（noaux_tc）没有建成参数；
//! - top-k、SwiGLU、它们的 backward、几处梯度相加是 elementwise 字节占位，每处注释读写；
//! - 共享专家和 routed experts 串行（不在另一条 stream 上重叠）；
//! - EP 组跨节点（EP16）时 all-to-all 用 `op::moe_alltoall_across_nodes`（DeepEP internode 式：RDMA 段按 `p2p_inter` 计价，
//!   NVLink 转发段用节点内的 `moe_alltoall`，两段串行）；EP 组在节点内（EP8）时照旧用 `moe_alltoall`。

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

// ───────────────────────── dense MLP / 共享专家 ─────────────────────────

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
    /// name_prefix 是 slot 路径前缀（"dense_ffn"、"moe.shared_expert"）。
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
        let mut next = || gathered.next().expect("all-gather 的输出少于分片数");
        MlpWeights { gate_up: next(), down: next() }
    }

    pub fn forward(&self, weights: &MlpWeights, hidden: Tensor) -> (Tensor, MlpSaved) {
        let name_prefix = &self.name_prefix;
        let gate_up = op::gemm(&format!("{name_prefix}.gate_up"), hidden, weights.gate_up.transposed(), GemmOutput::New);
        // SwiGLU 字节占位：每 token 读 2·intermediate·2、写 intermediate·2（op::swiglu）。
        let activated = op::swiglu(&format!("{name_prefix}.activation"), gate_up, self.intermediate.clone());
        let output = op::gemm(&format!("{name_prefix}.down"), activated, weights.down.transposed(), GemmOutput::New);
        (output, MlpSaved { input: hidden, gate_up, activated })
    }

    /// 返回 (输入的梯度，完整 fp32 梯度 [gate_up, down])。
    pub fn backward(&self, weights: &MlpWeights, saved: &MlpSaved, output_grad: Tensor) -> (Tensor, Vec<Tensor>) {
        let name_prefix = &self.name_prefix;
        let activated_grad = op::gemm(&format!("{name_prefix}.down.dgrad"), output_grad, weights.down, GemmOutput::New);
        let down_grad = op::gemm_wgrad_new_gradient(&format!("{name_prefix}.down.wgrad"), output_grad, saved.activated);
        // SwiGLU backward 字节占位：每 token 读 activated 的梯度（intermediate·2）和 gate_up（2·intermediate·2），
        // 写 gate_up 的梯度（2·intermediate·2）。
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
    /// 本 EP rank 的本地专家 [本地专家, 2·moe_intermediate, hidden]，在专家组内分片。
    experts_gate_up: ShardedParameter,
    /// [本地专家, hidden, moe_intermediate]。
    experts_down: ShardedParameter,
    num_experts: Dim,
    top_k: Dim,
    intermediate: Dim,
    hidden: Dim,
    expert_parallel: ExpertParallelTraining,
    /// EP 组跨节点时 all-to-all 分两段用。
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

    /// EP 的 all-to-all：EP 组跨节点时用两段的 `moe_alltoall_across_nodes`，节点内用 `moe_alltoall`。
    fn alltoall(&self, name: &str, input: Tensor, routing: Tensor, output_shape: Vec<Extent>, direction: MoeAlltoallDirection) -> Tensor {
        match self.expert_parallel.group.fabric {
            Fabric::Infiniband => op::moe_alltoall_across_nodes(name, input, routing, output_shape, direction, &self.expert_parallel, self.gpus_per_node,
                &self.cross_node_profile_gpu),
            _ => moe_train::moe_alltoall(name, input, routing, output_shape, direction, &self.expert_parallel),
        }
    }

    /// 稠密组的分片（router、共享专家），顺序同 [`weights_from`](Self::weights_from) 和 backward 的梯度。
    pub fn dense_shards(&self) -> Vec<&ShardedParameter> {
        let mut shards = vec![&self.router];
        shards.extend(self.shared_expert.shards());
        shards
    }

    /// 专家组的分片。
    pub fn expert_shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.experts_gate_up, &self.experts_down]
    }

    pub fn weights_from(&self, dense: &mut impl Iterator<Item = Tensor>, experts: &mut impl Iterator<Item = Tensor>) -> MoeWeights {
        let router = dense.next().expect("all-gather 的输出少于分片数");
        let shared_expert = self.shared_expert.weights_from(dense);
        let mut next_expert = || experts.next().expect("专家 all-gather 的输出少于分片数");
        MoeWeights { router, shared_expert, experts_gate_up: next_expert(), experts_down: next_expert() }
    }

    /// 专家侧的 shape [Tokens, top_k, 宽]。
    fn expert_rows(&self, width: Dim) -> Vec<Extent> {
        vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.top_k.clone()), Extent::Fixed(width)]
    }

    fn token_rows(&self) -> Vec<Extent> {
        vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.hidden.clone())]
    }

    pub fn forward(&self, weights: &MoeWeights, hidden: Tensor) -> (Tensor, MoeSaved) {
        let router_logits = op::gemm_fp32_output("moe.router", hidden, weights.router);
        // top-k 字节占位：每 token 读 num_experts·4，写 top_k 个权重和 top_k 个下标（各 4 字节）。
        let routing = op::elementwise("moe.router_topk", &[router_logits], vec![2 * self.top_k.clone()], DType::Fp32);
        let dispatched = self.alltoall("moe.dispatch", hidden, routing, self.expert_rows(self.hidden.clone()), MoeAlltoallDirection::Dispatch);
        let gate_up = moe_train::grouped_gemm("moe.experts.gate_up", dispatched, weights.experts_gate_up, &self.expert_parallel);
        // 专家侧 SwiGLU 字节占位：每 token 读 top_k·2·intermediate·2、写 top_k·intermediate·2。
        let activated = op::elementwise("moe.experts.activation", &[gate_up], vec![self.top_k.clone(), self.intermediate.clone()], ACTIVATION_DTYPE);
        let expert_output = moe_train::grouped_gemm("moe.experts.down", activated, weights.experts_down, &self.expert_parallel);
        let combined = self.alltoall("moe.combine", expert_output, routing, self.token_rows(), MoeAlltoallDirection::Combine);
        let (shared_output, shared_expert) = self.shared_expert.forward(&weights.shared_expert, hidden);
        // 共享专家与 routed 的和字节占位：每 token 读 2·hidden·2、写 hidden·2。
        let output = op::elementwise("moe.output_add", &[combined, shared_output], vec![self.hidden.clone()], ACTIVATION_DTYPE);
        (output, MoeSaved { input: hidden, router_logits, routing, dispatched, gate_up, activated, shared_expert })
    }

    /// 返回 (输入的梯度，稠密组的完整 fp32 梯度（顺序同 [`dense_shards`](Self::dense_shards)），专家组的完整 fp32 梯度)。
    pub fn backward(&self, weights: &MoeWeights, saved: &MoeSaved, output_grad: Tensor) -> (Tensor, Vec<Tensor>, Vec<Tensor>) {
        let (shared_input_grad, shared_grads) = self.shared_expert.backward(&weights.shared_expert, &saved.shared_expert, output_grad);
        // combine 的 backward：输出梯度按 dispatch 的方向发往专家。
        let expert_output_grad = self.alltoall("moe.combine.backward", output_grad, saved.routing, self.expert_rows(self.hidden.clone()),
            MoeAlltoallDirection::Dispatch);
        let activated_grad = moe_train::grouped_gemm_dgrad("moe.experts.down.dgrad", expert_output_grad, weights.experts_down, &self.expert_parallel);
        let down_grad = moe_train::grouped_gemm_wgrad("moe.experts.down.wgrad", expert_output_grad, saved.activated, &self.expert_parallel);
        // 专家侧 SwiGLU backward 字节占位：每 token 读 activated 的梯度（top_k·intermediate·2）和 gate_up（top_k·2·intermediate·2），
        // 写 gate_up 的梯度（top_k·2·intermediate·2）。
        let gate_up_grad = op::elementwise("moe.experts.activation.backward", &[activated_grad, saved.gate_up],
            vec![self.top_k.clone(), 2 * self.intermediate.clone()], ACTIVATION_DTYPE);
        let dispatched_grad = moe_train::grouped_gemm_dgrad("moe.experts.gate_up.dgrad", gate_up_grad, weights.experts_gate_up, &self.expert_parallel);
        let gate_up_weight_grad = moe_train::grouped_gemm_wgrad("moe.experts.gate_up.wgrad", gate_up_grad, saved.dispatched, &self.expert_parallel);
        // dispatch 的 backward：专家侧的输入梯度按 combine 的方向发回、在本地按 token 相加。
        let routed_input_grad = self.alltoall("moe.dispatch.backward", dispatched_grad, saved.routing, self.token_rows(), MoeAlltoallDirection::Combine);
        // top-k 权重的梯度和 router logits 的梯度字节占位：每 token 读输出梯度（hidden·2，求每个专家输出与它的内积；
        // 专家输出本身没有再读，偏少 top_k·hidden·2）、top-k 结果（2·top_k·4）和 logits（num_experts·4），写 logits 的梯度（num_experts·2）。
        let logits_grad = op::elementwise("moe.router_topk.backward", &[output_grad, saved.routing, saved.router_logits], vec![self.num_experts.clone()],
            ACTIVATION_DTYPE);
        let router_input_grad = op::gemm("moe.router.dgrad", logits_grad, weights.router, GemmOutput::New);
        let router_grad = op::gemm_wgrad_new_gradient("moe.router.wgrad", logits_grad, saved.input);
        // 三路输入梯度相加字节占位：每 token 读 3·hidden·2、写 hidden·2。
        let input_grad = op::elementwise("moe.input_grad_add", &[routed_input_grad, shared_input_grad, router_input_grad], vec![self.hidden.clone()],
            ACTIVATION_DTYPE);
        let mut dense_grads = vec![router_grad];
        dense_grads.extend(shared_grads);
        (input_grad, dense_grads, vec![gate_up_weight_grad, down_grad])
    }
}
