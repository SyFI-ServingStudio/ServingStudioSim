//! FFN 子层：dense MLP 和 MoE 的各段（router、共享专家、一个 EP rank 的 routed experts），一个 rank 的视角。
//! 照 `worklet/vllm_glm52_dense_ffn_local.rs`、`glm52_moe_router_local.rs`、`vllm_glm52_shared_expert_local.rs`、
//! `nvfp4_moe_local.rs` / `bf16_moe_local.rs`。

use crate::unison::model::glm52::config::Glm52ModelCfg;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::dsl::{self, AsyncStream, Tensor};
use crate::unison::op::math::RoutingRule;
use crate::unison::op::{self, ExpertRouting, ExpertWeights, GemmOutput};

/// 共享专家在 aux stream 上和 routed experts 重叠的行数上限（vLLM `shared_experts.py`）。
/// Why no call adds the shared experts to the routed ones.
pub const SHARED_EXPERTS_NOT_ADDED: &str = "the engine adds the shared experts' output to the routed output; the addition is not recorded";
const SHARED_EXPERTS_STREAM_MAX_ROWS: u32 = 256;
/// 不建模两条 stream 的争用（同原 arch 的 overlap = 1）。
pub const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream::new("shared_experts");
pub const NVFP4_GROUP: u32 = 16;

/// SwiGLU MLP：gate‖up → SiLU·mul → down。权重是 fp8 时每个 gemm 之前先量化激活。
pub struct SwigluMlp {
    name: String,
    gate_up: Tensor,
    down: Tensor,
    intermediate: Dim,
}

impl SwigluMlp {
    /// intermediate 是这个 rank 的宽度。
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
        let activated = op::swiglu(&format!("{}.act_and_mul", self.name), gate_up, self.intermediate.clone());
        self.linear("down", activated, self.down)
    }
}

/// 78 层主体和 MTP 层共用的路由规则（checkpoint 的 sigmoid 打分、单组 top-8、输出乘 5/2）。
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

/// routed experts 怎么分到各 GPU。
#[derive(Clone, Copy, Debug)]
pub enum ExpertSplit {
    /// 每个 rank 拿一部分专家，每个专家是完整的（EP）。
    ByExpert { rank_count: u32 },
    /// 每个 rank 都有全部专家，各切一段宽度（TP）；各 rank 一样，只写一份。
    ByWidth { rank_count: u32 },
}

pub struct MoeWeights {
    pub router: Tensor,
    pub shared_experts: SwigluMlp,
    pub shared_expert_count: u32,
    /// 每个 EP rank 一份完整专家，按负载排名（0 = 最忙）。
    pub experts: Vec<ExpertWeights>,
    pub routing: ExpertRouting,
}

impl MoeWeights {
    /// shared_tensor_parallel_size 是切共享专家宽度的 rank 数。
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

    /// 路由打分。vLLM 的 router 在每个 rank 上是完整一份、不量化。
    pub fn router_logits(&self, input: Tensor) -> Tensor {
        op::gemm("moe.router", input, self.router.transposed(), GemmOutput::New)
    }

    /// 共享专家和 routed experts 重叠的迭代。
    pub fn shared_experts_overlap(row_count_source: RowCountSource) -> BatchPredicate {
        BatchPredicate::row_count_at_most(row_count_source, SHARED_EXPERTS_STREAM_MAX_ROWS)
    }

    /// 一个 EP rank 在自己有全部行时的专家：共享专家（行数少时在 aux stream 上与 routed 重叠，否则排在后面）和它那份 routed experts。
    /// 返回 routed 的输出。两者相加不在录制里，后面的 all-reduce 直接读这个张量。
    pub fn shared_and_routed(&self, input: Tensor, router_logits: Tensor, rank: u32) -> Tensor {
        let overlap = Self::shared_experts_overlap(RowCountSource::Tokens);
        let (shared_done, _) = dsl::start_async(SHARED_EXPERTS_STREAM, || dsl::when(&overlap, || self.shared_experts.forward(input)));
        let experts = self.experts[rank as usize];
        let routed = if experts.down.dtype() == input.dtype() {
            op::bf16_fused_moe("moe.routed_experts", input, router_logits, experts, &self.routing, rank)
        } else {
            let quantized = op::nvfp4_quant("moe.routed_input_quant", input, NVFP4_GROUP, "linear_e4m3");
            op::fused_moe("moe.routed_experts", input, quantized, NVFP4_GROUP, router_logits, experts, &self.routing, rank)
        };
        dsl::wait(shared_done);
        dsl::when(&overlap.negated(), || self.shared_experts.forward(input));
        dsl::omitted_launch("moe.add_shared", &[routed], SHARED_EXPERTS_NOT_ADDED);
        routed
    }
}
