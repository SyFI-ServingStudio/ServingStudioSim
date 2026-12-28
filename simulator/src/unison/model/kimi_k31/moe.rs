//! latent MoE：routed experts 在 latent 宽度上跑（down → experts → norm → up），共享专家在原宽度上跑，最后相加。

use crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::KimiK31ModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, AsyncStream, Tensor};
use crate::unison::op::{self, ExpertParallelGroup, ExpertRouting, ExpertWeights, GemmOutput};

use super::batch::{shared_experts_on_aux_stream, EXPERT_RANKS};
use super::model::TensorParallelGroup;

/// 不建模两条 stream 的争用（同原 arch 的 `STREAM_OVERLAP = 1`）。
const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream::new("shared_experts");
const NVFP4_GROUP: u32 = 16;
const NVFP4_SCALE_FORMAT: &str = "linear_e4m3";

/// SiTU-GLU MLP：dense 层是 bf16，共享专家是 MXFP8（激活在 gemm 里量化）。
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

/// 专家怎么分到各 GPU、跨 GPU 怎么通信。
pub enum MoeExchange {
    /// 纯 TP：每个 GPU 有全部行，算自己的专家，输出 all-reduce。
    TensorParallel(TensorParallelGroup),
    /// 序列并行：每个 GPU 只有自己的行，dispatch 收齐、combine 切回。
    ExpertParallel(ExpertParallelGroup),
}

pub struct LatentMoeBlock {
    router: Tensor,
    latent_down: Tensor,
    latent_norm: Tensor,
    latent_up: Tensor,
    shared_experts: GatedMlp,
    /// 每个 EP rank 一份，按负载排名（0 = 最忙）。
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
        // 纯 TP 在 fused MoE 里路由，bias 由它读；EP 的单组 top-k 按字节占位计价，没有列 bias。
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

    /// input: [PaddedTokens, hidden]。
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

    /// 路由、降到 latent、量化、experts。返回这个 GPU 的行 [PaddedTokens, latent]（纯 TP 时还没有跨 GPU 求和）。
    fn routed_experts(&self, input: Tensor) -> Tensor {
        // gate 只算一次：vLLM 的 `FusedMoEFactory` 没拿到 gate，不会重算 logits。
        let router_logits = op::router_gate("moe.router.gate", input, self.router);
        let rank_count = self.experts.len() as u32;
        match &self.exchange {
            MoeExchange::TensorParallel(_) => {
                let (latent, quantized) = self.quantized_latent(input);
                // 每个 rank 的部分和由后面的 all-reduce 相加；墙钟取最慢的 rank。
                dsl::own_rank("moe.ranks", dsl::per_rank(rank_count, |rank| {
                    op::fused_moe(&format!("moe.routed_rank{rank}"), latent, quantized, NVFP4_GROUP, router_logits, self.experts[rank as usize], &self.routing, rank)
                }))
            }
            MoeExchange::ExpertParallel(group) => {
                // 单组 top-k：读一行 logits，写 top_k 个 fp32 权重和 int32 ID（借 Fp32 表示 4 字节）。
                let top_k = Dim::param("top_k", self.routing.top_k);
                let selected = op::elementwise("moe.single_group_topk", &[router_logits], vec![2 * top_k.clone()], DType::Fp32);
                dsl::define_parts(selected, &[("weights", top_k.clone()), ("ids", top_k)]);
                let (latent, quantized) = self.quantized_latent(input);
                // 各 EP rank 的行数相同、程序相同，用这个 GPU 的张量代表每个 rank。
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
