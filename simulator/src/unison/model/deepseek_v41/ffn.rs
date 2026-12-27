//! MoE FFN。三种拓扑：
//! - TP：每个 GPU 有全部行，只算自己的专家和自己那份共享专家，最后 all-reduce；
//! - DP + vLLM：各 rank 路由自己的行，全部行收到每个 GPU，专家算完再散回去；共享专家在自己的 rank 上算；
//! - DeepInfer：DeepGEMM 的 mega MoE 一次发射跨整个 EP 组，共享专家也在里面。

use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::mega_mhc::SF_LAYOUT_MEGA_MOE;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::dsl::{self, AsyncStream, Tensor};
use crate::unison::op::{self, ExpertGroup, ExpertParallelGroup, ExpertRouting, ExpertWeights, FusedSharedExperts, GemmOutput, MegaMoeRankInputs, MhcBoundary};
use crate::worklet::deepseek_v41_common::SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD;

use super::attention::{beside, Geometry, ResidualStream, SublayerInput, MHC_STREAM, ROWS, SERIAL};
use super::batch::{has_rows, RUNS};

const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream::new("shared_experts");
/// MXFP8 / MXFP4 的一个 scale 管几个元素。
const MX_GROUP: u32 = 32;

/// 专家怎么放、怎么跨 GPU 交换。
#[derive(Clone, Debug)]
pub enum MoeExchange {
    /// 每个 GPU 有全部行。
    TensorParallel { expert_ranks: u32, demand: ExpertDemand },
    /// 各 rank 的行收到每个 GPU。
    AllGather { group: ExpertParallelGroup, demand: ExpertDemand },
    /// 一次 mega MoE 发射。group.demand 由各层换成自己的。
    MegaMoe(ExpertGroup),
}

pub struct MoeBlock {
    geometry: Geometry,
    exchange: MoeExchange,
    mhc: MhcBoundary,
    router: Tensor,
    experts: ExpertWeights,
    shared_gate_up: Tensor,
    shared_down: Tensor,
}

/// 交换之前一个 rank 的结果。
pub struct RankLocal {
    input: SublayerInput,
    quantized: Tensor,
    /// top-k 权重和 ID。
    selected: Tensor,
    /// 行多时共享专家在这里串行算完。
    serial_shared: Option<Tensor>,
}

fn few_rows() -> BatchPredicate {
    BatchPredicate::row_count_at_most(ROWS, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD)
}

impl MoeBlock {
    pub fn new(name: &str, layer: u32, geometry: &Geometry, exchange: &MoeExchange) -> Self {
        let model = &geometry.model;
        let ranks = geometry.tensor_parallel.rank_count;
        let hidden = geometry.hidden.clone();
        let num_experts = Dim::param("num_experts", model.num_experts);
        let intermediate = Dim::param("moe_intermediate", model.moe_intermediate_size);
        let shared_local = Dim::lit(model.num_shared_experts * model.moe_intermediate_size / ranks);
        let exchange = match exchange {
            // 强制均衡不看分布：各层是同一个 kernel，可以折叠。
            MoeExchange::MegaMoe(group) if matches!(group.placement, SlotPlacement::ForcedBalance { .. }) => MoeExchange::MegaMoe(ExpertGroup {
                demand: ExpertDemand::uniform(model.num_experts),
                skew_demand: None,
                ..group.clone()
            }),
            MoeExchange::MegaMoe(group) => MoeExchange::MegaMoe(ExpertGroup {
                demand: group.demand.layer(layer as usize).expect("构建部署时已检查每层的专家分布"),
                ..group.clone()
            }),
            other => other.clone(),
        };
        let local_experts = match &exchange {
            MoeExchange::TensorParallel { expert_ranks, .. } => num_experts.clone() / *expert_ranks,
            MoeExchange::AllGather { group, .. } => num_experts.clone() / group.rank_count,
            MoeExchange::MegaMoe(group) => Dim::lit(group.physical_slots() / group.rank_count),
        };
        let weight = |local: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("{name}.{local}.weight"), shape, dtype);
        MoeBlock {
            mhc: geometry.mhc_boundary(name, "ffn", "input_norm"),
            router: weight("gate", vec![if matches!(exchange, MoeExchange::MegaMoe(_)) { Dim::lit(model.num_experts) } else { num_experts }, hidden.clone()], DType::Bf16),
            experts: ExpertWeights {
                gate_up: weight("experts.gate_up", vec![local_experts.clone(), 2 * intermediate.clone(), hidden.clone()], DType::Mxfp4E2m1),
                down: weight("experts.down", vec![local_experts, hidden.clone(), intermediate], DType::Mxfp4E2m1),
                score_bias: None,
            },
            shared_gate_up: weight("shared.gate_up", vec![2 * shared_local.clone(), hidden.clone()], DType::Mxfp8E4m3),
            shared_down: weight("shared.down", vec![hidden, shared_local], DType::Mxfp8E4m3),
            geometry: geometry.clone(),
            exchange,
        }
    }

    fn routing(&self, demand: &ExpertDemand) -> ExpertRouting {
        ExpertRouting {
            num_experts: Dim::param("num_experts", self.geometry.model.num_experts),
            top_k: self.geometry.model.top_k,
            n_group: 1,
            topk_group: 1,
            // router 已经乘过 routed scaling。
            scaling_numerator: 1,
            scaling_denominator: 1,
            method: "precomputed_dsv4".into(),
            demand: demand.clone(),
            gated_activation: None,
            extra_token_points: Vec::new(),
            rule: self.geometry.constants.routing.clone(),
            swiglu_limit: self.geometry.constants.swiglu_limit,
        }
    }

    /// 选专家、把激活量化成 MXFP8。
    fn route(&self, input: SublayerInput) -> (Tensor, Tensor) {
        let top_k = Dim::param("top_k", self.geometry.model.top_k);
        let logits = op::gemm_fp32_output("ffn.routed.gate", input.bf16, self.router);
        let selected = op::row_stream("ffn.routed.topk", ROWS, &[logits], &[("selected", vec![2 * top_k.clone()], DType::Fp32)])[0];
        dsl::define_parts(selected, &[("weights", top_k.clone()), ("ids", top_k)]);
        let hidden = self.geometry.hidden.clone();
        let written = [("data", vec![hidden.clone()], DType::Fp8E4m3), ("scales", vec![hidden / MX_GROUP], DType::Fp8E4m3)];
        let quantized = op::row_stream("ffn.routed.input_quant", ROWS, &[input.bf16], &written)[0];
        (selected, op::viewed_as("ffn.routed.quantized", quantized, quantized.shape(), DType::Mxfp8E4m3))
    }

    fn shared(&self, input: SublayerInput, suffix: &str) -> Tensor {
        let gate_up = op::gemm(&format!("ffn.shared.gate_up{suffix}"), input.mxfp8, self.shared_gate_up.transposed(), GemmOutput::New);
        let activated = op::row_stream(&format!("ffn.shared.act{suffix}"), ROWS, &[gate_up], &[("output", vec![self.shared_down.last_dim()], DType::Bf16)])[0];
        let quantized = op::quantized_by_producer("ffn.shared.act.mxfp8", activated, DType::Mxfp8E4m3);
        op::gemm(&format!("ffn.shared.down{suffix}"), quantized, self.shared_down.transposed(), GemmOutput::New)
    }

    /// 最忙的 rank 的专家。补齐的行 ID 为 −1，不进专家：行数是真实的行。
    fn busiest_experts(&self, quantized: Tensor, selected: [Tensor; 2], demand: &ExpertDemand) -> Tensor {
        let scheduled = |value: Tensor| dsl::view_with_rows(value, RowCountSource::Tokens, "ffn.routed.scheduled");
        dsl::when(&has_rows(RowCountSource::Tokens), || {
            op::gathered_fused_moe("ffn.routed.experts", scheduled(quantized), DType::Bf16, MX_GROUP, &selected.map(scheduled), self.experts, &self.routing(demand), 0)
        })
    }

    fn add_residual(&self, routed: Tensor, shared: Tensor) -> Tensor {
        op::row_stream("ffn.residual_add", ROWS, &[routed, shared], &[("output", vec![self.geometry.hidden.clone()], DType::Bf16)])[0]
    }

    pub fn is_rank_local(&self) -> bool {
        matches!(self.exchange, MoeExchange::TensorParallel { .. })
    }

    /// TP：整个子层都在自己的 GPU 上。
    pub fn forward(&self, stream: &mut ResidualStream) {
        let MoeExchange::TensorParallel { demand, .. } = &self.exchange else { panic!("跨 rank 的 MoE 分成 rank_local 和 exchange 两段") };
        let geometry = &self.geometry;
        let output = geometry.boundary("ffn", stream, &self.mhc, SF_LAYOUT_MEGA_MOE, |input| {
            let shared = |suffix: &str| self.shared(input, suffix);
            let (routed, shared) = beside(geometry.has_streams(), &few_rows(), &[(SHARED_EXPERTS_STREAM, &shared)], || {
                let (selected, quantized) = self.route(input);
                let routed = self.busiest_experts(quantized, [dsl::part(selected, "weights"), dsl::part(selected, "ids")], demand);
                dsl::view_with_rows(routed, ROWS, "ffn.routed.output")
            });
            geometry.all_reduce("ffn.tp_all_reduce", self.add_residual(routed, shared[0]))
        });
        stream.pending = output;
    }

    /// 交换之前，在每个 rank 自己的批次上。
    pub fn rank_local(&self, stream: &mut ResidualStream) -> RankLocal {
        let input = self.geometry.enter("ffn", stream, &self.mhc, SF_LAYOUT_MEGA_MOE);
        match &self.exchange {
            MoeExchange::MegaMoe(group) => {
                let selected = op::mega_gate("ffn.routed.mega_gate", input.bf16, self.router, group);
                RankLocal { input, quantized: input.mxfp8, selected, serial_shared: None }
            }
            _ => {
                let (selected, quantized) = self.route(input);
                let serial_shared = dsl::when(&few_rows().negated(), || self.shared(input, SERIAL));
                RankLocal { input, quantized, selected, serial_shared: Some(serial_shared) }
            }
        }
    }

    /// 整组一起的一段。流的 pending 换成各 rank 的输出。
    pub fn exchange(&self, locals: &[RankLocal], streams: &mut [ResidualStream]) {
        match &self.exchange {
            MoeExchange::TensorParallel { .. } => panic!("TP 没有跨 rank 的交换"),
            MoeExchange::MegaMoe(group) => {
                let shared = FusedSharedExperts { count: self.geometry.model.num_shared_experts, weights: vec![self.shared_gate_up, self.shared_down] };
                let experts = [self.experts.gate_up, self.experts.down];
                let ranks: Vec<_> = locals.iter().map(|local| MegaMoeRankInputs { activations: local.quantized, selected: std::slice::from_ref(&local.selected), experts: &experts }).collect();
                let outputs = op::mega_moe("ffn.routed.mega_moe", &ranks, ROWS, Some(shared), DType::Mxfp8E4m3, group, false);
                streams.iter_mut().zip(outputs).for_each(|(stream, output)| stream.pending = output);
            }
            MoeExchange::AllGather { group, demand } => {
                let ranks = group.rank_count;
                let runs = BatchPredicate::flag(RUNS);
                // 各 rank 的共享专家（行少时）和混合系数在旁边的 stream 上，和收、算、散同时跑。
                let (shared_done, concurrent_shared) = dsl::start_async(SHARED_EXPERTS_STREAM, || {
                    dsl::per_rank_with_local_batch(ranks, |rank| dsl::when(&runs, || dsl::when(&few_rows(), || self.shared(locals[rank as usize].input, ""))))
                });
                let (mixes_done, _) = dsl::start_async(MHC_STREAM, || {
                    dsl::per_rank_with_local_batch(ranks, |rank| dsl::when(&runs, || self.geometry.next_mixes("ffn", &streams[rank as usize], &self.mhc)))
                });
                let of_ranks = |value: &dyn Fn(&RankLocal) -> Tensor| locals.iter().map(value).collect::<Vec<_>>();
                let (gathered, weights, ids) = op::moe_ep_quantized_all_gather("ffn.routed.all_gather", &of_ranks(&|local| local.quantized),
                    &of_ranks(&|local| dsl::part(local.selected, "weights")), &of_ranks(&|local| dsl::part(local.selected, "ids")), group);
                let partial = self.busiest_experts(gathered, [weights, ids], demand);
                let partial = dsl::view_with_rows(partial, RowCountSource::GatheredTokens, "ffn.routed.partial");
                let routed = op::moe_ep_reduce_scatter("ffn.routed.reduce_scatter", &vec![partial; ranks as usize], ROWS, group);
                dsl::wait(shared_done);
                dsl::wait(mixes_done);
                let outputs = dsl::per_rank_with_local_batch(ranks, |rank| {
                    let rank = rank as usize;
                    dsl::when(&runs, || {
                        let shared = dsl::select(&few_rows(), concurrent_shared[rank], locals[rank].serial_shared.unwrap(), "ffn.shared.output");
                        self.add_residual(routed[rank], shared)
                    })
                });
                streams.iter_mut().zip(outputs).for_each(|(stream, output)| stream.pending = output);
            }
        }
    }
}
