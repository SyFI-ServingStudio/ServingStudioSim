//! The MoE FFN, in three topologies:
//! - TP: every GPU has all rows, runs its own experts and its share of the shared experts, then all-reduces;
//! - DP + vLLM (default): each rank routes its rows, every GPU gathers all rows, expert outputs are scattered back; shared experts stay local;
//! - DeepInfer or DP vLLM DSpark with deep_gemm_mega_moe: one launch of DeepGEMM's mega MoE spans the whole EP group, shared experts included.

use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::expert_placement::SlotPlacement;
use kernel::kernels::mega_mhc::SF_LAYOUT_MEGA_MOE;
use kernel::Dim;
use model_shared::cuda_graphs::PADDING_PRICED_AS_FREE;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, AsyncStream, Tensor};
use op::{self, ExpertGroup, ExpertParallelGroup, ExpertRouting, ExpertWeights, FusedSharedExperts, GemmOutput, MegaMoeRankInputs, MhcBoundary};
use crate::layers::attention::{Geometry, ResidualStream, SublayerInput, beside, MHC_STREAM, ROWS, SERIAL};
use crate::rules::batch::{has_rows, RUNS};
use crate::rules::vllm::{moe_rows_per_launch, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD};


const SHARED_EXPERTS_STREAM: AsyncStream = AsyncStream::new("shared_experts");
/// Elements per MXFP8 / MXFP4 scale.
const MX_GROUP: u32 = 32;

/// Where the experts are and how rows cross GPUs.
#[derive(Clone, Debug)]
pub enum MoeExchange {
    /// Every GPU has all rows.
    TensorParallel { expert_ranks: u32, demand: ExpertDemand },
    /// Every rank's rows are gathered on every GPU.
    AllGather { group: ExpertParallelGroup, demand: ExpertDemand },
    /// One mega MoE launch. Each layer replaces group.demand with its own.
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

/// One rank's results before the exchange.
pub struct RankLocal {
    input: SublayerInput,
    quantized: Tensor,
    /// Top-k weights and IDs.
    selected: Tensor,
    /// With many rows, the shared experts have already run serially here.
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
            // Forced balance ignores the distribution, so every layer has the same kernel and can fold.
            MoeExchange::MegaMoe(group) if matches!(group.placement, SlotPlacement::ForcedBalance { .. }) => MoeExchange::MegaMoe(ExpertGroup {
                demand: ExpertDemand::uniform(model.num_experts),
                skew_demand: None,
                ..group.clone()
            }),
            MoeExchange::MegaMoe(group) => MoeExchange::MegaMoe(ExpertGroup {
                demand: group.demand.layer(layer as usize).expect("the deployment build checked every layer's expert distribution"),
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
            // The router output already includes the routed scaling.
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

    /// Selects experts and quantizes the activations to MXFP8.
    fn route(&self, input: SublayerInput) -> (Tensor, Tensor) {
        let top_k = Dim::param("top_k", self.geometry.model.top_k);
        let logits = op::gemm_fp32_output("ffn.routed.gate", input.bf16, self.router);
        let selected = op::row_stream("ffn.routed.topk", ROWS, &[logits], &[("selected", vec![2 * top_k.clone()], DType::Fp32)])[0];
        dsl::define_parts(selected, &[("weights", top_k.clone()), ("ids", top_k)]);
        let hidden = self.geometry.hidden.clone();
        let written = [("data", vec![hidden.clone()], DType::Fp8E4m3), ("scales", vec![hidden / MX_GROUP], DType::Fp8E4m3)];
        let quantized = op::row_stream("ffn.routed.input_quant", ROWS, &[input.bf16], &written)[0];
        (selected, op::quantized_by_producer("ffn.routed.quantized", quantized, DType::Mxfp8E4m3))
    }

    fn shared(&self, input: SublayerInput, suffix: &str) -> Tensor {
        let gate_up = op::gemm(&format!("ffn.shared.gate_up{suffix}"), input.mxfp8, self.shared_gate_up.transposed(), GemmOutput::New);
        let activated = op::row_stream(&format!("ffn.shared.act{suffix}"), ROWS, &[gate_up], &[("output", vec![self.shared_down.last_dim()], DType::Bf16)])[0];
        let quantized = self.geometry.gemm_input("ffn.shared.act.mxfp8", activated);
        op::gemm(&format!("ffn.shared.down{suffix}"), quantized, self.shared_down.transposed(), GemmOutput::New)
    }

    /// The busiest rank's experts. Padded rows have ID −1 and reach no expert, so the row count is the real rows.
    fn busiest_experts(&self, quantized: Tensor, selected: [Tensor; 2], demand: &ExpertDemand) -> Tensor {
        dsl::when(&has_rows(RowCountSource::Tokens), || {
            let model = &self.geometry.model;
            let output = op::gathered_fused_moe("ffn.routed.experts", quantized, DType::Bf16, MX_GROUP, &selected, self.experts, &self.routing(demand), RowCountSource::Tokens, 0,
                Some(moe_rows_per_launch(model.top_k, model.num_experts)));
            dsl::approximate_last_call(PADDING_PRICED_AS_FREE);
            output
        })
    }

    fn add_residual(&self, routed: Tensor, shared: Tensor) -> Tensor {
        op::row_stream("ffn.residual_add", ROWS, &[routed, shared], &[("output", vec![self.geometry.hidden.clone()], DType::Bf16)])[0]
    }

    pub fn is_rank_local(&self) -> bool {
        matches!(self.exchange, MoeExchange::TensorParallel { .. })
    }

    /// TP: the whole sublayer runs on its own GPU.
    pub fn forward(&self, stream: &mut ResidualStream) {
        let MoeExchange::TensorParallel { demand, .. } = &self.exchange else { panic!("a MoE across ranks runs as rank_local and exchange") };
        let geometry = &self.geometry;
        let output = geometry.boundary("ffn", stream, &self.mhc, SF_LAYOUT_MEGA_MOE, |input| {
            let shared = |suffix: &str| self.shared(input, suffix);
            let (routed, shared) = beside(geometry.has_streams(), &few_rows(), &[(SHARED_EXPERTS_STREAM, &shared)], || {
                let (selected, quantized) = self.route(input);
                self.busiest_experts(quantized, [dsl::part(selected, "weights"), dsl::part(selected, "ids")], demand)
            });
            geometry.all_reduce("ffn.tp_all_reduce", self.add_residual(routed, shared[0]))
        });
        stream.pending = output;
    }

    /// The part before the exchange, on each rank's own batch.
    pub fn rank_local(&self, stream: &mut ResidualStream) -> RankLocal {
        let input = self.geometry.enter("ffn", stream, &self.mhc, SF_LAYOUT_MEGA_MOE);
        match &self.exchange {
            MoeExchange::MegaMoe(group) => {
                let selected = op::mega_gate("ffn.routed.mega_gate", input.bf16, self.router, group);
                if self.geometry.vllm().is_some() {
                    dsl::omitted_launch(
                        "ffn.routed.prepare_megamoe_inputs",
                        &[input.bf16, selected],
                        "vLLM quantizes activations into the DeepGEMM symmetric buffer before the exchange",
                    );
                }
                RankLocal { input, quantized: input.mxfp8, selected, serial_shared: None }
            }
            _ => {
                let (selected, quantized) = self.route(input);
                let serial_shared = dsl::when(&few_rows().negated(), || self.shared(input, SERIAL));
                RankLocal { input, quantized, selected, serial_shared: Some(serial_shared) }
            }
        }
    }

    /// vLLM computes the split mHC coefficients beside either EP exchange.
    fn start_mixes(&self, streams: &[ResidualStream]) -> dsl::AsyncHandle {
        let runs = BatchPredicate::flag(RUNS);
        dsl::start_async(MHC_STREAM, || {
            dsl::per_rank_with_local_batch(streams.len() as u32, |rank| {
                dsl::when(&runs, || self.geometry.next_mixes("ffn", &streams[rank as usize], &self.mhc))
            })
        })
        .0
    }

    /// The part the whole group runs together. Sets each stream's pending to its rank's output.
    pub fn exchange(&self, locals: &[RankLocal], streams: &mut [ResidualStream]) {
        #[derive(Debug, PartialEq)]
        enum Exchange { GatherScatter, MegaMoe }
        let chosen = match &self.exchange {
            MoeExchange::TensorParallel { .. } => panic!("TP has no exchange across ranks"),
            MoeExchange::AllGather { .. } => Exchange::GatherScatter,
            MoeExchange::MegaMoe(_) => Exchange::MegaMoe,
        };
        let outputs = dsl::variant("moe", chosen, [
            (Exchange::GatherScatter, &|| self.gather_scatter(locals, streams)),
            (Exchange::MegaMoe, &|| self.mega_moe(locals, streams)),
        ]);
        streams.iter_mut().zip(outputs).for_each(|(stream, output)| stream.pending = output);
    }

    fn mega_moe(&self, locals: &[RankLocal], streams: &[ResidualStream]) -> Vec<Tensor> {
        let MoeExchange::MegaMoe(group) = &self.exchange else { unreachable!() };
        let shared = FusedSharedExperts { count: self.geometry.model.num_shared_experts, weights: vec![self.shared_gate_up, self.shared_down] };
        let experts = [self.experts.gate_up, self.experts.down];
        let ranks: Vec<_> = locals.iter().map(|local| MegaMoeRankInputs { activations: local.quantized, selected: std::slice::from_ref(&local.selected), experts: &experts }).collect();
        // vLLM routes scheduled rows (including a dummy draft block), excluding graph padding and idle target rows.
        let mixes = self.geometry.vllm().map(|_| self.start_mixes(streams));
        let routed_rows = if self.geometry.vllm().is_some() { RowCountSource::Tokens } else { ROWS };
        let outputs = op::mega_moe("ffn.routed.mega_moe", &ranks, routed_rows, Some(shared), DType::Mxfp8E4m3, group, false);
        if let Some(done) = mixes {
            dsl::wait(done);
        }
        outputs
    }

    fn gather_scatter(&self, locals: &[RankLocal], streams: &[ResidualStream]) -> Vec<Tensor> {
        let MoeExchange::AllGather { group, demand } = &self.exchange else { unreachable!() };
        let ranks = group.rank_count;
        let runs = BatchPredicate::flag(RUNS);
        // Each rank's shared experts (with few rows) and mix coefficients run on side streams, beside gather, experts and scatter.
        let (shared_done, concurrent_shared) = dsl::start_async(SHARED_EXPERTS_STREAM, || {
            dsl::per_rank_with_local_batch(ranks, |rank| dsl::when(&runs, || dsl::when(&few_rows(), || self.shared(locals[rank as usize].input, ""))))
        });
        let mixes_done = self.start_mixes(streams);
        let of_ranks = |value: &dyn Fn(&RankLocal) -> Tensor| locals.iter().map(value).collect::<Vec<_>>();
        let (gathered, weights, ids) = op::moe_ep_quantized_all_gather("ffn.routed.all_gather", &of_ranks(&|local| local.quantized),
            &of_ranks(&|local| dsl::part(local.selected, "weights")), &of_ranks(&|local| dsl::part(local.selected, "ids")), group);
        let partial = self.busiest_experts(gathered, [weights, ids], demand);
        let routed = op::moe_ep_reduce_scatter("ffn.routed.reduce_scatter", &vec![partial; ranks as usize], ROWS, group);
        dsl::wait(shared_done);
        dsl::wait(mixes_done);
        dsl::per_rank_with_local_batch(ranks, |rank| {
            let rank = rank as usize;
            dsl::when(&runs, || {
                let shared = dsl::select(&few_rows(), concurrent_shared[rank], locals[rank].serial_shared.unwrap(), "ffn.shared.output");
                self.add_residual(routed[rank], shared)
            })
        })
    }
}
