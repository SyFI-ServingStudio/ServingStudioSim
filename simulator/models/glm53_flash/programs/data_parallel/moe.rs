//! The MoE sublayer under DP attention (vLLM's `allgather_reducescatter` + TRT-LLM experts; `prepare_finalize/naive_dp_ep.py`).
//!
//! ```text
//! each DP rank   shared expert (on the main stream, before the gate, when T_r > 256)
//! each DP rank   gate ×2, (NVFP4) grouped top-k, input glue, dispatch quantization                  ┐ with T_r ≤ 256 the shared
//! whole group    all_gatherv → fused MoE over all gathered tokens on each EP rank → reduce_scatterv ┘ expert overlaps, aux stream
//! each DP rank   shared + routed add
//! ```
//!
//! In an iteration where no rank uses the aux stream, that stream takes 0 time and `Parallel` has no contention
//! (`kernel/cost_tree.rs`), so the main stream is recorded only once.
//!
//! Unlike `MoeBlock` of the TP version (`tensor_parallel/moe.rs`), the dispatch separates quantization (each rank's local rows) from the
//! fused MoE (the gathered rows), and the shared expert's two positions are in the rank section before the dispatch and in the aux window.
//!
//! No capture of this deployment exists. NVFP4 follows vLLM 0.36.0: the top-k marks padding -1 and the experts skip it. FP8 follows fork
//! 3f667d7: its kernel selects the experts from the gathered logits, so it routes padding too. 0.36.0 would select first and call the
//! routed FP8 kernel, which has no profile here.

use cost_tree::StreamContention;

use common::Fabric;
use kernel::bridge::DType;
use kernel::expert_placement::SlotPlacement;
use kernel::Dim;
use model_shared::cuda_graphs::PADDING_PRICED_AS_FREE;
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::dsl::{self, Stash, Tensor};
use op::{self, ExpertGroup, ExpertParallelGroup, ExpertRouting, ExpertWeights, FusedSharedExperts, MegaMoeRankInputs};
use crate::config::SHARED_EXPERTS_CONTENTION_DP_EP8;
use crate::layers::ffn::{declare_score_bias, expert_weight, MlpBlock, WeightPrecision, SCALE_TRANSPOSE_CALL, SHARED_EXPERTS_STREAM, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD};

/// Rows each rank schedules, without CUDA graph padding or an empty rank's dummy row; in the iteration's batch, all ranks' together
/// ([`with_scheduled_total`]). These are the rows vLLM routes to experts.
pub(super) const SCHEDULED_ROWS: &str = "scheduled_rows";

/// The iteration's batch with the ranks' [`SCHEDULED_ROWS`] added up.
pub(super) fn with_scheduled_total(iteration: IterationBatch) -> IterationBatch {
    let total = iteration.rank_batches.iter().map(|rank_batch| rank_batch.resolve_row_count(RowCountSource::Named(SCHEDULED_ROWS))).sum();
    iteration.with_row_count(SCHEDULED_ROWS, total)
}

/// How the routed experts cross EP ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeExchange {
    /// All-gather the activations → fused MoE on each EP rank → reduce-scatter: three launches. The deployment's table picks the backends.
    GatherScatter,
    /// One MegaMoE launch that includes the shared expert.
    MegaMoe,
}

/// How the deployment runs the MoE layer's small launches. `Default` is the aligned vLLM TP4 capture.
#[derive(Clone, Copy, Debug)]
pub struct MoeKernelPath {
    /// Compute the router gate once per layer; otherwise twice (for routing, and for the fused MoE's logits).
    pub router_gate_once: bool,
    /// Transpose the gathered scales once before the FP8 fused MoE (`moe.routed_scale_transpose`); NVFP4 has no such step.
    pub input_copy: bool,
    /// Contention of the shared expert on the aux stream with the routed chain, measured per kernel set.
    pub shared_experts_contention: &'static StreamContention,
    /// One rank's scheduling budget (vLLM's `max_num_batched_tokens`); it sets the top of the exchange profiles' token grid.
    pub rank_token_budget: u32,
    pub exchange: MoeExchange,
    /// Do the shared + routed add inside the next mHC post (MegaMoE has no such add).
    pub sum_in_next_post: bool,
}

impl Default for MoeKernelPath {
    fn default() -> Self {
        MoeKernelPath {
            router_gate_once: false,
            input_copy: true,
            shared_experts_contention: &SHARED_EXPERTS_CONTENTION_DP_EP8,
            rank_token_budget: 8192,
            exchange: MoeExchange::GatherScatter,
            sum_in_next_post: false,
        }
    }
}

/// What a layer's FFN hands to the next mHC post, [PaddedTokens, hidden].
#[derive(Clone, Copy)]
pub enum FeedForwardOutput {
    Whole(Tensor),
    /// Not added yet; the post sums them.
    Addends { routed: Tensor, shared: Tensor },
}

/// One DP rank's state when it enters the aux window.
#[derive(Clone, Copy, Stash)]
pub struct MoeRankInputs {
    /// The FFN input [PaddedTokens, hidden], read by the gate, the input glue and the shared expert.
    hidden: Tensor,
    /// Shared expert output on the main stream when T_r > 256 (zero otherwise). None with MegaMoe, whose launch includes the shared expert.
    serial_shared: Option<Tensor>,
}

/// What one DP rank sends to the dispatch.
struct DispatchInputs {
    /// The quantized activations.
    quantized: Tensor,
    /// FP8: router logits [PaddedTokens, experts], gathered with the activations; the fused MoE does the routing.
    /// NVFP4: (top-k weights, top-k IDs) selected before the dispatch.
    routing: RankRouting,
}

enum RankRouting {
    Logits(Tensor),
    Selected { weights: Tensor, ids: Tensor },
}

pub struct ExpertParallelMoeBlock {
    router: Tensor,
    /// Read by the grouped top-k before the dispatch for NVFP4; FP8 routes inside the fused MoE, which reads it
    /// ([`ExpertWeights::score_bias`]).
    score_bias: Tensor,
    shared_expert: MlpBlock,
    shared_expert_count: u32,
    /// One per EP rank (288 / dp whole experts), ranked by load (0 = busiest).
    experts: Vec<ExpertWeights>,
    routing: ExpertRouting,
    precision: WeightPrecision,
    group: ExpertParallelGroup,
    path: MoeKernelPath,
}

impl ExpertParallelMoeBlock {
    pub fn new(layer: usize, hidden: &Dim, dp_size: u32, routing: ExpertRouting, moe_intermediate: &Dim, shared_expert_count: u32,
        routed_precision: WeightPrecision, shared_precision: WeightPrecision, path: MoeKernelPath) -> Self {
        let data_parallel_size = Dim::param("dp", dp_size);
        let local_experts = routing.num_experts.clone() / data_parallel_size;
        let score_bias = declare_score_bias(layer, &routing);
        let routes_in_kernel = routed_precision == WeightPrecision::Fp8Block;
        let experts = (0..dp_size)
            .map(|rank| ExpertWeights {
                gate_up: expert_weight(&format!("layers.{layer}.moe.routed_rank{rank}.gate_up.weight"),
                    vec![local_experts.clone(), 2 * moe_intermediate.clone(), hidden.clone()], routed_precision),
                down: expert_weight(&format!("layers.{layer}.moe.routed_rank{rank}.down.weight"),
                    vec![local_experts.clone(), hidden.clone(), moe_intermediate.clone()], routed_precision),
                score_bias: routes_in_kernel.then_some(score_bias),
            })
            .collect();
        ExpertParallelMoeBlock {
            router: dsl::parameter(&format!("layers.{layer}.moe.router.weight"), vec![routing.num_experts.clone(), hidden.clone()], DType::Bf16),
            score_bias,
            shared_expert: MlpBlock::new(layer, "moe.shared_expert", hidden, moe_intermediate.clone() * shared_expert_count, shared_precision, routing.swiglu_limit),
            shared_expert_count,
            experts,
            routing,
            precision: routed_precision,
            group: ExpertParallelGroup::new(dp_size, Fabric::Nvlink, path.rank_token_budget * dp_size),
            path,
        }
    }

    /// The shared expert overlaps gate → dispatch → experts → combine on the aux stream on ranks within the row threshold.
    fn overlapped() -> BatchPredicate {
        BatchPredicate::row_count_at_most(RowCountSource::PaddedTokens, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD)
    }

    /// One DP rank's part before the aux window (call it in `dsl::per_rank_with_local_batch`): the shared expert on the main stream.
    /// hidden: [PaddedTokens, hidden].
    pub fn before_exchange(&self, hidden: Tensor) -> MoeRankInputs {
        let serial_shared = (self.path.exchange == MoeExchange::GatherScatter)
            .then(|| dsl::when(&Self::overlapped().negated(), || self.shared_expert.forward(hidden)));
        MoeRankInputs { hidden, serial_shared }
    }

    /// One DP rank's main-stream part before the dispatch: gate, (NVFP4) top-k, quantization.
    fn before_dispatch(&self, hidden: Tensor) -> DispatchInputs {
        let router_logits = op::router_gate("moe.router.gate", hidden, self.router);
        if !self.path.router_gate_once {
            op::router_gate("moe.router.gate_recompute", hidden, self.router);
        }
        // vLLM's monolithic NVFP4 kernel declines DP + EP (`experts/trtllm_nvfp4_moe.py:476-481`): each rank selects its top-k before the
        // dispatch.
        let routing = if self.precision == WeightPrecision::Nvfp4 {
            let (weights, ids) = op::grouped_topk_select("moe.router_select", router_logits, self.score_bias, &self.routing);
            RankRouting::Selected { weights, ids }
        } else {
            RankRouting::Logits(router_logits)
        };
        // The trtllm fused MoE takes row-major ue8m0 scales (FP8) or linear e4m3 scales (NVFP4).
        let quantized = match self.precision {
            WeightPrecision::Fp8Block => op::fp8_per_token_group_quant("moe.dispatch_quant", hidden, 128, "ue8m0_row_major"),
            WeightPrecision::Nvfp4 => op::nvfp4_quant("moe.dispatch_quant", hidden, 16, "linear_e4m3"),
            WeightPrecision::Bf16 => panic!("GLM-5.3-Flash's routed experts are FP8 block or NVFP4"),
        };
        DispatchInputs { quantized, routing }
    }

    /// The part that crosses EP ranks, as the deployment picks ([`MoeExchange`]). Returns what each DP rank hands to the next mHC post.
    pub fn exchange_and_combine(&self, rank_inputs: &[MoeRankInputs]) -> Vec<FeedForwardOutput> {
        dsl::variant("moe", self.path.exchange, [
            (MoeExchange::GatherScatter, &|| self.gather_scatter(rank_inputs)),
            (MoeExchange::MegaMoe, &|| self.mega_moe(rank_inputs).into_iter().map(FeedForwardOutput::Whole).collect()),
        ])
    }

    /// Each rank's gate and quantization → dispatch → fused MoE on each EP rank → combine, beside the shared experts on the aux stream
    /// (one per DP rank, started before the gate and waited for after the combine).
    /// Each DP rank then adds shared and routed, or leaves the add to the next mHC post.
    fn gather_scatter(&self, rank_inputs: &[MoeRankInputs]) -> Vec<FeedForwardOutput> {
        // The fused MoE's input_dtype is the activations' dtype before quantization.
        let activation_dtype = rank_inputs[0].hidden.dtype();
        let (shared_done, concurrent_shared) = dsl::start_async(dsl::AsyncStream::contended(SHARED_EXPERTS_STREAM.name, self.path.shared_experts_contention), || {
            dsl::per_rank_with_local_batch(self.group.rank_count, |rank| {
                dsl::when(&Self::overlapped(), || self.shared_expert.forward(rank_inputs[rank as usize].hidden))
            })
        });
        let dispatch_inputs = dsl::per_rank_with_local_batch(self.group.rank_count, |rank| self.before_dispatch(rank_inputs[rank as usize].hidden));
        let quantized: Vec<Tensor> = dispatch_inputs.iter().map(|rank_dispatch| rank_dispatch.quantized).collect();
        let (gathered, gathered_routing, group_size) = match self.precision {
            WeightPrecision::Fp8Block => {
                let logits: Vec<Tensor> = dispatch_inputs.iter().map(|rank_dispatch| match rank_dispatch.routing {
                    RankRouting::Logits(logits) => logits,
                    RankRouting::Selected { .. } => unreachable!("FP8 routes inside the fused MoE"),
                }).collect();
                let (gathered, gathered_logits) = op::moe_ep_all_gather("moe.dispatch_all_gather", &quantized, &logits, &self.group);
                (gathered, vec![gathered_logits], 128)
            }
            WeightPrecision::Nvfp4 => {
                let (weights, ids): (Vec<Tensor>, Vec<Tensor>) = dispatch_inputs.iter().map(|rank_dispatch| match rank_dispatch.routing {
                    RankRouting::Selected { weights, ids } => (weights, ids),
                    RankRouting::Logits(_) => unreachable!("NVFP4 selects its top-k before the dispatch"),
                }).unzip();
                let (gathered, gathered_weights, gathered_ids) =
                    op::moe_ep_quantized_all_gather("moe.dispatch_all_gather", &quantized, &weights, &ids, &self.group);
                (gathered, vec![gathered_weights, gathered_ids], 16)
            }
            WeightPrecision::Bf16 => unreachable!(),
        };
        // EP ranks are ordered by load, not tied to a GPU: each is priced over all gathered tokens, and the wall time is the slowest one's.
        let partial_outputs = dsl::per_rank(self.group.rank_count, |rank| {
            if self.path.input_copy && self.precision == WeightPrecision::Fp8Block {
                op::transpose_block_scale(SCALE_TRANSPOSE_CALL, gathered, group_size);
            }
            let output = op::gathered_fused_moe(&format!("moe.routed_rank{rank}.fused_moe"), gathered, activation_dtype, group_size,
                &gathered_routing, self.experts[rank as usize], &self.routing, RowCountSource::Named(SCHEDULED_ROWS), rank, None);
            if self.precision == WeightPrecision::Nvfp4 {
                dsl::approximate_last_call(PADDING_PRICED_AS_FREE);
            }
            output
        });
        let routed_outputs = op::moe_ep_reduce_scatter("moe.combine_reduce_scatter", &partial_outputs, RowCountSource::PaddedTokens, &self.group);
        dsl::wait(shared_done);
        dsl::per_rank_with_local_batch(self.group.rank_count, |rank| {
            let index = rank as usize;
            let serial_shared = rank_inputs[index].serial_shared.expect("before_exchange gives the main stream's shared expert");
            let shared = dsl::select(&Self::overlapped(), concurrent_shared[index], serial_shared, "moe.shared_output");
            let routed = routed_outputs[index];
            if self.path.sum_in_next_post {
                return FeedForwardOutput::Addends { routed, shared };
            }
            FeedForwardOutput::Whole(op::add("moe.combine_glue", shared, routed))
        })
    }

    /// Each rank's gate, top-k and quantization, then one MegaMoE launch for the whole group.
    fn mega_moe(&self, rank_inputs: &[MoeRankInputs]) -> Vec<Tensor> {
        assert_eq!(self.precision, WeightPrecision::Nvfp4, "MegaMoE exists only for the NVFP4 checkpoint");
        let dispatch_inputs = dsl::per_rank_with_local_batch(self.group.rank_count, |rank| self.before_dispatch(rank_inputs[rank as usize].hidden));
        let routing: Vec<[Tensor; 2]> = dispatch_inputs.iter().map(|rank_dispatch| match rank_dispatch.routing {
            RankRouting::Selected { weights, ids } => [weights, ids],
            RankRouting::Logits(_) => unreachable!("NVFP4 selects its top-k before the dispatch"),
        }).collect();
        let weights: Vec<[Tensor; 2]> = self.experts.iter().map(|experts| [experts.gate_up, experts.down]).collect();
        let ranks: Vec<MegaMoeRankInputs> = dispatch_inputs.iter().zip(&routing).zip(&weights)
            .map(|((rank_dispatch, selected), experts)| MegaMoeRankInputs { activations: rank_dispatch.quantized, selected, experts })
            .collect();
        let shared_weights = self.shared_expert.weights().to_vec();
        let shared_dtype = shared_weights[0].dtype();
        let experts = ExpertGroup {
            rank_count: self.group.rank_count,
            num_experts: self.routing.num_experts.get(),
            experts_per_token: self.routing.top_k,
            intermediate: self.experts[0].down.last_dim(),
            scoring: self.routing.method.clone(),
            demand: self.routing.demand.clone(),
            placement: SlotPlacement::Contiguous,
            skew_demand: None,
            max_rows_per_rank: self.path.rank_token_budget,
            swiglu_limit: self.routing.swiglu_limit,
        };
        // The `false`: the time of routing imbalance is not reported separately.
        op::mega_moe("moe.mega_moe", &ranks, RowCountSource::Named(SCHEDULED_ROWS), Some(FusedSharedExperts { count: self.shared_expert_count, weights: shared_weights }),
            shared_dtype, &experts, false)
    }
}
