//! DP attention 下的 MoE 子层：原 arch `MoeBlock` 的 DSL 版本（vLLM `allgather_reducescatter` + TRT-LLM experts）。
//!
//! ```text
//! 每个 DP rank   共享专家（T_r > 256 时在主 stream 上，先于 gate）
//! 每个 DP rank   gate ×2、（NVFP4）grouped top-k、input glue、dispatch 量化                  ┐ T_r ≤ 256 时共享专家在
//! 整组           all_gatherv → 每个 EP rank 对收齐的 token 跑 fused MoE → reduce_scatterv ┘ aux stream 上和这两段重叠
//! 每个 DP rank   共享 + routed 相加
//! ```
//!
//! 没有 rank 用 aux stream 的迭代里，那条 stream 时间为 0，`Parallel` 不除 overlap（`timing/cost_tree.rs`），所以主 stream
//! 只录一份。原 arch 把它编两份（窗口里、窗口外各一份），每次迭代恰有一份写零，计价相同。
//!
//! 和 TP 版（`glm53_flash_tp/ffn.rs` 的 `MoeBlock`）的差别：量化和 fused MoE 被 dispatch 隔开（量化在各 rank 本地行上，
//! fused MoE 在收齐的行上），共享专家的两种位置分在 dispatch 之前的 rank 段和 aux 窗口里。

use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::dsl::{self, Tensor};
use crate::unison::op::{self, ExpertGroup, ExpertParallelGroup, ExpertRouting, ExpertWeights, FusedSharedExperts, MegaMoeRankInputs};
use crate::unison::model::glm53_flash_tp::ffn::{declare_score_bias, MlpBlock, WeightPrecision, SCALE_TRANSPOSE_CALL, SHARED_EXPERTS_STREAM, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD};

/// 每个 rank 调度的行数：CUDA graph 补齐的行和空 rank 的 dummy 行不算。
pub(super) const SCHEDULED_ROWS: &str = "scheduled_rows";

/// routed experts 怎么跨 EP rank。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeExchange {
    /// 收齐各 rank 的激活 → 每个 EP rank 的 fused MoE → 求和分回；三次发射。通信用哪种 backend 看部署的表。
    GatherScatter,
    /// 一次 MegaMoE 发射，共享专家也在里面。
    MegaMoe,
}

/// 部署怎么跑 MoE 层的那几次小发射。`Default` 是对齐过的 vLLM TP4 capture。
#[derive(Clone, Copy, Debug)]
pub struct MoeKernelPath {
    /// router gate 每层只算一次；否则算两次（一次给路由，一次给 fused MoE 的 logits）。
    pub router_gate_once: bool,
    /// FP8 的 fused MoE 之前把收齐的 scale 转置一次（`moe.routed_scale_transpose`）；NVFP4 没有。
    pub input_copy: bool,
    /// 共享专家在 aux stream 上和 routed 那一路并行时的 overlap：每套 kernel 拟合一个。
    pub shared_experts_overlap: f32,
    /// 一个 rank 的调度预算（vLLM 的 `max_num_batched_tokens`），决定通信 profile 的 token 网格上限。
    pub rank_token_budget: u32,
    pub exchange: MoeExchange,
    /// 共享 + routed 的相加放进下一个 mHC post（MegaMoe 时没有这次相加）。
    pub sum_in_next_post: bool,
}

impl Default for MoeKernelPath {
    fn default() -> Self {
        MoeKernelPath {
            router_gate_once: false,
            input_copy: true,
            shared_experts_overlap: SHARED_EXPERTS_STREAM.overlap,
            rank_token_budget: 8192,
            exchange: MoeExchange::GatherScatter,
            sum_in_next_post: false,
        }
    }
}

/// 一层的 FFN 交给下一个 mHC post 的东西，[PaddedTokens, hidden]。
#[derive(Clone, Copy)]
pub enum FeedForwardOutput {
    Whole(Tensor),
    /// 还没相加，由 post 求和。
    Addends { routed: Tensor, shared: Tensor },
}

/// 一个 DP rank 进入 aux 窗口时的状态。
#[derive(Clone, Copy)]
pub struct MoeRankInputs {
    /// FFN 的输入 [PaddedTokens, hidden]：gate、input glue 和共享专家都读它。
    hidden: Tensor,
    /// T_r > 256 时主 stream 上的共享专家输出（否则写零）。MegaMoe 时共享专家在那次发射里，没有。
    serial_shared: Option<Tensor>,
}

impl MoeRankInputs {
    /// 同一段写了两种走法时，取这一迭代走的那种的结果。
    pub fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self) -> Self {
        MoeRankInputs {
            hidden: dsl::select(predicate, when_true.hidden, when_false.hidden, "moe.input"),
            serial_shared: when_true.serial_shared.zip(when_false.serial_shared)
                .map(|(when_true, when_false)| dsl::select(predicate, when_true, when_false, "moe.serial_shared")),
        }
    }
}

/// 一个 DP rank 发给 dispatch 的东西。
struct DispatchInputs {
    /// 量化后的激活。
    quantized: Tensor,
    /// FP8：router logits [PaddedTokens, experts]，随激活一起 gather，路由在 fused MoE 里做。
    /// NVFP4：dispatch 前选好的 (top-k 权重, top-k ID)。
    routing: RankRouting,
}

enum RankRouting {
    Logits(Tensor),
    Selected { weights: Tensor, ids: Tensor },
}

pub struct ExpertParallelMoeBlock {
    router: Tensor,
    /// NVFP4 由 dispatch 之前的 grouped top-k 读；FP8 在 fused MoE 里路由，由它读（[`ExpertWeights::score_bias`]）。
    score_bias: Tensor,
    shared_expert: MlpBlock,
    shared_expert_count: u32,
    /// 每个 EP rank 一份（288 / dp 个完整专家），按负载排名（0 = 最忙）。
    experts: Vec<ExpertWeights>,
    routing: ExpertRouting,
    precision: WeightPrecision,
    group: ExpertParallelGroup,
    path: MoeKernelPath,
}

impl ExpertParallelMoeBlock {
    pub fn new(layer: usize, hidden: &Dim, dp_size: u32, routing: ExpertRouting, moe_intermediate: &Dim, shared_expert_count: u32,
        routed_precision: WeightPrecision, shared_precision: WeightPrecision, path: MoeKernelPath) -> Self {
        let dtype = routed_precision.weight_dtype();
        let data_parallel_size = Dim::param("dp", dp_size);
        let local_experts = routing.num_experts.clone() / data_parallel_size;
        let score_bias = declare_score_bias(layer, &routing);
        let routes_in_kernel = routed_precision == WeightPrecision::Fp8Block;
        let experts = (0..dp_size)
            .map(|rank| ExpertWeights {
                gate_up: dsl::parameter(&format!("layers.{layer}.moe.routed_rank{rank}.gate_up.weight"),
                    vec![local_experts.clone(), 2 * moe_intermediate.clone(), hidden.clone()], dtype),
                down: dsl::parameter(&format!("layers.{layer}.moe.routed_rank{rank}.down.weight"),
                    vec![local_experts.clone(), hidden.clone(), moe_intermediate.clone()], dtype),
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

    /// 共享专家在 aux stream 上和 gate → dispatch → experts → combine 重叠：这个 rank 的行数不超过阈值时（按 rank 求值）。
    fn overlapped() -> BatchPredicate {
        BatchPredicate::row_count_at_most(RowCountSource::PaddedTokens, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD)
    }

    /// 一个 DP rank 在 aux 窗口之前的部分（在 `dsl::per_rank_with_local_batch` 里调用）：主 stream 上的共享专家。
    /// hidden: [PaddedTokens, hidden]。
    pub fn before_exchange(&self, hidden: Tensor) -> MoeRankInputs {
        let serial_shared = (self.path.exchange == MoeExchange::GatherScatter)
            .then(|| dsl::when(&Self::overlapped().negated(), || self.shared_expert.forward(hidden)));
        MoeRankInputs { hidden, serial_shared }
    }

    /// 一个 DP rank 上 dispatch 之前的主 stream 部分：gate、（NVFP4）top-k、量化。
    fn before_dispatch(&self, hidden: Tensor) -> DispatchInputs {
        let router_logits = op::router_gate("moe.router.gate", hidden, self.router);
        if !self.path.router_gate_once {
            op::router_gate("moe.router.gate_recompute", hidden, self.router);
        }
        // NVFP4 的 modular experts 不接 DP + EP 的 monolithic 路由：dispatch 前每个 rank 先选好 top-k。
        let routing = if self.precision == WeightPrecision::Nvfp4 {
            let (weights, ids) = op::grouped_topk_select("moe.router_select", router_logits, self.score_bias, &self.routing);
            RankRouting::Selected { weights, ids }
        } else {
            RankRouting::Logits(router_logits)
        };
        // trtllm fused MoE 要 row-major ue8m0 scale（FP8）或 linear e4m3 scale（NVFP4）。
        let quantized = match self.precision {
            WeightPrecision::Fp8Block => op::fp8_per_token_group_quant("moe.dispatch_quant", hidden, 128, "ue8m0_row_major"),
            WeightPrecision::Nvfp4 => op::nvfp4_quant("moe.dispatch_quant", hidden, 16, "linear_e4m3"),
            WeightPrecision::Bf16 => panic!("GLM-5.3-Flash 的 routed experts 是 FP8 block 或 NVFP4"),
        };
        DispatchInputs { quantized, routing }
    }

    /// 整组跨 EP rank 的部分，部署选一种实现（[`MoeExchange`]）。返回每个 DP rank 交给下一个 mHC post 的东西。
    pub fn exchange_and_combine(&self, rank_inputs: &[MoeRankInputs]) -> Vec<FeedForwardOutput> {
        dsl::variant("moe", self.path.exchange, [
            (MoeExchange::GatherScatter, &|| self.gather_scatter(rank_inputs)),
            (MoeExchange::MegaMoe, &|| self.mega_moe(rank_inputs).into_iter().map(FeedForwardOutput::Whole).collect()),
        ])
    }

    /// 各 rank 的 gate 和量化 → dispatch → 每个 EP rank 的 fused MoE → combine，旁边是 aux stream 上的共享专家
    /// （各 DP rank 各一份，在 gate 之前发出，combine 之后等）。
    /// 之后每个 DP rank 把共享和 routed 相加，或留给下一个 mHC post。
    fn gather_scatter(&self, rank_inputs: &[MoeRankInputs]) -> Vec<FeedForwardOutput> {
        // fused MoE 的 input_dtype 是量化前激活的 dtype。
        let activation_dtype = rank_inputs[0].hidden.dtype();
        let (shared_done, concurrent_shared) = dsl::start_async(dsl::AsyncStream { overlap: self.path.shared_experts_overlap, ..SHARED_EXPERTS_STREAM }, || {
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
                    RankRouting::Selected { .. } => unreachable!("FP8 在 fused MoE 里路由"),
                }).collect();
                let (gathered, gathered_logits) = op::moe_ep_all_gather("moe.dispatch_all_gather", &quantized, &logits, &self.group);
                (gathered, vec![gathered_logits], 128)
            }
            WeightPrecision::Nvfp4 => {
                let (weights, ids): (Vec<Tensor>, Vec<Tensor>) = dispatch_inputs.iter().map(|rank_dispatch| match rank_dispatch.routing {
                    RankRouting::Selected { weights, ids } => (weights, ids),
                    RankRouting::Logits(_) => unreachable!("NVFP4 在 dispatch 前选好 top-k"),
                }).unzip();
                let (gathered, gathered_weights, gathered_ids) =
                    op::moe_ep_quantized_all_gather("moe.dispatch_all_gather", &quantized, &weights, &ids, &self.group);
                (gathered, vec![gathered_weights, gathered_ids], 16)
            }
            WeightPrecision::Bf16 => unreachable!(),
        };
        // EP rank 按负载排名，不对应具体 GPU：每个都对收齐的全部 token 计价，墙钟取最慢的。
        let partial_outputs = dsl::per_rank(self.group.rank_count, |rank| {
            if self.path.input_copy && self.precision == WeightPrecision::Fp8Block {
                op::transpose_block_scale(SCALE_TRANSPOSE_CALL, gathered, group_size);
            }
            op::gathered_fused_moe(&format!("moe.routed_rank{rank}.fused_moe"), gathered, activation_dtype, group_size,
                &gathered_routing, self.experts[rank as usize], &self.routing, rank)
        });
        let routed_outputs = op::moe_ep_reduce_scatter("moe.combine_reduce_scatter", &partial_outputs, RowCountSource::PaddedTokens, &self.group);
        dsl::wait(shared_done);
        dsl::per_rank_with_local_batch(self.group.rank_count, |rank| {
            let index = rank as usize;
            let serial_shared = rank_inputs[index].serial_shared.expect("before_exchange 给了主 stream 上的共享专家");
            let shared = dsl::select(&Self::overlapped(), concurrent_shared[index], serial_shared, "moe.shared_output");
            let routed = routed_outputs[index];
            if self.path.sum_in_next_post {
                return FeedForwardOutput::Addends { routed, shared };
            }
            FeedForwardOutput::Whole(op::add("moe.combine_glue", shared, routed))
        })
    }

    /// 各 rank 的 gate、top-k、量化，然后整组一次 MegaMoE。
    fn mega_moe(&self, rank_inputs: &[MoeRankInputs]) -> Vec<Tensor> {
        assert_eq!(self.precision, WeightPrecision::Nvfp4, "MegaMoE 只有 NVFP4 checkpoint 的版本");
        let dispatch_inputs = dsl::per_rank_with_local_batch(self.group.rank_count, |rank| self.before_dispatch(rank_inputs[rank as usize].hidden));
        let routing: Vec<[Tensor; 2]> = dispatch_inputs.iter().map(|rank_dispatch| match rank_dispatch.routing {
            RankRouting::Selected { weights, ids } => [weights, ids],
            RankRouting::Logits(_) => unreachable!("NVFP4 在 dispatch 前选好 top-k"),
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
        // 原 arch 不单列路由不均衡的时间。
        op::mega_moe("moe.mega_moe", &ranks, RowCountSource::Named(SCHEDULED_ROWS), Some(FusedSharedExperts { count: self.shared_expert_count, weights: shared_weights }),
            shared_dtype, &experts, false)
    }
}
