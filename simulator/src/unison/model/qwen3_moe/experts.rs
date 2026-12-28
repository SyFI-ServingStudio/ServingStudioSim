//! 路由专家：各 EP rank 的负载（部署按路由分布算）。子网本身见 [`grouped_experts`](crate::unison::model::grouped_experts)。

use crate::unison::model::qwen3_moe::config::MoeModelCfg;
use crate::timing::routing::RoutingDistribution;
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::model::grouped_experts::{ExpertKernels, Experts};
use crate::unison::op::ExpertLoad;

/// 部署给的批次：第 r 份是 EP rank r 的，token_count 是全部 DP 组的 token，[`ROUTED_ROWS`] 是落到它的 (token, 专家) 行数。
pub const EXPERT_RANKS: &str = "expert_ranks";
pub const ROUTED_ROWS: RowCountSource = RowCountSource::Named("routed_rows");

/// 各 EP rank 的专家负载：全部专家的分配比例按编号连续切给各 rank。
#[derive(Clone)]
pub struct ExpertPlacement {
    rank_ppm: Vec<Vec<u32>>,
    experts_per_token: u32,
    kernels: ExpertKernels,
}

impl ExpertPlacement {
    pub fn new(expert_ppm: &[u32], ep_size: u16, experts_per_token: u32, kernels: ExpertKernels) -> Self {
        let ep_size = usize::from(ep_size);
        assert!(expert_ppm.len() % ep_size == 0, "专家数 {} 不能被 ep {ep_size} 整除", expert_ppm.len());
        let rank_ppm = expert_ppm.chunks(expert_ppm.len() / ep_size).map(<[u32]>::to_vec).collect();
        ExpertPlacement { rank_ppm, experts_per_token, kernels }
    }

    pub fn rank_count(&self) -> u32 {
        self.rank_ppm.len() as u32
    }

    pub fn load(&self, rank_index: u32) -> ExpertLoad {
        ExpertLoad {
            local_ppm: self.rank_ppm[rank_index as usize].clone(),
            experts_per_token: self.experts_per_token,
            token_rows: RowCountSource::Tokens,
            routed_rows: ROUTED_ROWS,
        }
    }

    pub fn experts(&self, weight_prefix: &str, model: &MoeModelCfg, rank_index: u32) -> Experts {
        Experts::new(&format!("{weight_prefix}.{rank_index}"), &model.hidden, &model.moe_intermediate, model.compute_dtype(), self.load(rank_index), self.kernels)
    }

    /// 给批次加上 [`EXPERT_RANKS`]。
    pub fn with_expert_ranks(&self, batch: IterationBatch) -> IterationBatch {
        let token_count = batch.token_count;
        let selections = token_count * self.experts_per_token;
        let ranks = self.rank_ppm.iter().map(|local_ppm| {
            IterationBatch { token_count, ..Default::default() }.with_row_count("routed_rows", self.routed_rows(selections, local_ppm))
        }).collect();
        batch.with_named_batch(EXPERT_RANKS, IterationBatch::from_rank_batches(ranks))
    }

    /// 期望行数取整：vLLM 的 kernel 按逐专家取整后的行数测，另一组按整个 rank 向上取整。
    fn routed_rows(&self, selections: u32, local_ppm: &[u32]) -> u32 {
        match self.kernels {
            ExpertKernels::BlockScaleFp8 => RoutingDistribution::to_per_expert_counts(selections, local_ppm).into_iter().sum(),
            ExpertKernels::GroupedGemm => {
                let rank_ppm: u64 = local_ppm.iter().copied().map(u64::from).sum();
                (u64::from(selections) * rank_ppm).div_ceil(1_000_000) as u32
            }
        }
    }
}
