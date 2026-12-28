//! Each EP rank's expert load, from the routing distribution. Expert network: [`grouped_experts`](crate::unison::model::grouped_experts).

use crate::unison::model::qwen3_moe::config::MoeModelCfg;
use crate::timing::routing::RoutingDistribution;
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::model::grouped_experts::{ExpertKernels, Experts};
use crate::unison::op::ExpertLoad;

/// Named batch from the deployment: part r is EP rank r's. token_count: tokens of all DP groups; [`ROUTED_ROWS`]: (token, expert) rows.
pub const EXPERT_RANKS: &str = "expert_ranks";
pub const ROUTED_ROWS: RowCountSource = RowCountSource::Named("routed_rows");

/// Expert load of each EP rank: the shares of all experts, split among the ranks in contiguous blocks by expert id.
#[derive(Clone)]
pub struct ExpertPlacement {
    rank_ppm: Vec<Vec<u32>>,
    experts_per_token: u32,
    kernels: ExpertKernels,
}

impl ExpertPlacement {
    pub fn new(expert_ppm: &[u32], ep_size: u16, experts_per_token: u32, kernels: ExpertKernels) -> Self {
        let ep_size = usize::from(ep_size);
        assert!(expert_ppm.len() % ep_size == 0, "{} experts are not divisible by ep {ep_size}", expert_ppm.len());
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

    /// Adds [`EXPERT_RANKS`] to the batch.
    pub fn with_expert_ranks(&self, batch: IterationBatch) -> IterationBatch {
        let token_count = batch.token_count;
        let selections = token_count * self.experts_per_token;
        let ranks = self.rank_ppm.iter().map(|local_ppm| {
            IterationBatch { token_count, ..Default::default() }.with_row_count("routed_rows", self.routed_rows(selections, local_ppm))
        }).collect();
        batch.with_named_batch(EXPERT_RANKS, IterationBatch::from_rank_batches(ranks))
    }

    /// Rounds the expected rows: vLLM's kernels are measured with rows rounded per expert, the others round the whole rank up.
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
