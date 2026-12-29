//! vLLM's candidate mask (`model_executor/kernels/attention/dsa/
//! candidate_blocks.py` `apply_candidate_mask`): one launch flags each row's
//! candidate blocks, the next writes -inf over every other logit. The engine
//! always issues both. The mask rewrites the whole matrix, so in decode the time
//! follows its width more than the keys the rows hold.
//!
//! Config, input and grid are [`candidate_block_topk`](super::candidate_block_topk)'s.

use crate::bridge::{ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::candidate_block_topk::{self as blocks, CandidateBlockKernelConfig, CandidateBlockKernelInput};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::SweepGrid;

pub struct CandidateBlockMaskSpec;

impl KernelSpec for CandidateBlockMaskSpec {
    type Config = CandidateBlockKernelConfig;
    type Input = CandidateBlockKernelInput;

    const KIND: KernelKind = "candidate_block_mask";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        blocks::sweep_grid(config)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        blocks::infeasible_mask(config, grid)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        blocks::validate_config(config)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        blocks::enumerate(config, grid, backend)
    }
}

register_kernel!(CandidateBlockMaskKernel, CandidateBlockMaskSpec);
