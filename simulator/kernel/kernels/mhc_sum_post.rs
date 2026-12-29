//! The mHC post alone, summing the sub-layer's partial outputs and the shared expert's output on the way into the
//! streams: [`mhc_post`](crate::kernels::mhc_post) for a sub-layer output that is not added up yet.
//!
//! Same identity as `mhc_fused_sum_post_pre_rms_norm`, same token grid as the other mHC kinds; one launch.

use crate::bridge::{ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::mhc_fused_sum_post_pre_rms_norm::{enumerate, MhcFusedSumKernelConfig};
use crate::kernels::mhc_pre_rms_norm::{infeasible_mask, sweep_grid, MhcRmsNormKernelInput};
use crate::sweep::SweepGrid;

pub struct MhcSumPostSpec;

impl KernelSpec for MhcSumPostSpec {
    type Config = MhcFusedSumKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "mhc_sum_post";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        sweep_grid()
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        infeasible_mask(&config.hidden_size, config.hc_mult, config.hidden_dtype, grid)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        enumerate(config, grid, backend)
    }
}

register_kernel!(MhcSumPostKernel, MhcSumPostSpec);
