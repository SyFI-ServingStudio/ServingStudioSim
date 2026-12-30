//! The seam between two mHC sub-layers in one call: the post of the finished one, then the combine and RMSNorm of the next one's input
//! with pre mixes computed earlier. [`mhc_fused_post_pre_rms_norm`](super::mhc_fused_post_pre_rms_norm) also computes the mixes.

use crate::bridge::{ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::mhc_combine_rms_norm::MhcCombineRmsNormKernelConfig;
use crate::kernels::mhc_pre_rms_norm::MhcRmsNormKernelInput;
use crate::sweep::SweepGrid;

pub struct MhcPostCombineRmsNormSpec;

impl KernelSpec for MhcPostCombineRmsNormSpec {
    type Config = MhcCombineRmsNormKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "mhc_post_combine_rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        config.sweep_grid()
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        config.enumerate(grid, backend)
    }
}

register_kernel!(MhcPostCombineRmsNormKernel, MhcPostCombineRmsNormSpec);
