//! DeepInfer's unfused shifted mHC pre (`_hc_pre` with `hc_shifted`, before
//! the layer norm): apply-mix, DeepGEMM `tf32_hc_prenorm_gemm` (fixed 16
//! K-splits) + reduce, split-mixes and Sinkhorn, five launches. Layer 0 and the
//! Engram layers' attention entries.
//!
//! Same args and token grid as the other mHC kinds.

use crate::bridge::{ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::mhc_pre_rms_norm::{infeasible_mask, 
    enumerate, sweep_grid, MhcRmsNormKernelConfig, MhcRmsNormKernelInput,
};
use crate::sweep::SweepGrid;

pub struct MhcShiftedPreSpec;

impl KernelSpec for MhcShiftedPreSpec {
    type Config = MhcRmsNormKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "mhc_shifted_pre";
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

register_kernel!(MhcShiftedPreKernel, MhcShiftedPreSpec);
