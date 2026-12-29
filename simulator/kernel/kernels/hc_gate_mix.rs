//! Hyper-connection block input, the gated mean over the normalized streams: the
//! vLLM fork's (892da082) `hc_gate_mix` Triton op, one program per (token, 512-feature tile).
//!
//! The schema is the multi-stream residual one the mHC kinds use (`hidden_size`,
//! `hc_mult`, `hidden_dtype`, swept over `num_tokens`), so the Config, Input,
//! grid and payload are shared with them.

use crate::bridge::{ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::mhc_pre_rms_norm::{infeasible_mask, 
    enumerate, sweep_grid, MhcRmsNormKernelConfig, MhcRmsNormKernelInput,
};
use crate::sweep::SweepGrid;

pub struct HcGateMixSpec;

impl KernelSpec for HcGateMixSpec {
    type Config = MhcRmsNormKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "hc_gate_mix";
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

register_kernel!(HcGateMixKernel, HcGateMixSpec);
