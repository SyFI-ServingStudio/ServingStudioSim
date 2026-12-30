//! Hyper-connection up projection with the gated mean over the normalized
//! streams, in one launch. The gate never reaches memory. Config, Input and grid
//! are those of [`hc_down_silu`](super::hc_down_silu).

use crate::bridge::{ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::hc_down_silu::{
    enumerate, sweep_grid, HcLowRankKernelConfig, HcLowRankKernelInput,
};
use crate::sweep::SweepGrid;

pub struct HcUpGateMixSpec;

impl KernelSpec for HcUpGateMixSpec {
    type Config = HcLowRankKernelConfig;
    type Input = HcLowRankKernelInput;

    const KIND: KernelKind = "hc_up_gate_mix";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        sweep_grid()
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// The streams in bf16, and the check's FP32 copy of them.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let values = config.hc_mult * config.hidden_size.get();
        let bytes = DType::Bf16.size_bytes() + DType::Fp32.size_bytes();
        grid.too_large_to_profile(|cell| cell[0] * f64::from(values * bytes))
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        enumerate(config, grid, backend)
    }
}

register_kernel!(HcUpGateMixKernel, HcUpGateMixSpec);
