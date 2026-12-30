//! Hyper-connection down projection with SiLU on its low-rank columns, in one
//! launch: `low_rank` activated columns and one injection logit per stream, from
//! the token's normalized streams. The weight's padding rows are skipped, so they
//! are not a field.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HcLowRankKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    pub low_rank: Dim,
    #[compute_dtype]
    pub hidden_dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct HcLowRankKernelInput {
    pub num_tokens: u32,
}

/// `vllm_auto` runs another kernel from 9 rows on in the down projection (vLLM's
/// `SM100_DOWN_MIN_M` at hidden 2560, rank 320) and from 33 on in the up
/// projection. Both sides of each switch are measured, and so is every count up
/// to 8, where vLLM tunes the kernel per count.
pub(crate) fn sweep_grid() -> SweepGrid {
    SweepGrid::new(vec![Axis::chain([
        Axis::arithmetic(1, 9, 1),
        Axis::values([12, 16, 24, 32, 33, 48]),
        Axis::token_axis(),
    ])])
}

pub(crate) fn enumerate(
    config: &HcLowRankKernelConfig,
    grid: &SweepGrid,
    backend: &'static str,
) -> Vec<ArgsPayload> {
    grid.expand_1d(|num_tokens| {
        ArgsPayload::new()
            .with("backend", backend)
            .with("num_tokens", num_tokens as u32)
            .with("hidden_size", config.hidden_size.get())
            .with("hc_mult", config.hc_mult)
            .with("low_rank", config.low_rank.get())
            .with("hidden_dtype", config.hidden_dtype.as_str())
    })
}

pub struct HcDownSiluSpec;

impl KernelSpec for HcDownSiluSpec {
    type Config = HcLowRankKernelConfig;
    type Input = HcLowRankKernelInput;

    const KIND: KernelKind = "hc_down_silu";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        sweep_grid()
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        enumerate(config, grid, backend)
    }
}

register_kernel!(HcDownSiluKernel, HcDownSiluSpec);

#[cfg(test)]
mod tests {
    use super::sweep_grid;

    #[test]
    fn grid_has_both_sides_of_the_row_switches() {
        let grid = sweep_grid();
        let rows = &grid.axes()[0];
        for pair in [[8.0, 9.0], [32.0, 33.0]] {
            assert!(rows.windows(2).any(|window| window == pair), "{pair:?} in {rows:?}");
        }
    }
}
