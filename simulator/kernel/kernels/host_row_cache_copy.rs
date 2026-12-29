//! Copy of the rows an admission found missing ([`host_row_cache_admit`](super::host_row_cache_admit)) into another layer's GPU buffer,
//! for a layer that reuses the selection. The axes are the admission's.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::host_row_cache_admit::{check_row_bytes, MISSING_ROW_POINTS, REQUEST_POINTS};
use crate::sweep::SweepGrid;
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HostRowCacheCopyKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub row_bytes: u32,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct HostRowCacheCopyKernelInput {
    pub requests: u32,
    pub missing_rows: u32,
}

pub struct HostRowCacheCopySpec;

/// Rows one request can miss at most in the profiled plans: 8 query rows of 2048 selections.
const MOST_ROWS_PER_REQUEST: f64 = 16384.0;

impl KernelSpec for HostRowCacheCopySpec {
    type Config = HostRowCacheCopyKernelConfig;
    type Input = HostRowCacheCopyKernelInput;

    const KIND: KernelKind = "host_row_cache_copy";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![REQUEST_POINTS.map(f64::from).to_vec(), MISSING_ROW_POINTS.map(f64::from).to_vec()])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|requests, missing_rows| missing_rows > requests * MOST_ROWS_PER_REQUEST)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        check_row_bytes(config.row_bytes)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|requests, missing_rows| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("requests", requests as u32)
                .with("missing_rows", missing_rows as u32)
                .with("row_bytes", config.row_bytes)
        })
    }
}

register_kernel!(HostRowCacheCopyKernel, HostRowCacheCopySpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerate_emits_every_python_arg() {
        let config = HostRowCacheCopyKernelConfig { backends: vec!["cuda_shared_tile"], gpu_name: "NVIDIA B200".to_string(), row_bytes: 576 };
        let grid = HostRowCacheCopySpec::sweep_grid(&config);
        let payloads = HostRowCacheCopySpec::enumerate(&config, &grid, "cuda_shared_tile");
        let mut names: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["backend", "missing_rows", "requests", "row_bytes"]);
    }
}
