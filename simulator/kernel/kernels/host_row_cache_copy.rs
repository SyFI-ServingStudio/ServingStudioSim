//! Copy of the rows an admission found missing ([`host_row_cache_admit`](super::host_row_cache_admit)) into another layer's GPU buffer,
//! for a layer that reuses the selection. The axes are the admission's, with other points.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{register_kernel, KernelSpec, PastGrid};
use crate::kernels::host_row_cache_admit::{check_row_bytes, launches_of_most_requests, REQUEST_POINTS};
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

/// One CTA works per 700 rows and copies 512 at a time, so until about five CTAs fill the link the time drops where another CTA starts
/// and jumps where a CTA needs a second round: a point on each side of those steps.
const MISSING_ROW_POINTS: [u32; 36] = [
    0, 8, 64, 128, 256, 512, 520, 700, 704, 768, 1024, 1032, 1400, 1408, 1536, 1544, 2048, 2100, 2112, 2800, 2816, 3500, 3520, 4096, 6144, 8192,
    12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 262144, 524288,
];

/// Rows one request can miss at most in the profiled plans: 8 query rows of 2048 selections.
const MOST_ROWS_PER_REQUEST: f64 = 16384.0;

impl KernelSpec for HostRowCacheCopySpec {
    type Config = HostRowCacheCopyKernelConfig;
    type Input = HostRowCacheCopyKernelInput;

    const KIND: KernelKind = "host_row_cache_copy";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(|_config, _grid, input, _backend| {
        launches_of_most_requests(input.requests, input.missing_rows, |requests, missing_rows| HostRowCacheCopyKernelInput { requests, missing_rows })
    });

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
