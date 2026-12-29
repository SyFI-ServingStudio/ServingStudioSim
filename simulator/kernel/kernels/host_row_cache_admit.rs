//! Admission of selected cache rows from pinned host memory into a per-request GPU buffer: one launch that finds the missing rows,
//! gives them slots and loads them.
//!
//! ## Axes
//!
//! | axis | meaning | why it is one |
//! |---|---|---|
//! | `requests` | requests in the launch | a cluster of 8 CTAs copies one request's rows, so few requests cannot fill the link |
//! | `missing_rows` | rows loaded, over all requests | the bytes over PCIe |
//!
//! The size of the buffer is not an axis: 32,768 and 65,536 rows per request measured the same on B200. The misses are taken as even
//! over the requests.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{register_kernel, KernelSpec, OffGrid, PastGrid};
use crate::sweep::SweepGrid;
use crate::{KernelConfig, SweepCoords};

/// The kernels' own limit on requests in one launch.
const MAX_REQUESTS: u32 = 32;

pub(crate) const REQUEST_POINTS: [u32; 7] = [1, 2, 4, 8, 16, 24, 32];
/// A launch runs even when nothing is missing, so the axis starts at 0. The last point is every selection of 32 requests with 8 query
/// rows of 2048.
const MISSING_ROW_POINTS: [u32; 24] = [
    0, 8, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 262144, 524288,
];

/// More requests than one launch takes are launched in even groups. No other input is past the grid: a request cannot miss more rows than
/// it selects.
pub(crate) fn launches_of_most_requests<I>(requests: u32, missing_rows: u32, input: impl Fn(u32, u32) -> I) -> OffGrid<I> {
    let launches = requests.div_ceil(MAX_REQUESTS);
    if launches <= 1 {
        return OffGrid::Trend;
    }
    let share = |total: u32, launch: u32| total / launches + u32::from(launch < total % launches);
    OffGrid::Launches((0..launches).map(|launch| input(share(requests, launch), share(missing_rows, launch))).collect())
}

/// The row widths the kernels are compiled for: one layer's MLA latent and RoPE key in fp8, plain or with scales.
pub(crate) fn check_row_bytes(row_bytes: u32) -> anyhow::Result<()> {
    anyhow::ensure!(matches!(row_bytes, 576 | 656), "the host row cache kernels are compiled for rows of 576 or 656 bytes, not {row_bytes}");
    Ok(())
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HostRowCacheAdmitKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query rows per request, each with its own selection.
    pub query_rows: u32,
    /// Rows one query row selects.
    pub top_k: u32,
    pub row_bytes: u32,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct HostRowCacheAdmitKernelInput {
    pub requests: u32,
    pub missing_rows: u32,
}

pub struct HostRowCacheAdmitSpec;

impl KernelSpec for HostRowCacheAdmitSpec {
    type Config = HostRowCacheAdmitKernelConfig;
    type Input = HostRowCacheAdmitKernelInput;

    const KIND: KernelKind = "host_row_cache_admit";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(|_config, _grid, input, _backend| {
        launches_of_most_requests(input.requests, input.missing_rows, |requests, missing_rows| HostRowCacheAdmitKernelInput { requests, missing_rows })
    });

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![REQUEST_POINTS.map(f64::from).to_vec(), MISSING_ROW_POINTS.map(f64::from).to_vec()])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    /// More missing rows than selections.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let selected = f64::from(config.query_rows) * f64::from(config.top_k);
        grid.expand_2d(|requests, missing_rows| missing_rows > requests * selected)
    }

    /// What the vendored kernels are compiled for (`profiling/runners/attention/host_row_cache.py`).
    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        check_row_bytes(config.row_bytes)?;
        anyhow::ensure!(
            config.top_k == 2048 && matches!(config.query_rows, 1 | 8),
            "the host row cache admission is compiled for top_k 2048 and 1 or 8 query rows per request, not top_k {} and {} query rows",
            config.top_k,
            config.query_rows
        );
        Ok(())
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|requests, missing_rows| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("requests", requests as u32)
                .with("missing_rows", missing_rows as u32)
                .with("query_rows", config.query_rows)
                .with("top_k", config.top_k)
                .with("row_bytes", config.row_bytes)
        })
    }
}

register_kernel!(HostRowCacheAdmitKernel, HostRowCacheAdmitSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(query_rows: u32, row_bytes: u32) -> HostRowCacheAdmitKernelConfig {
        HostRowCacheAdmitKernelConfig { backends: vec!["cuda_cluster_ring"], gpu_name: "NVIDIA B200".to_string(), query_rows, top_k: 2048, row_bytes }
    }

    #[test]
    fn enumerate_emits_every_python_arg() {
        let config = config(8, 576);
        let grid = HostRowCacheAdmitSpec::sweep_grid(&config);
        let payloads = HostRowCacheAdmitSpec::enumerate(&config, &grid, "cuda_cluster_ring");
        let mut names: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["backend", "missing_rows", "query_rows", "requests", "row_bytes", "top_k"]);
    }

    /// Catches a spec the runner refuses: more missing rows than the requests select.
    #[test]
    fn only_shapes_with_enough_selections_are_profiled() {
        let config = config(1, 576);
        let grid = HostRowCacheAdmitSpec::sweep_grid(&config);
        let mask = HostRowCacheAdmitSpec::infeasible_mask(&config, &grid);
        let shapes = grid.expand_2d(|requests, missing_rows| (requests as u32, missing_rows as u32));
        let stripped = |shape: (u32, u32)| mask[shapes.iter().position(|&other| other == shape).unwrap()];
        assert!(!stripped((1, 2048)));
        assert!(stripped((1, 3072)));
        assert!(!stripped((32, 65536)));
        assert!(stripped((32, 98304)));
    }

    /// Catches 33 requests priced as one launch, or rows lost in the split.
    #[test]
    fn more_requests_than_a_launch_takes_are_several_launches() {
        assert!(matches!(launches_of_most_requests(32, 5000, |requests, rows| (requests, rows)), OffGrid::Trend));
        let OffGrid::Launches(launches) = launches_of_most_requests(65, 5000, |requests, rows| (requests, rows)) else { panic!() };
        assert_eq!(launches, [(22, 1667), (22, 1667), (21, 1666)]);
    }

    /// Catches a deployment priced from another kernel's rows: other widths take a different path in the source, or none.
    #[test]
    fn shapes_the_kernels_are_not_compiled_for_are_refused() {
        assert!(HostRowCacheAdmitSpec::validate_config(&config(8, 656)).is_ok());
        assert!(HostRowCacheAdmitSpec::validate_config(&config(4, 576)).is_err());
        assert!(HostRowCacheAdmitSpec::validate_config(&config(8, 4096)).is_err_and(|error| error.to_string().contains("4096")));
    }
}
