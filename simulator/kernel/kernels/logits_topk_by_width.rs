//! Row-wise top-k over score matrices whose width moves from call to call.
//!
//! Reads the `logits_topk` rows (same args, same backends) on a grid of rows and columns. In
//! [`logits_topk`](super::logits_topk) the width names the call site, as a vocabulary does;
//! the scores of a prefill chunk against the keys of its context are as wide as the context.
//!
//! A framework that scores a chunk in pieces selects from each piece: one input per piece.

use crate::bridge::{ArgsPayload, DType, KernelKind, de_backends};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::logits_topk::LogitsTopkSpec;
use crate::sweep::{Axis, SweepGrid, MAX_PROFILE_ALLOCATION_BYTES};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LogitsTopkByWidthKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub top_k: u32,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct LogitsTopkByWidthKernelInput {
    /// Rows selected over.
    pub num_rows: u32,
    /// Columns of each row.
    pub num_columns: u32,
}

/// FlashInfer's `topk_clusters_exact` gives a row 8 clusters up to 32 rows, 4 below 128, 2
/// below 256 and 1 from there on, and 1 at any count below 8192 columns. With one cluster a
/// row, B200's 148 SMs end a wave every 74 rows; 296 | 297 is one of those steps.
const ROWS_AXIS: [u32; 20] = [
    1, 4, 16, 32, 33, 64, 96, 127, 128, 192, 255, 256, 296, 297, 512, 1024, 2048, 4096, 8192,
    16384,
];
/// Time steps up past each power of two and dips at it (B200, 8192 rows: 238, 224 and 256 us
/// at 3968, 4096 and 4224 columns), so each holds its neighbors of whole 128 columns. It
/// drops once more between 22528 and 24448 (1024 rows: 74 to 65 us).
const COLUMNS_AXIS: [u32; 22] = [
    512, 1024, 1152, 2048, 2176, 3968, 4096, 4224, 8064, 8192, 8320, 16256, 16384, 16512, 22528,
    24448, 24576, 24704, 49152, 65536, 131072, 262144,
];

pub struct LogitsTopkByWidthSpec;

impl KernelSpec for LogitsTopkByWidthSpec {
    type Config = LogitsTopkByWidthKernelConfig;
    type Input = LogitsTopkByWidthKernelInput;

    const KIND: KernelKind = "logits_topk_by_width";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn profile_kind() -> KernelKind {
        LogitsTopkSpec::KIND
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::values(ROWS_AXIS), Axis::values(COLUMNS_AXIS)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let top_k = f64::from(config.top_k);
        let element = f64::from(config.dtype.size_bytes());
        grid.expand_2d(|rows, columns| {
            columns < top_k || rows * columns * element > MAX_PROFILE_ALLOCATION_BYTES
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_rows, num_columns| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_rows", num_rows as u32)
                .with("num_columns", num_columns as u32)
                .with("top_k", config.top_k)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(LogitsTopkByWidthKernel, LogitsTopkByWidthSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::logits_topk::LogitsTopkKernelConfig;

    /// A name or value that differs from `logits_topk`'s makes every row unreachable.
    #[test]
    fn it_reads_the_rows_of_the_fixed_width_kind() {
        let config = LogitsTopkByWidthKernelConfig {
            backends: vec!["flashinfer_unsorted"],
            gpu_name: "NVIDIA B200".into(),
            top_k: 511,
            dtype: DType::Fp32,
        };
        let fixed = LogitsTopkKernelConfig {
            backends: config.backends.clone(),
            gpu_name: config.gpu_name.clone(),
            num_columns: 512.into(),
            top_k: 511,
            dtype: DType::Fp32,
        };
        let grid = LogitsTopkByWidthSpec::sweep_grid(&config);
        let ours = LogitsTopkByWidthSpec::enumerate(&config, &grid, "flashinfer_unsorted");
        let theirs = LogitsTopkSpec::enumerate(&fixed, &LogitsTopkSpec::sweep_grid(&fixed), "flashinfer_unsorted");
        assert_eq!(ours[0].fields(), theirs[0].fields());
        assert_eq!(LogitsTopkByWidthSpec::profile_kind(), "logits_topk");
    }
}
