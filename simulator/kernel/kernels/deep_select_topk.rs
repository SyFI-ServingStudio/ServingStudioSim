//! DeepSelect's bf16 row top-k (`deep_select.interface.topk`, one
//! `topk_select_bf16_normal::topk_kernel` launch, one CTA per row).
//!
//! DeepInfer's prefill indexer calls it on every logits chunk (top 512) and on
//! the candidate source layer's block scores (top 2048). The coordinates are
//! the row count and the valid scores per row; a call whose rows end at
//! different points (causal windows) is queried at their mean length.
//!
//! The row axis brackets DeepSelect's dispatch: a single wave of CTAs (rows
//! <= SM count, 148 on SM100) runs the 512-thread kernel, more rows the
//! 256-thread one, and at most six rows of at least 512K columns the cluster
//! kernel (`csrc/api.cpp`).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

/// Past one wave the time steps per wave of CTAs, not per row (B200: rows
/// 149-256 cost the same, 512 twice that), so the axis brackets the 256-thread
/// kernel's two CTAs per SM (296 rows per wave) as well.
const ROW_POINTS: [u32; 21] = [
    1, 6, 7, 16, 32, 64, 128, 148, 149, 192, 256, 296, 297, 384, 512, 592, 593, 1024, 2048, 4096,
    8192,
];

const ROW_LEN_POINTS: [u32; 14] = [
    512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 98304, 131072, 196608, 262144, 524288,
    1048576,
];

/// Short rows a top-k narrower than the first [`ROW_LEN_POINTS`] entry still
/// selects from (a top-128 over 16-token blocks of a 2K-8K context): every
/// point from `top_k` up. A row no longer than `top_k` is a copy and one past
/// it runs the selection, so the axis also holds `top_k + 1`: without it a
/// 200-long top-128 row interpolated between the copy at 128 and 256 came out
/// 18-29% low on B200 (minimax-m4 4db86f1c). Top-k of 512 and wider keep the
/// axis unchanged.
const SHORT_ROW_LEN_POINTS: [u32; 3] = [128, 256, 384];

/// The row-length axis, up to the first point at or past `max_row_len`.
pub(crate) fn row_len_points(top_k: u32, max_row_len: u32) -> Vec<u32> {
    let mut short: Vec<u32> = SHORT_ROW_LEN_POINTS
        .iter()
        .copied()
        .filter(|&n| n >= top_k && n < ROW_LEN_POINTS[0])
        .collect();
    if short.first() == Some(&top_k) {
        short.insert(1, top_k + 1);
    }
    let mut points: Vec<u32> = short.into_iter().chain(ROW_LEN_POINTS).collect();
    if let Some(i) = points.iter().position(|&n| n >= max_row_len) {
        points.truncate(i + 1);
    }
    points
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DeepSelectTopkKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub top_k: u32,
    #[compute_dtype]
    pub dtype: DType,
    /// Longest row the deployment selects from. Bounds the row-length axis only.
    pub max_row_len: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct DeepSelectTopkKernelInput {
    pub num_rows: u32,
    pub row_len: u32,
}

pub struct DeepSelectTopkSpec;

impl KernelSpec for DeepSelectTopkSpec {
    type Config = DeepSelectTopkKernelConfig;
    type Input = DeepSelectTopkKernelInput;

    const KIND: KernelKind = "deep_select_topk";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::values(ROW_POINTS),
            Axis::values(row_len_points(config.top_k, config.max_row_len)),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        // One CTA streams each row: rows x length is the work.
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(
            (1..=4096).contains(&config.top_k),
            "DeepSelect bf16 top-k takes top_k in 1..=4096"
        );
        anyhow::ensure!(config.max_row_len >= 1, "max_row_len must be positive");
        Ok(())
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_rows, row_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_rows", num_rows as u32)
                .with("row_len", row_len as u32)
                .with("top_k", config.top_k)
                .with("dtype", config.dtype.as_str())
        })
    }
}

impl DeepSelectTopkSpec {
    /// A row shorter than the row-length axis's first point (`top_k` or 512)
    /// is a copy of at most that many scores: hold that point's time. The
    /// cache's Product extension below it ran to 0 ms (DSv4.1 decode rows of
    /// 1-91 scores). Rows past the row axis still extend linearly, as one
    /// launch at the lifted row length.
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        let first = row_len_points(config.top_k, config.max_row_len)[0];
        if input.row_len >= first {
            return OffGrid::Trend;
        }
        if input.num_rows <= *ROW_POINTS.last().expect("non-empty axis") {
            return OffGrid::Edge;
        }
        OffGrid::Launches(vec![DeepSelectTopkKernelInput {
            num_rows: input.num_rows,
            row_len: first,
        }])
    }
}

register_kernel!(DeepSelectTopkKernel, DeepSelectTopkSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(max_row_len: u32) -> DeepSelectTopkKernelConfig {
        DeepSelectTopkKernelConfig {
            backends: vec!["deep_select"],
            gpu_name: "NVIDIA B200".to_string(),
            top_k: 512,
            dtype: DType::Bf16,
            max_row_len,
        }
    }

    #[test]
    fn enumerate_emits_every_python_arg() {
        let grid = SweepGrid::new(vec![Axis::values([4096]), Axis::values([65536])]);
        let payloads = DeepSelectTopkSpec::enumerate(&config(131072), &grid, "deep_select");
        let mut names: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["backend", "dtype", "num_rows", "row_len", "top_k"]);
    }

    /// The single-wave / multi-wave dispatch edge must be a pair of grid
    /// points, or interpolation smears the switch across 128..192 rows.
    #[test]
    fn row_axis_brackets_the_sm100_wave_edge() {
        let grid = DeepSelectTopkSpec::sweep_grid(&config(131072));
        let rows = &grid.axes()[0];
        assert!(rows.contains(&148.0) && rows.contains(&149.0));
        // Two 256-thread CTAs per SM: the second wave starts at 297 rows. Without
        // the pair, 384 decode rows interpolate 256..512 and lose a quarter.
        assert!(rows.contains(&296.0) && rows.contains(&297.0));
        assert_eq!(grid.axes()[1].last(), Some(&131072.0));
    }

    /// Catches a top-128 axis that starts at 512 (short block rows
    /// extrapolated) or a change to the top-512 / top-2048 axes already filled.
    #[test]
    fn narrow_top_k_adds_short_rows_only() {
        assert_eq!(row_len_points(512, 131072)[0], 512);
        assert_eq!(row_len_points(2048, 131072)[0], 512);
        assert_eq!(row_len_points(512, 131072).len(), 10);
        let narrow = row_len_points(128, 65536);
        assert_eq!(&narrow[..5], &[128, 129, 256, 384, 512]);
        assert_eq!(narrow.last(), Some(&65536));
        assert_eq!(row_len_points(256, 65536)[..2], [256, 257]);
        // A deployment whose rows never pass 300 blocks stops at 384.
        assert_eq!(row_len_points(128, 300), vec![128, 129, 256, 384]);
        // Past the last point the whole axis stays.
        assert_eq!(row_len_points(512, 2_000_000).len(), ROW_LEN_POINTS.len());
    }

    /// Rows shorter than the first row-length point hold that point (never a
    /// Product extension toward 0 ms); rows past the row axis keep extending
    /// from the lifted length.
    #[test]
    fn short_rows_hold_the_row_length_edge() {
        let c = config(131072);
        let at = |num_rows, row_len| {
            DeepSelectTopkSpec::off_grid(&c, &DeepSelectTopkKernelInput { num_rows, row_len }, "deep_select")
        };
        assert!(matches!(at(64, 512), OffGrid::Trend));
        assert!(matches!(at(64, 200), OffGrid::Edge));
        match at(16384, 200) {
            OffGrid::Launches(l) => assert!(l.len() == 1 && l[0].num_rows == 16384 && l[0].row_len == 512),
            _ => panic!("rows past the axis must extend from the lifted row length"),
        }
    }
}
