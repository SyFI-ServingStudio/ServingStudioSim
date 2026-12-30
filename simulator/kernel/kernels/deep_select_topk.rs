//! DeepSelect's bf16 row top-k (`deep_select.interface.topk`, one
//! `topk_select_bf16_normal::topk_kernel` launch, one CTA per row).
//!
//! DeepInfer's prefill indexer calls it on every logits chunk (top 512) and on
//! the candidate source layer's block scores (top 2048). The coordinates are
//! the row count and the valid scores per row; a call whose rows end at
//! different points (causal windows) is queried at their mean length.
//!
//! The row axis brackets DeepSelect's dispatch (`csrc/api.cpp`): a top-k of at
//! most 1024 runs one 512-thread CTA per SM while the rows fit in one wave and
//! two 256-thread CTAs per SM otherwise; a wider one always runs one 512-thread
//! CTA per SM; and at most six rows of at least 512K columns run the cluster
//! kernel.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

/// SMs of the two GPUs this kind is measured on. The B200 has 148
/// (`gpu/spec.json`); the B300 has no `sm_count` there, and its rows step at the
/// same places (148 -> 149, 296 -> 297, 592 -> 593).
const SMS: u32 = 148;

const LAST_ROWS: u32 = 8192;

/// Past one wave the time steps per wave of CTAs, not per row (B200: rows
/// 149-256 cost the same, 512 twice that), so the axis holds both sides of the
/// first steps: after one wave, where the dispatch changes, and after each of
/// the first two waves of 2 * SM rows, or, for a top-k past 1024, of the first
/// five waves of SM rows. Not bracketed: the third wave of 2 * SM rows, whose last
/// row (888) is priced 10-15% high on B200.
fn row_points(top_k: u32) -> Vec<f64> {
    let (rows_per_wave, waves) = if top_k <= 1024 { (2 * SMS, 2) } else { (SMS, 5) };
    Axis::sorted([
        Axis::values([1, 6, 7, 16, 32, 64, 128, 192, 256, 384, 512, 1024, 2048, 4096, LAST_ROWS]),
        Axis::wave_edges(SMS, 1),
        Axis::wave_edges(rows_per_wave, waves),
    ])
}

const ROW_LEN_POINTS: [u32; 14] = [
    512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 98304, 131072, 196608, 262144, 524288,
    1048576,
];

/// Short rows a top-k narrower than the first [`ROW_LEN_POINTS`] entry still
/// selects from (a top-128 over 16-token blocks of a 2K-8K context).
const SHORT_ROW_LEN_POINTS: [u32; 3] = [128, 256, 384];

/// The row-length axis, up to the first point at or past `max_row_len`. A row no
/// longer than `top_k` is a copy and one past it runs the selection, so the axis
/// holds both `top_k` and `top_k + 1`. Between the copy and the next point
/// alone, B200 rows of `top_k + 1` came out 18-29% low at a top-128 and
/// up to 74% low at a top-2048.
pub(crate) fn row_len_points(top_k: u32, max_row_len: u32) -> Vec<u32> {
    let short = SHORT_ROW_LEN_POINTS.into_iter().filter(|&n| n >= top_k);
    let mut points: Vec<u32> = short.chain(ROW_LEN_POINTS).chain([top_k, top_k + 1]).collect();
    points.sort_unstable();
    points.dedup();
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
            row_points(config.top_k),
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
    /// cache's Product extension below it ran to 0 ms (decode rows of 1-91
    /// scores). Rows past the row axis still extend linearly, as one
    /// launch at the lifted row length.
    fn off_grid(
        _config: &<Self as KernelSpec>::Config,
        grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        let first = grid.axes()[1][0] as u32;
        if input.row_len >= first {
            return OffGrid::Trend;
        }
        if input.num_rows <= LAST_ROWS {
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
        assert_eq!(rows.len(), 21);
    }

    /// A top-k past 1024 runs one CTA per SM at any row count, so it steps every
    /// 148 rows; a narrower one does not step at 444.
    #[test]
    fn wide_top_k_steps_every_wave_of_one_cta_per_sm() {
        let wide = row_points(2048);
        for last in [148.0, 296.0, 444.0, 592.0, 740.0] {
            assert!(wide.windows(2).any(|pair| pair == [last, last + 1.0]), "{last}");
        }
        assert!(!row_points(1024).contains(&444.0));
    }

    /// Catches a top-128 axis that starts at 512 (short block rows
    /// extrapolated) or an axis without the first row length that runs the selection.
    #[test]
    fn row_lengths_bracket_the_copy_and_reach_narrow_top_k() {
        assert_eq!(row_len_points(512, 131072)[0], 512);
        assert_eq!(row_len_points(2048, 131072)[0], 512);
        assert_eq!(row_len_points(512, 131072).len(), 11);
        assert_eq!(row_len_points(2048, 131072)[..5], [512, 1024, 2048, 2049, 4096]);
        let narrow = row_len_points(128, 65536);
        assert_eq!(&narrow[..5], &[128, 129, 256, 384, 512]);
        assert_eq!(narrow.last(), Some(&65536));
        assert_eq!(row_len_points(256, 65536)[..2], [256, 257]);
        // A deployment whose rows never pass 300 blocks stops at 384.
        assert_eq!(row_len_points(128, 300), vec![128, 129, 256, 384]);
        // Past the last point the whole axis stays.
        assert_eq!(row_len_points(512, 2_000_000).len(), ROW_LEN_POINTS.len() + 1);
    }

    /// Rows shorter than the first row-length point hold that point (never a
    /// Product extension toward 0 ms); rows past the row axis keep extending
    /// from the lifted length.
    #[test]
    fn short_rows_hold_the_row_length_edge() {
        let c = config(131072);
        let at = |num_rows, row_len| {
            DeepSelectTopkSpec::off_grid(&c, &DeepSelectTopkSpec::sweep_grid(&c), &DeepSelectTopkKernelInput { num_rows, row_len }, "deep_select")
        };
        assert!(matches!(at(64, 512), OffGrid::Trend));
        assert!(matches!(at(64, 200), OffGrid::Edge));
        match at(16384, 200) {
            OffGrid::Launches(l) => assert!(l.len() == 1 && l[0].num_rows == 16384 && l[0].row_len == 512),
            _ => panic!("rows past the axis must extend from the lifted row length"),
        }
    }
}
