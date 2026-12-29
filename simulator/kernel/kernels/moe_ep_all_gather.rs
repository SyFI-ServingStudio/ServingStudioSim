//! Ragged hidden-state plus router-logit all-gatherv for naive DP/EP MoE.
//!
//! `hidden_dtype` bf16 gathers the unquantized hidden states. `fp8_e4m3` is
//! vLLM's block-FP8 prepare (`naive_dp_ep.py`): fp8 activations plus their fp32
//! per-128-element scales as the extra tensor, alongside the fp32 router logits.

use std::collections::BTreeSet;
use std::sync::Mutex;

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, BackendGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MoeEpCollectiveKernelInput {
    pub per_rank_tokens: Vec<u32>,
}

/// vLLM runs a different NCCL call when every rank carries the same count:
/// `all_gather`/`reduce_scatter` instead of one grouped broadcast/reduce per
/// root (`cuda_communicator.py` `all_gatherv`/`reduce_scatterv`). The second
/// coordinate keeps the two apart: the largest rank's count when the ranks
/// differ, and zero when they are equal, so an equal split reads only the zero
/// line and a ragged one never interpolates toward it.
impl SweepCoords for MoeEpCollectiveKernelInput {
    fn coords(&self) -> Coords {
        let total = self.per_rank_tokens.iter().copied().sum::<u32>();
        let maximum = self.per_rank_tokens.iter().copied().max().unwrap_or(0);
        let equal = self.per_rank_tokens.iter().all(|&tokens| tokens == maximum);
        let ragged_max = if equal { 0 } else { maximum };
        Coords::new([f64::from(total), f64::from(ragged_max)])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["total_tokens", "ragged_max_rank_tokens"]
    }
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoeEpAllGatherKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    pub hidden_size: Dim,
    pub num_experts: Dim,
    #[compute_dtype]
    pub hidden_dtype: DType,
    pub router_dtype: DType,
    pub fabric: String,
    /// Largest token count summed over the group, which bounds the grid's
    /// total-token axis. One rank's scheduler budget times num_gpus when every
    /// rank can fill its batch.
    pub max_total_tokens: u32,
}

pub struct MoeEpAllGatherSpec;

impl KernelSpec for MoeEpAllGatherSpec {
    type Config = MoeEpAllGatherKernelConfig;
    type Input = MoeEpCollectiveKernelInput;

    const KIND: KernelKind = "moe_ep_all_gather";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // PyNcclCommunicator accepts any world size but disables itself at one rank, where no collective runs.
        anyhow::ensure!(config.num_gpus >= 2, "EP all-gather needs >= 2 ranks, got {}", config.num_gpus);
        // The dtypes the runner packs (`moe_ep_collectives_vllm_pynccl.py`).
        anyhow::ensure!(
            matches!(config.hidden_dtype, DType::Bf16 | DType::Fp8E4m3),
            "the grouped EP all-gather is measured for bf16 and fp8_e4m3 rows, not {}",
            config.hidden_dtype.as_str()
        );
        anyhow::ensure!(
            config.router_dtype == DType::Fp32,
            "the grouped EP all-gather is measured with fp32 router logits, not {}",
            config.router_dtype.as_str()
        );
        // One node over NVLink, or the job's nodes over InfiniBand (vllm_pynccl).
        anyhow::ensure!(matches!(config.fabric.as_str(), "nvlink" | "infiniband"), "fabric must be nvlink or infiniband, got {:?}", config.fabric);
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        collective_grid(config.max_total_tokens)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|total, ragged_max| {
            canonical_tokens(config.num_gpus, total as u32, ragged_max as u32).is_none()
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|total, ragged_max| {
            let per_rank_tokens =
                canonical_tokens(config.num_gpus, total as u32, ragged_max as u32)
                    .unwrap_or_else(|| vec![total as u32; config.num_gpus as usize]);
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("per_rank_tokens", per_rank_tokens)
                .with("hidden_size", config.hidden_size.get())
                .with("num_experts", config.num_experts.get())
                .with("hidden_dtype", config.hidden_dtype.as_str())
                .with("router_dtype", config.router_dtype.as_str())
                .with("fabric", config.fabric.clone())
        })
    }
}

/// Points of the largest per-rank batch, the second grid axis; 0 is the
/// equal-split line.
const RANK_TOKEN_POINTS: [u32; 9] = [0, 1, 4, 16, 64, 256, 1024, 4096, 8192];
/// The largest per-rank batch the collective grid measures.
pub const MAX_RANK_TOKENS: u32 = RANK_TOKEN_POINTS[RANK_TOKEN_POINTS.len() - 1];
/// Total-token points; the ones below 16384 are also per-rank points.
const TOTAL_TOKEN_POINTS: [u32; 11] = [1, 4, 16, 64, 256, 1024, 4096, 8192, 16384, 32768, 65536];

/// The (total tokens, ragged largest rank tokens) grid shared by the naive
/// DP/EP MoE collectives. The total axis ends at the first point at or past
/// `max_total_tokens`.
pub(crate) fn collective_grid(max_total_tokens: u32) -> SweepGrid {
    collective_grid_with_totals(max_total_tokens, &[])
}

/// [`collective_grid`] with extra total-token points chosen by the arch (the
/// totals its steps actually exchange), merged into the shared axis in order.
/// The extra totals are measured on the equal-split line only: see
/// [`extra_total_off_the_zero_line`].
pub(crate) fn collective_grid_with_totals(max_total_tokens: u32, extra_totals: &[u32]) -> SweepGrid {
    let totals = with_extra_totals(Axis::values(TOTAL_TOKEN_POINTS), max_total_tokens, extra_totals);
    SweepGrid::new(vec![totals, Axis::values(RANK_TOKEN_POINTS)])
}

/// `points` through the first at or past `max_total_tokens`, plus the extra
/// totals up to it.
fn with_extra_totals(points: Vec<f64>, max_total_tokens: u32, extra_totals: &[u32]) -> Vec<f64> {
    let extra = extra_totals.iter().copied().filter(|&total| total <= max_total_tokens);
    let mut totals = Axis::chain([Axis::through(points, max_total_tokens), Axis::values(extra)]);
    totals.sort_by(f64::total_cmp);
    totals
}

/// Whether a grid cell is a ragged cell at an arch-added total. Those totals
/// are added for equal-split steps, so only their zero-line cell is profiled;
/// the ragged cells stay unmeasured (infeasible) and ragged lookups keep
/// reading the shared totals' rows.
pub(crate) fn extra_total_off_the_zero_line(total_tokens: u32, ragged_max_rank_tokens: u32) -> bool {
    ragged_max_rank_tokens != 0 && !TOTAL_TOKEN_POINTS.contains(&total_tokens)
}

/// The per-rank counts profiled at one grid cell, or `None` when the cell
/// names no such split. `ragged_max_rank_tokens == 0` is the equal split, which
/// needs `total_tokens` divisible by the group; otherwise rank 0 carries the
/// maximum and the rest is spread as evenly as it fits, and a cell whose only
/// such split is equal is left to the zero line.
pub(crate) fn canonical_tokens(
    num_gpus: u32,
    total_tokens: u32,
    ragged_max_rank_tokens: u32,
) -> Option<Vec<u32>> {
    if num_gpus < 2 || total_tokens == 0 {
        return None;
    }
    if ragged_max_rank_tokens == 0 {
        return (total_tokens % num_gpus == 0)
            .then(|| vec![total_tokens / num_gpus; num_gpus as usize]);
    }
    let max_rank_tokens = ragged_max_rank_tokens;
    if max_rank_tokens > total_tokens || total_tokens >= max_rank_tokens.checked_mul(num_gpus)? {
        return None;
    }
    let mut tokens = vec![0; num_gpus as usize];
    tokens[0] = max_rank_tokens;
    let mut remaining = total_tokens - max_rank_tokens;
    for rank in 1..num_gpus as usize {
        let ranks_left = num_gpus as usize - rank;
        let count = remaining.div_ceil(ranks_left as u32).min(max_rank_tokens);
        tokens[rank] = count;
        remaining -= count;
    }
    (remaining == 0).then_some(tokens)
}

/// The fixed MNNVL exchange backends
/// (`profiling/runners/comm/csrc/mnnvl_fixed_exchange.cuh`).
const FIXED_EXCHANGE_BACKENDS: [&str; 2] = ["mnnvl_lamport", "mnnvl_pull"];

/// max/mean lines of [`split_ratio_grid`] besides the even split (1) and all
/// rows on one rank (the group size). The reduce-scatter turns from its send
/// side to its busiest receiver between 1.25 and 2.
const SPLIT_RATIOS: [f64; 3] = [1.25, 1.5, 2.0];

/// Backends of FlashInfer's MixedComm kernels, which take equal splits only.
const EQUAL_SPLIT_BACKENDS: &str = "flashinfer_mixed_comm_";

/// Whether `backend` runs the exchange `spec`: the MixedComm kernels run groups
/// of 2, 4 or 8 with the same rows on every rank and rows of whole 16-byte
/// vectors (`profiling/runners/comm/flashinfer_direct_exchange.py`); the other
/// backends run every split.
pub(crate) fn runs_split(backend: &str, hidden_size: u32, spec: &ArgsPayload) -> bool {
    if !backend.starts_with(EQUAL_SPLIT_BACKENDS) {
        return true;
    }
    let Some(ranks) = spec.fields().get("per_rank_tokens").and_then(|ranks| ranks.as_array()) else {
        return false;
    };
    matches!(ranks.len(), 2 | 4 | 8) && ranks.iter().all(|rows| *rows == ranks[0]) && hidden_size % 8 == 0
}

/// The (total rows, max/mean rows) grid of [`FIXED_EXCHANGE_BACKENDS`]. They are one
/// launch whose work follows the ranks' counts, with no separate path for equal
/// ones (unlike vLLM's NCCL calls, see [`MoeEpCollectiveKernelInput`]), so the
/// even split is the ratio-1 end of the axis and a nearly even one is priced
/// next to it. FlashInfer's MixedComm kernels run only that even end
/// ([`runs_split`]), measured from one row per rank. `None` for other backends
/// and for group sizes the totals do not divide by. A config's own equal-split
/// totals join the total-row axis.
pub(crate) fn split_ratio_grid(
    backend: &'static str,
    num_gpus: u32,
    max_total_tokens: u32,
    extra_total_tokens: &[u32],
    spec: impl Fn(Vec<u32>) -> ArgsPayload,
) -> Option<BackendGrid> {
    let equal_only = backend.starts_with(EQUAL_SPLIT_BACKENDS);
    if !(equal_only || FIXED_EXCHANGE_BACKENDS.contains(&backend)) || num_gpus < 2 {
        return None;
    }
    if !num_gpus.is_power_of_two() {
        static WARNED: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());
        if WARNED.lock().expect("split-ratio warnings").insert(num_gpus) {
            tracing::warn!(
                "[build]   {backend} collectives over {num_gpus} ranks have no total_tokens x \
                 max_over_mean_rank_tokens grid; a nearly even split is priced as an uneven one"
            );
        }
        return None;
    }
    let extra_points = equal_only.then_some(num_gpus);
    let mut points = Axis::values(TOTAL_TOKEN_POINTS.into_iter().chain([512, 2048]).chain(extra_points));
    points.sort_by(f64::total_cmp);
    let totals = with_extra_totals(points, max_total_tokens, extra_total_tokens);
    let mut ratios = vec![1.0];
    ratios.extend(SPLIT_RATIOS.into_iter().filter(|&r| r < f64::from(num_gpus)));
    ratios.push(f64::from(num_gpus));
    let grid = SweepGrid::new(vec![totals, ratios]);
    let specs = grid.expand_2d(|total, ratio| {
        let largest = total * ratio / f64::from(num_gpus);
        if largest.fract() != 0.0 {
            return None;
        }
        let ragged_max = if ratio == 1.0 { 0 } else { largest as u32 };
        canonical_tokens(num_gpus, total as u32, ragged_max).map(&spec)
    });
    Some(BackendGrid {
        grid,
        axis_names: &["total_tokens", "max_over_mean_rank_tokens"],
        // At one ratio the time grows linearly with the rows.
        cache_kind: CacheKind::Cache2DLinear(Extrapolation::Product),
        specs,
        infeasible: Vec::new(),
    })
}

/// [`MoeEpCollectiveKernelInput`]'s coordinates on [`split_ratio_grid`]'s axes.
pub(crate) fn split_ratio_coords(num_gpus: u32, kind_coords: &Coords) -> Coords {
    let (total, ragged_max) = (kind_coords[0], kind_coords[1]);
    let ranks = f64::from(num_gpus);
    let ratio = if ragged_max == 0.0 {
        1.0
    } else {
        (ragged_max * ranks / total).clamp(1.0, ranks)
    };
    Coords::new([total, ratio])
}

register_kernel!(MoeEpAllGatherKernel, MoeEpAllGatherSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_splits_read_the_zero_line_and_ragged_ones_their_maximum() {
        let ragged = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![128, 96, 0, 32],
        };
        assert_eq!(&*ragged.coords(), &[256.0, 128.0]);
        let nearly_equal = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![2, 1, 1, 1, 1, 1, 1, 1],
        };
        assert_eq!(&*nearly_equal.coords(), &[9.0, 2.0]);
        let equal = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![4; 8],
        };
        assert_eq!(&*equal.coords(), &[32.0, 0.0]);
    }

    #[test]
    fn canonical_tokens_profile_an_equal_split_only_on_the_zero_line() {
        assert_eq!(canonical_tokens(4, 256, 128), Some(vec![128, 43, 43, 42]));
        assert_eq!(canonical_tokens(4, 256, 32), None);
        // The ragged cell whose only split is equal belongs to the zero line.
        assert_eq!(canonical_tokens(4, 256, 64), None);
        assert_eq!(canonical_tokens(4, 256, 0), Some(vec![64; 4]));
        assert_eq!(canonical_tokens(8, 16, 0), Some(vec![2; 8]));
        assert_eq!(canonical_tokens(8, 4, 0), None);
    }

    #[test]
    fn an_equal_split_is_priced_from_equal_split_rows_only() {
        use crate::bridge::KernelMetrics;
        use crate::cache::{Cache, Cache2DLinear};
        let timed = |time_ms: f64| KernelMetrics {
            exposed_time_ms: None,
            time_ms,
            tflops: None,
            memory_bandwidth_gbps: None,
            algbw_gbps: None,
            busbw_gbps: None,
            energy_j: 0.0,
        };
        // 8 ranks: the ragged rows cost 200, the equal-split rows 20.
        let grid = collective_grid(8192);
        let (totals, maxima) = (&grid.axes()[0], &grid.axes()[1]);
        let samples: Vec<KernelMetrics> = totals
            .iter()
            .flat_map(|&total| maxima.iter().map(move |&ragged_max| (total, ragged_max)))
            .map(
                |(total, ragged_max)| match canonical_tokens(8, total as u32, ragged_max as u32) {
                    None => KernelMetrics::non_finite(),
                    Some(_) if ragged_max == 0.0 => timed(0.020),
                    Some(_) => timed(0.200),
                },
            )
            .collect();
        let (cache, _) = Cache2DLinear::from_samples(&grid, &samples);
        let time_us = |per_rank_tokens: Vec<u32>| {
            let coords = MoeEpCollectiveKernelInput { per_rank_tokens }.coords();
            f64::from(cache.eval(&coords).m.time_ms) * 1e3
        };
        for tokens in [1, 2, 4, 8, 32, 88] {
            assert!(
                (time_us(vec![tokens; 8]) - 20.0).abs() < 1e-3,
                "{tokens} per rank"
            );
        }
        assert!((time_us(vec![2, 1, 1, 1, 1, 1, 1, 1]) - 200.0).abs() < 1e-3);
        assert!((time_us(vec![88, 87, 87, 87, 87, 87, 87, 87]) - 200.0).abs() < 1e-3);
    }

    #[test]
    fn extra_totals_merge_into_the_axis_and_stay_on_the_zero_line() {
        let shared = collective_grid(8192);
        assert_eq!(collective_grid_with_totals(8192, &[]).axes(), shared.axes());
        let extended = collective_grid_with_totals(8192, &[48, 32, 64, 16384]);
        // Merged in order, duplicates of shared points and totals past the
        // bound dropped; the ragged axis is unchanged.
        assert_eq!(
            extended.axes()[0],
            vec![1.0, 4.0, 16.0, 32.0, 48.0, 64.0, 256.0, 1024.0, 4096.0, 8192.0]
        );
        assert_eq!(extended.axes()[1], shared.axes()[1]);
        assert!(!extra_total_off_the_zero_line(48, 0));
        assert!(extra_total_off_the_zero_line(48, 4));
        assert!(!extra_total_off_the_zero_line(64, 4));
    }

    #[test]
    fn collective_grid_extends_totals_only_to_the_requested_bound() {
        let small = collective_grid(8192);
        assert_eq!(small.axes()[0].last(), Some(&8192.0));
        // A budget between points keeps the point above it.
        assert_eq!(collective_grid(3072).axes()[0].last(), Some(&4096.0));
        let large = collective_grid(65536);
        assert_eq!(large.axes()[0].last(), Some(&65536.0));
        assert_eq!(large.axes()[1].first(), Some(&0.0));
        assert_eq!(large.axes()[1].last(), Some(&8192.0));
    }

    fn split_grid(backend: &'static str, num_gpus: u32, extra: &[u32]) -> Option<BackendGrid> {
        split_ratio_grid(backend, num_gpus, 8192, extra, |tokens| {
            ArgsPayload::new().with("per_rank_tokens", tokens)
        })
    }

    #[test]
    fn only_the_mnnvl_exchange_prices_even_and_uneven_splits_on_one_axis() {
        assert!(split_grid("vllm_pynccl", 8, &[]).is_none());
        // An extra total is one more line; one already on the axis changes nothing.
        let totals = |extra: &[u32]| split_grid("mnnvl_lamport", 8, extra).unwrap().grid.axes()[0].clone();
        assert_eq!(totals(&[8192]), totals(&[]));
        assert_eq!(totals(&[6144]).len(), totals(&[]).len() + 1);
        assert!(split_grid("mnnvl_pull", 6, &[]).is_none());
        let grid = split_grid("mnnvl_lamport", 8, &[]).unwrap();
        assert_eq!(grid.grid.axes()[1], vec![1.0, 1.25, 1.5, 2.0, 8.0]);
        assert_eq!(split_grid("mnnvl_pull", 2, &[]).unwrap().grid.axes()[1], vec![1.0, 1.25, 1.5, 2.0]);
        // Row-major cells: the 4096-row line, one split per ratio.
        let row = grid.grid.axes()[0].iter().position(|&t| t == 4096.0).unwrap();
        let largest: Vec<u64> = grid.specs[row * 5..row * 5 + 5]
            .iter()
            .map(|spec| spec.as_ref().unwrap().fields()["per_rank_tokens"][0].as_u64().unwrap())
            .collect();
        assert_eq!(largest, [512, 640, 768, 1024, 4096]);
        // 16 rows over 8 ranks have no 1.25 split.
        let row = grid.grid.axes()[0].iter().position(|&t| t == 16.0).unwrap();
        assert!(grid.specs[row * 5].is_some() && grid.specs[row * 5 + 1].is_none());
    }

    /// FlashInfer's MixedComm kernels are measured on equal splits only, from one row per rank, and an uneven split is out of their
    /// reach, so best-of-N takes a backend that runs it.
    #[test]
    fn an_equal_split_kernel_does_not_reach_an_uneven_split() {
        use crate::kernels::{KernelSpec, RowAllGatherKernelConfig, RowAllGatherSpec};
        let backend = "flashinfer_mixed_comm_multicast";
        let config = |num_gpus| RowAllGatherKernelConfig {
            backends: vec![backend],
            gpu_name: "NVIDIA B200".into(),
            num_gpus,
            hidden_size: crate::Dim::lit(7168),
            dtype: DType::Bf16,
            fabric: "nvlink".into(),
            max_total_tokens: 8192,
            extra_total_tokens: Vec::new(),
        };
        let own = RowAllGatherSpec::backend_grid(&config(8), backend).unwrap();
        let runs: Vec<u64> = own.specs.iter().flatten().filter(|spec| RowAllGatherSpec::backend_runs(&config(8), backend, spec))
            .map(|spec| {
                let ranks = spec.fields()["per_rank_tokens"].as_array().unwrap();
                assert!(ranks.iter().all(|rows| *rows == ranks[0]));
                ranks[0].as_u64().unwrap()
            }).collect();
        assert_eq!(runs, [1, 2, 8, 32, 64, 128, 256, 512, 1024]);
        let grid = RowAllGatherSpec::sweep_grid(&config(6));
        assert!(RowAllGatherSpec::enumerate(&config(6), &grid, backend).iter().all(|spec| !RowAllGatherSpec::backend_runs(&config(6), backend, spec)));
    }

    #[test]
    fn a_split_one_row_short_of_even_sits_next_to_the_even_line() {
        let ratio = |per_rank_tokens: Vec<u32>| {
            let ranks = per_rank_tokens.len() as u32;
            let kind_coords = MoeEpCollectiveKernelInput { per_rank_tokens }.coords();
            split_ratio_coords(ranks, &kind_coords).as_slice().to_vec()
        };
        assert_eq!(ratio(vec![512; 8]), [4096.0, 1.0]);
        let short = ratio(vec![512, 512, 512, 512, 512, 512, 512, 511]);
        assert_eq!(short[0], 4095.0);
        assert!(short[1] > 1.0 && short[1] < 1.001);
        assert_eq!(ratio(vec![0, 0, 7, 0]), [7.0, 4.0]);
    }

    /// Regression: 3 rows over 4 ranks as [1, 1, 0, 1] sat between the 1- and
    /// 4-row lines at max/mean 1.33, where neither has a 1.25 or 1.5 split, and
    /// the run aborted without a price. Every split of 1 to 32 rows has one, and
    /// filling the gaps moves no input the measured cells already answer.
    #[test]
    fn every_split_of_a_few_rows_has_a_price() {
        use crate::bridge::KernelMetrics;
        use crate::cache::interp::CoverageFlags;
        use crate::cache::BackendCache;
        for ranks in [2u32, 4, 8] {
            let own = split_grid("mnnvl_lamport", ranks, &[]).unwrap();
            let samples: Vec<KernelMetrics> = own
                .specs
                .iter()
                .map(|spec| {
                    let Some(spec) = spec else {
                        return KernelMetrics::non_finite();
                    };
                    let rows: Vec<u64> =
                        serde_json::from_value(spec.fields()["per_rank_tokens"].clone()).unwrap();
                    let (total, largest) = (rows.iter().sum::<u64>(), *rows.iter().max().unwrap());
                    KernelMetrics {
                        time_ms: 5.0 + 0.01 * total as f64 + 0.1 * largest as f64,
                        energy_j: 1.0,
                        ..KernelMetrics::non_finite()
                    }
                })
                .collect();
            let fit = || {
                BackendCache::fit(own.cache_kind, &own.grid, &samples)
                    .0
            };
            let (measured, mut filled) = (fit(), fit());
            filled
                .fill_gaps(own.cache_kind, &own.grid, &samples);
            let mut gaps = Vec::new();
            for total in 1..=32u32 {
                for largest in total.div_ceil(ranks)..=total {
                    let ragged_max = if largest * ranks == total { 0 } else { largest };
                    let kind_coords = Coords::new([f64::from(total), f64::from(ragged_max)]);
                    let coords = split_ratio_coords(ranks, &kind_coords);
                    let (before, after) = (measured.eval(&coords), filled.eval(&coords));
                    assert!(
                        !after.coverage.contains(CoverageFlags::NO_COVERAGE)
                            && (5.0..12.0).contains(&after.m.time_ms),
                        "{total} rows, largest {largest} of {ranks} ranks: {} ms",
                        after.m.time_ms
                    );
                    if before.coverage.contains(CoverageFlags::NO_COVERAGE) {
                        assert!(after.coverage.contains(CoverageFlags::EXTRAPOLATED));
                        gaps.push((total, largest));
                    } else {
                        assert_eq!(before.m.time_ms.to_bits(), after.m.time_ms.to_bits());
                        assert_eq!(before.coverage, after.coverage);
                    }
                }
            }
            assert_eq!(gaps, if ranks == 4 { vec![(3, 1)] } else { vec![] });
        }
    }
}
