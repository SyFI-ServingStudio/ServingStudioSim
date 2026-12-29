//! Ragged hidden-state plus router-logit all-gatherv for naive DP/EP MoE.
//!
//! `hidden_dtype` bf16 gathers the unquantized hidden states. `fp8_e4m3` is
//! vLLM's block-FP8 prepare (`naive_dp_ep.py`): fp8 activations plus their fp32
//! per-128-element scales as the extra tensor, alongside the fp32 router logits.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, BackendGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MoeEpCollectiveKernelInput {
    pub per_rank_tokens: Vec<u32>,
}

/// `(total rows, split)`, the split being the largest rank's rows over the
/// mean, from 1 to the group size, and [`EQUAL_SPLIT`] when all ranks carry the
/// same count. vLLM runs another NCCL call for an equal split
/// (`all_gather`/`reduce_scatter` instead of one grouped broadcast/reduce per
/// root, `cuda_communicator.py` `all_gatherv`/`reduce_scatterv`), so the two are
/// measured apart: an equal split reads only its own line and an uneven one,
/// whose ratio is above 1, never interpolates toward it.
impl SweepCoords for MoeEpCollectiveKernelInput {
    fn coords(&self) -> Coords {
        let total = self.per_rank_tokens.iter().copied().sum::<u32>();
        let largest = self.per_rank_tokens.iter().copied().max().unwrap_or(0);
        let equal = self.per_rank_tokens.iter().all(|&tokens| tokens == largest);
        let mean = f64::from(total) / self.per_rank_tokens.len() as f64;
        Coords::new([f64::from(total), if equal { EQUAL_SPLIT } else { f64::from(largest) / mean }])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["total_tokens", "max_over_mean_rank_tokens"]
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
        collective_grid(config.num_gpus, config.max_total_tokens, &[])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|total, split| split_tokens(config.num_gpus, total, split).is_none())
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|total, split| {
            let per_rank_tokens = split_tokens(config.num_gpus, total, split)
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

/// The split coordinate of ranks that all carry the same count.
const EQUAL_SPLIT: f64 = 0.0;
/// Largest-over-mean lines of an uneven split besides the group size (every row
/// on one rank). At 1 the split is one row off even. The reduce-scatter turns
/// from its send side to its busiest receiver between 1.25 and 2.
const SPLIT_RATIOS: [f64; 4] = [1.0, 1.25, 1.5, 2.0];
/// The largest per-rank batch the collective grid measures: an equal split of
/// its last total over 8 ranks.
pub const MAX_RANK_TOKENS: u32 = TOTAL_TOKEN_POINTS[TOTAL_TOKEN_POINTS.len() - 1] / 8;
const TOTAL_TOKEN_POINTS: [u32; 13] = [1, 4, 16, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];

/// The `(total rows, split)` grid of the DP/EP MoE collectives, see
/// [`MoeEpCollectiveKernelInput`]'s coordinates. A total is a multiple of the
/// group, so an equal split is measured at each; the first is one row per rank,
/// with a single row below it. The axis ends at the first point at or past
/// `max_total_tokens`; `extra_totals` are more points, the totals a program's
/// steps exchange.
pub(crate) fn collective_grid(num_gpus: u32, max_total_tokens: u32, extra_totals: &[u32]) -> SweepGrid {
    let points = std::iter::once(1).chain(TOTAL_TOKEN_POINTS.map(|total| total.next_multiple_of(num_gpus)));
    let points = Axis::through(Axis::chain([Axis::values(points)]), max_total_tokens);
    let extra = extra_totals.iter().copied().filter(|&total| total <= max_total_tokens);
    let mut totals = Axis::chain([points, Axis::values(extra)]);
    totals.sort_by(f64::total_cmp);
    let ranks = f64::from(num_gpus);
    let uneven = SPLIT_RATIOS.into_iter().filter(|&ratio| ratio < ranks).chain([ranks]);
    SweepGrid::new(vec![totals, std::iter::once(EQUAL_SPLIT).chain(uneven).collect()])
}

/// The per-rank counts measured at one cell of [`collective_grid`]: the uneven
/// split nearest to the ratio from above, since a few rows do not split at every
/// one, so each uneven cell has a measurement. `None` for an equal split of a
/// total the group does not divide, which no input asks for.
pub(crate) fn split_tokens(num_gpus: u32, total: f64, split: f64) -> Option<Vec<u32>> {
    let total_tokens = total as u32;
    if split == EQUAL_SPLIT {
        return canonical_tokens(num_gpus, total_tokens, 0);
    }
    let largest = (total * split / f64::from(num_gpus)).ceil() as u32;
    canonical_tokens(num_gpus, total_tokens, largest.max(total_tokens / num_gpus + 1).min(total_tokens))
}

/// `total_tokens` over the group with `ragged_max_rank_tokens` on rank 0 and the
/// rest spread as evenly as it fits; 0 asks for the equal split. `None` when
/// there is no such split, or the only one is equal and was not asked for.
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

/// [`collective_grid`] for [`FIXED_EXCHANGE_BACKENDS`] and the MixedComm kernels,
/// which run only its even end ([`runs_split`]); `None` for the others.
/// They are one launch whose work follows the ranks' counts, with no separate
/// path for equal ones, so the even split is the ratio-1 end of the split axis
/// and a nearly even one is priced next to it.
pub(crate) fn fixed_exchange_grid(
    backend: &'static str,
    num_gpus: u32,
    max_total_tokens: u32,
    extra_total_tokens: &[u32],
    spec: impl Fn(Vec<u32>) -> ArgsPayload,
) -> Option<BackendGrid> {
    if !(backend.starts_with(EQUAL_SPLIT_BACKENDS) || FIXED_EXCHANGE_BACKENDS.contains(&backend)) {
        return None;
    }
    let shared = collective_grid(num_gpus, max_total_tokens, extra_total_tokens);
    let grid = SweepGrid::new(vec![shared.axes()[0].clone(), shared.axes()[1][1..].to_vec()]);
    let specs = grid.expand_2d(|total, ratio| {
        let even = (ratio == 1.0).then(|| split_tokens(num_gpus, total, EQUAL_SPLIT)).flatten();
        even.or_else(|| split_tokens(num_gpus, total, ratio)).map(&spec)
    });
    Some(BackendGrid {
        grid,
        axis_names: &["total_tokens", "max_over_mean_rank_tokens"],
        cache_kind: CacheKind::Cache2DLinear(Extrapolation::Product),
        specs,
        infeasible: Vec::new(),
    })
}

/// [`MoeEpCollectiveKernelInput`]'s coordinates on [`fixed_exchange_grid`]'s axes.
pub(crate) fn fixed_exchange_coords(kind_coords: &Coords) -> Coords {
    Coords::new([kind_coords[0], kind_coords[1].max(1.0)])
}

register_kernel!(MoeEpAllGatherKernel, MoeEpAllGatherSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::KernelMetrics;
    use crate::cache::{Cache, Cache2DLinear};

    fn coords(per_rank_tokens: Vec<u32>) -> Vec<f64> {
        MoeEpCollectiveKernelInput { per_rank_tokens }.coords().to_vec()
    }

    #[test]
    fn an_input_is_placed_by_its_total_and_how_uneven_it_is() {
        assert_eq!(coords(vec![128, 96, 0, 32]), [256.0, 2.0]);
        assert_eq!(coords(vec![0, 0, 7, 0]), [7.0, 4.0]);
        assert_eq!(coords(vec![4; 8]), [32.0, EQUAL_SPLIT]);
        let short = coords(vec![512, 512, 512, 512, 512, 512, 512, 511]);
        assert!(short[1] > 1.0 && short[1] < 1.001);
        // The fixed exchange has no path of its own for an equal split.
        assert_eq!(&*fixed_exchange_coords(&Coords::new([32.0, EQUAL_SPLIT])), &[32.0, 1.0]);
        assert_eq!(&*fixed_exchange_coords(&Coords::new([7.0, 4.0])), &[7.0, 4.0]);
    }

    #[test]
    fn canonical_tokens_give_the_equal_split_only_when_asked() {
        assert_eq!(canonical_tokens(4, 256, 128), Some(vec![128, 43, 43, 42]));
        assert_eq!(canonical_tokens(4, 256, 32), None);
        assert_eq!(canonical_tokens(4, 256, 64), None);
        assert_eq!(canonical_tokens(4, 256, 0), Some(vec![64; 4]));
        assert_eq!(canonical_tokens(8, 4, 0), None);
    }

    #[test]
    fn the_totals_follow_the_group_and_reach_past_the_budget() {
        let totals = |num_gpus, max, extra: &[u32]| collective_grid(num_gpus, max, extra).axes()[0].clone();
        assert_eq!(totals(8, 300, &[]), [1.0, 8.0, 16.0, 64.0, 256.0, 512.0]);
        assert_eq!(totals(4, 300, &[]), [1.0, 4.0, 16.0, 64.0, 256.0, 512.0]);
        assert_eq!(totals(6, 60, &[]), [1.0, 6.0, 18.0, 66.0]);
        // An extra total is one more line; one already there or past the budget changes nothing.
        assert_eq!(totals(8, 300, &[48, 64, 512]), [1.0, 8.0, 16.0, 48.0, 64.0, 256.0, 512.0]);
    }

    #[test]
    fn each_cell_measures_the_split_nearest_to_its_ratio() {
        let grid = collective_grid(8, 4096, &[]);
        assert_eq!(grid.axes()[1], [EQUAL_SPLIT, 1.0, 1.25, 1.5, 2.0, 8.0]);
        assert_eq!(collective_grid(2, 4096, &[]).axes()[1], [EQUAL_SPLIT, 1.0, 1.25, 1.5, 2.0]);
        let largest = |total, split| split_tokens(8, total, split).map(|tokens| tokens[0]);
        assert_eq!([0.0, 1.0, 1.25, 1.5, 2.0, 8.0].map(|split| largest(4096.0, split)), [512, 513, 640, 768, 1024, 4096].map(Some));
        // One row per rank has no 1.25 split; two on one rank is the nearest.
        assert_eq!([1.0, 1.25, 2.0, 8.0].map(|split| largest(8.0, split)), [2, 2, 2, 8].map(Some));
        assert_eq!(split_tokens(8, 1.0, EQUAL_SPLIT), None);
        let own = |backend| fixed_exchange_grid(backend, 8, 4096, &[], |tokens| ArgsPayload::new().with("per_rank_tokens", tokens));
        assert!(own("vllm_pynccl").is_none());
        let own = own("mnnvl_lamport").unwrap();
        assert_eq!(own.grid.axes()[1], [1.0, 1.25, 1.5, 2.0, 8.0]);
        let even = own.grid.axes()[0].iter().position(|&total| total == 4096.0).unwrap() * 5;
        assert_eq!(own.specs[even].as_ref().unwrap().fields()["per_rank_tokens"], serde_json::json!(vec![512; 8]));
        assert!(own.specs.iter().all(Option::is_some));
    }

    /// Regressions: 3 rows over 4 ranks as [1, 1, 0, 1], one row on each of 8
    /// ranks, and [100, 37, 100, 37] sat in cells with unmeasured corners.
    #[test]
    fn every_input_reads_measured_corners_and_equal_splits_only_their_own() {
        for ranks in [2u32, 3, 4, 6, 8] {
            let grid = collective_grid(ranks, 4096, &[]);
            let samples: Vec<KernelMetrics> = grid.expand_2d(|total, split| match split_tokens(ranks, total, split) {
                None => KernelMetrics::non_finite(),
                Some(tokens) => KernelMetrics {
                    time_ms: if split == EQUAL_SPLIT { 1.0 } else { 5.0 + 0.001 * f64::from(tokens[0]) },
                    energy_j: 0.0,
                    ..KernelMetrics::non_finite()
                },
            });
            let (cache, _) = Cache2DLinear::from_samples(&grid, &samples);
            for total in (1..=64u32).chain([274, 1370, 2015]) {
                for largest in total.div_ceil(ranks)..=total {
                    let equal = largest * ranks == total;
                    let Some(per_rank_tokens) = canonical_tokens(ranks, total, if equal { 0 } else { largest }) else { continue };
                    let read = cache.eval(&coords(per_rank_tokens));
                    assert!(read.coverage.is_empty(), "{total} rows, largest {largest} of {ranks} ranks");
                    let time_ms = read.m.time_ms;
                    assert!(if equal { time_ms == 1.0 } else { time_ms >= 5.0 }, "{total} rows, largest {largest} of {ranks} ranks: {time_ms} ms");
                }
            }
        }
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
}
