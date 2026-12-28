//! Per-backend wrapper around a fitted `Box<dyn Cache>`.
//!
//! `*Kernel` holds a `Vec<BackendCache>` (one per entry in
//! `*KernelConfig.backends`) and runs best-of-N over their `.eval()`
//! results. Keeping this struct in its own file isolates the wrapping concern
//! from the abstract `Cache` trait and its variants in `cache/mod.rs`.

use crate::bridge::{BuildError, KernelKind, KernelMetrics};
use crate::cache::interp::{CoverageFlags, LeafMetrics};
use crate::cache::{build_cache, Cache, CacheKind, Extrapolation, OutlierWarning, PeakRates};
use crate::sweep::SweepGrid;

/// Per-backend cache wrapper: a fitted `Box<dyn Cache>` and the range of each
/// grid axis. `*Kernel` runs best-of-N over a `Vec<BackendCache>` via `eval`.
pub(crate) struct BackendCache {
    cache: Box<dyn Cache>,
    bounds: Vec<(f64, f64)>,
    /// The last two distinct points of each axis (`None` for a one-point
    /// axis): the segment [`Self::eval_last_segment`] extends above the grid.
    last_segments: Vec<Option<(f64, f64)>>,
    /// Whether a lookup above the grid takes [`Self::eval_last_segment`]
    /// instead of the cache's own off-grid form ([`extends_last_segment`]).
    extend_last_segment: bool,
    /// [`PeakRates::network_bytes_per_flop`] and `network_bytes_per_byte`,
    /// read from the raw samples, because the fitted cells keep only FLOPs and
    /// HBM bytes.
    network_ratios: (f64, f64),
    /// Set when this backend's code cannot run some grid cells
    /// (`KernelSpec::backend_runs`): see [`Reach`].
    reach: Option<Reach>,
    /// Answers the inputs whose surrounding cells all name no shape: see
    /// [`Self::fill_gaps`].
    filled: Option<Box<dyn Cache>>,
}

/// The part of the grid a backend's code can run, when that is not all of it.
struct Reach {
    /// The range of each axis over the runnable cells, with a side opened to
    /// infinity where the runnable cells reach the grid's own edge: past that
    /// edge the backend is unmeasured, not unable, and the spec's off-grid rule
    /// answers as for any backend.
    open: Vec<(f64, f64)>,
    /// The backend refitted over the box its runnable cells span, which answers
    /// an input outside [`Self::open`]; `None` when it runs no cell.
    runnable: Option<Box<BackendCache>>,
}

/// Cache kinds whose own answer above the grid is not a measured trend, and so
/// extend each axis's last measured segment there instead:
///
/// - `Cache2DLinear(Clamp)` holds the edge value by design;
/// - `Cache3DLinear` extends the trilinear form, whose cross terms multiply two
///   overshooting axes, and falls back to a convex blend (the edge value)
///   whenever the edge cell has a masked corner.
///
/// Below the first point they hold the edge (the near field is a
/// launch-overhead plateau, where a far-field slope would run the time to
/// zero). The other kinds keep their own form: `Cache1DLinear` already extends
/// its edge segments (over the points it kept, so it does this itself), `Cache2DLinear(Product | Weighted)` their physics or
/// fitted slopes, `Cache1DDirect` scales through the origin.
pub(crate) fn extends_last_segment(kind: CacheKind) -> bool {
    matches!(kind, CacheKind::Cache3DLinear | CacheKind::Cache2DLinear(Extrapolation::Clamp))
}

impl BackendCache {
    pub(crate) fn fit(
        kernel_kind: KernelKind,
        _backend: &'static str,
        cache_kind: CacheKind,
        sweep_grid: &SweepGrid,
        samples: &[KernelMetrics],
    ) -> Result<(Self, Vec<OutlierWarning>), BuildError> {
        let (cache, warnings) = build_cache(kernel_kind, cache_kind, sweep_grid, samples)?;
        let last_segments = sweep_grid
            .axes()
            .iter()
            .map(|axis| {
                let mut points = axis.clone();
                points.sort_by(f64::total_cmp);
                points.dedup();
                (points.len() >= 2).then(|| (points[points.len() - 2], points[points.len() - 1]))
            })
            .collect();
        let bounds = sweep_grid
            .axes()
            .iter()
            .map(|axis| {
                axis.iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
                        (lo.min(x), hi.max(x))
                    })
            })
            .collect();
        Ok((
            Self {
                cache,
                bounds,
                last_segments,
                extend_last_segment: extends_last_segment(cache_kind),
                network_ratios: network_ratios(samples),
                reach: None,
                filled: None,
            },
            warnings,
        ))
    }

    /// Cover the inputs of a 2D grid whose surrounding cells all name no shape
    /// (3 rows over 4 ranks: no split of 1 or 4 rows has a max/mean of 1.25 or
    /// 1.5). A cell without a shape takes the line between its nearest measured
    /// neighbours at the same first coordinate, or the only one there is. Every
    /// input the measured cells answer keeps that answer; the others read this
    /// second fit, flagged `EXTRAPOLATED`.
    pub(crate) fn fill_gaps(
        &mut self,
        kernel_kind: KernelKind,
        cache_kind: CacheKind,
        sweep_grid: &SweepGrid,
        samples: &[KernelMetrics],
    ) -> Result<(), BuildError> {
        let xs = &sweep_grid.axes()[1];
        let mut filled = samples.to_vec();
        for (line, out) in samples.chunks(xs.len()).zip(filled.chunks_mut(xs.len())) {
            for (j, cell) in out.iter_mut().enumerate().filter(|(_, cell)| !cell.is_finite()) {
                let below = (0..j).rev().find(|&i| line[i].is_finite());
                let above = (j + 1..xs.len()).find(|&i| line[i].is_finite());
                *cell = match (below, above) {
                    (Some(lo), Some(hi)) => {
                        let t = (xs[j] - xs[lo]) / (xs[hi] - xs[lo]);
                        let blend = |a: f64, b: f64| a + t * (b - a);
                        KernelMetrics {
                            time_ms: blend(line[lo].time_ms, line[hi].time_ms),
                            energy_j: blend(line[lo].energy_j, line[hi].energy_j),
                            ..line[lo].clone()
                        }
                    }
                    (Some(only), None) | (None, Some(only)) => line[only].clone(),
                    (None, None) => continue,
                };
            }
        }
        self.filled = Some(build_cache(kernel_kind, cache_kind, sweep_grid, &filled)?.0);
        Ok(())
    }

    /// Restrict this backend to the grid cells its code can run. `runs` and
    /// `samples` are row-major over `sweep_grid`; a cell it cannot run holds a
    /// non-finite sample, so the full-grid fit already drops it.
    ///
    /// Only an axis side where the grid holds cells this backend cannot run is
    /// cut. An input beyond a cut side is answered by [`Self::runnable`]: the
    /// backend refitted over the box of the cells it runs, so it extrapolates
    /// from what it measured, and best-of-N prefers any backend that reaches
    /// the input.
    pub(crate) fn limit_reach(
        &mut self,
        kernel_kind: KernelKind,
        backend: &'static str,
        cache_kind: CacheKind,
        sweep_grid: &SweepGrid,
        runs: &[bool],
        samples: &[KernelMetrics],
    ) -> Result<Vec<OutlierWarning>, BuildError> {
        let axes = sweep_grid.axes();
        let mut span = vec![(f64::INFINITY, f64::NEG_INFINITY); axes.len()];
        for_each_cell(axes, |cell, coords| {
            if runs[cell] {
                for (d, &x) in coords.iter().enumerate() {
                    span[d] = (span[d].0.min(x), span[d].1.max(x));
                }
            }
        });
        let open = span
            .iter()
            .zip(&self.bounds)
            .map(|(&(lo, hi), &(grid_lo, grid_hi))| {
                (
                    if lo <= grid_lo { f64::NEG_INFINITY } else { lo },
                    if hi >= grid_hi { f64::INFINITY } else { hi },
                )
            })
            .collect();
        let inside = |coords: &[f64]| coords.iter().zip(&span).all(|(x, &(lo, hi))| (lo..=hi).contains(x));
        let (runnable, warnings) = if runs.iter().any(|&ok| ok) {
            let sub_axes: Vec<Vec<f64>> = axes
                .iter()
                .zip(&span)
                .map(|(axis, &(lo, hi))| axis.iter().copied().filter(|x| (lo..=hi).contains(x)).collect())
                .collect();
            let mut sub_samples = Vec::new();
            for_each_cell(axes, |cell, coords| {
                if inside(coords) {
                    sub_samples.push(samples[cell].clone());
                }
            });
            let (cache, warnings) =
                Self::fit(kernel_kind, backend, cache_kind, &SweepGrid::new(sub_axes), &sub_samples)?;
            (Some(Box::new(cache)), warnings)
        } else {
            (None, Vec::new())
        };
        self.reach = Some(Reach { open, runnable });
        Ok(warnings)
    }

    /// Whether `sweep` lies within this backend's reach: always, unless
    /// [`Self::limit_reach`] cut it.
    pub(crate) fn reaches(&self, sweep: &[f64]) -> bool {
        self.reach.as_ref().is_none_or(|reach| {
            sweep
                .iter()
                .zip(&reach.open)
                .all(|(&x, &(lo, hi))| (lo..=hi).contains(&x))
        })
    }

    /// For an input this backend does not reach: the backend over the cells
    /// it runs, and the input with every axis below that box's low edge
    /// raised to it. Below the runnable cells sits the launch-overhead near
    /// field, where extrapolating down a measured slope can run the time to
    /// zero, so it holds the edge; above them the caller applies the spec's
    /// off-grid rule to the refitted cache. `None` when the backend runs no
    /// cell.
    pub(crate) fn runnable(&self, sweep: &[f64]) -> Option<(&BackendCache, Vec<f64>)> {
        let inner = self.reach.as_ref()?.runnable.as_deref()?;
        let raised = sweep
            .iter()
            .zip(&inner.bounds)
            .map(|(&x, &(lo, _))| x.max(lo))
            .collect();
        Some((inner, raised))
    }

    /// `(min, max)` of each grid axis.
    pub(crate) fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    /// The cache's answer past its grid, in words (lookup warnings).
    pub(crate) fn off_grid_policy(&self, kind: CacheKind) -> String {
        match kind {
            CacheKind::Cache3DLinear | CacheKind::Cache2DLinear(Extrapolation::Clamp)
                if self.extend_last_segment =>
            {
                format!("{kind:?}: each axis's last measured segment extended above the grid, the edge held below")
            }
            CacheKind::Cache1DLinear => "Cache1DLinear: the edge segment extended, never below the last point above the grid".into(),
            CacheKind::Cache1DDirect => {
                "Cache1DDirect: through the origin above, the first bucket held below".into()
            }
            CacheKind::Cache2DLinear(Extrapolation::Product) => {
                "Cache2DLinear(Product): the bilinear form extended, never below the edge above the grid".into()
            }
            CacheKind::Cache2DLinear(Extrapolation::Weighted) => {
                "Cache2DLinear(Weighted): the edge plus the fitted top-band slope per axis".into()
            }
            other => format!("{other:?}: the cache's own form"),
        }
    }

    /// Whether `sweep` lies within every axis's profiled range.
    pub(crate) fn contains(&self, sweep: &[f64]) -> bool {
        sweep
            .iter()
            .zip(&self.bounds)
            .all(|(&x, &(lo, hi))| (lo..=hi).contains(&x))
    }

    /// The answer past the grid that is the nearest grid point's: clamp
    /// `sweep` into the grid and read that point. Flagged `EXTRAPOLATED`.
    pub(crate) fn eval_at_edge(&self, sweep: &[f64]) -> LeafMetrics {
        let mut edge = self.cache.eval(&self.clamp(sweep));
        edge.coverage |= CoverageFlags::EXTRAPOLATED;
        edge
    }

    /// The answer past the grid that holds the nearest grid point's bandwidth:
    /// clamp `sweep` into the grid, read that point, and scale all its metrics
    /// by the input's logical `bytes` over the point's own, so the input runs
    /// at the edge's bandwidth. Flagged `EXTRAPOLATED`. Falls back to the
    /// cache's own extrapolation when the edge reports no bytes.
    pub(crate) fn eval_at_edge_bandwidth(&self, sweep: &[f64], bytes: f64) -> LeafMetrics {
        let mut edge = self.eval_at_edge(sweep);
        let edge_bytes = f64::from(edge.m.bytes);
        if !(edge_bytes > 0.0 && edge_bytes.is_finite() && bytes.is_finite() && bytes >= 0.0) {
            return self.eval(sweep);
        }
        edge.m.scale((bytes / edge_bytes) as f32);
        edge
    }

    /// Metrics fast path for CostTree eval — the caller (`Kernel::eval`)
    /// selects best-of-N itself. See `Cache::eval`.
    ///
    /// Past the top of an axis, a cache that would not follow a measured trend
    /// there ([`extends_last_segment`]) extends the axis's last measured
    /// segment instead: see [`Self::eval_last_segment`].
    pub(crate) fn eval(&self, sweep: &[f64]) -> LeafMetrics {
        if self.extend_last_segment && !self.contains(sweep) {
            return self.eval_last_segment(sweep);
        }
        let leaf = self.cache.eval(sweep);
        match &self.filled {
            Some(filled) if leaf.coverage.contains(CoverageFlags::NO_COVERAGE) => {
                let mut leaf = filled.eval(sweep);
                leaf.coverage |= CoverageFlags::EXTRAPOLATED;
                leaf
            }
            _ => leaf,
        }
    }

    /// The edge answer (the input clamped into the grid) plus, for each axis
    /// the input passes the top of, that axis's last measured segment extended
    /// linearly: `f(hi) + (x - hi) / (hi - prev) * (f(hi) - f(prev))`, both ends
    /// read at the same clamped other coordinates. Per-axis rises add (no
    /// cross term) and a falling segment adds nothing, so a larger shape never
    /// prices below the edge. Below the first point the edge is held. Flagged
    /// `EXTRAPOLATED`.
    pub(crate) fn eval_last_segment(&self, sweep: &[f64]) -> LeafMetrics {
        let clamped = self.clamp(sweep);
        let mut out = self.cache.eval(&clamped);
        if out.coverage.contains(CoverageFlags::NO_COVERAGE) {
            return out;
        }
        let edge = out.m;
        for (axis, &x) in sweep.iter().enumerate() {
            let Some((prev, hi)) = self.last_segments[axis] else {
                continue;
            };
            if x <= hi {
                continue;
            }
            let mut at_prev = clamped.clone();
            at_prev[axis] = prev;
            let lower = self.cache.eval(&at_prev);
            if lower.coverage.contains(CoverageFlags::NO_COVERAGE) {
                continue;
            }
            let steps = ((x - hi) / (hi - prev)) as f32;
            let rise = |top: f32, bottom: f32| (top - bottom).max(0.0) * steps;
            out.m.time_ms += rise(edge.time_ms, lower.m.time_ms);
            out.m.flops += rise(edge.flops, lower.m.flops);
            out.m.bytes += rise(edge.bytes, lower.m.bytes);
            out.m.energy_j += rise(edge.energy_j, lower.m.energy_j);
        }
        out.coverage |= CoverageFlags::EXTRAPOLATED;
        out
    }

    /// `sweep` clamped into the grid on every axis.
    fn clamp(&self, sweep: &[f64]) -> Vec<f64> {
        sweep
            .iter()
            .zip(&self.bounds)
            .map(|(&x, &(lo, hi))| x.clamp(lo, hi))
            .collect()
    }

    /// Peak achieved rates over this backend's fitted grid — see
    /// [`Cache::peak_rates`]. `Kernel::peak_rates` merges these across backends.
    pub(crate) fn peak_rates(&self) -> PeakRates {
        PeakRates {
            network_bytes_per_flop: self.network_ratios.0,
            network_bytes_per_byte: self.network_ratios.1,
            ..self.cache.peak_rates()
        }
    }
}

/// Call `f(cell, coords)` for every cell of `axes` in row-major order (the
/// last axis varies fastest), `cell` counting from 0.
fn for_each_cell(axes: &[Vec<f64>], mut f: impl FnMut(usize, &[f64])) {
    if axes.iter().any(Vec::is_empty) {
        return;
    }
    let mut index = vec![0usize; axes.len()];
    let mut coords: Vec<f64> = axes.iter().map(|axis| axis[0]).collect();
    let cells: usize = axes.iter().map(Vec::len).product();
    for cell in 0..cells {
        f(cell, &coords);
        for d in (0..axes.len()).rev() {
            index[d] += 1;
            if index[d] < axes[d].len() {
                coords[d] = axes[d][index[d]];
                break;
            }
            index[d] = 0;
            coords[d] = axes[d][0];
        }
    }
}

/// `(Σ network bytes / Σ FLOPs, Σ network bytes / Σ HBM bytes)` over the
/// finite samples that carry network bytes beside local work: only a kind that
/// fuses communication into compute does (a collective has no FLOPs or HBM
/// rate, a local kernel no bus bandwidth). Its network bytes scale with its
/// work (a fused GEMM's gathered or scattered rows, a MoE layer's routed rows,
/// a fused norm's tokens), so one ratio per config carries them through the
/// cache: per FLOP when the kind does FLOPs, else per HBM byte.
fn network_ratios(samples: &[KernelMetrics]) -> (f64, f64) {
    let (mut network_bytes, mut flops, mut hbm_bytes) = (0.0, 0.0, 0.0);
    for sample in samples.iter().filter(|sample| sample.is_finite()) {
        let sample_network = sample.network_bytes();
        if sample_network <= 0.0 || sample.memory_bandwidth_gbps.is_none() {
            continue;
        }
        network_bytes += sample_network;
        flops += sample.flops() as f64;
        hbm_bytes += sample.bytes() as f64;
    }
    if flops > 0.0 {
        (network_bytes / flops, 0.0)
    } else if hbm_bytes > 0.0 {
        (0.0, network_bytes / hbm_bytes)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::BackendCache;
    use crate::bridge::KernelMetrics;
    use crate::cache::interp::CoverageFlags;
    use crate::cache::CacheKind;
    use crate::sweep::SweepGrid;

    fn sample(time_ms: f64) -> KernelMetrics {
        KernelMetrics {
            exposed_time_ms: None,
            time_ms,
            tflops: Some(1.0),
            memory_bandwidth_gbps: Some(2.0),
            algbw_gbps: None,
            busbw_gbps: None,
            energy_j: 1.0,
        }
    }

    #[test]
    fn fused_samples_carry_network_bytes_per_flop_or_per_byte() {
        // A fused GEMM row: 1 TFLOP/s, 2 GB/s HBM, 0.5 GB/s on the wire.
        let fused = |tflops: f64| KernelMetrics {
            busbw_gbps: Some(0.5),
            tflops: Some(tflops),
            ..sample(2.0)
        };
        let close = |(a, b): (f64, f64), (x, y): (f64, f64)| {
            assert!((a - x).abs() <= 1e-12 * x.abs().max(1e-12), "{a} != {x}");
            assert!((b - y).abs() <= 1e-12 * y.abs().max(1e-12), "{b} != {y}");
        };
        close(
            super::network_ratios(&[fused(1.0), fused(1.0)]),
            (0.5e9 / 1e12, 0.0),
        );
        // Without FLOPs the ratio is per HBM byte.
        close(super::network_ratios(&[fused(0.0)]), (0.0, 0.25));
        // A local kernel or a collective carries none.
        assert_eq!(super::network_ratios(&[sample(2.0)]), (0.0, 0.0));
        let collective = KernelMetrics {
            busbw_gbps: Some(0.5),
            tflops: None,
            memory_bandwidth_gbps: None,
            ..sample(2.0)
        };
        assert_eq!(super::network_ratios(&[collective]), (0.0, 0.0));
    }

    #[test]
    fn backend_cache_eval_interpolates() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let (cache, _warnings) = BackendCache::fit(
            "single_gemm",
            "torch",
            CacheKind::Cache1DLinear,
            &grid,
            &[sample(1.0), sample(3.0)],
        )
        .expect("fit must succeed for a finite 1D batch");

        // Midpoint between the two profiled times (1.0, 3.0) → 2.0 ms.
        let leaf = cache.eval(&[1.5]);
        assert_eq!(leaf.m.time_ms, 2.0);
    }

    #[test]
    fn past_the_grid_holds_the_edge_bandwidth() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let (cache, _warnings) = BackendCache::fit(
            "single_gemm",
            "torch",
            CacheKind::Cache1DLinear,
            &grid,
            &[sample(1.0), sample(3.0)],
        )
        .expect("fit must succeed for a finite 1D batch");
        assert!(cache.contains(&[2.0]));
        assert!(!cache.contains(&[10.0]));

        // The edge (x=2) runs 3 ms at 2 GB/s: 6e6 bytes. The cache's own line
        // would give 19 ms at x=10.
        let at_bandwidth = cache.eval_at_edge_bandwidth(&[10.0], 2e7);
        assert!((at_bandwidth.m.time_ms - 10.0).abs() < 1e-4);
        assert!((at_bandwidth.m.energy_j - 10.0 / 3.0).abs() < 1e-4);
        assert!(at_bandwidth.coverage.contains(CoverageFlags::EXTRAPOLATED));
    }

    /// `f(x, y, z) = x + 10 y + 100 z` on a 3x2x2 grid, with the edge cell's
    /// corner at (3, 2, 2) masked (NaN), fitted as `Cache3DLinear`.
    fn linear_3d_with_masked_corner(f: impl Fn(f64, f64, f64) -> f64) -> BackendCache {
        let axes = vec![vec![1.0, 2.0, 3.0], vec![1.0, 2.0], vec![1.0, 2.0]];
        let mut samples = Vec::new();
        for &x in &axes[0] {
            for &y in &axes[1] {
                for &z in &axes[2] {
                    let masked = (x, y, z) == (3.0, 2.0, 2.0);
                    samples.push(sample(if masked { f64::NAN } else { f(x, y, z) }));
                }
            }
        }
        BackendCache::fit("test_3d", "test", CacheKind::Cache3DLinear, &SweepGrid::new(axes), &samples)
            .expect("fit")
            .0
    }

    fn time(cache: &BackendCache, at: &[f64]) -> f32 {
        let leaf = cache.eval(at);
        if !cache.contains(at) {
            assert!(leaf.coverage.contains(CoverageFlags::EXTRAPOLATED), "{at:?}");
        }
        leaf.m.time_ms
    }

    /// Above the grid the last measured segment of each axis carries on, also
    /// when the edge cell has a masked corner (the trilinear form there falls
    /// back to the edge value); the rises of two axes add.
    #[test]
    fn above_the_grid_a_3d_cache_extends_each_axis_last_segment() {
        let cache = linear_3d_with_masked_corner(|x, y, z| x + 10.0 * y + 100.0 * z);
        assert_eq!(time(&cache, &[5.0, 1.0, 1.0]), 115.0);
        assert_eq!(time(&cache, &[5.0, 3.0, 1.0]), 135.0);
        assert_eq!(time(&cache, &[3.0, 1.0, 4.0]), 413.0);
    }

    /// Below the first point the edge is held; a falling last segment adds
    /// nothing (a larger shape never prices below the edge).
    #[test]
    fn below_the_grid_holds_and_a_falling_segment_adds_nothing() {
        let cache = linear_3d_with_masked_corner(|x, y, z| x + 10.0 * y + 100.0 * z);
        assert_eq!(time(&cache, &[0.25, 1.0, 1.0]), 111.0);
        let falling = linear_3d_with_masked_corner(|x, y, z| 10.0 - x + 10.0 * y + 100.0 * z);
        assert_eq!(time(&falling, &[6.0, 1.0, 1.0]), time(&falling, &[3.0, 1.0, 1.0]));
    }

    /// A `Clamp` 2D cache extends above the grid instead of holding the edge;
    /// the other kinds keep their own off-grid form.
    #[test]
    fn only_clamp_and_3d_caches_take_the_last_segment() {
        use crate::cache::Extrapolation;
        let grid = SweepGrid::new(vec![vec![1.0, 2.0], vec![1.0, 2.0]]);
        let samples: Vec<_> = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0), (2.0, 2.0)]
            .iter()
            .map(|&(x, y)| sample(x + 10.0 * y))
            .collect();
        let fit = |kind| BackendCache::fit("test_2d", "test", kind, &grid, &samples).unwrap().0;
        let clamp = fit(CacheKind::Cache2DLinear(Extrapolation::Clamp));
        assert_eq!(time(&clamp, &[4.0, 1.0]), 14.0);
        assert_eq!(time(&clamp, &[0.5, 1.0]), 11.0);
        assert!(super::extends_last_segment(CacheKind::Cache3DLinear));
        assert!(!super::extends_last_segment(CacheKind::Cache1DLinear));
        assert!(!super::extends_last_segment(CacheKind::Cache2DLinear(Extrapolation::Product)));
    }

    /// Fit `samples` over `grid`, then limit it to the cells `runs` marks
    /// (a cell it cannot run holds a non-finite sample, as the build does).
    fn limited(grid: &SweepGrid, cache_kind: CacheKind, samples: Vec<KernelMetrics>, runs: &[bool]) -> BackendCache {
        let samples: Vec<KernelMetrics> = samples
            .into_iter()
            .zip(runs)
            .map(|(sample, &ok)| if ok { sample } else { KernelMetrics::non_finite() })
            .collect();
        let (mut cache, _warnings) =
            BackendCache::fit("single_gemm", "torch", cache_kind, grid, &samples).expect("fit");
        cache
            .limit_reach("single_gemm", "torch", cache_kind, grid, runs, &samples)
            .expect("refit over the runnable cells");
        cache
    }

    /// A backend whose code stops at x = 3 on a 1..4 grid: past 3 it answers
    /// from the cells it runs, below the grid's own first point it is merely
    /// unmeasured and stays reachable.
    #[test]
    fn a_limited_backend_reaches_only_the_cells_it_runs() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0, 3.0, 4.0]]);
        let samples = vec![sample(1.0), sample(2.0), sample(3.0), sample(4.0)];
        let cache = limited(&grid, CacheKind::Cache1DLinear, samples, &[true, true, true, false]);
        assert!(cache.reaches(&[3.0]));
        assert!(!cache.reaches(&[3.5]), "past the last cell it runs");
        assert!(cache.reaches(&[0.5]), "below the grid's own edge");
        let (runnable, raised) = cache.runnable(&[3.5]).expect("runs three cells");
        assert_eq!(raised, vec![3.5]);
        assert!(!runnable.contains(&raised));
        assert!((runnable.eval(&raised).m.time_ms - 3.5).abs() < 1e-4);
    }

    /// A limit on one axis leaves the other axis open past the grid, and an
    /// input below the runnable cells holds their low edge.
    #[test]
    fn a_limit_on_one_axis_leaves_the_others_open_past_the_grid() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0, 4.0], vec![1.0, 2048.0, 4096.0]]);
        let runs = [false, true, true, false, true, true, false, true, true];
        let samples = (0..9).map(|i| sample(1.0 + i as f64)).collect();
        let cache = limited(
            &grid,
            CacheKind::Cache2DLinear(crate::cache::Extrapolation::Product),
            samples,
            &runs,
        );
        assert!(cache.reaches(&[8.0, 3000.0]), "batch past the grid stays reachable");
        assert!(cache.reaches(&[2.0, 8192.0]), "context past the grid stays reachable");
        assert!(!cache.reaches(&[2.0, 100.0]), "the cut context side");
        let (runnable, raised) = cache.runnable(&[2.0, 100.0]).expect("runs six cells");
        assert_eq!(raised, vec![2.0, 2048.0]);
        assert_eq!(runnable.eval(&raised).m.time_ms, 5.0);
    }

    #[test]
    fn a_backend_that_runs_no_cell_reaches_nothing() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let cache = limited(&grid, CacheKind::Cache1DLinear, vec![sample(1.0), sample(2.0)], &[false, false]);
        assert!(!cache.reaches(&[1.0]));
        assert!(!cache.reaches(&[3.0]));
        assert!(cache.runnable(&[1.0]).is_none());
    }

    #[test]
    fn reach_follows_row_major_cells_in_two_axes() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0], vec![10.0, 20.0, 30.0]]);
        // Runs (1, 10), (1, 20), (2, 10), (2, 20): axis 1 stops at 20.
        let cache = limited(
            &grid,
            CacheKind::Cache2DLinear(crate::cache::Extrapolation::Clamp),
            vec![sample(1.0); 6],
            &[true, true, false, true, true, false],
        );
        assert!(cache.reaches(&[2.0, 20.0]));
        assert!(!cache.reaches(&[2.0, 25.0]));
    }
}
