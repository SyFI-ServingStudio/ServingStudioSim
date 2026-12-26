//! Per-backend wrapper around a fitted `Box<dyn Cache>`.
//!
//! `*Kernel` holds a `Vec<BackendCache>` (one per entry in
//! `*KernelConfig.backends`) and runs best-of-N over their `.eval()`
//! results. Keeping this struct in its own file isolates the wrapping concern
//! from the abstract `Cache` trait and its variants in `cache/mod.rs`.

use crate::timing::bridge::{BuildError, KernelKind, KernelMetrics};
use crate::timing::cache::interp::{CoverageFlags, LeafMetrics};
use crate::timing::cache::{build_cache, Cache, CacheKind, Extrapolation, OutlierWarning, PeakRates};
use crate::timing::sweep::SweepGrid;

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
/// its edge segments, `Cache2DLinear(Product | Weighted)` their physics or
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
            },
            warnings,
        ))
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
            CacheKind::Cache1DLinear => "Cache1DLinear: the edge segment extended".into(),
            CacheKind::Cache1DDirect => {
                "Cache1DDirect: through the origin above, the first bucket held below".into()
            }
            CacheKind::Cache2DLinear(Extrapolation::Product) => {
                "Cache2DLinear(Product): the bilinear form extended".into()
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
        self.cache.eval(sweep)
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
    use crate::timing::bridge::KernelMetrics;
    use crate::timing::cache::interp::CoverageFlags;
    use crate::timing::cache::CacheKind;
    use crate::timing::sweep::SweepGrid;

    fn sample(time_ms: f64) -> KernelMetrics {
        KernelMetrics {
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
        use crate::timing::cache::Extrapolation;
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
}
