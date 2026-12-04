//! Per-backend wrapper around a fitted `Box<dyn Cache>`.
//!
//! `*Kernel` holds a `Vec<BackendCache>` (one per entry in
//! `*KernelConfig.backends`) and runs best-of-N over their `.eval()`
//! results. Keeping this struct in its own file isolates the wrapping concern
//! from the abstract `Cache` trait and its variants in `cache/mod.rs`.

use crate::timing::bridge::{BuildError, KernelKind, KernelMetrics};
use crate::timing::cache::interp::{CoverageFlags, LeafMetrics};
use crate::timing::cache::{build_cache, Cache, CacheKind, OutlierWarning, PeakRates};
use crate::timing::sweep::SweepGrid;

/// Per-backend cache wrapper: a fitted `Box<dyn Cache>` and the range of each
/// grid axis. `*Kernel` runs best-of-N over a `Vec<BackendCache>` via `eval`.
pub(crate) struct BackendCache {
    cache: Box<dyn Cache>,
    bounds: Vec<(f64, f64)>,
    /// The last two distinct points of each axis (`None` for a one-point
    /// axis): the segment [`Self::eval`] extends above the grid when the
    /// cache would otherwise hold the edge.
    last_segments: Vec<Option<(f64, f64)>>,
    /// Whether past-the-top lookups take [`Self::eval_last_segment`] instead of
    /// the cache's own off-grid form (see [`extends_last_segment`]).
    extend_last_segment: bool,
    /// [`PeakRates::network_bytes_per_flop`] and `network_bytes_per_byte`,
    /// read from the raw samples, because the fitted cells keep only FLOPs and
    /// HBM bytes.
    network_ratios: (f64, f64),
}

/// Cache kinds whose own off-grid answer can hold the edge value on a token /
/// size axis, and so take the last-segment extension above the grid instead:
///
/// - `Cache2DLinear(Clamp)` holds the edge by design;
/// - `Cache3DLinear` falls back to a convex blend (= the edge value) whenever
///   the edge cell has a masked corner, which is how `mega_moe` priced 16,384
///   tokens at its 8,192-token row (2026-11-28: 1.606 ms vs 3.09 ms measured;
///   the 4096 -> 8192 segment extended to 16384 gives 3.082 ms).
///
/// Below the first point they still hold the edge (a smaller shape is not
/// cheaper than the smallest measured one by a straight line), and the other
/// kinds keep their declared form: `Cache1DLinear` already extends its edge
/// segments, `Cache2DLinear(Product | Weighted)` extend with their own
/// physics/fitted slopes, `Cache1DDirect` scales through the origin.
pub(crate) fn extends_last_segment(kind: CacheKind) -> bool {
    matches!(
        kind,
        CacheKind::Cache3DLinear
            | CacheKind::Cache2DLinear(crate::timing::cache::Extrapolation::Clamp)
    )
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

    /// `sweep` clamped into the grid's range on every axis.
    pub(crate) fn clamp(&self, sweep: &[f64]) -> Vec<f64> {
        sweep
            .iter()
            .zip(&self.bounds)
            .map(|(&x, &(lo, hi))| x.clamp(lo, hi))
            .collect()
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
        let clamped = self.clamp(sweep);
        let mut edge = self.cache.eval(&clamped);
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
    /// Past the top of an axis, a cache that would hold the edge
    /// ([`extends_last_segment`]) extends the axis's last measured segment
    /// instead: see [`Self::eval_last_segment`].
    pub(crate) fn eval(&self, sweep: &[f64]) -> LeafMetrics {
        if self.extend_last_segment && !self.contains(sweep) {
            return self.eval_last_segment(sweep);
        }
        self.cache.eval(sweep)
    }

    /// The edge answer (the input clamped into the grid) plus, for each axis
    /// the input passes the top of, the axis's last measured segment extended
    /// linearly: `f(hi) + (x - hi) / (hi - prev) * (f(hi) - f(prev))`, both
    /// ends read at the same (clamped) other coordinates. Per-axis increments
    /// add (no cross term), and a falling segment adds nothing, so a larger
    /// shape never prices below the edge. Below the first point the edge
    /// value is held. Flagged `EXTRAPOLATED`.
    pub(crate) fn eval_last_segment(&self, sweep: &[f64]) -> LeafMetrics {
        let clamped = self.clamp(sweep);
        let mut out = self.cache.eval(&clamped);
        if out.coverage.contains(CoverageFlags::NO_COVERAGE) {
            return out;
        }
        let base = out.m;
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
            out.m.time_ms += rise(base.time_ms, lower.m.time_ms);
            out.m.flops += rise(base.flops, lower.m.flops);
            out.m.bytes += rise(base.bytes, lower.m.bytes);
            out.m.energy_j += rise(base.energy_j, lower.m.energy_j);
        }
        out.coverage |= CoverageFlags::EXTRAPOLATED;
        out
    }

    /// For a lookup past the top of `axis`: the two measured points the
    /// extension used, as `((prev, time_ms), (hi, time_ms))` at the input's
    /// other (clamped) coordinates. For warnings only.
    pub(crate) fn last_segment_points(
        &self,
        sweep: &[f64],
        axis: usize,
    ) -> Option<((f64, f32), (f64, f32))> {
        let (prev, hi) = self.last_segments.get(axis).copied().flatten()?;
        let mut at = self.clamp(sweep);
        at[axis] = hi;
        let top = self.cache.eval(&at);
        at[axis] = prev;
        let bottom = self.cache.eval(&at);
        Some(((prev, bottom.m.time_ms), (hi, top.m.time_ms)))
    }

    /// Whether past-the-top lookups extend the last segment (for warnings).
    pub(crate) fn extends_last_segment(&self) -> bool {
        self.extend_last_segment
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

    /// The 2026-11-28 `mega_moe` case: a 3D cache whose edge cell has a
    /// masked corner used to hold the 8,192-token row for 16,384 tokens. It
    /// now extends the 4096 -> 8192 segment: 0.868 -> 1.606 ms gives 3.082 ms
    /// (measured 3.086 ms).
    #[test]
    fn a_masked_3d_edge_cell_extends_its_last_segment() {
        let grid = SweepGrid::new(vec![vec![4096.0, 8192.0], vec![0.0, 1.0], vec![1.0, 2.0]]);
        // Row-major (tokens, fill, light): the (8192, 0, 1) corner is masked.
        let times = [0.868, 0.868, 0.868, 0.868, f64::NAN, 1.606, 1.606, 1.606];
        let samples: Vec<KernelMetrics> = times.iter().map(|&t| sample(t)).collect();
        let (cache, _) = BackendCache::fit(
            "mega_moe",
            "deepgemm",
            CacheKind::Cache3DLinear,
            &grid,
            &samples,
        )
        .unwrap();
        let leaf = cache.eval(&[16384.0, 1.0, 2.0]);
        assert!((leaf.m.time_ms - 3.082).abs() < 1e-4, "{}", leaf.m.time_ms);
        assert!(leaf.coverage.contains(CoverageFlags::EXTRAPOLATED));
        let ((x0, t0), (x1, t1)) = cache.last_segment_points(&[16384.0, 1.0, 2.0], 0).unwrap();
        assert_eq!((x0, x1), (4096.0, 8192.0));
        assert!((t0 - 0.868).abs() < 1e-5 && (t1 - 1.606).abs() < 1e-5);
        // Below the first point the edge is held.
        let below = cache.eval(&[1024.0, 1.0, 2.0]);
        assert!((below.m.time_ms - 0.868).abs() < 1e-5);
        assert!(below.coverage.contains(CoverageFlags::EXTRAPOLATED));
    }

    /// `Cache2DLinear(Clamp)` extends the last segment above the grid; a
    /// falling last segment adds nothing (never below the edge).
    #[test]
    fn a_clamp_2d_cache_extends_above_and_never_falls() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0], vec![1.0, 2.0]]);
        let rising = [1.0, 1.0, 3.0, 3.0].map(sample);
        let (cache, _) = BackendCache::fit(
            "t",
            "b",
            CacheKind::Cache2DLinear(crate::timing::cache::Extrapolation::Clamp),
            &grid,
            &rising,
        )
        .unwrap();
        assert!((cache.eval(&[4.0, 1.5]).m.time_ms - 7.0).abs() < 1e-5);
        let falling = [3.0, 3.0, 1.0, 1.0].map(sample);
        let (cache, _) = BackendCache::fit(
            "t",
            "b",
            CacheKind::Cache2DLinear(crate::timing::cache::Extrapolation::Clamp),
            &grid,
            &falling,
        )
        .unwrap();
        assert!((cache.eval(&[4.0, 1.5]).m.time_ms - 1.0).abs() < 1e-5);
    }
}
