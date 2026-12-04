use crate::timing::bridge::KernelMetrics;
use crate::timing::cache::interp::{
    locate, CoverageFlags, LeafMetrics, Metrics4, MONOTONICITY_TOLERANCE,
};
use crate::timing::cache::{peak_over_cells, Cache, OutlierKind, OutlierWarning, PeakRates};
use crate::timing::sweep::SweepGrid;

/// Fraction of the axis maximum below which a sample is left out of the
/// above-grid slope fit, as in the 2D `Weighted` policy: the small-shape end of
/// a profile grid is a launch-overhead plateau whose slope says nothing about
/// the far field.
const UPPER_BAND_FRACTION: f32 = 0.25;

/// Piecewise-linear interpolation over one monotonic axis. Stored struct-of-
/// arrays: `xs` is the dense ascending search key (so the branchless `locate`
/// scans a contiguous f32 slice), `metrics` holds the parallel sample values.
///
/// Past the top of the grid the cache continues from the last measured point
/// with a slope fitted by least squares over the grid's top band (samples at or
/// above a quarter of the largest x), one slope per metric. Continuing the last
/// segment instead lets one noisy end point set the cost of everything above
/// the grid: on the B200 `flashinfer_mxfp8` GEMM (n 25600, k 6144) the
/// 7680 -> 8192 segment runs at 1540 TFLOP/s against 2450-2750 across the top
/// band, and carried to m = 65536 it charged 12.8 ms where the band gives 8.2.
/// With fewer than three band samples the last segment is still used. Below the
/// grid the first segment continues as before.
#[derive(Clone, Debug)]
pub struct Cache1DLinear {
    xs: Vec<f32>,
    metrics: Vec<Metrics4>,
    /// Per-metric slope above the grid; `None` when the top band is too thin.
    upper_slope: Option<Metrics4>,
}

impl Cache for Cache1DLinear {
    fn from_samples(grid: &SweepGrid, samples: &[KernelMetrics]) -> (Self, Vec<OutlierWarning>) {
        assert_eq!(grid.axes().len(), 1, "Cache1DLinear requires a 1D grid");
        assert_eq!(
            grid.axes()[0].len(),
            samples.len(),
            "sample count must match 1D sweep grid length"
        );
        let mut warnings = Vec::new();
        let mut rows: Vec<(f32, Metrics4)> = Vec::with_capacity(samples.len());
        for (&x, sample) in grid.axes()[0].iter().zip(samples.iter()) {
            if !sample.is_finite() {
                warnings.push(OutlierWarning {
                    kind: OutlierKind::NonFinite,
                    detail: format!("x={x}: sample has non-finite or negative metric; dropped"),
                });
                continue;
            }
            rows.push((x as f32, Metrics4::from_sample(sample)));
        }
        rows.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));

        // Monotonicity scan on the x-sorted finite points: time should be
        // non-decreasing as x grows (bigger problem size costs more). A drop
        // beyond `MONOTONICITY_TOLERANCE` of the previous point flags a
        // `MonotonicityBreak` — a noisy sample or scheduler cliff worth surfacing.
        for pair in rows.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            if hi.1.time_ms < lo.1.time_ms * (1.0 - MONOTONICITY_TOLERANCE) {
                warnings.push(OutlierWarning {
                    kind: OutlierKind::MonotonicityBreak,
                    detail: format!(
                        "time {:.4}ms (x={}) → {:.4}ms (x={}) drops >{:.0}%, non-monotonic",
                        lo.1.time_ms,
                        lo.0,
                        hi.1.time_ms,
                        hi.0,
                        MONOTONICITY_TOLERANCE * 100.0
                    ),
                });
            }
        }

        let xs: Vec<f32> = rows.iter().map(|row| row.0).collect();
        let metrics: Vec<Metrics4> = rows.iter().map(|row| row.1).collect();
        let upper_slope = fit_upper_slope(&xs, &metrics);
        (
            Self {
                xs,
                metrics,
                upper_slope,
            },
            warnings,
        )
    }

    fn eval(&self, sweep: &[f64]) -> LeafMetrics {
        assert_eq!(
            sweep.len(),
            1,
            "Cache1DLinear lookup requires one coordinate"
        );
        let x = sweep[0];
        if self.xs.is_empty() || x.is_nan() {
            // Empty cache / NaN coord → zero placeholder, flagged NoCoverage so a
            // 0-time result can't pass silently as a real measurement downstream.
            return LeafMetrics::MISS;
        }
        let (m, extrapolated) = match (self.upper_slope, self.xs.last()) {
            (Some(slope), Some(&top)) if (x as f32) > top => {
                let mut m = slope;
                m.scale(x as f32 - top);
                let mut value = *self.metrics.last().expect("xs and metrics are parallel");
                value.add_scaled(m, 1.0);
                (value, true)
            }
            _ => self.interpolate(x as f32),
        };
        LeafMetrics {
            m: m.clamped(),
            coverage: if extrapolated {
                CoverageFlags::EXTRAPOLATED
            } else {
                CoverageFlags::EMPTY
            },
            backend_index: LeafMetrics::NO_BACKEND,
        }
    }

    fn peak_rates(&self) -> PeakRates {
        peak_over_cells(self.metrics.iter().copied())
    }
}

/// Least-squares slope of each metric against x over the samples at or above
/// `UPPER_BAND_FRACTION` of the largest x. `None` with fewer than three such
/// samples, no spread in x, or a time slope that is not positive: the caller
/// then keeps the last-segment slope.
fn fit_upper_slope(xs: &[f32], metrics: &[Metrics4]) -> Option<Metrics4> {
    let top = *xs.last()?;
    let band: Vec<(f64, Metrics4)> = xs
        .iter()
        .zip(metrics)
        .filter(|(&x, _)| x >= top * UPPER_BAND_FRACTION)
        .map(|(&x, &m)| (f64::from(x), m))
        .collect();
    if band.len() < 3 {
        return None;
    }
    let count = band.len() as f64;
    let mean_x = band.iter().map(|(x, _)| x).sum::<f64>() / count;
    let sxx: f64 = band.iter().map(|(x, _)| (x - mean_x).powi(2)).sum();
    if !sxx.is_finite() || sxx <= 0.0 {
        return None;
    }
    let slope_of = |value: &dyn Fn(&Metrics4) -> f32| -> f32 {
        let mean_y = band.iter().map(|(_, m)| f64::from(value(m))).sum::<f64>() / count;
        let sxy: f64 = band
            .iter()
            .map(|(x, m)| (x - mean_x) * (f64::from(value(m)) - mean_y))
            .sum();
        (sxy / sxx) as f32
    };
    let time_ms = slope_of(&|m| m.time_ms);
    // Time that falls with size has no asymptote to extend; keep the old path.
    if !time_ms.is_finite() || time_ms <= 0.0 {
        return None;
    }
    Some(Metrics4 {
        time_ms,
        flops: slope_of(&|m| m.flops),
        bytes: slope_of(&|m| m.bytes),
        energy_j: slope_of(&|m| m.energy_j),
    })
}

impl Cache1DLinear {
    /// Locate the bracketing interval for `x` once (shared branchless `locate`),
    /// then lerp all four metrics in a single pass. Returns the interpolated
    /// `Metrics4` plus whether `x` fell outside the grid (edge segments
    /// extrapolate; never clamp). Callers that need only one field still pay one
    /// locate, not four. Precondition: `xs` is non-empty (caller checks).
    fn interpolate(&self, x: f32) -> (Metrics4, bool) {
        let (lo, hi, t, outside) = locate(&self.xs, x);
        (self.metrics[lo].lerp(self.metrics[hi], t), outside)
    }
}

#[cfg(test)]
mod tests {
    use crate::timing::bridge::KernelMetrics;
    use crate::timing::cache::interp::CoverageFlags;
    use crate::timing::cache::{Cache, Cache1DLinear, OutlierKind};
    use crate::timing::sweep::SweepGrid;

    fn finite_sample(time_ms: f64) -> KernelMetrics {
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
    fn linear_1d_interpolates_and_extrapolates() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let samples = vec![
            KernelMetrics {
                time_ms: 1.0,
                tflops: Some(1.0),
                memory_bandwidth_gbps: Some(2.0),
                algbw_gbps: None,
                busbw_gbps: None,
                energy_j: 3.0,
            },
            KernelMetrics {
                time_ms: 3.0,
                tflops: Some(1.0),
                memory_bandwidth_gbps: Some(2.0),
                algbw_gbps: None,
                busbw_gbps: None,
                energy_j: 5.0,
            },
        ];
        let (cache, warnings) = Cache1DLinear::from_samples(&grid, &samples);
        assert!(warnings.is_empty());

        let inside = cache.eval(&[1.5]);
        assert_eq!(inside.m.time_ms, 2.0);
        assert!(inside.coverage.is_empty());

        let outside = cache.eval(&[3.0]);
        assert_eq!(outside.m.time_ms, 5.0);
        assert!(outside.coverage.contains(CoverageFlags::EXTRAPOLATED));
    }

    /// x = 1..=8 at 1 ms per unit, except the last point measured 1 ms slow.
    fn noisy_last_point() -> Cache1DLinear {
        let xs: Vec<f64> = (1..=8).map(f64::from).collect();
        let samples = xs
            .iter()
            .map(|&x| finite_sample(if x == 8.0 { 9.0 } else { x }))
            .collect::<Vec<_>>();
        Cache1DLinear::from_samples(&SweepGrid::new(vec![xs]), &samples).0
    }

    #[test]
    fn above_the_grid_one_noisy_last_segment_does_not_set_the_slope() {
        let cache = noisy_last_point();
        // The last segment (7 -> 8) costs 2 ms per unit; the top band
        // (x >= 2) fits about 1.08 ms per unit. From the measured 9 ms at x = 8,
        // x = 16 lands near 17.6 ms, not the 25 ms the last segment would give.
        let far = cache.eval(&[16.0]);
        assert!(far.coverage.contains(CoverageFlags::EXTRAPOLATED));
        assert!(
            far.m.time_ms > 17.0 && far.m.time_ms < 18.5,
            "{}",
            far.m.time_ms
        );
    }

    #[test]
    fn above_the_grid_the_curve_starts_at_the_last_measurement() {
        let cache = noisy_last_point();
        let at_edge = cache.eval(&[8.0]).m.time_ms;
        let just_past = cache.eval(&[8.001]).m.time_ms;
        assert_eq!(at_edge, 9.0);
        assert!((just_past - 9.0).abs() < 0.01, "{just_past}");
        // Inside the grid nothing changes: x = 7.5 still lies on the 7 -> 8 segment.
        assert_eq!(cache.eval(&[7.5]).m.time_ms, 8.0);
    }

    #[test]
    fn a_thin_or_falling_top_band_keeps_the_last_segment() {
        // Two points: no band fit, the old two-point line.
        let two = Cache1DLinear::from_samples(
            &SweepGrid::new(vec![vec![1.0, 2.0]]),
            &[finite_sample(1.0), finite_sample(3.0)],
        )
        .0;
        assert_eq!(two.eval(&[3.0]).m.time_ms, 5.0);
        // Time falling across the band: no positive slope to extend.
        let falling = Cache1DLinear::from_samples(
            &SweepGrid::new(vec![vec![4.0, 5.0, 6.0]]),
            &[finite_sample(3.0), finite_sample(2.0), finite_sample(1.5)],
        )
        .0;
        assert_eq!(falling.eval(&[7.0]).m.time_ms, 1.0);
    }

    #[test]
    fn non_finite_samples_become_outlier_warnings_and_are_dropped() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0, 3.0]]);
        let samples = vec![
            KernelMetrics {
                time_ms: 1.0,
                tflops: Some(1.0),
                memory_bandwidth_gbps: Some(2.0),
                algbw_gbps: None,
                busbw_gbps: None,
                energy_j: 1.0,
            },
            KernelMetrics {
                time_ms: f64::NAN,
                tflops: Some(1.0),
                memory_bandwidth_gbps: Some(2.0),
                algbw_gbps: None,
                busbw_gbps: None,
                energy_j: 2.0,
            },
            KernelMetrics {
                time_ms: 3.0,
                tflops: Some(1.0),
                memory_bandwidth_gbps: Some(2.0),
                algbw_gbps: None,
                busbw_gbps: None,
                energy_j: 3.0,
            },
        ];
        let (cache, warnings) = Cache1DLinear::from_samples(&grid, &samples);
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].kind, OutlierKind::NonFinite);

        // The dropped middle point still leaves a 2-point grid that interpolates
        // 1.0→3.0 linearly across x=1..3, so eval(&[2.0]) ≈ 2.0.
        let mid = cache.eval(&[2.0]);
        assert_eq!(mid.m.time_ms, 2.0);
    }

    #[test]
    fn all_non_finite_samples_make_empty_cache_flagged_no_coverage() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let samples = vec![
            KernelMetrics {
                time_ms: f64::NAN,
                tflops: Some(1.0),
                memory_bandwidth_gbps: Some(2.0),
                algbw_gbps: None,
                busbw_gbps: None,
                energy_j: 1.0,
            },
            KernelMetrics {
                time_ms: f64::INFINITY,
                tflops: Some(1.0),
                memory_bandwidth_gbps: Some(2.0),
                algbw_gbps: None,
                busbw_gbps: None,
                energy_j: 1.0,
            },
        ];
        let (cache, warnings) = Cache1DLinear::from_samples(&grid, &samples);
        // Both samples dropped at fit time → empty cache.
        assert_eq!(warnings.len(), 2);
        assert!(warnings.iter().all(|w| w.kind == OutlierKind::NonFinite));

        // Lookup on the empty cache returns zero, loudly flagged NoCoverage
        // (not a silent valid-looking 0-time result).
        let result = cache.eval(&[1.5]);
        assert_eq!(result.m.time_ms, 0.0);
        assert_eq!(result.m.flops, 0.0);
        assert!(result.coverage.contains(CoverageFlags::NO_COVERAGE));
    }

    #[test]
    fn non_monotonic_time_flags_monotonicity_break() {
        // x = 1,2,3; times 1.0 → 0.5 → 2.0. The 1.0→0.5 drop (50%) exceeds the 10% tol.
        let grid = SweepGrid::new(vec![vec![1.0, 2.0, 3.0]]);
        let (_cache, warnings) = Cache1DLinear::from_samples(
            &grid,
            &[finite_sample(1.0), finite_sample(0.5), finite_sample(2.0)],
        );
        assert!(warnings
            .iter()
            .any(|w| w.kind == OutlierKind::MonotonicityBreak));
    }

    #[test]
    fn eval_on_empty_cache_is_zero() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let mut nan = finite_sample(0.0);
        nan.time_ms = f64::NAN;
        let (cache, _) = Cache1DLinear::from_samples(&grid, &[nan.clone(), nan]);
        let leaf = cache.eval(&[1.5]);
        assert_eq!(leaf.m.time_ms, 0.0);
        assert!(leaf.coverage.contains(CoverageFlags::NO_COVERAGE));
    }

    #[test]
    fn nan_coordinate_returns_no_coverage_zero() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let (cache, _) =
            Cache1DLinear::from_samples(&grid, &[finite_sample(1.0), finite_sample(3.0)]);

        let leaf = cache.eval(&[f64::NAN]);
        assert_eq!(leaf.m.time_ms, 0.0);
        assert!(leaf.coverage.contains(CoverageFlags::NO_COVERAGE));
    }

    #[test]
    fn small_time_dip_within_tolerance_is_not_flagged() {
        // 1.0 → 0.95 is a 5% dip, within the 10% tolerance — no MonotonicityBreak.
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let (_cache, warnings) =
            Cache1DLinear::from_samples(&grid, &[finite_sample(1.0), finite_sample(0.95)]);
        assert!(warnings
            .iter()
            .all(|w| w.kind != OutlierKind::MonotonicityBreak));
    }
}
