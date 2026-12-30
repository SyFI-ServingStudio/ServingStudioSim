//! Per-backend wrapper around a fitted `Box<dyn Cache>`.
//!
//! `*Kernel` holds a `Vec<BackendCache>` (one per entry in
//! `*KernelConfig.backends`) and runs best-of-N over their `.eval()`
//! results. Keeping this struct in its own file isolates the wrapping concern
//! from the abstract `Cache` trait and its variants in `cache/mod.rs`.

use crate::bridge::KernelMetrics;
use crate::cache::interp::{CoverageFlags, LeafMetrics, Metrics4};
use crate::cache::{build_cache, Cache, CacheKind, Extrapolation, OutlierWarning, PeakRates};
use crate::sweep::SweepGrid;

/// Per-backend cache wrapper: a fitted `Box<dyn Cache>` and the range of each
/// grid axis. `*Kernel` runs best-of-N over a `Vec<BackendCache>` via `eval`.
pub(crate) struct BackendCache {
    cache: Box<dyn Cache>,
    bounds: Vec<(f64, f64)>,
    axes: Vec<Vec<f64>>,
    /// Whether overshoots of several axes multiply: see [`Extrapolation`].
    product: bool,
    /// Allocated only for a kernel that requests a one-dimensional upper-band fit.
    upper_band: Option<Box<UpperBand>>,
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

/// Extend the measured edge with the slope of a least-squares line. The
/// fitted intercept is deliberately discarded so the price is continuous.
#[derive(Clone)]
struct UpperBand {
    edge: Metrics4,
    slope: Metrics4,
}

impl UpperBand {
    fn fit(xs: &[f64], samples: &[KernelMetrics], top: f64) -> Option<Self> {
        let band: Vec<_> = xs
            .iter()
            .copied()
            .zip(samples)
            .filter(|(x, sample)| *x >= top * 0.25 && sample.is_finite())
            .map(|(x, sample)| (x, Metrics4::from_sample(sample)))
            .collect();
        if band.len() < 3 {
            return None;
        }
        let n = band.len() as f64;
        let mean_x = band.iter().map(|(x, _)| x).sum::<f64>() / n;
        let sxx = band.iter().map(|(x, _)| (x - mean_x).powi(2)).sum::<f64>();
        if !sxx.is_finite() || sxx <= 0.0 {
            return None;
        }
        let slope_of = |value: fn(Metrics4) -> f32| {
            let mean = band.iter().map(|&(_, m)| f64::from(value(m))).sum::<f64>() / n;
            let sxy = band.iter().map(|&(x, m)| (x - mean_x) * (f64::from(value(m)) - mean)).sum::<f64>();
            (sxy / sxx) as f32
        };
        let time_ms = slope_of(|m| m.time_ms);
        if !time_ms.is_finite() || time_ms <= 0.0 {
            return None;
        }
        let edge = band.iter().find(|(x, _)| *x == top)?.1;
        let slope = Metrics4 {
            time_ms,
            flops: slope_of(|m| m.flops),
            bytes: slope_of(|m| m.bytes),
            energy_j: slope_of(|m| m.energy_j),
        };
        Some(Self { edge, slope })
    }
}

/// One prediction of [`BackendCache::held_out`].
#[derive(Clone, Copy, Debug)]
pub struct HeldOut {
    pub axis: usize,
    /// Whether the largest points were left out, or the smallest.
    pub above: bool,
    /// Predicted over measured time.
    pub ratio: f64,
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

/// An axis lists its points in declaration order; the first and last measured points are found by size.
fn sorted(points: &[f64]) -> Vec<f64> {
    let mut points = points.to_vec();
    points.sort_by(f64::total_cmp);
    points
}

impl BackendCache {
    pub(crate) fn fit(
        cache_kind: CacheKind,
        sweep_grid: &SweepGrid,
        samples: &[KernelMetrics],
    ) -> (Self, Vec<OutlierWarning>) {
        let (cache, warnings) = build_cache(cache_kind, sweep_grid, samples);
        // An axis point whose every sample is missing is not a measured edge.
        let axes = sweep_grid.axes();
        let mut bounds = vec![(f64::INFINITY, f64::NEG_INFINITY); axes.len()];
        for_each_cell(axes, |cell, coords| {
            if samples[cell].is_finite() {
                for (bound, &x) in bounds.iter_mut().zip(coords) {
                    *bound = (bound.0.min(x), bound.1.max(x));
                }
            }
        });
        (
            Self {
                cache,
                bounds,
                axes: axes.iter().map(|points| sorted(points)).collect(),
                product: matches!(cache_kind, CacheKind::Cache2DLinear(Extrapolation::Product) | CacheKind::Cache3DLinear(Extrapolation::Product)),
                upper_band: None,
                network_ratios: network_ratios(samples),
                reach: None,
                filled: None,
            },
            warnings,
        )
    }

    /// The band ends at the largest measured coordinate, even when the
    /// declared grid has larger cells that the backend could not profile.
    pub(crate) fn fit_upper_band(&mut self, grid: &SweepGrid, samples: &[KernelMetrics]) {
        let [xs] = grid.axes() else { return };
        self.upper_band = UpperBand::fit(xs, samples, self.bounds[0].1).map(Box::new);
    }

    pub(crate) fn uses_upper_band(&self, sweep: &[f64]) -> bool {
        self.upper_band.is_some() && sweep[0] > self.bounds[0].1
    }

    /// Cover the inputs of a 2D grid whose surrounding cells all name no shape
    /// (3 rows over 4 ranks: no split of 1 or 4 rows has a max/mean of 1.25 or
    /// 1.5). A cell without a shape takes the line between its nearest measured
    /// neighbours at the same first coordinate, or the only one there is. Every
    /// input the measured cells answer keeps that answer; the others read this
    /// second fit, flagged `EXTRAPOLATED`. A 1D grid has no such gap: its fit
    /// joins the measured points on both sides of a dropped one.
    pub(crate) fn fill_gaps(
        &mut self,
        cache_kind: CacheKind,
        sweep_grid: &SweepGrid,
        samples: &[KernelMetrics],
    ) {
        let [_, xs] = sweep_grid.axes() else { return };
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
        self.filled = Some(build_cache(cache_kind, sweep_grid, &filled).0);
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
        cache_kind: CacheKind,
        sweep_grid: &SweepGrid,
        runs: &[bool],
        samples: &[KernelMetrics],
    ) -> Vec<OutlierWarning> {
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
            .zip(axes)
            .map(|(&(lo, hi), axis)| {
                let grid_lo = axis.iter().copied().fold(f64::INFINITY, f64::min);
                let grid_hi = axis.iter().copied().fold(f64::NEG_INFINITY, f64::max);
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
            let (mut cache, warnings) =
                Self::fit(cache_kind, &SweepGrid::new(sub_axes), &sub_samples);
            // Restriction only removes unmeasured cells, so the same fit applies.
            cache.upper_band = self.upper_band.clone();
            (Some(Box::new(cache)), warnings)
        } else {
            (None, Vec::new())
        };
        self.reach = Some(Reach { open, runnable });
        warnings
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

    /// The first and last point of each axis that has a sample.
    pub(crate) fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    /// The first and last grid point of each axis that this backend's code runs; empty when it runs none.
    pub(crate) fn runnable_bounds(&self) -> &[(f64, f64)] {
        match &self.reach {
            Some(reach) => reach.runnable.as_deref().map_or(&[], BackendCache::bounds),
            None => &self.bounds,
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
    /// at the edge's bandwidth. An input that is nowhere below the grid never costs
    /// less than the edge. Flagged `EXTRAPOLATED`. Falls back to
    /// [`Self::eval_past_grid`] when the edge or the input has no bytes: a launch
    /// is never free.
    pub(crate) fn eval_at_edge_bandwidth(&self, sweep: &[f64], bytes: f64) -> LeafMetrics {
        let mut edge = self.eval_at_edge(sweep);
        let edge_bytes = f64::from(edge.m.bytes);
        if !(edge_bytes > 0.0 && edge_bytes.is_finite() && bytes.is_finite() && bytes > 0.0) {
            return self.eval(sweep);
        }
        let scale = (bytes / edge_bytes) as f32;
        let below = sweep.iter().zip(&self.bounds).any(|(&x, &(lo, _))| x < lo);
        edge.m.scale(if below { scale } else { scale.max(1.0) });
        edge
    }

    /// Metrics fast path for CostTree eval — the caller (`Kernel::eval`)
    /// selects best-of-N itself. See `Cache::eval`.
    pub(crate) fn eval(&self, sweep: &[f64]) -> LeafMetrics {
        if self.contains(sweep) {
            self.eval_inside(sweep)
        } else {
            self.eval_past_grid(sweep)
        }
    }

    fn eval_inside(&self, sweep: &[f64]) -> LeafMetrics {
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

    /// Continue from the nearest measured edge, using the fitted upper band when available.
    ///
    /// Above the grid a launch is a start and work: the start is what the first point of the axis takes beyond its own share of the
    /// work, the last point's remaining time is its work, and n times the size is n times that work at that speed. Several axes past
    /// their last points add their extra work, and what they do together multiplies when the kernel says so ([`Extrapolation`]). Below the grid the time
    /// follows the slope from the first point to twice it.
    ///
    /// Checked by leaving out measured points of single axes: 4x away half of the points came within 1.06x and nine in ten within
    /// 1.7x, 32x away 1.3x and 6.2x. The more of the edge is start, the worse. It is a stand-in, not a
    /// measurement: extend the grid to what runs ask for.
    ///
    /// Bounds: above, never below the edge; below, never above the edge and never below the edge scaled by size, and a launch is
    /// never free. Flagged `EXTRAPOLATED`.
    pub(crate) fn eval_past_grid(&self, sweep: &[f64]) -> LeafMetrics {
        if let Some(band) = self.upper_band.as_ref().filter(|_| self.uses_upper_band(sweep)) {
            let mut m = band.edge;
            m.add_scaled(band.slope, (sweep[0] - self.bounds[0].1) as f32);
            return LeafMetrics { m: m.clamped(), coverage: CoverageFlags::EXTRAPOLATED, ..LeafMetrics::ZERO };
        }
        let clamped = self.clamp(sweep);
        let mut out = self.eval_inside(&clamped);
        if out.coverage.contains(CoverageFlags::NO_COVERAGE) {
            return out;
        }
        let known = out.coverage;
        out.coverage |= CoverageFlags::EXTRAPOLATED;
        let edge = out.m;
        // A point as well measured as the edge is.
        let measured = |replaced: &[(usize, f64)]| {
            let mut point = clamped.clone();
            replaced.iter().for_each(|&(axis, x)| point[axis] = x);
            let leaf = self.eval_inside(&point);
            known.contains(leaf.coverage).then_some(leaf.m)
        };
        // The axes past their last points, each with its first measured point on the line through the edge (the edge if it is alone).
        let mut above: Vec<(usize, f64)> = Vec::new();
        let (mut fall, mut fraction) = (Metrics4::ZERO, 1.0);
        for (axis, (&x, &(lo, hi))) in sweep.iter().zip(&self.bounds).enumerate() {
            if x > hi && hi > 0.0 {
                let first = self.axes[axis].iter().copied().find(|&first| first >= lo && first < hi && measured(&[(axis, first)]).is_some());
                above.push((axis, first.unwrap_or(hi)));
            } else if x < lo {
                fraction *= (x / lo) as f32;
                let from = (2.0 * lo).min(hi);
                if let Some(far) = self.at(&clamped, &[(axis, from)]).filter(|_| from > lo) {
                    fall.add_scaled(far.zip(edge, |far, edge| (far - edge).max(0.0)), ((lo - x) / (from - lo)) as f32);
                }
            }
        }
        // The work at the edge that grows with one axis, and with several together when they multiply: how much the time rises from
        // the first points to the edge (for several, beyond what fewer of them explain), over the share of the work that adds.
        let mut works = vec![edge; 1 << above.len()];
        for group in 1usize..1 << above.len() {
            if group.count_ones() > 1 && !self.product {
                continue;
            }
            let axes: Vec<_> = above.iter().enumerate().filter(|(bit, _)| group >> bit & 1 == 1).map(|(_, &axis)| axis).collect();
            let corners = (0usize..1 << axes.len()).map(|first| {
                let at: Vec<_> = axes.iter().enumerate().filter(|(bit, _)| first >> bit & 1 == 1).map(|(_, &axis)| axis).collect();
                let corner = if at.is_empty() { Some(edge) } else { measured(&at) };
                corner.map(|corner| (if first.count_ones() % 2 == 0 { 1.0 } else { -1.0 }, corner))
            });
            let share: f64 = axes.iter().map(|&(axis, lo)| 1.0 - lo.max(0.0) / clamped[axis]).product();
            let work = match corners.collect::<Option<Vec<(f32, Metrics4)>>>() {
                Some(corners) if share > 0.0 => {
                    let mut rise = Metrics4::ZERO;
                    corners.iter().for_each(|&(sign, corner)| rise.add_scaled(corner, sign));
                    rise.zip(edge, |rise, edge| (rise / share as f32).clamp(0.0, edge.max(0.0)))
                }
                // Not measured. One axis: nothing to tell a start from, so all of it is work. Several: no more than fewer of them do.
                _ => (0..above.len()).filter(|bit| group >> bit & 1 == 1).fold(edge, |least, bit| least.zip(works[group & !(1 << bit)], f32::min)),
            };
            works[group] = work;
            out.m.add_scaled(work, axes.iter().map(|&(axis, _)| sweep[axis] / clamped[axis] - 1.0).product::<f64>() as f32);
        }
        if fraction < 1.0 {
            let top = out.m;
            out.m = top.zip(fall, |top, fall| (top - fall).max(top * fraction));
            if out.m.time_ms <= 0.0 {
                out.m.time_ms = top.time_ms;
            }
        }
        out
    }

    /// Test [`Self::eval_past_grid`] on this table itself: along every line of every axis, leave out the points within 4x of an end
    /// and predict the end from the rest.
    pub(crate) fn held_out(&self, upper_band: bool) -> Vec<HeldOut> {
        const REACH: f64 = 4.0;
        let mut out = Vec::new();
        for axis in 0..self.axes.len() {
            let mut lines = self.axes.clone();
            let points = std::mem::replace(&mut lines[axis], vec![0.0]);
            for_each_cell(&lines, |_, line| {
                let mut point = line.to_vec();
                let mut measured: Vec<(f64, f64)> = Vec::new();
                for &x in &points {
                    point[axis] = x;
                    let leaf = self.cache.eval(&point);
                    if leaf.coverage.is_empty() && leaf.m.time_ms > 0.0 {
                        measured.push((x, f64::from(leaf.m.time_ms)));
                    }
                }
                measured.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (Some(&first), Some(&last)) = (measured.first(), measured.last()) else { return };
                for (above, end) in [(true, last), (false, first)] {
                    let kept: Vec<_> = measured.iter().filter(|(x, _)| if above { x * REACH <= end.0 } else { *x >= end.0 * REACH }).collect();
                    // Three points over a factor of two, or there is no trend to follow.
                    if end.0 <= 0.0 || kept.len() < 3 || kept[kept.len() - 1].0 < 2.0 * kept[0].0 {
                        continue;
                    }
                    let grid = SweepGrid::new(vec![kept.iter().map(|(x, _)| *x).collect()]);
                    let samples: Vec<_> = kept.iter().map(|(_, time_ms)| KernelMetrics { time_ms: *time_ms, energy_j: 0.0, ..KernelMetrics::non_finite() }).collect();
                    let (mut cache, _) = Self::fit(CacheKind::Cache1DLinear, &grid, &samples);
                    if upper_band && self.axes.len() == 1 && above {
                        cache.fit_upper_band(&grid, &samples);
                    }
                    let predicted = cache.eval_past_grid(&[end.0]).m.time_ms;
                    out.push(HeldOut { axis, above, ratio: f64::from(predicted) / end.1 });
                }
            });
        }
        out
    }

    /// The metrics at `point` with some coordinates replaced; `None` where nothing was measured.
    fn at(&self, point: &[f64], replaced: &[(usize, f64)]) -> Option<Metrics4> {
        let mut point = point.to_vec();
        for &(axis, x) in replaced {
            point[axis] = x;
        }
        let leaf = self.eval_inside(&point);
        (!leaf.coverage.contains(CoverageFlags::NO_COVERAGE)).then_some(leaf.m)
    }

    /// `sweep` clamped into the measured range on every axis.
    fn clamp(&self, sweep: &[f64]) -> Vec<f64> {
        sweep
            .iter()
            .zip(&self.bounds)
            .map(|(&x, &(lo, hi))| if lo <= hi { x.clamp(lo, hi) } else { x })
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
    use crate::cache::{CacheKind, Extrapolation};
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
    fn a_line_with_unmeasured_sizes_keeps_its_fit() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0, 3.0, 4.0]]);
        let samples = [sample(1.0), KernelMetrics::non_finite(), sample(3.0), KernelMetrics::non_finite()];
        let (mut cache, _) = BackendCache::fit(CacheKind::Cache1DLinear, &grid, &samples);
        let read = |cache: &BackendCache| {
            [1.5, 2.0, 6.0].map(|x| {
                let leaf = cache.eval(&[x]);
                (leaf.m.time_ms, leaf.coverage.contains(CoverageFlags::EXTRAPOLATED))
            })
        };
        let before = read(&cache);
        cache.fill_gaps(CacheKind::Cache1DLinear, &grid, &samples);
        assert_eq!(read(&cache), before);
        assert_eq!(before[1], (2.0, false));
        assert!(before[2].1);
    }

    #[test]
    fn upper_band_uses_only_measured_points_and_clamps_falling_metrics() {
        let grid = SweepGrid::new(vec![vec![8., 1., 2., 4., 6., 64.]]);
        let samples = [8., 7., 2., 4., f64::NAN, f64::NAN].map(|t| KernelMetrics {
            energy_j: 9.0 - t,
            ..sample(t)
        });
        let (mut cache, _) = BackendCache::fit(CacheKind::Cache1DLinear, &grid, &samples);
        cache.fit_upper_band(&grid, &samples);
        let leaf = cache.eval(&[16.0]);
        assert_eq!(leaf.m.time_ms, 16.0);
        assert_eq!(leaf.m.energy_j, 0.0);
        assert_eq!(leaf.m.flops, 16e9);
        assert_eq!(leaf.m.bytes, 32e6);
    }

    #[test]
    fn upper_band_falls_back_to_trend_for_thin_flat_or_falling_bands() {
        let grid = SweepGrid::new(vec![vec![1., 4., 6., 8.]]);
        for times in [[1., f64::NAN, 5., 8.], [1., 8., 8., 8.], [1., 8., 7., 6.]] {
            let samples = times.map(sample);
            let (mut cache, _) = BackendCache::fit(CacheKind::Cache1DLinear, &grid, &samples);
            let trend = cache.eval(&[16.]).m.time_ms;
            cache.fit_upper_band(&grid, &samples);
            assert!(!cache.uses_upper_band(&[16.]));
            assert_eq!(cache.eval(&[16.]).m.time_ms, trend);
        }
    }

    #[test]
    fn upper_band_ignores_multidimensional_grids() {
        let grid = SweepGrid::new(vec![vec![1., 2.], vec![2., 4., 8.]]);
        let samples = [1., 3., 9., 2., 6., 18.].map(sample);
        let (mut cache, _) = BackendCache::fit(CacheKind::Cache2DLinear(Extrapolation::Product), &grid, &samples);
        let trend = cache.eval(&[3., 16.]).m.time_ms;
        cache.fit_upper_band(&grid, &samples);
        assert_eq!(cache.eval(&[3., 16.]).m.time_ms, trend);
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
        let (cache, _warnings) = BackendCache::fit(CacheKind::Cache1DLinear,
            &grid,
            &[sample(1.0), sample(3.0)],
        );

        // Midpoint between the two profiled times (1.0, 3.0) → 2.0 ms.
        let leaf = cache.eval(&[1.5]);
        assert_eq!(leaf.m.time_ms, 2.0);
    }

    #[test]
    fn past_the_grid_holds_the_edge_bandwidth() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0]]);
        let (cache, _warnings) = BackendCache::fit(CacheKind::Cache1DLinear,
            &grid,
            &[sample(1.0), sample(3.0)],
        );
        assert!(cache.contains(&[2.0]));
        assert!(!cache.contains(&[10.0]));

        // The edge (x=2) runs 3 ms at 2 GB/s: 6e6 bytes. The cache's own line
        // would give 19 ms at x=10.
        let at_bandwidth = cache.eval_at_edge_bandwidth(&[10.0], 2e7);
        assert!((at_bandwidth.m.time_ms - 10.0).abs() < 1e-4);
        assert!((at_bandwidth.m.energy_j - 10.0 / 3.0).abs() < 1e-4);
        assert!(at_bandwidth.coverage.contains(CoverageFlags::EXTRAPOLATED));
        // Fewer bytes than the edge above the grid, and none at all below it.
        assert_eq!(cache.eval_at_edge_bandwidth(&[10.0], 1.0).m.time_ms, 3.0);
        assert!(cache.eval_at_edge_bandwidth(&[0.5], 0.0).m.time_ms > 0.0);
    }

    fn time(cache: &BackendCache, at: &[f64]) -> f32 {
        let leaf = cache.eval(at);
        assert_eq!(leaf.coverage.contains(CoverageFlags::EXTRAPOLATED), !cache.contains(at), "{at:?}");
        leaf.m.time_ms
    }

    fn table(kind: CacheKind, axes: &[&[f64]], f: impl Fn(&[f64]) -> f64) -> BackendCache {
        let grid = SweepGrid::new(axes.iter().map(|axis| axis.to_vec()).collect());
        let mut samples = Vec::new();
        super::for_each_cell(grid.axes(), |_, coords| samples.push(sample(f(coords))));
        BackendCache::fit(kind, &grid, &samples).0
    }

    /// 5 to start and 1 per unit of size, however the points in between lie; a table without a start keeps the last point's rate.
    #[test]
    fn above_the_grid_only_the_work_grows() {
        let cache = table(CacheKind::Cache1DLinear, &[&[1.0, 2.0, 4.0]], |x| if x[0] == 2.0 { 8.5 } else { 5.0 + x[0] });
        assert_eq!(time(&cache, &[32.0]), 37.0);
        let slower = table(CacheKind::Cache1DLinear, &[&[1.0, 2.0, 4.0]], |x| if x[0] == 4.0 { 5.0 } else { x[0] });
        assert_eq!(time(&slower, &[32.0]), 40.0);
        let falling = table(CacheKind::Cache1DLinear, &[&[1.0, 2.0]], |x| 3.0 - x[0]);
        assert_eq!(time(&falling, &[100.0]), 1.0);
    }

    /// The first point is the smallest one, wherever the axis lists it.
    #[test]
    fn the_order_of_the_points_does_not_change_a_price() {
        let price = |points: &[f64]| time(&table(CacheKind::Cache1DLinear, &[points], |x| 5.0 + x[0]), &[32.0]);
        assert_eq!(price(&[2.0, 1.0, 4.0]), 37.0);
        assert_eq!(price(&[1.0, 2.0, 4.0]), 37.0);
    }

    /// The last grid point has no sample, so the edge is the one before it.
    #[test]
    fn the_edge_is_the_last_measured_point() {
        let cache = table(CacheKind::Cache1DLinear, &[&[1.0, 2.0, 3.0]], |x| if x[0] == 3.0 { f64::NAN } else { x[0] });
        assert_eq!(time(&cache, &[3.0]), 3.0);
        assert_eq!(time(&cache, &[4.0]), 4.0);
    }

    #[test]
    fn below_the_grid_time_falls_but_not_to_zero() {
        let line = |a: f64, b: f64| table(CacheKind::Cache1DLinear, &[&[10.0, 20.0]], move |x| if x[0] == 10.0 { a } else { b });
        assert_eq!(time(&line(4.0, 6.0), &[5.0]), 3.0);
        // This slope reaches 0 at 5: the time follows the size instead, without a jump.
        let priced: Vec<f32> = (1..=10).map(|x| line(4.0, 12.0).eval(&[f64::from(x)]).m.time_ms).collect();
        assert!(priced.windows(2).all(|pair| pair[0] < pair[1] && pair[1] - pair[0] < 0.9), "{priced:?}");
        assert_eq!((priced[4], priced[9]), (2.0, 4.0));
        assert_eq!(time(&line(4.0, 12.0), &[0.0]), 4.0, "a launch is never free");
        assert_eq!(time(&line(4.0, 2.0), &[5.0]), 4.0, "a smaller shape never costs more than the edge");
    }

    #[test]
    fn two_overshoots_add_or_multiply_as_the_kernel_says() {
        let axes: [&[f64]; 2] = [&[1.0, 2.0, 4.0], &[1.0, 2.0, 4.0]];
        let work = |x: &[f64]| x[0] * x[1];
        assert_eq!(time(&table(CacheKind::Cache2DLinear(Extrapolation::Product), &axes, work), &[8.0, 16.0]), 128.0);
        // 16 + 4 * 4 + 12 * 4
        assert_eq!(time(&table(CacheKind::Cache2DLinear(Extrapolation::Sum), &axes, work), &[8.0, 16.0]), 80.0);
    }

    /// A 3D table adds the rises of its axes; an edge cell with a missing corner still follows the trend.
    #[test]
    fn a_3d_table_adds_the_rises_of_its_axes() {
        let cache = table(CacheKind::Cache3DLinear(Extrapolation::Sum), &[&[1.0, 2.0, 4.0], &[1.0, 2.0], &[1.0, 2.0]], |x| {
            if x == [4.0, 2.0, 2.0] { f64::NAN } else { x[0] + 10.0 * x[1] + 100.0 * x[2] }
        });
        assert_eq!(time(&cache, &[6.0, 1.0, 1.0]), 116.0);
        assert_eq!(time(&cache, &[6.0, 3.0, 1.0]), 136.0);
        assert_eq!(time(&cache, &[4.0, 1.0, 4.0]), 414.0);
    }

    /// A start, work per row and work per row and column: past one axis, just past the second, and well past both.
    #[test]
    fn a_second_overshoot_continues_from_the_first() {
        let cost = |x: &[f64]| 1.0 + 9.0 * x[0] + x[0] * x[1] / 100.0;
        let cache = table(CacheKind::Cache2DLinear(Extrapolation::Product), &[&[1.0, 2.0], &[100.0, 200.0]], cost);
        for at in [[4.0, 200.0], [4.0, 201.0], [2.0, 800.0], [16.0, 1600.0]] {
            let got = f64::from(time(&cache, &at));
            assert!((got - cost(&at)).abs() < 1e-3 * got, "{at:?}: {got}");
        }
    }

    /// Without the corner of both first points, what two axes do together is no more than either does alone; without an axis's first
    /// point the next measured one tells its start.
    #[test]
    fn an_unmeasured_first_point_does_not_turn_the_start_into_work() {
        let axes: [&[f64]; 2] = [&[1.0, 2.0, 4.0], &[1.0, 2.0, 4.0]];
        let without = |hole: fn(&[f64]) -> bool, work: f64| {
            table(CacheKind::Cache2DLinear(Extrapolation::Product), &axes, move |x| if hole(x) { f64::NAN } else { 100.0 + work * x[0] * x[1] })
        };
        let near = |got: f32, want: f32| assert!((got - want).abs() < 1e-3 * want, "{got} against {want}");
        near(time(&without(|x| x[0] <= 2.0 && x[1] <= 2.0, 1.0), &[16.0, 16.0]), 356.0);
        near(time(&without(|x| x[0] <= 2.0 && x[1] <= 2.0, 0.0), &[16.0, 16.0]), 100.0);
        near(time(&without(|x| x == [1.0, 1.0], 1.0), &[16.0, 16.0]), 356.0);
        near(time(&without(|x| x == [1.0, 4.0], 1.0), &[16.0, 4.0]), 164.0);
        let alone = table(CacheKind::Cache1DLinear, &[&[4.0]], |_| 100.0);
        near(time(&alone, &[8.0]), 200.0);
    }

    /// Requests, query and cache length: 4x past all three is 64x the work, and 4x past two of them 16x.
    #[test]
    fn a_3d_table_multiplies_its_axes_when_the_kernel_says_so() {
        let axes: [&[f64]; 3] = [&[1.0, 2.0], &[1.0, 2.0], &[1.0, 2.0]];
        let cache = table(CacheKind::Cache3DLinear(Extrapolation::Product), &axes, |x| 1.0 + x[0] * x[1] * x[2]);
        assert_eq!(time(&cache, &[8.0, 8.0, 8.0]), 513.0);
        assert_eq!(time(&cache, &[8.0, 2.0, 8.0]), 129.0);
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
            BackendCache::fit(cache_kind, grid, &samples);
        cache
            .limit_reach(cache_kind, grid, runs, &samples);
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
            CacheKind::Cache2DLinear(Extrapolation::Product),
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
            CacheKind::Cache2DLinear(Extrapolation::Sum),
            vec![sample(1.0); 6],
            &[true, true, false, true, true, false],
        );
        assert!(cache.reaches(&[2.0, 20.0]));
        assert!(!cache.reaches(&[2.0, 25.0]));
    }
}
