//! Cache interpolation primitives for L1 kernels.

use crate::bridge::KernelMetrics;
use crate::cache::interp::{LeafMetrics, Metrics4};
use crate::sweep::SweepGrid;

pub mod backend;
pub mod interp;
pub mod linear_1d;
pub mod linear_2d;
pub mod linear_3d;

pub(crate) use backend::BackendCache;
pub use backend::HeldOut;
pub use linear_1d::Cache1DLinear;
pub use linear_2d::Cache2DLinear;
pub use linear_3d::Cache3DLinear;

pub trait Cache: Send + Sync {
    fn from_samples(grid: &SweepGrid, samples: &[KernelMetrics]) -> (Self, Vec<OutlierWarning>)
    where
        Self: Sized;

    /// All four metrics + coverage flags, allocation-free — the CostTree eval
    /// path's per-leaf value (streamed into `buf[slot]`, then rolled up by
    /// [`CostTree::aggregate`](crate::CostTree)). NaN/empty → zero, fields
    /// clamped non-negative; off-grid lookups set `EXTRAPOLATED`/`NO_COVERAGE`.
    fn eval(&self, sweep: &[f64]) -> LeafMetrics;

    /// Peak achieved compute / bandwidth rates over this cache's fitted grid
    /// cells — the per-config "best batching" ceiling the optimality analyzer
    /// divides work by. Reads the stored cells directly (no interpolation, no
    /// coords remap), so it is correct for re-axis caches too. Default zero for
    /// variants that carry no per-cell metrics (never built today).
    fn peak_rates(&self) -> PeakRates {
        PeakRates::default()
    }
}

/// Peak achieved compute / bandwidth rates over a kernel cache's fitted grid —
/// the per-config batching ceiling. `tflops` is the fastest compute rate
/// (`flops / time`) any profiled shape reached; `gbps` the fastest bandwidth
/// (`bytes / time`); `max_arithmetic_intensity_flops_per_byte` records whether
/// any fitted shape can cross the GPU's hardware ridge point. A comm kernel (no
/// flops) reports zero compute rate/intensity and a real `gbps`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PeakRates {
    pub tflops: f64,
    pub gbps: f64,
    pub max_arithmetic_intensity_flops_per_byte: f64,
    /// Network bytes per FLOP of a kind that fuses communication into compute
    /// (`Σ network bytes / Σ FLOPs` over the profiled samples); `0` for every
    /// other kind. Its leaves log FLOPs and HBM bytes like a local kernel, and
    /// the optimality analyzer recovers their network bytes as FLOPs × this.
    pub network_bytes_per_flop: f64,
    /// The same per HBM byte, for a fused kind that does no FLOPs (a
    /// reduce-scatter fused with a norm, a quantize fused with a gather).
    pub network_bytes_per_byte: f64,
}

impl PeakRates {
    /// Element-wise max — the best over a kernel's several backend caches
    /// (best-of-N applies to peaks too).
    pub fn merge(self, other: PeakRates) -> PeakRates {
        PeakRates {
            tflops: self.tflops.max(other.tflops),
            gbps: self.gbps.max(other.gbps),
            max_arithmetic_intensity_flops_per_byte: self
                .max_arithmetic_intensity_flops_per_byte
                .max(other.max_arithmetic_intensity_flops_per_byte),
            network_bytes_per_flop: self
                .network_bytes_per_flop
                .max(other.network_bytes_per_flop),
            network_bytes_per_byte: self
                .network_bytes_per_byte
                .max(other.network_bytes_per_byte),
        }
    }
}

/// Fold a cache's stored cells into their peak achieved rates. A cell counts only
/// when its time is finite and strictly positive (dropped / infeasible cells hold
/// `Metrics4::ZERO` or a non-finite value and are skipped); each rate counts only
/// when its numerator is finite and positive (a comm cell's `flops == 0` adds no
/// compute rate).
pub(crate) fn peak_over_cells(cells: impl IntoIterator<Item = Metrics4>) -> PeakRates {
    let mut peak = PeakRates::default();
    for c in cells {
        let time_ms = c.time_ms as f64;
        if !(time_ms.is_finite() && time_ms > 0.0) {
            continue;
        }
        let secs = time_ms / 1e3;
        let flops = c.flops as f64;
        if flops.is_finite() && flops > 0.0 {
            peak.tflops = peak.tflops.max(flops / secs / 1e12);
        }
        let bytes = c.bytes as f64;
        if bytes.is_finite() && bytes > 0.0 {
            peak.gbps = peak.gbps.max(bytes / secs / 1e9);
            if flops.is_finite() && flops > 0.0 {
                peak.max_arithmetic_intensity_flops_per_byte = peak
                    .max_arithmetic_intensity_flops_per_byte
                    .max(flops / bytes);
            }
        }
    }
    peak
}

/// How the axes of a 2D or 3D cache combine for an input past the last point of more than one
/// ([`BackendCache::eval_past_grid`]). Inside the grid, and past one axis only, both are the same. The
/// kernel states it because it follows from what its axes mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extrapolation {
    /// The product of the axes *is* the work (cached and new tokens of `flashinfer_attn_prefill`;
    /// requests, query and cache length of `flashinfer_attn_rect`): the overshoots multiply. Added,
    /// they priced `flashinfer_attn_rect` at 0.4x the measured time 4x past all three axes.
    Product,
    /// The axes are separate loads (rows sent and rows received, queries and cache size): the
    /// overshoots add. Multiplying them priced `moe_alltoall` at 78x the measured time 16x past its grid.
    Sum,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheKind {
    Cache1DLinear,
    /// Bilinear over a rectangular grid.
    Cache2DLinear(Extrapolation),
    /// Trilinear over a rectangular grid.
    Cache3DLinear(Extrapolation),
}

/// What `from_samples` noticed in the samples. The build logs it at debug level;
/// `detail` is a line to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutlierKind {
    /// A sample's numeric metrics were not all finite + non-negative.
    NonFinite,
    /// Adjacent grid points violate the expected monotonic-in-time relation.
    MonotonicityBreak,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlierWarning {
    pub kind: OutlierKind,
    pub detail: String,
}

/// Build the cache of one kind over `grid`.
pub fn build_cache(kind: CacheKind, grid: &SweepGrid, samples: &[KernelMetrics]) -> (Box<dyn Cache>, Vec<OutlierWarning>) {
    fn boxed<C: Cache + 'static>((cache, warnings): (C, Vec<OutlierWarning>)) -> (Box<dyn Cache>, Vec<OutlierWarning>) {
        (Box::new(cache), warnings)
    }
    match kind {
        CacheKind::Cache1DLinear => boxed(Cache1DLinear::from_samples(grid, samples)),
        CacheKind::Cache2DLinear(_) => boxed(Cache2DLinear::from_samples(grid, samples)),
        CacheKind::Cache3DLinear(_) => boxed(Cache3DLinear::from_samples(grid, samples)),
    }
}

#[cfg(test)]
mod tests {
    use super::{peak_over_cells, Metrics4};

    #[test]
    fn grid_peaks_include_maximum_arithmetic_intensity() {
        let peak = peak_over_cells([
            Metrics4 {
                time_ms: 2.0,
                flops: 400.0,
                bytes: 20.0,
                energy_j: 0.0,
            },
            Metrics4 {
                time_ms: 1.0,
                flops: 300.0,
                bytes: 10.0,
                energy_j: 0.0,
            },
        ]);

        assert_eq!(peak.max_arithmetic_intensity_flops_per_byte, 30.0);
    }
}
