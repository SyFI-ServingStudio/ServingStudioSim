//! One block boundary of a gated hyper-connection residual: the finished block's output RMSNorm and its gated add into the
//! streams, then the next block's gates, its input mixed from the streams, and that input's RMSNorm.
//!
//! [`hc_combine`](super::hc_combine) is the post alone; [`mhc_fused_post_pre_rms_norm`](super::mhc_fused_post_pre_rms_norm) is the
//! boundary of a residual whose streams a matrix mixes.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::sweep::{Axis, Coords, SweepGrid, MAX_PROFILE_ALLOCATION_BYTES};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HcFusedPostPreRmsNormKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    /// The call first finishes the previous block: RMSNorm of its output, then the gated add into the streams.
    pub fused_post: bool,
    #[compute_dtype]
    pub hidden_dtype: DType,
}

/// Triton compiles one kernel for token counts that are multiples of 16 and another for the rest. With the post fused, the
/// second takes 1.3x the time of the whole boundary on B200 (8184 against 8176 rows). Below `SPLIT_FROM` rows the two agree.
const TRITON_DIVISOR: u32 = 16;
const SPLIT_FROM: u32 = 128;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct HcFusedPostPreRmsNormKernelInput {
    pub num_tokens: u32,
}

/// `(rows, 0)` for a multiple of 16 and for every count below `SPLIT_FROM`, `(rows - 1, 1)` for the rest: one row past a
/// grid point, all multiples of 16 there, is never a multiple.
impl SweepCoords for HcFusedPostPreRmsNormKernelInput {
    fn coords(&self) -> Coords {
        let uneven = self.num_tokens >= SPLIT_FROM && self.num_tokens % TRITON_DIVISOR != 0;
        Coords::new([f64::from(self.num_tokens - u32::from(uneven)), f64::from(u8::from(uneven))])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["num_tokens", "uneven"]
    }
}

pub struct HcFusedPostPreRmsNormSpec;

impl KernelSpec for HcFusedPostPreRmsNormSpec {
    type Config = HcFusedPostPreRmsNormKernelConfig;
    type Input = HcFusedPostPreRmsNormKernelInput;

    const KIND: KernelKind = "hc_fused_post_pre_rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    /// `sglang_auto` changes kernels after 45 rows (B200, one wave of clusters), at 64 and at 128; both sides are measured.
    /// From 128 it runs 64 rows a block, and the fourth block still shows: from 193 rows, and from 208 of the multiples of 16.
    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        let row_bytes = 2 * (config.hc_mult + 1) * config.hidden_size.get() * config.hidden_dtype.size_bytes();
        let mut rows = Axis::sorted([Axis::pow2(0, 4), Axis::values([24, 45, 46, 63, 96, 127, 192, 208]), Axis::token_axis()]);
        rows.retain(|rows| rows * f64::from(row_bytes) <= MAX_PROFILE_ALLOCATION_BYTES);
        SweepGrid::new(vec![rows, vec![0.0, 1.0]])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|rows, uneven| {
            let extra = u32::from(uneven == 1.0 && rows as u32 >= SPLIT_FROM);
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", rows as u32 + extra)
                .with("hidden_size", config.hidden_size.get())
                .with("hc_mult", config.hc_mult)
                .with("fused_post", config.fused_post)
                .with("hidden_dtype", config.hidden_dtype.as_str())
        })
    }
}

register_kernel!(HcFusedPostPreRmsNormKernel, HcFusedPostPreRmsNormSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> HcFusedPostPreRmsNormKernelConfig {
        HcFusedPostPreRmsNormKernelConfig {
            backends: vec!["sglang_auto"],
            gpu_name: "NVIDIA B200".to_string(),
            hidden_size: 3072.into(),
            hc_mult: 4,
            fused_post: true,
            hidden_dtype: DType::Bf16,
        }
    }

    /// Defect caught: a full prefill chunk priced by the slower kernel of uneven row counts, or the reverse.
    #[test]
    fn every_measured_row_count_is_read_back_at_its_own_grid_point() {
        let config = config();
        let grid = HcFusedPostPreRmsNormSpec::sweep_grid(&config);
        let points = grid.expand(|cell| [cell[0], cell[1]]);
        for (payload, point) in HcFusedPostPreRmsNormSpec::enumerate(&config, &grid, "sglang_auto").iter().zip(points) {
            let num_tokens = payload.uint("num_tokens") as u32;
            let coords = HcFusedPostPreRmsNormKernelInput { num_tokens }.coords();
            if num_tokens < SPLIT_FROM {
                assert_eq!(&*coords, &[point[0], 0.0]);
            } else {
                assert_eq!(&*coords, &point);
            }
        }
    }

    #[test]
    fn grid_has_both_sides_of_the_row_switches() {
        let grid = HcFusedPostPreRmsNormSpec::sweep_grid(&config());
        for pair in [[45.0, 46.0], [63.0, 64.0], [127.0, 128.0]] {
            assert!(grid.axes()[0].windows(2).any(|window| window == pair), "{pair:?}");
        }
        assert!(grid.axes()[0].len() * 2 <= 500);
    }
}
