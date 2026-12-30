//! mHC pre block with fused RMSNorm.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MhcRmsNormKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    #[compute_dtype]
    pub hidden_dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MhcRmsNormKernelInput {
    pub num_tokens: u32,
}

pub(crate) fn sweep_grid() -> SweepGrid {
    SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
}

/// Cells too large to profile. The streams and one plain row, read or written,
/// bound every launch of the family: a pre reads the `hc_mult` streams and
/// writes a row, a post the reverse, and a fused post + pre does both.
pub(crate) fn infeasible_mask(
    hidden_size: &Dim,
    hc_mult: u32,
    dtype: DType,
    grid: &SweepGrid,
) -> Vec<bool> {
    let row = hidden_size.get() * dtype.size_bytes();
    grid.too_large_to_profile(|cell| cell[0] * f64::from(2 * (hc_mult + 1) * row))
}

pub(crate) fn enumerate(
    config: &MhcRmsNormKernelConfig,
    grid: &SweepGrid,
    backend: &'static str,
) -> Vec<ArgsPayload> {
    grid.expand_1d(|num_tokens| {
        ArgsPayload::new()
            .with("backend", backend)
            .with("num_tokens", num_tokens as u32)
            .with("hidden_size", config.hidden_size.get())
            .with("hc_mult", config.hc_mult)
            .with("hidden_dtype", config.hidden_dtype.as_str())
    })
}

pub struct MhcPreRmsNormSpec;

impl KernelSpec for MhcPreRmsNormSpec {
    type Config = MhcRmsNormKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "mhc_pre_rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        sweep_grid()
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        infeasible_mask(&config.hidden_size, config.hc_mult, config.hidden_dtype, grid)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        enumerate(config, grid, backend)
    }
}

register_kernel!(MhcPreRmsNormKernel, MhcPreRmsNormSpec);

#[cfg(test)]
mod tests {
    use super::{MhcPreRmsNormSpec, MhcRmsNormKernelConfig};
    use crate::bridge::DType;
    use crate::kernels::engine::KernelSpec;

    #[test]
    fn sweep_covers_small_and_large_public_dispatch_paths() {
        let config = MhcRmsNormKernelConfig {
            backends: vec!["vllm_tilelang"],
            gpu_name: "NVIDIA H200".to_string(),
            hidden_size: 7168.into(),
            hc_mult: 4,
            hidden_dtype: DType::Bf16,
        };
        let payloads = MhcPreRmsNormSpec::enumerate(
            &config,
            &MhcPreRmsNormSpec::sweep_grid(&config),
            "vllm_tilelang",
        );
        for num_tokens in [8, 128] {
            assert!(payloads
                .iter()
                .any(|payload| payload.fields()["num_tokens"] == num_tokens));
        }
    }
}
