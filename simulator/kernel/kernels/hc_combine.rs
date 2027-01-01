//! Standalone hyper-connection combine, a block's gated add into every stream: vLLM's
//! `hc_combine` and SGLang's `fused_hy4_ihc_post` Triton ops.
//!
//! `hc_combine_norm` shares the config and the grid.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::mhc_pre_rms_norm::{infeasible_mask, MhcRmsNormKernelInput};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HcCombineKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    /// The block's output is still a sum to be made: the launch also reads a second
    /// output and one gate logit per token, and adds `sigmoid(gate) * second`.
    pub gated_addend: bool,
    #[compute_dtype]
    pub hidden_dtype: DType,
}

/// `hc_combine_norm` compiles for fewer warps after 64 and after 128 rows; both
/// sides of each switch are measured.
pub(crate) fn sweep_grid() -> SweepGrid {
    SweepGrid::new(vec![Axis::chain([
        Axis::pow2(0, 6),
        Axis::values([65, 128, 129]),
        Axis::token_axis(),
    ])])
}

pub(crate) fn enumerate(
    config: &HcCombineKernelConfig,
    grid: &SweepGrid,
    backend: &'static str,
) -> Vec<ArgsPayload> {
    grid.expand_1d(|num_tokens| {
        ArgsPayload::new()
            .with("backend", backend)
            .with("num_tokens", num_tokens as u32)
            .with("hidden_size", config.hidden_size.get())
            .with("hc_mult", config.hc_mult)
            .with("gated_addend", config.gated_addend)
            .with("hidden_dtype", config.hidden_dtype.as_str())
    })
}

pub struct HcCombineSpec;

impl KernelSpec for HcCombineSpec {
    type Config = HcCombineKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "hc_combine";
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

register_kernel!(HcCombineKernel, HcCombineSpec);
