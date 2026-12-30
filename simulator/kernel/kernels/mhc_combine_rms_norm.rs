//! The mHC combine and the RMSNorm of the next sub-layer's input, `RMSNorm(Σₖ preₖ · streamₖ)`, with pre mixes computed earlier: what runs
//! where no post fuses with it.
//!
//! The query is the call's token count. `max_tokens_per_rank` only bounds the token axis.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::mega_moe::token_points;
use crate::kernels::mhc_pre_rms_norm::MhcRmsNormKernelInput;
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig};

/// The config of the combines that read finished pre mixes.
#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MhcCombineRmsNormKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    #[compute_dtype]
    pub hidden_dtype: DType,
    /// Largest token count of one call. Bounds the token axis only.
    pub max_tokens_per_rank: u32,
}

impl MhcCombineRmsNormKernelConfig {
    pub(crate) fn sweep_grid(&self) -> SweepGrid {
        SweepGrid::new(vec![token_points(self.max_tokens_per_rank)])
    }

    pub(crate) fn enumerate(&self, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("hidden_size", self.hidden_size.get())
                .with("hc_mult", self.hc_mult)
                .with("hidden_dtype", self.hidden_dtype.as_str())
        })
    }
}

pub struct MhcCombineRmsNormSpec;

impl KernelSpec for MhcCombineRmsNormSpec {
    type Config = MhcCombineRmsNormKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "mhc_combine_rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        config.sweep_grid()
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        config.enumerate(grid, backend)
    }
}

register_kernel!(MhcCombineRmsNormKernel, MhcCombineRmsNormSpec);
