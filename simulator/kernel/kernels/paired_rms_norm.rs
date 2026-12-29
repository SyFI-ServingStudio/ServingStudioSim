//! Two Gemma RMSNorms of different widths over the same rows in one launch: vLLM's `fused_pre_fc_norms_split` Triton op, one program
//! per row.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind, INDEX_32BIT_ELEMENTS};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PairedRmsNormKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub first_hidden_size: Dim,
    pub second_hidden_size: Dim,
    #[compute_dtype]
    pub hidden_dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct PairedRmsNormKernelInput {
    pub num_tokens: u32,
}

pub struct PairedRmsNormSpec;

impl KernelSpec for PairedRmsNormSpec {
    type Config = PairedRmsNormKernelConfig;
    type Input = PairedRmsNormKernelInput;

    const KIND: KernelKind = "paired_rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// The Triton op indexes with 32 signed bits: at 262,144 rows of 10,240 every element past 2^31 came out wrong
    /// (B200), and 131,072 rows were right.
    fn backend_runs(config: &Self::Config, _backend: &'static str, spec: &ArgsPayload) -> bool {
        let widest = config.first_hidden_size.get().max(config.second_hidden_size.get());
        spec.uint("num_tokens") * u64::from(widest) <= INDEX_32BIT_ELEMENTS / 2
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("first_hidden_size", config.first_hidden_size.get())
                .with("second_hidden_size", config.second_hidden_size.get())
                .with("hidden_dtype", config.hidden_dtype.as_str())
        })
    }
}

register_kernel!(PairedRmsNormKernel, PairedRmsNormSpec);
