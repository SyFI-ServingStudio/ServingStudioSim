//! Verification of every request's draft tokens and the draw of its next token: the launches of vLLM's `rejection_sample`, whose times
//! follow the requests, each with the same number of logits rows.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SpeculativeRejectionSampleKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Draft tokens plus the bonus token.
    pub logits_per_request: u32,
    pub vocab_size: Dim,
    #[compute_dtype]
    pub logits_dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct SpeculativeRejectionSampleKernelInput {
    pub num_requests: u32,
}

pub struct SpeculativeRejectionSampleSpec;

impl KernelSpec for SpeculativeRejectionSampleSpec {
    type Config = SpeculativeRejectionSampleKernelConfig;
    type Input = SpeculativeRejectionSampleKernelInput;

    const KIND: KernelKind = "speculative_rejection_sample";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::values([1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_requests| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_requests", num_requests as u32)
                .with("logits_per_request", config.logits_per_request)
                .with("vocab_size", config.vocab_size.get())
                .with("logits_dtype", config.logits_dtype.as_str())
        })
    }
}

register_kernel!(SpeculativeRejectionSampleKernel, SpeculativeRejectionSampleSpec);
