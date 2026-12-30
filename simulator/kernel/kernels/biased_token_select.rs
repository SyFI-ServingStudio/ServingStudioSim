//! Logits of one step on their way to a greedy token: add a bias, store them, and pick the largest, each only where the call does it. A
//! vocabulary shard adds its bias and stores; after the all-gather the full width is stored and selected.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::mega_moe::token_points;
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BiasedTokenSelectKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Vocabulary columns of a row.
    pub width: Dim,
    pub has_bias: bool,
    pub returns_argmax: bool,
    #[compute_dtype]
    pub input_dtype: DType,
    pub store_dtype: DType,
    /// Most rows of one call. Bounds the row axis only.
    pub max_rows: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct BiasedTokenSelectKernelInput {
    pub num_rows: u32,
}

pub struct BiasedTokenSelectSpec;

impl KernelSpec for BiasedTokenSelectSpec {
    type Config = BiasedTokenSelectKernelConfig;
    type Input = BiasedTokenSelectKernelInput;

    const KIND: KernelKind = "biased_token_select";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![token_points(config.max_rows)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_rows| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_rows", num_rows as u32)
                .with("width", config.width.get())
                .with("has_bias", config.has_bias)
                .with("returns_argmax", config.returns_argmax)
                .with("input_dtype", config.input_dtype.as_str())
                .with("store_dtype", config.store_dtype.as_str())
        })
    }
}

register_kernel!(BiasedTokenSelectKernel, BiasedTokenSelectSpec);
