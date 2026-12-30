//! RoPE on the end of every head of one tensor, or its inverse, in one launch: the last `rope_dim` elements of each head turn by the row's
//! position. The call may write more heads than it reads, for a kernel after it that wants a padded query.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::mega_moe::token_points;
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RopeRotateKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: Dim,
    /// Heads of the output tensor; those past `num_heads` stay zero.
    pub output_heads: Dim,
    pub head_dim: Dim,
    pub rope_dim: u32,
    pub inverse: bool,
    #[compute_dtype]
    pub dtype: DType,
    /// Most rows of one call. Bounds the row axis only.
    pub max_rows: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct RopeRotateKernelInput {
    pub num_tokens: u32,
}

pub struct RopeRotateSpec;

impl KernelSpec for RopeRotateSpec {
    type Config = RopeRotateKernelConfig;
    type Input = RopeRotateKernelInput;

    const KIND: KernelKind = "rope_rotate";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.output_heads.get() >= config.num_heads.get(), "output_heads {} are fewer than num_heads {}", config.output_heads.get(), config.num_heads.get());
        anyhow::ensure!((1..=config.head_dim.get()).contains(&config.rope_dim), "rope_dim {} does not fit a head of {}", config.rope_dim, config.head_dim.get());
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![token_points(config.max_rows)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("num_heads", config.num_heads.get())
                .with("output_heads", config.output_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("rope_dim", config.rope_dim)
                .with("inverse", config.inverse)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(RopeRotateKernel, RopeRotateSpec);
