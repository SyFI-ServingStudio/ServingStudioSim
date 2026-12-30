//! One row to every residual stream, or the mean of the streams back to one row: what an mHC model launches where a tensor without streams
//! meets one with them.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::mega_moe::token_points;
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamMapOperation {
    /// Copies one row to every stream.
    Broadcast,
    /// Averages the streams into one row.
    Mean,
}

impl StreamMapOperation {
    fn as_str(self) -> &'static str {
        match self {
            Self::Broadcast => "broadcast",
            Self::Mean => "mean",
        }
    }
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ResidualStreamMapKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub operation: StreamMapOperation,
    pub hidden_size: Dim,
    pub num_streams: u32,
    #[compute_dtype]
    pub dtype: DType,
    /// Most rows of one call. Bounds the row axis only.
    pub max_rows: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct ResidualStreamMapKernelInput {
    pub num_tokens: u32,
}

pub struct ResidualStreamMapSpec;

impl KernelSpec for ResidualStreamMapSpec {
    type Config = ResidualStreamMapKernelConfig;
    type Input = ResidualStreamMapKernelInput;

    const KIND: KernelKind = "residual_stream_map";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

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
                .with("operation", config.operation.as_str())
                .with("hidden_size", config.hidden_size.get())
                .with("num_streams", config.num_streams)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(ResidualStreamMapKernel, ResidualStreamMapSpec);
