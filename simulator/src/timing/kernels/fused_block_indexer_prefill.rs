//! Select blocks for one request's causal tail. Rows share a paged MXFP4 cache.
//! Context is the inclusive original-token length at the last query row.

use super::mqa_logits_prefill_chunk::{context_points, tail_infeasible, CHUNK_QUERY_POINTS};
use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::{CacheKind, Extrapolation};
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FusedBlockIndexerPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: u32,
    pub head_dim: u32,
    pub compress_ratio: u32,
    pub block_size: u32,
    pub page_size: u32,
    pub top_k: u32,
    #[compute_dtype]
    pub dtype: DType,
    pub max_context_len: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct FusedBlockIndexerPrefillKernelInput {
    pub num_queries: u32,
    pub context_len: u32,
}

pub struct FusedBlockIndexerPrefillSpec;

impl KernelSpec for FusedBlockIndexerPrefillSpec {
    type Config = FusedBlockIndexerPrefillKernelConfig;
    type Input = FusedBlockIndexerPrefillKernelInput;
    const KIND: KernelKind = "fused_block_indexer_prefill";

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        // Include both sides of enumeration and the deployment's normal prefill span.
        let mut contexts = context_points(c.max_context_len);
        contexts.extend([1.0, 2048.0, 2049.0]);
        contexts.sort_by(f64::total_cmp);
        contexts.dedup();
        SweepGrid::new(vec![Axis::values(CHUNK_QUERY_POINTS), contexts])
    }

    fn infeasible_mask(_: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        tail_infeasible(grid)
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn validate_config(c: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(
            (c.num_heads, c.head_dim, c.compress_ratio, c.block_size, c.page_size, c.top_k)
                == (16, 128, 4, 16, 64, 128)
                && c.dtype == DType::Mxfp4E2m1
                && (1..=1_048_576).contains(&c.max_context_len),
            "fused block selection requires 16x128 MXFP4, 4:1 pooling, 64-key pages, 16-token blocks, top-128, 65536 blocks"
        );
        Ok(())
    }

    fn enumerate(c: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_queries, context_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_queries", num_queries as u32)
                .with("context_len", context_len as u32)
                .with("num_heads", c.num_heads)
                .with("head_dim", c.head_dim)
                .with("compress_ratio", c.compress_ratio)
                .with("block_size", c.block_size)
                .with("page_size", c.page_size)
                .with("top_k", c.top_k)
                .with("dtype", c.dtype.as_str())
        })
    }
}

register_kernel!(FusedBlockIndexerPrefillKernel, FusedBlockIndexerPrefillSpec);
