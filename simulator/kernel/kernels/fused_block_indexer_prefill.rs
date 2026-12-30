//! Select blocks for one request's causal tail. Rows share a paged NVFP4 cache.
//! Context is the inclusive original-token length at the last query row.

use super::mqa_logits_prefill_chunk::{context_points, tail_infeasible, CHUNK_QUERY_POINTS};
use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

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
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        let short = super::fused_block_indexer_decode::longest_enumerated_context(c.block_size, c.top_k);
        let mut contexts = context_points(c.max_context_len);
        contexts.extend([1, short, short + 1].map(f64::from));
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
        super::fused_block_indexer_decode::validate_key(
            c.dtype,
            c.page_size,
            c.num_heads,
            c.head_dim,
            c.compress_ratio,
            c.block_size,
            c.top_k,
            c.max_context_len,
        )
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_is_a_causal_tail_and_matches_python_fields() {
        let c = FusedBlockIndexerPrefillKernelConfig {
            backends: vec!["persistent_tiles"],
            gpu_name: "NVIDIA B200".into(),
            num_heads: 16,
            head_dim: 128,
            compress_ratio: 4,
            block_size: 16,
            page_size: 32,
            top_k: 128,
            dtype: DType::Nvfp4E2m1,
            max_context_len: 131072,
        };
        assert!(FusedBlockIndexerPrefillSpec::validate_config(&c).is_ok());
        let grid = FusedBlockIndexerPrefillSpec::sweep_grid(&c);
        let specs = FusedBlockIndexerPrefillSpec::enumerate(&c, &grid, "persistent_tiles");
        let mask = FusedBlockIndexerPrefillSpec::infeasible_mask(&c, &grid);
        // A causal tail never has more query rows than context tokens.
        for (spec, &drop) in specs.iter().zip(&mask) {
            let f = spec.fields();
            let (q, ctx) = (
                f["num_queries"].as_u64().unwrap(),
                f["context_len"].as_u64().unwrap(),
            );
            assert_eq!(drop, q > ctx, "{q} rows at context {ctx}");
        }
        assert!(mask.iter().filter(|&&d| !d).count() <= 500);
        assert_eq!(
            specs[0]
                .fields()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [
                "backend",
                "block_size",
                "compress_ratio",
                "context_len",
                "dtype",
                "head_dim",
                "num_heads",
                "num_queries",
                "page_size",
                "top_k"
            ]
        );
    }
}
