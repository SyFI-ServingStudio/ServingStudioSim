//! Sparse GQA over the rows of prefill chunks: every row attends the blocks of
//! `block_size` tokens an indexer selected for it, and `group_size` neighbouring
//! rows share one tile over the union of their blocks. One public call: the
//! partial tail blocks zeroed, the attention, the sigmoid output gate.
//!
//! The physical coordinates are `(num_rows, context_len)`, `context_len` being
//! the tokens the last row of a request sees. Rows past `context_len` belong to
//! further requests of that length, so the grid has no infeasible corner.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BlockSparseGqaPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_q_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    /// Blocks selected per row, and the tokens of each.
    pub block_topk: u32,
    pub block_size: u32,
    pub group_size: u32,
    #[compute_dtype]
    pub q_dtype: DType,
    #[kv_dtype]
    pub kv_dtype: DType,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct BlockSparseGqaPrefillKernelInput {
    pub num_rows: u32,
    pub context_len: u32,
}

const ROWS_AXIS: [u32; 12] = [1, 8, 32, 128, 256, 512, 1024, 1536, 2048, 4096, 6144, 8192];
const CONTEXT_AXIS: [u32; 9] = [1, 64, 512, 1024, 2048, 4096, 8192, 32768, 131072];

pub struct BlockSparseGqaPrefillSpec;

impl KernelSpec for BlockSparseGqaPrefillSpec {
    type Config = BlockSparseGqaPrefillKernelConfig;
    type Input = BlockSparseGqaPrefillKernelInput;

    const KIND: KernelKind = "block_sparse_gqa_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::values(ROWS_AXIS), Axis::values(CONTEXT_AXIS)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_rows, context_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_rows", num_rows as u32)
                .with("context_len", context_len as u32)
                .with("num_q_heads", config.num_q_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("block_topk", config.block_topk)
                .with("block_size", config.block_size)
                .with("group_size", config.group_size)
                .with("q_dtype", config.q_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str())
        })
    }
}

register_kernel!(BlockSparseGqaPrefillKernel, BlockSparseGqaPrefillSpec);

#[cfg(test)]
mod tests {
    use super::*;

    /// The payload must carry exactly the Python args, or every lookup misses.
    #[test]
    fn enumerate_emits_the_python_args() {
        let cfg = BlockSparseGqaPrefillKernelConfig {
            backends: vec!["flashinfer_prims_ts"],
            gpu_name: "NVIDIA B200".into(),
            num_q_heads: Dim::param("num_q_heads", 24),
            num_kv_heads: Dim::param("num_kv_heads", 2),
            head_dim: Dim::param("head_dim", 256),
            block_topk: 512,
            block_size: 4,
            group_size: 8,
            q_dtype: DType::Fp8E4m3,
            kv_dtype: DType::Fp8E4m3,
        };
        let grid = BlockSparseGqaPrefillSpec::sweep_grid(&cfg);
        let specs = BlockSparseGqaPrefillSpec::enumerate(&cfg, &grid, "flashinfer_prims_ts");
        assert_eq!(specs.len(), ROWS_AXIS.len() * CONTEXT_AXIS.len());
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "backend",
                "block_size",
                "block_topk",
                "context_len",
                "group_size",
                "head_dim",
                "kv_dtype",
                "num_kv_heads",
                "num_q_heads",
                "num_rows",
                "q_dtype"
            ]
        );
    }
}
