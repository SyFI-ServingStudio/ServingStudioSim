//! DeepInfer's candidate block scores (`tilelang_ops/candidate_blocks.py`
//! `candidate_block_max`: a task-list launch and the block-max launch).
//!
//! On the candidate source layer each row's dense bf16 logits are reduced to
//! one score per `block_size` keys before DeepSelect keeps the top blocks.
//! Coordinates as [`mqa_logits_prefill_chunk`](super::mqa_logits_prefill_chunk):
//! the chunk's rows and the context they are a tail of.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::mqa_logits_prefill_chunk::{
    context_points, tail_infeasible, CHUNK_QUERY_POINTS,
};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CandidateBlockMaxKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub compress_ratio: u32,
    pub block_size: u32,
    #[compute_dtype]
    pub dtype: DType,
    /// Longest context the deployment runs. Bounds the context axis only.
    pub max_context_len: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct CandidateBlockMaxKernelInput {
    pub num_queries: u32,
    pub context_len: u32,
}

pub struct CandidateBlockMaxSpec;

impl KernelSpec for CandidateBlockMaxSpec {
    type Config = CandidateBlockMaxKernelConfig;
    type Input = CandidateBlockMaxKernelInput;

    const KIND: KernelKind = "candidate_block_max";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::values(CHUNK_QUERY_POINTS),
            context_points(config.max_context_len),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        // A streaming pass over rows x window.
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        tail_infeasible(grid)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // 8 / 16: DeepInfer's wrapper; 4: the same TileLang kernel (a 4:1
        // compressed index scored per 16-token block).
        anyhow::ensure!(
            matches!(config.block_size, 4 | 8 | 16),
            "block_size must be 4, 8 or 16"
        );
        Ok(())
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_queries, context_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_queries", num_queries as u32)
                .with("context_len", context_len as u32)
                .with("compress_ratio", config.compress_ratio)
                .with("block_size", config.block_size)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(CandidateBlockMaxKernel, CandidateBlockMaxSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerate_emits_every_python_arg() {
        let config = CandidateBlockMaxKernelConfig {
            backends: vec!["tilelang"],
            gpu_name: "NVIDIA B200".to_string(),
            compress_ratio: 1,
            block_size: 8,
            dtype: DType::Bf16,
            max_context_len: 131072,
        };
        let grid = SweepGrid::new(vec![Axis::values([140]), Axis::values([131072])]);
        let payloads = CandidateBlockMaxSpec::enumerate(&config, &grid, "tilelang");
        let mut names: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "backend",
                "block_size",
                "compress_ratio",
                "context_len",
                "dtype",
                "num_queries"
            ]
        );
    }

    /// Catches a 4:1-compressed index scored per 16-token block (4 keys per
    /// block) being refused, or a block size no runner times being accepted.
    #[test]
    fn validate_config_takes_the_profiled_block_sizes() {
        let mut config = CandidateBlockMaxKernelConfig {
            backends: vec!["tilelang"],
            gpu_name: "NVIDIA B300".to_string(),
            compress_ratio: 4,
            block_size: 4,
            dtype: DType::Bf16,
            max_context_len: 1048576,
        };
        assert!(CandidateBlockMaxSpec::validate_config(&config).is_ok());
        config.block_size = 32;
        assert!(CandidateBlockMaxSpec::validate_config(&config).is_err());
    }
}
