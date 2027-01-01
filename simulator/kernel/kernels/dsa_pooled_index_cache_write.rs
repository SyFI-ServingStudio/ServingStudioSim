//! Prefill write of pooled DSA index keys: one program per whole pool of the step's chunks.
//!
//! The decode step, which also keeps each request's latest raw keys in a ring, is
//! [`dsa_pooled_index_cache_update`](super::dsa_pooled_index_cache_update).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaPooledIndexCacheWriteKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Tokens compressed into one cached index key.
    pub pool_size: u32,
    pub index_dim: Dim,
    /// Pooled keys per index-cache page.
    pub block_size: u32,
    #[compute_dtype]
    pub input_dtype: DType,
    #[kv_dtype]
    pub cache_dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct DsaPooledIndexCacheWriteKernelInput {
    /// Pools written, over all requests of the step.
    pub num_pools: u32,
}

pub struct DsaPooledIndexCacheWriteSpec;

impl KernelSpec for DsaPooledIndexCacheWriteSpec {
    type Config = DsaPooledIndexCacheWriteKernelConfig;
    type Input = DsaPooledIndexCacheWriteKernelInput;

    const KIND: KernelKind = "dsa_pooled_index_cache_write";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // One program per pool: 148, 296 and 592 are whole waves of B200's SMs.
        SweepGrid::new(vec![Axis::values([
            1, 2, 4, 8, 16, 32, 64, 96, 128, 148, 192, 256, 296, 384, 512, 592, 768, 1024, 1536,
            2048, 3072, 4096, 6144, 8192, 16384,
        ])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_pools| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_pools", num_pools as u32)
                .with("pool_size", config.pool_size)
                .with("index_dim", config.index_dim.get())
                .with("block_size", config.block_size)
                .with("input_dtype", config.input_dtype.as_str())
                .with("cache_dtype", config.cache_dtype.as_str())
        })
    }
}

register_kernel!(DsaPooledIndexCacheWriteKernel, DsaPooledIndexCacheWriteSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerate_emits_the_python_args() {
        let cfg = DsaPooledIndexCacheWriteKernelConfig {
            backends: vec!["sglang_triton"],
            gpu_name: "NVIDIA B200".into(),
            pool_size: 4,
            index_dim: Dim::param("index_dim", 128),
            block_size: 16,
            input_dtype: DType::Bf16,
            cache_dtype: DType::Fp8E4m3,
        };
        let grid = DsaPooledIndexCacheWriteSpec::sweep_grid(&cfg);
        let specs = DsaPooledIndexCacheWriteSpec::enumerate(&cfg, &grid, "sglang_triton");
        assert_eq!(specs.len(), 25);
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            ["backend", "block_size", "cache_dtype", "index_dim", "input_dtype", "num_pools", "pool_size"]
        );
    }
}
