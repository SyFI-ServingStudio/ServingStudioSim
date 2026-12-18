//! The fused QSA prepare launch of one step (vLLM `models/qwen4_exp/nvidia/
//! ops/qsa_prepare.py`): the sparse indexer's half (RMS-normalize and rotate the
//! indexer queries, push raw keys into each request's ring, pool every completed
//! group of `compress_ratio` keys into the compressed cache) and the main
//! attention's half (Q/K RMSNorm and partial RoPE, gate copy, K/V cache write)
//! in one grid. The main Q comes out in the cache dtype.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct QsaPrepareKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Indexer query heads; the indexer has one key head.
    pub num_heads: Dim,
    pub head_dim: Dim,
    pub compress_ratio: u32,
    pub ring_size: u32,
    pub main_q_heads: Dim,
    pub main_kv_heads: Dim,
    pub main_head_dim: Dim,
    #[compute_dtype]
    pub input_dtype: DType,
    /// Indexer query and compressed-key cache dtype.
    pub cache_dtype: DType,
    /// Main K/V cache dtype; the main query takes it too.
    #[kv_dtype]
    pub kv_dtype: DType,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct QsaPrepareKernelInput {
    pub num_tokens: u32,
}

pub struct QsaPrepareSpec;

impl KernelSpec for QsaPrepareSpec {
    type Config = QsaPrepareKernelConfig;
    type Input = QsaPrepareKernelInput;

    const KIND: KernelKind = "qsa_prepare";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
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
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("compress_ratio", config.compress_ratio)
                .with("ring_size", config.ring_size)
                .with("main_q_heads", config.main_q_heads.get())
                .with("main_kv_heads", config.main_kv_heads.get())
                .with("main_head_dim", config.main_head_dim.get())
                .with("input_dtype", config.input_dtype.as_str())
                .with("cache_dtype", config.cache_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str())
        })
    }
}

register_kernel!(QsaPrepareKernel, QsaPrepareSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerate_emits_the_python_args() {
        let cfg = QsaPrepareKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".into(),
            num_heads: Dim::param("num_heads", 4),
            head_dim: Dim::param("head_dim", 128),
            compress_ratio: 4,
            ring_size: 8,
            main_q_heads: Dim::param("main_q_heads", 24),
            main_kv_heads: Dim::param("main_kv_heads", 2),
            main_head_dim: Dim::param("main_head_dim", 256),
            input_dtype: DType::Bf16,
            cache_dtype: DType::Fp8E4m3,
            kv_dtype: DType::Fp8E4m3,
        };
        let grid = QsaPrepareSpec::sweep_grid(&cfg);
        let specs = QsaPrepareSpec::enumerate(&cfg, &grid, "vllm_triton");
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "backend",
                "cache_dtype",
                "compress_ratio",
                "head_dim",
                "input_dtype",
                "kv_dtype",
                "main_head_dim",
                "main_kv_heads",
                "main_q_heads",
                "num_heads",
                "num_tokens",
                "ring_size"
            ]
        );
    }
}
