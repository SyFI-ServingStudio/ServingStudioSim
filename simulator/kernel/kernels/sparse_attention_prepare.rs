//! Everything a sparse-attention layer does between its projection and its
//! token selection, in one launch: for the attention, RMSNorm and RoPE of Q and
//! K, the gate copied out, and K and V written to the paged cache; for the
//! indexer, its queries normalized and rotated, the raw keys kept in each
//! request's ring, and every completed group of `compress_ratio` keys pooled
//! into the compressed cache.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SparseAttentionPrepareKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_q_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    /// Indexer query heads; the indexer has one key head.
    pub index_heads: Dim,
    pub index_head_dim: Dim,
    pub compress_ratio: u32,
    pub ring_size: u32,
    #[compute_dtype]
    pub input_dtype: DType,
    /// The attention's cache, which its queries share.
    #[kv_dtype]
    pub kv_dtype: DType,
    /// The compressed-key cache, which the indexer's queries share.
    pub index_dtype: DType,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct SparseAttentionPrepareKernelInput {
    pub num_tokens: u32,
}

pub struct SparseAttentionPrepareSpec;

impl KernelSpec for SparseAttentionPrepareSpec {
    type Config = SparseAttentionPrepareKernelConfig;
    type Input = SparseAttentionPrepareKernelInput;

    const KIND: KernelKind = "sparse_attention_prepare";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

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
                .with("num_q_heads", config.num_q_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("index_heads", config.index_heads.get())
                .with("index_head_dim", config.index_head_dim.get())
                .with("compress_ratio", config.compress_ratio)
                .with("ring_size", config.ring_size)
                .with("input_dtype", config.input_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str())
                .with("index_dtype", config.index_dtype.as_str())
        })
    }
}

register_kernel!(SparseAttentionPrepareKernel, SparseAttentionPrepareSpec);

#[cfg(test)]
mod tests {
    use super::*;

    /// The payload must carry exactly the Python args, or every lookup misses.
    #[test]
    fn enumerate_emits_the_python_args() {
        let cfg = SparseAttentionPrepareKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".into(),
            num_q_heads: Dim::param("num_q_heads", 24),
            num_kv_heads: Dim::param("num_kv_heads", 2),
            head_dim: Dim::param("head_dim", 256),
            index_heads: Dim::param("index_heads", 4),
            index_head_dim: Dim::param("index_head_dim", 128),
            compress_ratio: 4,
            ring_size: 8,
            input_dtype: DType::Bf16,
            kv_dtype: DType::Fp8E4m3,
            index_dtype: DType::Fp8E4m3,
        };
        let grid = SparseAttentionPrepareSpec::sweep_grid(&cfg);
        let specs = SparseAttentionPrepareSpec::enumerate(&cfg, &grid, "vllm_triton");
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "backend",
                "compress_ratio",
                "head_dim",
                "index_dtype",
                "index_head_dim",
                "index_heads",
                "input_dtype",
                "kv_dtype",
                "num_kv_heads",
                "num_q_heads",
                "num_tokens",
                "ring_size"
            ]
        );
    }
}
