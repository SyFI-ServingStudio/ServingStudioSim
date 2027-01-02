//! The last step before sparse MLA over a cache of latent and rotary key side by side, in one
//! launch: RoPE on the query's rotary part and on the key, each token's row written to its cache
//! slot, and the query's two parts written next to each other. It writes only the live heads of
//! the wider query buffer the attention kernel reads.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MlaRopeCacheWriteQueryConcatKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query heads on this GPU.
    pub num_heads: Dim,
    /// Width of the KV latent and of an absorbed query.
    pub latent_dim: Dim,
    /// Width of the rotated part of a query or key.
    pub rope_dim: Dim,
    /// Element type of the queries, the KV rows and the cache.
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MlaRopeCacheWriteQueryConcatKernelInput {
    pub num_tokens: u32,
}

pub struct MlaRopeCacheWriteQueryConcatSpec;

impl KernelSpec for MlaRopeCacheWriteQueryConcatSpec {
    type Config = MlaRopeCacheWriteQueryConcatKernelConfig;
    type Input = MlaRopeCacheWriteQueryConcatKernelInput;

    const KIND: KernelKind = "mla_rope_cache_write_query_concat";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // SGLang `attention/mla_fused_prep.cuh`: `kNopeDim` and `kRopeDim` are compiled in.
        let (latent, rope) = (config.latent_dim.get(), config.rope_dim.get());
        anyhow::ensure!((latent, rope) == (512, 64), "mla_rope_cache_write_query_concat is compiled for latent_dim 512 and rope_dim 64, got {latent} and {rope}");
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Bf16 queries in and out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let heads = f64::from(config.num_heads.get());
        let width = f64::from(config.latent_dim.get() + config.rope_dim.get());
        grid.too_large_to_profile(|cell| cell[0] * heads * width * 4.0)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("num_heads", config.num_heads.get())
                .with("latent_dim", config.latent_dim.get())
                .with("rope_dim", config.rope_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(MlaRopeCacheWriteQueryConcatKernel, MlaRopeCacheWriteQueryConcatSpec);

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches a payload that differs from the Python args, which would miss every row.
    #[test]
    fn payload_matches_the_python_args() {
        let config = MlaRopeCacheWriteQueryConcatKernelConfig {
            backends: vec!["sglang_jit"],
            gpu_name: "NVIDIA B200".into(),
            num_heads: 32.into(),
            latent_dim: 512.into(),
            rope_dim: 64.into(),
            dtype: DType::Bf16,
        };
        let rows = MlaRopeCacheWriteQueryConcatSpec::enumerate(&config, &SweepGrid::new(vec![Axis::values([8])]), "sglang_jit");
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({"backend": "sglang_jit", "num_tokens": 8, "num_heads": 32, "latent_dim": 512, "rope_dim": 64, "dtype": "bf16"})
        );
    }
}
