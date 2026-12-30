//! SGLang `fused_fp8_qkv_kv_cache` quantizes Q and writes K and V to
//! independent FP8 pools in one launch. Each int64 slot indexes one token,
//! so the kernel sees no page size. Output Q, K and V are E4M3.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FusedFp8QkvKvCacheKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_qo_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct FusedFp8QkvKvCacheKernelInput {
    pub num_tokens: u32,
}

pub struct FusedFp8QkvKvCacheSpec;

impl KernelSpec for FusedFp8QkvKvCacheSpec {
    type Config = FusedFp8QkvKvCacheKernelConfig;
    type Input = FusedFp8QkvKvCacheKernelInput;

    const KIND: KernelKind = "fused_fp8_qkv_kv_cache";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.dtype == DType::Bf16, "expected BF16 Q/K/V input");
        anyhow::ensure!(
            config.num_kv_heads.get() > 0
                && config.num_qo_heads.get() > 0
                && config.head_dim.get() > 0,
            "query and KV head counts and head dimension must be positive"
        );
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let width = f64::from(config.num_qo_heads.get() + 2 * config.num_kv_heads.get())
            * f64::from(config.head_dim.get());
        grid.too_large_to_profile(|cell| cell[0] * (3.0 * width + 8.0))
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
                .with("num_qo_heads", config.num_qo_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(FusedFp8QkvKvCacheKernel, FusedFp8QkvKvCacheSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_prices_query_conversion_and_kv_in_the_same_row() {
        let mut config = FusedFp8QkvKvCacheKernelConfig {
            backends: vec!["sglang"],
            gpu_name: "NVIDIA B200".into(),
            num_qo_heads: 8.into(),
            num_kv_heads: 1.into(),
            head_dim: 128.into(),
            dtype: DType::Bf16,
        };
        let grid = FusedFp8QkvKvCacheSpec::sweep_grid(&config);
        let rows = FusedFp8QkvKvCacheSpec::enumerate(&config, &grid, "sglang");
        assert!(rows.len() <= 500);
        let key = |rows: &[ArgsPayload]| -> serde_json::Value {
            serde_json::to_value(rows[0].fields()).unwrap()
        };
        assert_eq!(
            key(&rows),
            serde_json::json!({
                "backend": "sglang", "num_tokens": 1, "num_qo_heads": 8, "num_kv_heads": 1,
                "head_dim": 128, "dtype": "bf16"
            })
        );
        config.num_qo_heads = 16.into();
        assert_ne!(
            key(&FusedFp8QkvKvCacheSpec::enumerate(&config, &grid, "sglang")),
            key(&rows)
        );
        config.dtype = DType::Fp8E4m3;
        assert!(FusedFp8QkvKvCacheSpec::validate_config(&config).is_err());
    }
}
