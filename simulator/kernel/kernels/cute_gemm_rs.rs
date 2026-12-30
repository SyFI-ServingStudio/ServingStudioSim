//! CuTe DSL SM100 fused GEMM + reduce-scatter (`Sm100GemmRsAr`, `all_reduce=False`).
//!
//! Row-parallel BF16 GEMM `[m, k] @ [n, k]^T` fused with NVLink-multicast
//! reduce-scatter across `num_gpus` TP ranks, writing `[cdiv(m, num_gpus), n]`
//! per rank.

use common::Fabric;
use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CuteGemmRsKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    pub n: Dim,
    pub k: Dim,
    #[compute_dtype]
    pub dtype: DType,
    pub fabric: Fabric,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct CuteGemmRsKernelInput {
    pub m: u32,
}

pub struct CuteGemmRsSpec;

impl KernelSpec for CuteGemmRsSpec {
    type Config = CuteGemmRsKernelConfig;
    type Input = CuteGemmRsKernelInput;

    const KIND: KernelKind = "cute_gemm_rs";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // Every rank gets an equal share of the 128-row tile, up to 16 ranks (runner `cute_gemm_rs.py`, `SUPPORTED_TP_SIZES`).
        anyhow::ensure!(matches!(config.num_gpus, 2 | 4 | 8 | 16), "cute_gemm_rs requires num_gpus in {{2, 4, 8, 16}}, got {}", config.num_gpus);
        // Not a kernel limit: `Sm100GemmRsAr` also takes mxfp8.
        anyhow::ensure!(config.dtype == DType::Bf16, "cute_gemm_rs is measured for bf16 only, not {}", config.dtype.as_str());
        anyhow::ensure!(config.fabric == Fabric::Nvlink, "cute_gemm_rs requires nvlink fabric: it reduces over NVLink multicast");
        // `Sm100GemmRsAr` tiles n by BN = 128 and bf16 k by BK = 64 (vLLM `kernels/linear/cute_dsl/gemm_rs_ar.py`).
        anyhow::ensure!(config.n.get() >= 128 && config.n.get() % 128 == 0, "cute_gemm_rs requires n % 128 == 0, got {}", config.n.get());
        anyhow::ensure!(config.k.get() >= 64 && config.k.get() % 64 == 0, "cute_gemm_rs requires k % 64 == 0, got {}", config.k.get());
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 30 points spanning [128..16384], aligned to the 2-CTA 256-row wave
        // across [1024..4096] and multiples of 128 everywhere (divisible by
        // every supported TP size in {2, 4, 8, 16}).
        SweepGrid::new(vec![Axis::chain([
            Axis::values([128, 256, 384, 512, 768]),
            Axis::arithmetic(1024, 4096, 256),
            Axis::arithmetic(4096, 8192, 512),
            Axis::arithmetic(8192, 16384, 2048),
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
        grid.expand_1d(|m| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("m", m as u32)
                .with("n", config.n.get())
                .with("k", config.k.get())
                .with("dtype", config.dtype.as_str())
                .with("fabric", config.fabric.as_str())
        })
    }
}

register_kernel!(CuteGemmRsKernel, CuteGemmRsSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::SweepCoords;
    use serde_json::Value;

    fn sample_config() -> CuteGemmRsKernelConfig {
        CuteGemmRsKernelConfig {
            backends: vec!["vllm_cutedsl"],
            gpu_name: "NVIDIA B200".to_string(),
            num_gpus: 8,
            n: Dim::lit(8192),
            k: Dim::lit(1024),
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink,
        }
    }

    /// Catches drift between Rust ArgsPayload keys and Python `CuteGemmRsArgs`.
    #[test]
    fn enumerate_matches_python_schema() {
        let cfg = sample_config();
        let grid = CuteGemmRsSpec::sweep_grid(&cfg);
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 30);
        assert!(grid.axes()[0].windows(2).all(|w| w[0] < w[1]));
        assert_eq!(grid.axes()[0].first(), Some(&128.0));
        assert_eq!(grid.axes()[0].last(), Some(&16384.0));

        let payloads = CuteGemmRsSpec::enumerate(&cfg, &grid, "vllm_cutedsl");
        assert_eq!(payloads.len(), 30);
        let fields = payloads[0].fields();
        assert_eq!(fields.len(), 7);
        assert_eq!(fields.get("backend"), Some(&Value::from("vllm_cutedsl")));
        assert_eq!(fields.get("num_gpus"), Some(&Value::from(8_u32)));
        assert_eq!(fields.get("m"), Some(&Value::from(128_u32)));
        assert_eq!(fields.get("n"), Some(&Value::from(8192_u32)));
        assert_eq!(fields.get("k"), Some(&Value::from(1024_u32)));
        assert_eq!(fields.get("dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("fabric"), Some(&Value::from("nvlink")));
    }

    /// Catches broken Input->coord projection or missing compute_dtype tag.
    #[test]
    fn config_dtype_and_input_coords() {
        let cfg = sample_config();
        assert_eq!(cfg.compute_dtype(), Some(DType::Bf16));
        let input = CuteGemmRsKernelInput { m: 8192 };
        assert_eq!(&*input.coords(), &[8192.0]);
        assert_eq!(CuteGemmRsKernelInput::coord_field_names(), &["m"]);
    }

    /// Catches accepting an invalid TP size that `Sm100GemmRsAr` rejects at runtime.
    #[test]
    fn rejects_invalid_tp_size() {
        let mut cfg = sample_config();
        cfg.num_gpus = 3;
        let error = CuteGemmRsSpec::validate_config(&cfg).unwrap_err();
        assert!(error.to_string().contains("cute_gemm_rs requires num_gpus"), "{error}");
    }
}
