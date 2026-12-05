//! CuTe DSL SM100 fused GEMM + reduce-scatter (`Sm100GemmRsAr`, `all_reduce=False`).
//!
//! Row-parallel BF16 GEMM `[m, k] @ [n, k]^T` fused with NVLink-multicast
//! reduce-scatter across `num_gpus` TP ranks, writing `[cdiv(m, num_gpus), n]`
//! per rank.

use crate::common::Fabric;
use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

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
    /// Additional full-chunk row count beyond the standard 16K sweep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_chunk_rows: Option<u32>,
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

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        // 30 points spanning [128..16384], aligned to the 2-CTA 256-row wave
        // across [1024..4096] and multiples of 128 everywhere (divisible by
        // every supported TP size in {2, 4, 8, 16}).
        SweepGrid::new(vec![Axis::chain([
            Axis::values([128, 256, 384, 512, 768]),
            Axis::arithmetic(1024, 4096, 256),
            Axis::arithmetic(4096, 8192, 512),
            Axis::arithmetic(8192, 16384, 2048),
            Axis::values(config.full_chunk_rows.filter(|&rows| rows > 16384)),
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
        assert!(
            matches!(config.num_gpus, 2 | 4 | 8 | 16),
            "cute_gemm_rs requires num_gpus in {{2, 4, 8, 16}}, got {}",
            config.num_gpus
        );
        assert_eq!(
            config.dtype,
            DType::Bf16,
            "cute_gemm_rs currently supports bf16"
        );
        assert_eq!(
            config.fabric,
            Fabric::Nvlink,
            "cute_gemm_rs requires nvlink fabric"
        );
        assert!(
            config.n.get() >= 128 && config.n.get() % 128 == 0,
            "cute_gemm_rs requires n % 128 == 0, got {}",
            config.n.get()
        );
        assert!(
            config.k.get() >= 64 && config.k.get() % 64 == 0,
            "cute_gemm_rs requires k % 64 == 0, got {}",
            config.k.get()
        );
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
    use crate::timing::kernels::engine::{KernelConfig, KernelSpec};
    use crate::timing::SweepCoords;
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
            full_chunk_rows: None,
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
    #[should_panic(expected = "cute_gemm_rs requires num_gpus")]
    fn rejects_invalid_tp_size() {
        let mut cfg = sample_config();
        cfg.num_gpus = 3;
        let grid = CuteGemmRsSpec::sweep_grid(&cfg);
        let _ = CuteGemmRsSpec::enumerate(&cfg, &grid, "vllm_cutedsl");
    }
}
