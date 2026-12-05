//! Fused all-gather + column-parallel GEMM via PyTorch symmetric memory
//! (`torch.ops.symm_mem.fused_all_gather_matmul`, `return_A=False`).
//!
//! All-gathers `[m / num_gpus, k]` BF16 shards across `num_gpus` TP ranks and
//! multiplies by `[n, k]^T` to produce `[m, n]`. Up to `m <= 2048` PyTorch
//! uses multimem all-gather + single GEMM; above `m > 2048` it overlaps
//! copy-engine all-gather with chunked GEMMs between symmetric-memory barriers.

use crate::common::Fabric;
use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FusedAgGemmKernelConfig {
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
pub struct FusedAgGemmKernelInput {
    pub m: u32,
}

pub struct FusedAgGemmSpec;

impl KernelSpec for FusedAgGemmSpec {
    type Config = FusedAgGemmKernelConfig;
    type Input = FusedAgGemmKernelInput;

    const KIND: KernelKind = "fused_ag_gemm";

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        // 27 points spanning [256..16384]. Brackets the m=2048 -> m=2112 regime
        // transition where torch.ops.symm_mem.fused_all_gather_matmul switches
        // from multimem all-gather + single GEMM to pipelined copy-engine +
        // chunked GEMMs. Every point is a multiple of 64 (divisible by TP 2/4/8/16).
        SweepGrid::new(vec![Axis::chain([
            Axis::values([256, 512, 768, 1024, 1536, 2048, 2112]),
            Axis::arithmetic(2304, 4096, 256),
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
            config.num_gpus >= 2,
            "fused_ag_gemm requires num_gpus >= 2, got {}",
            config.num_gpus
        );
        assert_eq!(config.dtype, DType::Bf16, "fused_ag_gemm supports bf16");
        assert_eq!(
            config.fabric,
            Fabric::Nvlink,
            "fused_ag_gemm requires nvlink fabric"
        );
        grid.expand_1d(|m| {
            let m_u32 = m as u32;
            assert!(
                m_u32 % config.num_gpus == 0,
                "fused_ag_gemm grid point m={m_u32} must be divisible by num_gpus={}",
                config.num_gpus
            );
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("m", m_u32)
                .with("n", config.n.get())
                .with("k", config.k.get())
                .with("dtype", config.dtype.as_str())
                .with("fabric", config.fabric.as_str())
        })
    }
}

register_kernel!(FusedAgGemmKernel, FusedAgGemmSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::kernels::engine::{KernelConfig, KernelSpec};
    use crate::timing::SweepCoords;
    use serde_json::Value;

    fn sample_config() -> FusedAgGemmKernelConfig {
        FusedAgGemmKernelConfig {
            backends: vec!["vllm_symm_mem"],
            gpu_name: "NVIDIA B200".to_string(),
            num_gpus: 8,
            n: Dim::lit(1280),
            k: Dim::lit(8192),
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink,
            full_chunk_rows: None,
        }
    }

    /// Catches drift between Rust ArgsPayload keys and Python `FusedAgGemmArgs`,
    /// and verifies the m=2048 -> m=2112 multimem/pipelined boundary is bracketed.
    #[test]
    fn enumerate_matches_python_schema_and_brackets_multimem_switch() {
        let cfg = sample_config();
        let grid = FusedAgGemmSpec::sweep_grid(&cfg);
        assert_eq!(grid.axes().len(), 1);
        let axis = &grid.axes()[0];
        assert_eq!(axis.len(), 27);
        assert!(axis.windows(2).all(|w| w[0] < w[1]));
        assert!(axis.contains(&2048.0));
        assert!(axis.contains(&2112.0));
        assert_eq!(axis.first(), Some(&256.0));
        assert_eq!(axis.last(), Some(&16384.0));

        let payloads = FusedAgGemmSpec::enumerate(&cfg, &grid, "vllm_symm_mem");
        assert_eq!(payloads.len(), 27);
        let fields = payloads[0].fields();
        assert_eq!(fields.len(), 7);
        assert_eq!(fields.get("backend"), Some(&Value::from("vllm_symm_mem")));
        assert_eq!(fields.get("num_gpus"), Some(&Value::from(8_u32)));
        assert_eq!(fields.get("m"), Some(&Value::from(256_u32)));
        assert_eq!(fields.get("n"), Some(&Value::from(1280_u32)));
        assert_eq!(fields.get("k"), Some(&Value::from(8192_u32)));
        assert_eq!(fields.get("dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("fabric"), Some(&Value::from("nvlink")));
    }

    /// Catches broken Input->coord projection or missing compute_dtype tag.
    #[test]
    fn config_dtype_and_input_coords() {
        let cfg = sample_config();
        assert_eq!(cfg.compute_dtype(), Some(DType::Bf16));
        let input = FusedAgGemmKernelInput { m: 8192 };
        assert_eq!(&*input.coords(), &[8192.0]);
        assert_eq!(FusedAgGemmKernelInput::coord_field_names(), &["m"]);
    }

    /// Catches accepting num_gpus < 2 which symmetric-memory all-gather cannot run.
    #[test]
    #[should_panic(expected = "fused_ag_gemm requires num_gpus >= 2")]
    fn rejects_single_gpu() {
        let mut cfg = sample_config();
        cfg.num_gpus = 1;
        let grid = FusedAgGemmSpec::sweep_grid(&cfg);
        let _ = FusedAgGemmSpec::enumerate(&cfg, &grid, "vllm_symm_mem");
    }
}
