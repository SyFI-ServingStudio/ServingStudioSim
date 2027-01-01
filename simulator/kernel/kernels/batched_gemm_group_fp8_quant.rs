//! Batched GEMM whose bf16 result is quantized to FP8 with one power-of-two
//! scale per 128 elements, in one launch: MLA's `W_UV` with the input
//! quantization of an FP8 output projection in its epilogue.
//!
//! Beside `batched_gemm_static_fp8_quant`: that kind quantizes under one static
//! scale, this one writes a scale per group and token.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BatchedGemmGroupFp8QuantKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Attention heads on this GPU, each with its own weight.
    pub num_batches: Dim,
    /// Output features per head.
    pub n: Dim,
    /// Input features per head.
    pub k: Dim,
    /// Element type of both inputs; the output is always FP8 E4M3.
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct BatchedGemmGroupFp8QuantKernelInput {
    /// Token rows per head.
    pub m: u32,
}

pub struct BatchedGemmGroupFp8QuantSpec;

impl KernelSpec for BatchedGemmGroupFp8QuantSpec {
    type Config = BatchedGemmGroupFp8QuantKernelConfig;
    type Input = BatchedGemmGroupFp8QuantKernelInput;

    const KIND: KernelKind = "batched_gemm_group_fp8_quant";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // vLLM `uv_quant.py`: RANK, V_DIM and `supported`; its scale words pack four 128-element groups, two heads.
        let (heads, n, k) = (config.num_batches.get(), config.n.get(), config.k.get());
        anyhow::ensure!((n, k) == (256, 512), "batched_gemm_group_fp8_quant computes n 256 from k 512, not n {n} from k {k}");
        anyhow::ensure!(heads > 0 && heads % 2 == 0, "batched_gemm_group_fp8_quant needs an even head count, got {heads}");
        anyhow::ensure!(config.dtype == DType::Bf16, "batched_gemm_group_fp8_quant takes bf16 inputs, not {}", config.dtype.as_str());
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Activation in and FP8 product out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| {
            cell[0] * f64::from(config.num_batches.get() * (config.k.get() * config.dtype.size_bytes() + config.n.get()))
        })
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|m| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_batches", config.num_batches.get())
                .with("m", m as u32)
                .with("n", config.n.get())
                .with("k", config.k.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(BatchedGemmGroupFp8QuantKernel, BatchedGemmGroupFp8QuantSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(num_batches: u32, n: u32, k: u32, dtype: DType) -> BatchedGemmGroupFp8QuantKernelConfig {
        BatchedGemmGroupFp8QuantKernelConfig { backends: vec!["vllm_cutedsl"], gpu_name: "NVIDIA B200".into(), num_batches: num_batches.into(), n: n.into(), k: k.into(), dtype }
    }

    /// Catches a payload that differs from the Python args, which would miss every row.
    #[test]
    fn payload_matches_the_python_args() {
        let rows = BatchedGemmGroupFp8QuantSpec::enumerate(&config(64, 256, 512, DType::Bf16), &SweepGrid::new(vec![Axis::values([4])]), "vllm_cutedsl");
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({"backend": "vllm_cutedsl", "num_batches": 64, "m": 4, "n": 256, "k": 512, "dtype": "bf16"})
        );
    }

    #[test]
    fn shapes_the_kernel_does_not_compile_are_errors() {
        let valid = |config| BatchedGemmGroupFp8QuantSpec::validate_config(&config).is_ok();
        assert!(valid(config(64, 256, 512, DType::Bf16)));
        assert!(!valid(config(63, 256, 512, DType::Bf16)));
        assert!(!valid(config(64, 192, 512, DType::Bf16)));
        assert!(!valid(config(64, 256, 512, DType::Fp16)));
    }
}
