//! GEMM (BF16 or FP32 inputs) whose production callable materializes an FP32 output.
//!
//! Backends: `torch_cublas` is `torch.mm(..., out_dtype=fp32)` alone;
//! `sglang_router_auto`, `vllm_ll_bf16_auto` and `vllm_gate_linear` time a
//! framework's whole router dispatch, which switches kernels with `m` inside
//! one call.
//!
//! vLLM's `GateLinear` runs the cute-DSL `ll_bf16_gemm` for m <= 16 and
//! `torch.mm(..., out_dtype=fp32)` above it: `vllm_gate_linear`. The alignment
//! fork's `_linear_with_fp32_out` switches at m > 64: `vllm_ll_bf16_auto`.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GemmFp32OutputKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub n: Dim,
    pub k: Dim,
    #[compute_dtype]
    pub input_dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct GemmFp32OutputKernelInput {
    pub m: u32,
}

pub struct GemmFp32OutputSpec;

/// The alignment fork's `_linear_with_fp32_out` dispatch (`moe.py`): cute-DSL
/// `ll_bf16` at m <= 64, cuBLAS `torch.mm(out_dtype=fp32)` above.
const VLLM_LL_BF16_AUTO: &str = "vllm_ll_bf16_auto";

/// vLLM's `GateLinear`: cute-DSL `ll_bf16` at m <= 16, cuBLAS above.
const VLLM_GATE_LINEAR: &str = "vllm_gate_linear";

/// `m` points added for `vllm_ll_bf16_auto`. The call switches kernels at
/// three points: m = 1 runs a separate `ll_bf16` instance that prefetches
/// weights under PDL (`ll_bf16_gemm_c1_pdl_kernel`); `ll_bf16` runs dot-product
/// at m <= 4 and split-K at m >= 5 (for k >= 2048); and `ll_bf16` (m <= 64)
/// gives way to cuBLAS (m >= 65). Both sides of each switch are measured so
/// linear interpolation never spans one. The dot-product kernel is compiled per
/// m (m is a constexpr, block size tuned per m), so m = 3 completes 1..=4. Every
/// CUDA-graph capture size up to 128 (multiples of 8), where decode batches are
/// padded to, is a measured point.
fn ll_bf16_m_points() -> Vec<f64> {
    Axis::chain([Axis::values([3, 5, 65]), Axis::arithmetic(8, 128, 8)])
}

impl KernelSpec for GemmFp32OutputSpec {
    type Config = GemmFp32OutputKernelConfig;
    type Input = GemmFp32OutputKernelInput;

    const KIND: KernelKind = "gemm_fp32_output";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        let mut m = Axis::chain([Axis::pow2(0, 4), Axis::token_axis()]);
        // `sglang_router_auto` switches inside the call too (B200: 2.8 us at
        // m = 4, 5.5 at 8), but both sides of its switch are not measured, so
        // m = 5..7 interpolate across it.
        if config.backends.contains(&VLLM_LL_BF16_AUTO) {
            m = Axis::chain([m, ll_bf16_m_points()]);
        }
        // The same `ll_bf16` switches (m = 3 and 5, see above), and the first
        // m that cuBLAS runs.
        if config.backends.contains(&VLLM_GATE_LINEAR) {
            m = Axis::chain([m, Axis::values([3, 5, 17])]);
        }
        m.sort_by(f64::total_cmp);
        SweepGrid::new(vec![m])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Activation in and fp32 product out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| {
            cell[0] * f64::from(config.k.get() * config.input_dtype.size_bytes() + config.n.get() * 4)
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|m| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("m", m as u32)
                .with("n", config.n.get())
                .with("k", config.k.get())
                .with("input_dtype", config.input_dtype.as_str())
        })
    }
}

register_kernel!(GemmFp32OutputKernel, GemmFp32OutputSpec);

#[cfg(test)]
mod tests {
    use super::{GemmFp32OutputKernelConfig, GemmFp32OutputSpec, VLLM_LL_BF16_AUTO};
    use crate::bridge::DType;
    use crate::kernels::engine::KernelSpec;

    #[test]
    fn output_precision_is_kind_semantics_not_a_payload_knob() {
        let config = GemmFp32OutputKernelConfig {
            backends: vec!["torch_cublas"],
            gpu_name: "NVIDIA H200".to_string(),
            n: 256.into(),
            k: 4096.into(),
            input_dtype: DType::Bf16,
        };
        let payload = GemmFp32OutputSpec::enumerate(
            &config,
            &GemmFp32OutputSpec::sweep_grid(&config),
            "torch_cublas",
        )
        .remove(0);
        assert_eq!(payload.fields()["m"], 1);
        assert_eq!(payload.fields()["n"], 256);
        assert_eq!(payload.fields()["k"], 4096);
        assert!(payload.fields().get("output_dtype").is_none());
    }

    fn m_axis(backends: Vec<&'static str>) -> Vec<f64> {
        let config = GemmFp32OutputKernelConfig {
            backends,
            gpu_name: "NVIDIA B200".to_string(),
            n: 264.into(),
            k: 4096.into(),
            input_dtype: DType::Bf16,
        };
        GemmFp32OutputSpec::sweep_grid(&config).axes()[0].clone()
    }

    #[test]
    fn ll_bf16_grid_brackets_kernel_switches() {
        let m = m_axis(vec![VLLM_LL_BF16_AUTO]);
        // Linear interpolation must never span a kernel switch inside the call.
        for switch in [1.0, 2.0, 4.0, 5.0, 64.0, 65.0] {
            assert!(m.contains(&switch), "missing m={switch}");
        }
        assert!(
            m.windows(2).all(|w| w[0] < w[1]),
            "axis must be strictly increasing"
        );
        // The other backends keep the rows they were profiled on.
        let shared = m_axis(vec!["torch_cublas"]);
        assert!(!shared.contains(&65.0));
        assert!(shared.iter().all(|v| m.contains(v)));
        assert!(m.len() <= 500);
    }
}
