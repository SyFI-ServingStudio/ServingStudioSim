//! Static per-tensor FP8 quantization of an activation, as Inductor compiles
//! vLLM's native `QuantFP8`. An attention output gate (`x * sigmoid(g)`) in
//! front of the projection fuses into the same kernel and adds a full read of
//! the gate rows, so it is a config field.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind, INDEX_32BIT_ELEMENTS};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StaticFp8QuantKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_dim: Dim,
    /// Each row is multiplied by the sigmoid of a same-width gate row first.
    pub gated: bool,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct StaticFp8QuantKernelInput {
    pub num_tokens: u32,
}

pub struct StaticFp8QuantSpec;

impl KernelSpec for StaticFp8QuantSpec {
    type Config = StaticFp8QuantKernelConfig;
    type Input = StaticFp8QuantKernelInput;

    const KIND: KernelKind = "static_fp8_quant";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// The rows, and the gate rows when gated, in; FP8 rows out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| {
            cell[0] * f64::from(config.hidden_dim.get() * ((1 + u32::from(config.gated)) * config.dtype.size_bytes() + 1))
        })
    }

    /// Past 2^32 elements `vllm_cuda`, and `vllm_inductor` with a gate, return
    /// wrong rows (B200: 6912 and 6144 columns x 1,048,576); 2^32 itself is right.
    fn backend_runs(config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        let wide_ok = backend == "vllm_inductor" && !config.gated;
        wide_ok || spec.uint("num_tokens") * spec.uint("hidden_dim") <= INDEX_32BIT_ELEMENTS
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
                .with("hidden_dim", config.hidden_dim.get())
                .with("gated", config.gated)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(StaticFp8QuantKernel, StaticFp8QuantSpec);
