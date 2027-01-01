//! Sigmoid router selection: each row's top_k experts by sigmoid score plus a per-expert bias, with normalized weights.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoeGroupedTopkKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_experts: Dim,
    pub top_k: Dim,
    /// Of the router logits.
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MoeGroupedTopkKernelInput {
    pub num_tokens: u32,
}

pub struct MoeGroupedTopkSpec;

impl KernelSpec for MoeGroupedTopkSpec {
    type Config = MoeGroupedTopkKernelConfig;
    type Input = MoeGroupedTopkKernelInput;

    const KIND: KernelKind = "moe_grouped_topk";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Logits in, weights and ids out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| cell[0] * f64::from(config.num_experts.get() * config.dtype.size_bytes() + 8 * config.top_k.get()))
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("num_experts", config.num_experts.get())
                .with("top_k", config.top_k.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(MoeGroupedTopkKernel, MoeGroupedTopkSpec);

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches a payload that differs from the Python args, which would miss every row.
    #[test]
    fn payload_matches_the_python_args() {
        let config = MoeGroupedTopkKernelConfig {
            backends: vec!["vllm_cuda"],
            gpu_name: "NVIDIA B200".into(),
            num_experts: 256.into(),
            top_k: 8.into(),
            dtype: DType::Fp32,
        };
        let rows = MoeGroupedTopkSpec::enumerate(&config, &SweepGrid::new(vec![Axis::values([2048])]), "vllm_cuda");
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({"backend": "vllm_cuda", "num_tokens": 2048, "num_experts": 256, "top_k": 8, "dtype": "fp32"})
        );
    }
}
