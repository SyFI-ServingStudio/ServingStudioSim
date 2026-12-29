//! The activation between the two GEMMs of always-on shared experts: each
//! expert's SiLU-and-mul, scaled by the expert's own factors and the token's
//! weight for that expert, over the experts' outputs side by side in one row
//! (vLLM's `sink_silu_mul_epilogue`). One program per token and block of
//! columns, so it is not [`silu_and_mul`](super::silu_and_mul) at another width.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ExpertWeightedSiluAndMulKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_experts: Dim,
    /// Width of one expert's gate half and of its up half on this rank.
    pub hidden_dim: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct ExpertWeightedSiluAndMulKernelInput {
    pub num_tokens: u32,
}

pub struct ExpertWeightedSiluAndMulSpec;

impl KernelSpec for ExpertWeightedSiluAndMulSpec {
    type Config = ExpertWeightedSiluAndMulKernelConfig;
    type Input = ExpertWeightedSiluAndMulKernelInput;

    const KIND: KernelKind = "expert_weighted_silu_and_mul";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Gate and up halves in, their product out, and one fp32 weight per expert.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let row_bytes = config.num_experts.get() * (3 * config.hidden_dim.get() * config.dtype.size_bytes() + 4);
        grid.too_large_to_profile(|cell| cell[0] * f64::from(row_bytes))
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
                .with("num_experts", config.num_experts.get())
                .with("hidden_dim", config.hidden_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(ExpertWeightedSiluAndMulKernel, ExpertWeightedSiluAndMulSpec);

#[cfg(test)]
mod tests {
    use super::{ExpertWeightedSiluAndMulKernelConfig, ExpertWeightedSiluAndMulSpec};
    use crate::bridge::DType;
    use crate::kernels::engine::KernelSpec;

    /// Defect caught: a payload that drifts from the Python args, or one that merges the experts into one width.
    #[test]
    fn payload_keeps_the_experts_apart() {
        let config = ExpertWeightedSiluAndMulKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".to_string(),
            num_experts: 2.into(),
            hidden_dim: 768.into(),
            dtype: DType::Bf16,
        };
        let grid = ExpertWeightedSiluAndMulSpec::sweep_grid(&config);
        let payload = &ExpertWeightedSiluAndMulSpec::enumerate(&config, &grid, "vllm_triton")[0];
        let mut fields: Vec<_> = payload.fields().keys().cloned().collect();
        fields.sort();
        assert_eq!(fields, ["backend", "dtype", "hidden_dim", "num_experts", "num_tokens"]);
        assert_eq!((payload.uint("num_experts"), payload.uint("hidden_dim")), (2, 768));
    }
}
