//! `attention_state_merge`: merges two attention results of the same queries over two disjoint sets of keys, weighted by their
//! logsumexp (vLLM's `merge_attn_states`): w = exp(lse − max(lse_a, lse_b)), output = (w_a·a + w_b·b) / (w_a + w_b).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AttentionStateMergeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: Dim,
    /// Output width per head.
    pub head_dim: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct AttentionStateMergeKernelInput {
    pub num_tokens: u32,
}

pub struct AttentionStateMergeSpec;

impl KernelSpec for AttentionStateMergeSpec {
    type Config = AttentionStateMergeKernelConfig;
    type Input = AttentionStateMergeKernelInput;

    const KIND: KernelKind = "attention_state_merge";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // vLLM `glm_loop/common/ops/kernels.py` `merge_banks`: one Triton program per head, as wide as the head.
        let head_dim = config.head_dim.get();
        anyhow::ensure!(head_dim.is_power_of_two(), "attention_state_merge needs a power-of-two head_dim, got {head_dim}");
        anyhow::ensure!(config.dtype == DType::Bf16, "attention_state_merge merges bf16 outputs, not {}", config.dtype.as_str());
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Two outputs in and one out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| cell[0] * f64::from(3 * config.num_heads.get() * config.head_dim.get() * config.dtype.size_bytes()))
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(AttentionStateMergeKernel, AttentionStateMergeSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(head_dim: u32, dtype: DType) -> AttentionStateMergeKernelConfig {
        AttentionStateMergeKernelConfig { backends: vec!["vllm_triton"], gpu_name: "NVIDIA B200".into(), num_heads: Dim::lit(64), head_dim: Dim::lit(head_dim), dtype }
    }

    /// Catches a payload that differs from the Python args, which would miss every row.
    #[test]
    fn payload_matches_the_python_args() {
        let rows = AttentionStateMergeSpec::enumerate(&config(512, DType::Bf16), &SweepGrid::new(vec![Axis::values([2048])]), "vllm_triton");
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({"backend": "vllm_triton", "num_tokens": 2048, "num_heads": 64, "head_dim": 512, "dtype": "bf16"})
        );
    }

    #[test]
    fn outputs_the_kernel_does_not_merge_are_errors() {
        assert!(AttentionStateMergeSpec::validate_config(&config(512, DType::Bf16)).is_ok());
        assert!(AttentionStateMergeSpec::validate_config(&config(384, DType::Bf16)).is_err());
        assert!(AttentionStateMergeSpec::validate_config(&config(512, DType::Fp16)).is_err());
    }
}
