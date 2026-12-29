//! `attention_state_merge`: merges two attention results of the same queries over two disjoint sets of keys, weighted by their
//! logsumexp (vLLM's `merge_attn_states`): w = exp(lse − max(lse_a, lse_b)), output = (w_a·a + w_b·b) / (w_a + w_b).
//!
//! No Python `AttentionStateMergeArgs` and no row in profile.db yet: the kernel does not build until a runner fills these payload fields.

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

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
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

    /// These payload fields are the contract with Python.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = AttentionStateMergeKernelConfig { backends: vec!["placeholder"], gpu_name: "NVIDIA B200".into(), num_heads: Dim::lit(16), head_dim: Dim::lit(256), dtype: DType::Bf16 };
        let payloads = AttentionStateMergeSpec::enumerate(&config, &AttentionStateMergeSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        assert_eq!(fields, ["backend", "dtype", "head_dim", "num_heads", "num_tokens"]);
    }
}
