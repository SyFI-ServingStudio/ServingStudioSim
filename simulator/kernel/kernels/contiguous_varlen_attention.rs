//! `contiguous_varlen_attention`: dense attention over a batch of requests of different lengths, with keys and values in contiguous
//! tensors rather than a paged KV cache. This is vLLM's `flash_attn_varlen_func(fa_version=4)`, used by MLA's `forward_mha`: one
//! causal call over the iteration's new tokens, one non-causal call over the prefix gathered from the cache for continued chunks,
//! then a merge of the two by logsumexp. A batch is priced by (total queries, average keys per query). In a causal call a request
//! has as many keys as tokens (the grid does not halve them).
//!
//! No Python `ContiguousVarlenAttentionArgs` and no row in profile.db yet: the kernel does not build until a runner fills these fields.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ContiguousVarlenAttentionKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: Dim,
    /// Query and key width per head.
    pub head_dim_qk: Dim,
    pub head_dim_v: Dim,
    /// Each query sees only itself and earlier tokens; false: it sees every key.
    pub causal: bool,
    /// Also write the logsumexp of every (query, head), in fp32.
    pub return_lse: bool,
    /// Most keys one request can have: the top of the key axis. Not in the payload.
    pub max_key_tokens: u32,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct ContiguousVarlenAttentionKernelInput {
    /// Queries summed over all requests.
    pub num_query_tokens: u32,
    /// Average keys per query. A causal grid point is ⌈num_query_tokens / num_key_tokens⌉ requests of equal length.
    pub num_key_tokens: u32,
}

pub struct ContiguousVarlenAttentionSpec;

impl KernelSpec for ContiguousVarlenAttentionSpec {
    type Config = ContiguousVarlenAttentionKernelConfig;
    type Input = ContiguousVarlenAttentionKernelInput;

    const KIND: KernelKind = "contiguous_varlen_attention";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        let top = config.max_key_tokens.max(1).next_power_of_two().ilog2();
        SweepGrid::new(vec![Axis::pow2(0, 13), Axis::pow2(0, top)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_query_tokens, num_key_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_query_tokens", num_query_tokens as u32)
                .with("num_key_tokens", num_key_tokens as u32)
                .with("num_heads", config.num_heads.get())
                .with("head_dim_qk", config.head_dim_qk.get())
                .with("head_dim_v", config.head_dim_v.get())
                .with("causal", config.causal)
                .with("return_lse", config.return_lse)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(ContiguousVarlenAttentionKernel, ContiguousVarlenAttentionSpec);

#[cfg(test)]
mod tests {
    use super::*;

    /// These payload fields are the contract with Python.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = ContiguousVarlenAttentionKernelConfig { backends: vec!["placeholder"], gpu_name: "NVIDIA B200".into(), num_heads: Dim::lit(16), head_dim_qk: Dim::lit(256), head_dim_v: Dim::lit(256), causal: true, return_lse: false, max_key_tokens: 2048, dtype: DType::Bf16 };
        let payloads = ContiguousVarlenAttentionSpec::enumerate(&config, &ContiguousVarlenAttentionSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        assert_eq!(fields, ["backend", "causal", "dtype", "head_dim_qk", "head_dim_v", "num_heads", "num_key_tokens", "num_query_tokens", "return_lse"]);
    }
}
