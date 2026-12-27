//! `attention_state_merge`：同一批 query 对两段不相交的 key 各做了一次 attention，按各自的 logsumexp 加权合成一次
//! （vLLM 的 `merge_attn_states`）：w = exp(lse − max(lse_a, lse_b))，输出 = (w_a·a + w_b·b) / (w_a + w_b)。
//!
//! Rust 侧先定契约：profile.db 还没有它的行，Python 的 `AttentionStateMergeArgs` 以后照这里的 payload 字段实现。没有行时建 kernel 会报错。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AttentionStateMergeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: Dim,
    /// 每头输出的宽度。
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

    /// 线上字段是给 Python 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = AttentionStateMergeKernelConfig { backends: vec!["placeholder"], gpu_name: "NVIDIA B200".into(), num_heads: Dim::lit(16), head_dim: Dim::lit(256), dtype: DType::Bf16 };
        let payloads = AttentionStateMergeSpec::enumerate(&config, &AttentionStateMergeSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        assert_eq!(fields, ["backend", "dtype", "head_dim", "num_heads", "num_tokens"]);
    }
}
