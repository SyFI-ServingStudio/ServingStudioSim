//! `contiguous_varlen_attention`：一批长短不一的请求各做一次稠密 attention，key 和 value 是连续张量（不是分页的 KV cache）。
//! vLLM 的 `flash_attn_varlen_func(fa_version=4)`，MLA 的 `forward_mha` 用它：先只看这一迭代的新 token（causal），续接的 chunk 再看一次
//! cache 里取出来的前文（非 causal），两次的结果按 logsumexp 合并。
//!
//! 一批请求按 (总 query 数, 每个 query 平均看多少个 key) 计价。causal 时一个请求的 key 数就是它的 token 数（计价网格不减半）。
//!
//! Rust 侧先定契约：profile.db 还没有它的行，Python 的 `ContiguousVarlenAttentionArgs` 以后照这里的 payload 字段实现。没有行时建 kernel 会报错。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::{CacheKind, Extrapolation};
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ContiguousVarlenAttentionKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: Dim,
    /// query 和 key 每头的宽度。
    pub head_dim_qk: Dim,
    pub head_dim_v: Dim,
    /// 每个 query 只看自己和之前的 token；假：看全部 key。
    pub causal: bool,
    /// 另外写出每个 (query, 头) 的 logsumexp（fp32）。
    pub return_lse: bool,
    /// 一个请求最多多少个 key：key 轴的上限。不进 payload。
    pub max_key_tokens: u32,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct ContiguousVarlenAttentionKernelInput {
    /// 全部请求的 query 数之和。
    pub num_query_tokens: u32,
    /// 每个 query 平均看多少个 key。causal 时网格点是 ⌈num_query_tokens / num_key_tokens⌉ 个等长请求。
    pub num_key_tokens: u32,
}

pub struct ContiguousVarlenAttentionSpec;

impl KernelSpec for ContiguousVarlenAttentionSpec {
    type Config = ContiguousVarlenAttentionKernelConfig;
    type Input = ContiguousVarlenAttentionKernelInput;

    const KIND: KernelKind = "contiguous_varlen_attention";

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

    /// 线上字段是给 Python 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = ContiguousVarlenAttentionKernelConfig { backends: vec!["placeholder"], gpu_name: "NVIDIA B200".into(), num_heads: Dim::lit(16), head_dim_qk: Dim::lit(256), head_dim_v: Dim::lit(256), causal: true, return_lse: false, max_key_tokens: 2048, dtype: DType::Bf16 };
        let payloads = ContiguousVarlenAttentionSpec::enumerate(&config, &ContiguousVarlenAttentionSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        assert_eq!(fields, ["backend", "causal", "dtype", "head_dim_qk", "head_dim_v", "num_heads", "num_key_tokens", "num_query_tokens", "return_lse"]);
    }
}
