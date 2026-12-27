//! `dsa_sparse_mla_train_backward`：DSA 稀疏 MLA attention（MQA 形式：latent KV 在所有头间共享）的训练反向，一次调用。
//!
//! 读 forward 的 latent query、全序列的 latent KV、indexer 选出的下标、forward 的输出和 logsumexp、输出梯度；
//! 写 latent query 的梯度和全序列 latent KV 的梯度（fp32 累加：不同 query 选中同一个 key 时原子加）。
//! 对应 DeepSeek V3.2 训练里 FlashMLA sparse 的 backward。
//!
//! 训练 kernel，Rust 侧先定契约：Python 的 `DsaSparseMlaTrainBackwardArgs` 以后照这里的 payload 字段（backend,
//! num_queries, num_cache_tokens, num_heads, latent_dim, rope_dim, value_dim, selected_k, dtype）实现 runner。
//!
//! CP 下每个 rank 的 query 是本地 token，key 侧是 all-gather 来的全序列：num_queries 是本地 token 数，
//! num_cache_tokens 是全序列长度。每个 query 读 selected_k 个 key（远大于 selected_k 的序列里几乎每行都读满），
//! 所以工作量约与 num_queries 成正比，num_cache_tokens 决定梯度缓冲和下标散布的范围。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::{CacheKind, Extrapolation};
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaSparseMlaTrainBackwardKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// query 头数（CP 不切头）。
    pub num_heads: Dim,
    /// latent KV 宽度（kv_lora_rank）。
    pub latent_dim: Dim,
    /// 位置部分的宽度（GLM-5.3-Flash 是 0）。
    pub rope_dim: Dim,
    /// value 宽度：MQA 形式下就是 latent。
    pub value_dim: Dim,
    /// 每个 query 选中的 key 数。
    pub selected_k: u32,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct DsaSparseMlaTrainBackwardKernelInput {
    pub num_queries: u32,
    pub num_cache_tokens: u32,
}

pub struct DsaSparseMlaTrainBackwardSpec;

impl KernelSpec for DsaSparseMlaTrainBackwardSpec {
    type Config = DsaSparseMlaTrainBackwardKernelConfig;
    type Input = DsaSparseMlaTrainBackwardKernelInput;

    const KIND: KernelKind = "dsa_sparse_mla_train_backward";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // query 1024 .. 65536（本地 token）；key 4096 .. 1048576（全序列）。
        SweepGrid::new(vec![Axis::pow2(10, 16), Axis::pow2(12, 20)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        // 工作量 ≈ query 数 × selected_k，key 数只加一份与它无关的梯度缓冲清零 / 散布：两轴相加。
        CacheKind::Cache2DLinear(Extrapolation::Weighted)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_queries, num_cache_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_queries", num_queries as u32)
                .with("num_cache_tokens", num_cache_tokens as u32)
                .with("num_heads", config.num_heads.get())
                .with("latent_dim", config.latent_dim.get())
                .with("rope_dim", config.rope_dim.get())
                .with("value_dim", config.value_dim.get())
                .with("selected_k", config.selected_k)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(DsaSparseMlaTrainBackwardKernel, DsaSparseMlaTrainBackwardSpec);

#[cfg(test)]
mod tests {
    use super::{DsaSparseMlaTrainBackwardKernelConfig, DsaSparseMlaTrainBackwardKernelInput, DsaSparseMlaTrainBackwardSpec};
    use crate::timing::bridge::DType;
    use crate::timing::kernels::engine::KernelSpec;
    use crate::timing::{Dim, SlotInput, SweepCoords};

    fn config() -> DsaSparseMlaTrainBackwardKernelConfig {
        DsaSparseMlaTrainBackwardKernelConfig {
            backends: vec!["placeholder"],
            gpu_name: "B200".to_string(),
            num_heads: Dim::lit(64),
            latent_dim: Dim::lit(512),
            rope_dim: Dim::lit(0),
            value_dim: Dim::lit(512),
            selected_k: 2048,
            dtype: DType::Bf16,
        }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = DsaSparseMlaTrainBackwardSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 2);
        assert_eq!(grid.axes()[0].len(), 7);
        assert_eq!(grid.axes()[1].len(), 9);
    }

    #[test]
    fn input_projects_to_both_axes_and_converts_to_slot_input() {
        let input = DsaSparseMlaTrainBackwardKernelInput { num_queries: 16384, num_cache_tokens: 131072 };
        assert_eq!(&*input.coords(), &[16384.0, 131072.0]);
        assert!(matches!(SlotInput::from(input), SlotInput::DsaSparseMlaTrainBackward(_)));
    }

    /// 线上字段是给 Python `DsaSparseMlaTrainBackwardArgs` 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = DsaSparseMlaTrainBackwardSpec::enumerate(&config, &DsaSparseMlaTrainBackwardSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_queries", "num_cache_tokens", "num_heads", "latent_dim", "rope_dim", "value_dim", "selected_k", "dtype"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
