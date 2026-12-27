//! `flash_attention_train_forward`：训练 forward 的 attention，读 query/key/value，写 output 和每个 (token, 头) 的 logsumexp（fp32，存给 backward）。
//!
//! 训练用的定长 causal attention（Megatron-LM 经 Transformer Engine 调 FlashAttention / cuDNN）：一个 micro-batch 里
//! 每条序列长度相同，所以序列长度是 Config，序列条数是运行时 Input。
//!
//! 训练 kernel，Rust 侧先定契约：Python 的 `FlashAttentionTrainForwardArgs` 以后照这里的 payload 字段（backend, num_sequences,
//! sequence_length, num_qo_heads, num_kv_heads, head_dim, causal, dtype）实现。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FlashAttentionTrainForwardKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// 这个 rank 上的 query 头数（TP 切分后）。
    pub num_qo_heads: Dim,
    /// 这个 rank 上的 key/value 头数（TP 切分后）。
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    /// 每条序列的 token 数（训练的 sequence length）。
    pub sequence_length: u32,
    pub causal: bool,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct FlashAttentionTrainForwardKernelInput {
    /// 一个 micro-batch 的序列条数。
    pub num_sequences: u32,
}

pub struct FlashAttentionTrainForwardSpec;

impl KernelSpec for FlashAttentionTrainForwardSpec {
    type Config = FlashAttentionTrainForwardKernelConfig;
    type Input = FlashAttentionTrainForwardKernelInput;

    const KIND: KernelKind = "flash_attention_train_forward";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 1 .. 512 条序列。
        SweepGrid::new(vec![Axis::pow2(0, 9)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_sequences| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_sequences", num_sequences as u32)
                .with("sequence_length", config.sequence_length)
                .with("num_qo_heads", config.num_qo_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("causal", config.causal)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(FlashAttentionTrainForwardKernel, FlashAttentionTrainForwardSpec);


#[cfg(test)]
mod tests {
    use super::{FlashAttentionTrainForwardKernelConfig, FlashAttentionTrainForwardSpec};
    use crate::timing::kernels::engine::KernelSpec;
    use crate::timing::bridge::DType;
    use crate::timing::Dim;

    fn config() -> FlashAttentionTrainForwardKernelConfig {
        FlashAttentionTrainForwardKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), num_qo_heads: Dim::lit(16), num_kv_heads: Dim::lit(4), head_dim: Dim::lit(128), sequence_length: 8192, causal: true, dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = FlashAttentionTrainForwardSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 10);
    }

    /// 线上字段是给 Python `FlashAttentionTrainForwardArgs` 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = FlashAttentionTrainForwardSpec::enumerate(&config, &FlashAttentionTrainForwardSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_sequences", "sequence_length", "num_qo_heads", "num_kv_heads", "head_dim", "causal", "dtype"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
