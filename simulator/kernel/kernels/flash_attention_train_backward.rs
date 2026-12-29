//! `flash_attention_train_backward`: reads query/key/value/output/output_grad/logsumexp, writes query_grad/key_grad/value_grad.
//!
//! Fixed-length causal attention for training (Megatron-LM through Transformer Engine, on FlashAttention / cuDNN). All
//! sequences of a micro-batch have the same length, so the length is in the Config and the sequence count is the Input.
//!
//! The payload fields (backend, num_sequences, sequence_length, num_qo_heads, num_kv_heads, head_dim, causal, dtype) match
//! the Python `FlashAttentionTrainBackwardArgs`.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FlashAttentionTrainBackwardKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query heads on this rank (after the TP split).
    pub num_qo_heads: Dim,
    /// Key/value heads on this rank (after the TP split).
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    /// Tokens per sequence (the training sequence length).
    pub sequence_length: u32,
    pub causal: bool,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct FlashAttentionTrainBackwardKernelInput {
    /// Sequences in one micro-batch.
    pub num_sequences: u32,
}

pub struct FlashAttentionTrainBackwardSpec;

impl KernelSpec for FlashAttentionTrainBackwardSpec {
    type Config = FlashAttentionTrainBackwardKernelConfig;
    type Input = FlashAttentionTrainBackwardKernelInput;

    const KIND: KernelKind = "flash_attention_train_backward";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 1 .. 512 sequences.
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

register_kernel!(FlashAttentionTrainBackwardKernel, FlashAttentionTrainBackwardSpec);


#[cfg(test)]
mod tests {
    use super::{FlashAttentionTrainBackwardKernelConfig, FlashAttentionTrainBackwardSpec};
    use crate::kernels::engine::KernelSpec;
    use crate::bridge::DType;
    use crate::Dim;

    fn config() -> FlashAttentionTrainBackwardKernelConfig {
        FlashAttentionTrainBackwardKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), num_qo_heads: Dim::lit(16), num_kv_heads: Dim::lit(4), head_dim: Dim::lit(128), sequence_length: 8192, causal: true, dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = FlashAttentionTrainBackwardSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 10);
    }

    /// These payload fields are the contract with the Python `FlashAttentionTrainBackwardArgs`.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = FlashAttentionTrainBackwardSpec::enumerate(&config, &FlashAttentionTrainBackwardSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_sequences", "sequence_length", "num_qo_heads", "num_kv_heads", "head_dim", "causal", "dtype"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
