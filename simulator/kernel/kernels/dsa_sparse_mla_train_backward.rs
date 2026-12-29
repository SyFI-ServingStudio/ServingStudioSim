//! `dsa_sparse_mla_train_backward`: the training backward of DSA sparse MLA attention (MQA form: all heads share the latent KV), one call.
//!
//! Reads the forward's latent query, the full-sequence latent KV, the indices the indexer selected, the forward output and
//! logsumexp, and the output gradient. Writes the gradients of the latent query and of the full-sequence latent KV (accumulated
//! in fp32, atomically because several queries can select the same key). This is the FlashMLA sparse backward of DeepSeek V3.2 training.
//!
//! The payload fields (backend, num_queries, num_cache_tokens, num_heads, latent_dim, rope_dim, value_dim, selected_k, dtype)
//! match the Python `DsaSparseMlaTrainBackwardArgs`.
//!
//! Under CP a rank's queries are its local tokens (num_queries) and the keys are the all-gathered full sequence
//! (num_cache_tokens). Each query reads selected_k keys (nearly every row is full when the sequence is much longer than that),
//! so the work grows with num_queries; num_cache_tokens sets the gradient buffer and how widely the indices scatter.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaSparseMlaTrainBackwardKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query heads (CP does not shard heads).
    pub num_heads: Dim,
    /// Latent KV width (kv_lora_rank).
    pub latent_dim: Dim,
    /// Width of the position part (0 in GLM-5.3-Flash).
    pub rope_dim: Dim,
    /// Value width: in the MQA form this is the latent.
    pub value_dim: Dim,
    /// Keys each query selects.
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
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // Queries 1024 .. 65536 (local tokens); keys 4096 .. 1048576 (full sequence).
        SweepGrid::new(vec![Axis::pow2(10, 16), Axis::pow2(12, 20)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        // Work ≈ queries × selected_k; the keys only add a separate cost (clearing the gradient buffer, scattering), so the axes add.
        CacheKind::Cache2DLinear(Extrapolation::Sum)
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
    use crate::bridge::DType;
    use crate::kernels::engine::KernelSpec;
    use crate::{Dim, SlotInput, SweepCoords};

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

    /// These payload fields are the contract with the Python `DsaSparseMlaTrainBackwardArgs`.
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
