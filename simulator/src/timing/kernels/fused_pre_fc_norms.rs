//! The MTP draft layer's two pre-FC Gemma RMSNorms in one launch: vLLM's
//! `fused_pre_fc_norms_split` (`vllm/kernels/triton/fused_pre_fc_norms.py`, one
//! program per token). The token embedding is normalized over `embedding_size`,
//! the multi-stream backbone hidden over `hidden_size` (all streams at once),
//! into two separate outputs that feed separate FC GEMMs.
//!
//! Rows are the draft pass's tokens, so the Input is `rms_norm`'s.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::kernels::rms_norm::RmsNormKernelInput;
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FusedPreFcNormsKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub embedding_size: Dim,
    pub hidden_size: Dim,
    #[compute_dtype]
    pub hidden_dtype: DType,
}

pub struct FusedPreFcNormsSpec;

impl KernelSpec for FusedPreFcNormsSpec {
    type Config = FusedPreFcNormsKernelConfig;
    type Input = RmsNormKernelInput;

    const KIND: KernelKind = "fused_pre_fc_norms";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // Draft passes run one to a few rows per request; keep those measured.
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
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
                .with("embedding_size", config.embedding_size.get())
                .with("hidden_size", config.hidden_size.get())
                .with("hidden_dtype", config.hidden_dtype.as_str())
        })
    }
}

register_kernel!(FusedPreFcNormsKernel, FusedPreFcNormsSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerate_emits_the_python_args() {
        let cfg = FusedPreFcNormsKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".into(),
            embedding_size: 2048.into(),
            hidden_size: 8192.into(),
            hidden_dtype: DType::Bf16,
        };
        let specs =
            FusedPreFcNormsSpec::enumerate(&cfg, &FusedPreFcNormsSpec::sweep_grid(&cfg), "vllm_triton");
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            ["backend", "embedding_size", "hidden_dtype", "hidden_size", "num_tokens"]
        );
    }
}
