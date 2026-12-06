//! GQA projections (Neuron): One rank's attention block without the attention core: input RMSNorm, the fused wqkv projection of its local Q / KV heads, q/k RMSNorm, RoPE, and the o_proj partial (plus the post-attention norm and residual gate on its rows).
//!
//! Neuron backends only (`neuron_<impl>`). Contract: `doc/pr/trn2-ergo/L1_CONTRACT.md`;
//! shapes are per rank. Rows: `tools/neuron-bench-import/ergo_rows.py` (Trainium2 roofline
//! calibrated on the GLM-5.3-Flash measured rows, backend `neuron_est`) until the ergo-trn2
//! kernel benches measure them.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::{CacheKind};
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::kernels::neuron_grid;
use crate::timing::sweep::SweepGrid;
use crate::timing::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GqaProjKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Model hidden width.
    pub hidden_size: u32,
    /// Query heads on this rank (heads / attn_tp).
    pub num_q_heads: u32,
    /// KV heads on this rank (max(kv_heads / attn_tp, 1)).
    pub num_kv_heads: u32,
    /// Head dimension.
    pub head_dim: u32,
    /// Activation dtype.
    #[compute_dtype]
    pub dtype: DType,
    /// Weight storage dtype.
    pub weight_dtype: DType,
}

#[derive(SweepCoords, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GqaProjKernelInput {
    /// Rows of the group (decode rows + prefill chunk rows), all gathered over the TP group.
    pub num_tokens: u32,
}

pub struct GqaProjSpec;

impl KernelSpec for GqaProjSpec {
    type Config = GqaProjKernelConfig;
    type Input = GqaProjKernelInput;
    const KIND: KernelKind = "gqa_proj";

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        neuron_grid::assert_neuron(Self::KIND, &config.backends);
        neuron_grid::grid_1d(neuron_grid::GQA_ROWS)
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
                .with("num_tokens", num_tokens.round() as u32)
                .with("hidden_size", config.hidden_size)
                .with("num_q_heads", config.num_q_heads)
                .with("num_kv_heads", config.num_kv_heads)
                .with("head_dim", config.head_dim)
                .with("dtype", config.dtype.as_str())
                .with("weight_dtype", config.weight_dtype.as_str())
        })
    }
}

register_kernel!(GqaProjKernel, GqaProjSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_matches_python_args() {
        let cfg = GqaProjKernelConfig {
            backends: vec!["neuron_est"],
            gpu_name: "AWS Trainium2 LNC2".to_string(),
            hidden_size: 8,
            num_q_heads: 8,
            num_kv_heads: 1,
            head_dim: 8,
            dtype: DType::Bf16,
            weight_dtype: DType::Bf16,
        };
        let grid = GqaProjSpec::sweep_grid(&cfg);
        let payloads = GqaProjSpec::enumerate(&cfg, &grid, "neuron_est");
        let keys: Vec<_> = payloads[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            ["backend", "dtype", "head_dim", "hidden_size", "num_kv_heads", "num_q_heads", "num_tokens", "weight_dtype"]
        );
    }
}
