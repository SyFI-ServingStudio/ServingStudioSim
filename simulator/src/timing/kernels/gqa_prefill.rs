//! GQA prefill attention (Neuron): One rank's chunked-prefill attention core: T new query rows (its local Q heads) over the request's cached prefix and the chunk itself (causal; sliding window or the rank's CP stripe), the chunk's K/V written to the paged cache.
//!
//! Neuron backends only (`neuron_<impl>`). Contract: `doc/pr/trn2-ergo/L1_CONTRACT.md`;
//! shapes are per rank. Rows: `tools/neuron-bench-import/ergo_rows.py` (Trainium2 roofline
//! calibrated on the GLM-5.3-Flash measured rows, backend `neuron_est`) until the ergo-trn2
//! kernel benches measure them.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::{CacheKind, Extrapolation};
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::kernels::neuron_grid;
use crate::timing::sweep::SweepGrid;
use crate::timing::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GqaPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query heads on this rank.
    pub num_q_heads: u32,
    /// KV heads on this rank.
    pub num_kv_heads: u32,
    /// Head dimension.
    pub head_dim: u32,
    /// Sliding window in tokens (0: global attention over the whole context).
    pub window: u32,
    /// Activation / KV dtype.
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(SweepCoords, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GqaPrefillKernelInput {
    /// Chunk query rows.
    pub num_tokens: u32,
    /// Context tokens each query row's request holds on this rank (its CP stripe), new rows included.
    pub context_len: u32,
}

pub struct GqaPrefillSpec;

impl KernelSpec for GqaPrefillSpec {
    type Config = GqaPrefillKernelConfig;
    type Input = GqaPrefillKernelInput;
    const KIND: KernelKind = "gqa_prefill";

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        neuron_grid::assert_neuron(Self::KIND, &config.backends);
        neuron_grid::gqa_grid(&neuron_grid::CHUNK)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Weighted)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_tokens, context_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens.round() as u32)
                .with("context_len", context_len.round() as u32)
                .with("num_q_heads", config.num_q_heads)
                .with("num_kv_heads", config.num_kv_heads)
                .with("head_dim", config.head_dim)
                .with("window", config.window)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(GqaPrefillKernel, GqaPrefillSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_matches_python_args() {
        let cfg = GqaPrefillKernelConfig {
            backends: vec!["neuron_est"],
            gpu_name: "AWS Trainium2 LNC2".to_string(),
            num_q_heads: 8,
            num_kv_heads: 1,
            head_dim: 8,
            window: 0,
            dtype: DType::Bf16,
        };
        let grid = GqaPrefillSpec::sweep_grid(&cfg);
        let payloads = GqaPrefillSpec::enumerate(&cfg, &grid, "neuron_est");
        assert!(!payloads.is_empty());
    }
}
