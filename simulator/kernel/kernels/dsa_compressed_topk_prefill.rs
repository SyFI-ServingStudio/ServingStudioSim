//! DSA indexer-prefill top-k over compressed keys, for one complete request batch.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::interp::LeafMetrics;
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::dsa_compressed_mqa_logits_prefill::{
    canonical_pairs, infeasible_mask, price_batch, sweep_grid, DsaCompressedPrefillKernelInput,
};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Coords, SweepGrid};
use crate::KernelConfig;

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaCompressedTopkPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
    pub max_logits_bytes: u64,
    pub compress_ratio: u32,
    pub top_k: u32,
    #[compute_dtype]
    pub logits_dtype: DType,
    pub index_dtype: String,
}

pub struct DsaCompressedTopkPrefillSpec;

impl KernelSpec for DsaCompressedTopkPrefillSpec {
    type Config = DsaCompressedTopkPrefillKernelConfig;
    type Input = DsaCompressedPrefillKernelInput;

    const KIND: KernelKind = "dsa_compressed_topk_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // Not a kernel limit: it splits the step into launches, and every row was measured under this budget.
        anyhow::ensure!(
            config.max_logits_bytes == 512 * 1024 * 1024,
            "max_logits_bytes is measured at 512 MiB only, got {}",
            config.max_logits_bytes
        );
        // The compressed indexer exists only on 4:1 layers (runner `dsa_compressed_prefill_workload.py`).
        anyhow::ensure!(config.compress_ratio == 4, "the compressed indexer runs at compress_ratio 4 only, got {}", config.compress_ratio);
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        sweep_grid(config.max_model_len, config.max_num_batched_tokens)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear(Extrapolation::Product)
    }

    fn price(
        config: &Self::Config,
        input: &Self::Input,
        coords: &Coords,
        point: &mut impl FnMut(&Coords) -> LeafMetrics,
    ) -> LeafMetrics {
        price_batch(input, config.max_num_batched_tokens, coords, point)
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        infeasible_mask(grid)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand(|coordinates| {
            let pairs = canonical_pairs(
                coordinates[0] as u32,
                coordinates[1] as u32,
                coordinates[2] as u32,
            )
            .unwrap_or_else(|| vec![(1, 4)]);
            ArgsPayload::new()
                .with("backend", backend)
                .with("query_context_pairs", serde_json::json!(pairs))
                .with("max_model_len", config.max_model_len)
                .with("max_num_batched_tokens", config.max_num_batched_tokens)
                .with("max_logits_bytes", config.max_logits_bytes)
                .with("compress_ratio", config.compress_ratio)
                .with("top_k", config.top_k)
                .with("logits_dtype", config.logits_dtype.as_str())
                .with("index_dtype", config.index_dtype.clone())
        })
    }
}

register_kernel!(DsaCompressedTopkPrefillKernel, DsaCompressedTopkPrefillSpec);
