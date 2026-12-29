//! DSA indexer-prefill top-k over compressed keys, for one complete request batch.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::interp::LeafMetrics;
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::causal_rows;
use crate::kernels::dsa_compressed_mqa_logits_prefill::{
    canonical_pairs, infeasible_mask, price_batch, sweep_grid, DsaCompressedPrefillKernelInput,
};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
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

/// The profiler's logical bytes: each (query, compressed key) logit read, each
/// query's row bounds, and its top-k indices written.
fn logical_bytes(
    config: &DsaCompressedTopkPrefillKernelConfig,
    input: &DsaCompressedPrefillKernelInput,
) -> f64 {
    let (mut queries, mut pairs) = (0.0, 0.0);
    for &(request_queries, context) in &input.query_context_pairs {
        queries += f64::from(request_queries);
        pairs += causal_rows::compressed(request_queries, context, config.compress_ratio, None);
    }
    f64::from(config.logits_dtype.size_bytes()) * pairs
        + 8.0 * queries
        + 4.0 * queries * f64::from(config.top_k)
}

pub struct DsaCompressedTopkPrefillSpec;

impl KernelSpec for DsaCompressedTopkPrefillSpec {
    type Config = DsaCompressedTopkPrefillKernelConfig;
    type Input = DsaCompressedPrefillKernelInput;

    const KIND: KernelKind = "dsa_compressed_topk_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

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

impl DsaCompressedTopkPrefillSpec {
    /// Past the grid the top-k holds its bandwidth, the only rate the profiler
    /// reports for it. That was chosen on rows timed on increasing scores. On the
    /// normal scores of today's rows a straight line through the last two points
    /// predicts the largest H200 points better: median error 3% against 5% along
    /// queries, 13% against 18% along context, 9% against 42% along requests.
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        OffGrid::Bandwidth(logical_bytes(config, input))
    }
}

register_kernel!(DsaCompressedTopkPrefillKernel, DsaCompressedTopkPrefillSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_bytes_match_the_profiler() {
        // profiling/runners/attention/dsa_compressed_topk_prefill_cuda.py:
        // 4 * valid_key_pairs + 8 * queries + 4 * queries * top_k. Four (4, 512)
        // requests read 127 + 127 + 127 + 128 C4 keys each.
        let config = DsaCompressedTopkPrefillKernelConfig {
            backends: vec!["vllm_cuda"],
            gpu_name: "NVIDIA H200".to_string(),
            max_model_len: 1_048_576,
            max_num_batched_tokens: 8192,
            max_logits_bytes: 512 * 1024 * 1024,
            compress_ratio: 4,
            top_k: 512,
            logits_dtype: DType::Fp32,
            index_dtype: "int32".to_string(),
        };
        let input = DsaCompressedPrefillKernelInput {
            query_context_pairs: vec![(4, 512); 4],
        };
        assert_eq!(
            logical_bytes(&config, &input),
            4.0 * 2036.0 + 8.0 * 16.0 + 4.0 * 16.0 * 512.0
        );
    }
}
