//! Compressed sparse MLA prefill over one complete request batch.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::causal_rows;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompressedSparseMlaPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
    pub prefill_chunk_size: u32,
    pub compress_ratio: u32,
    pub window_size: u32,
    pub selected_k: u32,
    pub selected_index_pattern: String,
    pub num_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    pub value_dim: Dim,
    #[compute_dtype]
    pub q_dtype: DType,
    #[kv_dtype]
    pub cache_dtype: DType,
    pub index_dtype: String,
    pub output_dtype: DType,
    pub cache_layout: String,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompressedSparseMlaPrefillKernelInput {
    pub query_context_pairs: Vec<(u32, u32)>,
}

impl CompressedSparseMlaPrefillKernelInput {
    fn work(&self) -> (u32, f64, u32) {
        assert!(!self.query_context_pairs.is_empty());
        let mut num_queries = 0_u32;
        let mut total_context = 0_u64;
        for &(queries, context) in &self.query_context_pairs {
            assert!(queries > 0 && queries <= context);
            num_queries = num_queries
                .checked_add(queries)
                .expect("query total must fit u32");
            total_context += u64::from(context);
        }
        let mean_context = total_context as f64 / self.query_context_pairs.len() as f64;
        let physical_launches = self.query_context_pairs.len().div_ceil(4) as u32;
        (num_queries, mean_context, physical_launches)
    }
}

impl SweepCoords for CompressedSparseMlaPrefillKernelInput {
    fn coords(&self) -> Coords {
        // What a row reads is in the Config; `cache_coords` owns the real projection.
        let (num_queries, mean_context, physical_launches) = self.work();
        Coords::new([
            f64::from(num_queries),
            mean_context,
            f64::from(physical_launches),
        ])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["num_queries", "equivalent_context", "physical_launches"]
    }
}

/// Cache rows the batch reads: each query row reads its window and, on a
/// compressed layer, the compressed rows before it up to `selected_k`.
fn rows_read(config: &CompressedSparseMlaPrefillKernelConfig, pairs: &[(u32, u32)]) -> f64 {
    pairs
        .iter()
        .map(|&(queries, context)| {
            let window = causal_rows::capped(queries, context, config.window_size);
            let selected = if config.compress_ratio > 1 {
                causal_rows::compressed(queries, context, config.compress_ratio, config.selected_k)
            } else {
                0.0
            };
            window + selected
        })
        .sum()
}

/// The context at which the canonical batch of the same queries and launches
/// reads as many cache rows as this one. The caps apply to each request, so
/// the mean context is wrong for short and long requests together (H200,
/// ratio 4: 1024 rows at 1024 tokens and 1024 at 65536 take 262 us, two
/// requests of the mean 33280 take 327), and for one request priced from a
/// four-request row. It is the answer when it reads the same rows, as in a
/// canonical batch and where every row reads its cap.
fn equivalent_context(
    config: &CompressedSparseMlaPrefillKernelConfig,
    input: &CompressedSparseMlaPrefillKernelInput,
) -> f64 {
    let (num_queries, mean_context, launches) = input.work();
    let reads = rows_read(config, &input.query_context_pairs);
    let canonical = |context: u32| {
        canonical_pairs(num_queries, context, launches).map(|pairs| rows_read(config, &pairs))
    };
    if canonical(mean_context.round() as u32) == Some(reads) {
        return mean_context;
    }
    let (mut low, mut high) = (0, config.max_model_len);
    while low + 1 < high {
        let middle = low + (high - low) / 2;
        if canonical(middle).is_some_and(|rows| rows >= reads) {
            high = middle;
        } else {
            low = middle;
        }
    }
    f64::from(high)
}

fn request_count(num_queries: u32, physical_launches: u32) -> Option<u32> {
    let minimum = 4 * (physical_launches - 1) + 1;
    (num_queries >= minimum).then(|| num_queries.min(4 * physical_launches))
}

fn canonical_pairs(
    num_queries: u32,
    context: u32,
    physical_launches: u32,
) -> Option<Vec<(u32, u32)>> {
    let num_requests = request_count(num_queries, physical_launches)?;
    let base = num_queries / num_requests;
    let remainder = num_queries % num_requests;
    let pairs = (0..num_requests)
        .map(|request| {
            let queries = base + u32::from(request < remainder);
            (queries, context)
        })
        .collect::<Vec<_>>();
    pairs
        .iter()
        .all(|&(queries, _)| queries <= context)
        .then_some(pairs)
}

/// The context points the kernel is measured at, up to `max_model_len`.
const CONTEXTS: [u32; 10] = [1, 32, 128, 512, 2048, 8192, 32768, 65536, 262144, 1048576];

pub struct CompressedSparseMlaPrefillSpec;

impl KernelSpec for CompressedSparseMlaPrefillSpec {
    type Config = CompressedSparseMlaPrefillKernelConfig;
    type Input = CompressedSparseMlaPrefillKernelInput;

    const KIND: KernelKind = "compressed_sparse_mla_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // Neither is a kernel limit: the runner takes any chunk and any positive top-k (`compressed_sparse_mla_prefill_flashmla.py`).
        anyhow::ensure!(config.prefill_chunk_size == 4, "prefill_chunk_size is measured at 4 requests only, got {}", config.prefill_chunk_size);
        let selected_k = if config.compress_ratio == 1 { 0 } else { 512 };
        anyhow::ensure!(
            config.selected_k == selected_k,
            "compress_ratio {} is measured at selected_k {selected_k} only, got {}",
            config.compress_ratio,
            config.selected_k
        );
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            causal_rows::query_axis(&causal_rows::PREFILL_QUERIES, config.max_num_batched_tokens),
            causal_rows::context_axis(&CONTEXTS, config.max_model_len),
            Axis::values([1, 2, 4, 8, 16]),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear(Extrapolation::Sum)
    }

    fn cache_coords(config: &Self::Config, input: &Self::Input) -> Coords {
        let (num_queries, _, launches) = input.work();
        let compressed = if config.compress_ratio > 1 { config.selected_k * config.compress_ratio } else { 0 };
        let requests = request_count(num_queries, launches).expect("every request has a query row");
        let context = causal_rows::within_axis(
            equivalent_context(config, input),
            causal_rows::last_context(&CONTEXTS, config.max_model_len),
            num_queries.div_ceil(requests),
            config.window_size.max(compressed),
        );
        Coords::new([f64::from(num_queries), context, f64::from(launches)])
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand(|coordinates| {
            canonical_pairs(
                coordinates[0] as u32,
                coordinates[1] as u32,
                coordinates[2] as u32,
            )
            .is_none()
        })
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
            .unwrap_or_else(|| vec![(1, 1)]);
            ArgsPayload::new()
                .with("backend", backend)
                .with("query_context_pairs", serde_json::json!(pairs))
                .with("max_model_len", config.max_model_len)
                .with("max_num_batched_tokens", config.max_num_batched_tokens)
                .with("prefill_chunk_size", config.prefill_chunk_size)
                .with("compress_ratio", config.compress_ratio)
                .with("window_size", config.window_size)
                .with("selected_k", config.selected_k)
                .with(
                    "selected_index_pattern",
                    config.selected_index_pattern.clone(),
                )
                .with("num_heads", config.num_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("value_dim", config.value_dim.get())
                .with(
                    "softmax_scale",
                    1.0 / f64::from(config.head_dim.get()).sqrt(),
                )
                .with("q_dtype", config.q_dtype.as_str())
                .with("cache_dtype", config.cache_dtype.as_str())
                .with("index_dtype", config.index_dtype.clone())
                .with("output_dtype", config.output_dtype.as_str())
                .with("cache_layout", config.cache_layout.clone())
        })
    }
}

register_kernel!(
    CompressedSparseMlaPrefillKernel,
    CompressedSparseMlaPrefillSpec
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SweepCoords;

    fn config() -> CompressedSparseMlaPrefillKernelConfig {
        serde_json::from_value(serde_json::json!({"gpu_name": "NVIDIA H200", "max_model_len": 1048576, "max_num_batched_tokens": 8192, "prefill_chunk_size": 4, "compress_ratio": 4, "window_size": 128, "selected_k": 512, "selected_index_pattern": "request_local_topk_plus_swa", "num_heads": 64, "num_kv_heads": 1, "head_dim": 512, "value_dim": 512, "q_dtype": "bf16", "cache_dtype": "bf16", "index_dtype": "int32", "output_dtype": "bf16", "cache_layout": "request_slot_major_flat_mqa_bf16_d512", "backends": ["vllm_flashmla_bf16"]})).unwrap()
    }

    #[test]
    fn five_requests_remain_one_input_with_two_physical_launches() {
        let input = CompressedSparseMlaPrefillKernelInput {
            query_context_pairs: vec![(4, 256), (3, 129), (2, 64), (1, 32), (5, 257)],
        };
        assert_eq!(input.coords()[0], 15.0);
        assert_eq!(input.coords()[2], 2.0);
    }

    #[test]
    fn a_batch_is_priced_at_the_context_that_reads_as_many_rows() {
        // Defect caught: the mean context, which lets a long request's rows past its cap make up for a short one's.
        for (compress_ratio, selected_k) in [(1, 0), (4, 512), (128, 512)] {
            let config = CompressedSparseMlaPrefillKernelConfig { compress_ratio, selected_k, ..config() };
            for pairs in [
                vec![(1024, 1024), (1024, 65536)],
                vec![(2000, 2048), (1, 100_000)],
                vec![(2048, 2048)],
            ] {
                let input = CompressedSparseMlaPrefillKernelInput { query_context_pairs: pairs };
                let reads = rows_read(&config, &input.query_context_pairs);
                let (queries, _, launches) = input.work();
                let context = equivalent_context(&config, &input).round() as u32;
                let equal = rows_read(&config, &canonical_pairs(queries, context, launches).unwrap());
                assert!((equal / reads - 1.0).abs() < 0.01, "ratio {compress_ratio} {input:?} reads {reads}, equal requests of {context} read {equal}");
            }
            // A measured batch keeps its own point.
            for context in [512, 2048, 8192, 65536, 1_048_576] {
                let input = CompressedSparseMlaPrefillKernelInput { query_context_pairs: canonical_pairs(2048, context, 1).unwrap() };
                assert_eq!(equivalent_context(&config, &input), f64::from(context));
            }
        }
    }

    #[test]
    fn a_context_past_the_axis_keeps_its_end_once_every_row_reads_its_cap() {
        // Defect caught: a launch that reads the same rows priced as more work because its context is longer.
        let context = |compress_ratio: u32, max_model_len: u32, pairs: Vec<(u32, u32)>| {
            let selected_k = if compress_ratio == 1 { 0 } else { 512 };
            let config = CompressedSparseMlaPrefillKernelConfig { compress_ratio, selected_k, max_model_len, ..config() };
            CompressedSparseMlaPrefillSpec::cache_coords(&config, &CompressedSparseMlaPrefillKernelInput { query_context_pairs: pairs })[1]
        };
        // 4:1 fills 512 at 2048 tokens; the axis ends at 65536 for a limit of 131072.
        assert_eq!(context(4, 131_072, vec![(2048, 131_072)]), 65536.0);
        // 128:1 fills 512 at 65536 tokens: at the axis's end four requests of one row have it, of two rows not.
        assert_eq!(context(128, 131_072, vec![(1, 131_072); 4]), 65536.0);
        assert_eq!(context(128, 131_072, vec![(2, 131_072); 4]), 131_072.0);
        // The window alone fills at 128 tokens.
        assert_eq!(context(1, 131_072, vec![(2048, 131_072)]), 65536.0);
    }
}
