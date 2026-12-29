//! Compressed sparse MLA prefill over one complete request batch.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::causal_rows;
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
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

/// Cache rows the batch's query rows read, summed over the query rows: each
/// reads its window and, on a compressed layer, the compressed rows before it
/// up to `selected_k`.
fn row_reads(config: &CompressedSparseMlaPrefillKernelConfig, pairs: &[(u32, u32)]) -> f64 {
    pairs
        .iter()
        .map(|&(queries, context)| {
            let window = causal_rows::capped(queries, context, config.window_size);
            let selected = if config.compress_ratio > 1 {
                causal_rows::compressed(queries, context, config.compress_ratio, Some(config.selected_k))
            } else {
                0.0
            };
            window + selected
        })
        .sum()
}

/// Different cache rows among those the batch reads. The simulator does not know
/// which compressed rows an indexer selects: it assumes, as the profiler does,
/// that each query row spreads its `selected_k` evenly over the ones it can see.
fn rows_read(config: &CompressedSparseMlaPrefillKernelConfig, pairs: &[(u32, u32)]) -> f64 {
    pairs
        .iter()
        .map(|&(queries, context)| {
            let window = causal_rows::recent_rows(queries, context, config.window_size);
            let selected = if config.compress_ratio > 1 {
                spread_rows(
                    ((context - queries + 1) / config.compress_ratio).into(),
                    (context / config.compress_ratio).into(),
                    config.selected_k.into(),
                )
            } else {
                0
            };
            window + selected as f64
        })
        .sum()
}

/// Different rows among those selected when each query row that can see
/// `n` rows, for every `n` in `first..=last`, takes all of them up to `k` and
/// past that the rows `j * (n - 1) / (k - 1)`, `j < k`. One more visible row
/// moves a pick by at most one, so pick `j` covers every row between its first
/// and its last place, and both grow with `j`.
fn spread_rows(first: u64, last: u64, k: u64) -> u64 {
    if last <= k {
        return last;
    }
    let first = first.max(k);
    let place = |j: u64, n: u64| j * (n - 1) / (k - 1).max(1);
    let mut covered = 0; // rows below this are counted or not selected
    (0..k)
        .map(|j| {
            let (from, to) = (place(j, first).max(covered), place(j, last) + 1);
            covered = covered.max(to);
            to.saturating_sub(from)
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
    let reads = row_reads(config, &input.query_context_pairs);
    let canonical = |context: u32| {
        canonical_pairs(num_queries, context, launches).map(|pairs| row_reads(config, &pairs))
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

/// The most requests a profiled batch holds: 16 launches of four.
const PROFILED_REQUESTS: usize = 64;

/// The bytes of the batch as the profiler counts them, when it fetches
/// `cache_rows` rows of the cache: q, the padded top-k plus window indices and
/// their lengths, those cache rows, the output, and the max/lse rows.
fn logical_bytes(
    config: &CompressedSparseMlaPrefillKernelConfig,
    input: &CompressedSparseMlaPrefillKernelInput,
    cache_rows: f64,
) -> f64 {
    let heads = f64::from(config.num_heads.get());
    let head_dim = f64::from(config.head_dim.get());
    let queries: f64 = input.query_context_pairs.iter().map(|&(queries, _)| f64::from(queries)).sum();
    let per_query = f64::from(config.q_dtype.size_bytes()) * heads * head_dim
        + 4.0 * f64::from(config.window_size + config.selected_k)
        + 4.0
        + f64::from(config.output_dtype.size_bytes()) * heads * f64::from(config.value_dim.get())
        + 8.0 * heads;
    queries * per_query + f64::from(config.cache_dtype.size_bytes()) * cache_rows * head_dim
}

pub struct CompressedSparseMlaPrefillSpec;

impl KernelSpec for CompressedSparseMlaPrefillSpec {
    type Config = CompressedSparseMlaPrefillKernelConfig;
    type Input = CompressedSparseMlaPrefillKernelInput;

    const KIND: KernelKind = "compressed_sparse_mla_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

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
            Axis::values([1, 32, 128, 512, 2048, 8192, 32768, 65536, 262144, 1048576])
                .into_iter()
                .filter(|&context| context <= f64::from(config.max_model_len))
                .collect(),
            Axis::values([1, 2, 4, 8, 16]),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear(Extrapolation::Sum)
    }

    fn cache_coords(config: &Self::Config, input: &Self::Input) -> Coords {
        let (num_queries, _, launches) = input.work();
        Coords::new([f64::from(num_queries), equivalent_context(config, input), f64::from(launches)])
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

    fn cell_input(cell: &ArgsPayload) -> Option<Self::Input> {
        Some(CompressedSparseMlaPrefillKernelInput { query_context_pairs: causal_rows::cell_pairs(cell) })
    }
}

impl CompressedSparseMlaPrefillSpec {
    /// Requests run four to a launch, one launch after another, so a batch
    /// past the profiled 16 launches is the sum of 64-request batches. Past
    /// the query and context axes the launch keeps its rate over the bytes its
    /// query rows read, a cache row counted for every one that reads it: on H200
    /// the largest measured points sit within 9% of their neighbor's rate and up
    /// to 39% off its TFLOPS.
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        if input.query_context_pairs.len() > PROFILED_REQUESTS {
            return OffGrid::Launches(
                input
                    .query_context_pairs
                    .chunks(PROFILED_REQUESTS)
                    .map(|pairs| CompressedSparseMlaPrefillKernelInput {
                        query_context_pairs: pairs.to_vec(),
                    })
                    .collect(),
            );
        }
        let pairs = &input.query_context_pairs;
        OffGrid::Rate {
            work: logical_bytes(config, input, row_reads(config, pairs)),
            bytes: logical_bytes(config, input, rows_read(config, pairs)),
        }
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
    fn logical_bytes_match_the_profiler() {
        // compressed_sparse_mla_prefill_flashmla.py `moved_bytes`.
        for (ratio, pairs, expected) in [
            (4, vec![(1, 8192); 4], 3_158_032.0),
            (4, vec![(3000, 8192), (500, 500), (2048, 1048576)], 887_421_616.0),
            (128, vec![(3000, 3000), (700, 70000)], 500_849_104.0),
        ] {
            let config = CompressedSparseMlaPrefillKernelConfig { compress_ratio: ratio, ..config() };
            let read = rows_read(&config, &pairs);
            let input = CompressedSparseMlaPrefillKernelInput { query_context_pairs: pairs };
            assert_eq!(logical_bytes(&config, &input, read), expected);
        }
    }

    #[test]
    fn spread_rows_counts_the_rows_that_are_picked() {
        for (first, last, k) in [(0, 0, 4), (1, 3, 4), (2, 9, 4), (4, 4, 4), (50, 50, 7), (50, 61, 7), (3, 400, 16), (300, 400, 1)] {
            let picked: std::collections::BTreeSet<u64> = (first..=last)
                .flat_map(|n| (0..k.min(n)).map(move |j| if n <= k { j } else { j * (n - 1) / (k - 1).max(1) }))
                .collect();
            assert_eq!(spread_rows(first, last, k), picked.len() as u64, "{first} {last} {k}");
        }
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
                let reads = row_reads(&config, &input.query_context_pairs);
                let (queries, _, launches) = input.work();
                let context = equivalent_context(&config, &input).round() as u32;
                let equal = row_reads(&config, &canonical_pairs(queries, context, launches).unwrap());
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
    fn more_than_sixteen_launches_split_into_profiled_batches() {
        let config = config();
        let input = CompressedSparseMlaPrefillKernelInput {
            query_context_pairs: vec![(16, 4096); 130],
        };
        let OffGrid::Launches(launches) =
            CompressedSparseMlaPrefillSpec::off_grid(&config, &CompressedSparseMlaPrefillSpec::sweep_grid(&config), &input, "vllm_flashmla_bf16")
        else {
            panic!("130 requests must split into launches");
        };
        let sizes: Vec<_> = launches
            .iter()
            .map(|l| l.query_context_pairs.len())
            .collect();
        assert_eq!(sizes, [64, 64, 2]);
    }
}
