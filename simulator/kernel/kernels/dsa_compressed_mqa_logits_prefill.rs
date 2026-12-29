//! DSA indexer-prefill MQA logits over compressed keys, for one complete request batch.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::interp::{CoverageFlags, LeafMetrics};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::causal_rows;
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaCompressedPrefillKernelInput {
    pub query_context_pairs: Vec<(u32, u32)>,
}

impl DsaCompressedPrefillKernelInput {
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
        (
            num_queries,
            total_context as f64 / self.query_context_pairs.len() as f64,
            self.query_context_pairs.len() as u32,
        )
    }
}

impl SweepCoords for DsaCompressedPrefillKernelInput {
    fn coords(&self) -> Coords {
        let (num_queries, mean_context, num_requests) = self.work();
        Coords::new([
            f64::from(num_queries),
            mean_context,
            f64::from(num_requests),
        ])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["num_queries", "mean_context", "num_requests"]
    }
}

pub(crate) fn sweep_grid(max_model_len: u32, max_num_batched_tokens: u32) -> SweepGrid {
    SweepGrid::new(vec![
        causal_rows::query_axis(&causal_rows::PREFILL_QUERIES, max_num_batched_tokens),
        Axis::values([4, 32, 128, 512, 2048, 8192, 32768, 65536, 262144, 1048576])
            .into_iter()
            .filter(|&context| context <= f64::from(max_model_len))
            .collect(),
        REQUEST_AXIS.to_vec(),
    ])
}

/// What a batch of short and long requests costs. The requests' keys lie side
/// by side in one logits matrix and each query row works on its own request's
/// span of it, so a request's rows take their share of a full batch of such
/// rows in a matrix of the same width: `requests` for a piece is the matrix's
/// width in its own contexts. No launch ends before the slowest request alone.
///
/// This is an approximation, so the price is flagged `EXTRAPOLATED`. Measured on
/// H200, 2048 rows in all, in us (this price in brackets); over these three it is off by
/// -16% to +26% for the top-k and by -21% to -3% for the logits:
///
/// | rows x context | top-k | logits |
/// |---|---|---|
/// | 1024 x 1024 beside 1024 x 65536 | 62 (59) | 266 (257) |
/// | 1900 x 8192 beside 148 x 65536 | 57 (72) | 121 (95) |
/// | 2000 x 2048 beside 1 x 100000 | 31 (26) | 105 (85) |
///
/// For the top-k the mean context gives 92, 105 and 156.
pub(crate) fn price_batch(
    input: &DsaCompressedPrefillKernelInput,
    max_num_batched_tokens: u32,
    coords: &Coords,
    point: &mut impl FnMut(&Coords) -> LeafMetrics,
) -> LeafMetrics {
    let pairs = &input.query_context_pairs;
    let (num_queries, ..) = input.work();
    let most_queries = causal_rows::PREFILL_QUERIES[causal_rows::PREFILL_QUERIES.len() - 1].min(max_num_batched_tokens);
    let one_context = pairs.iter().all(|&(_, context)| context == pairs[0].1);
    // Past the query axis `off_grid` answers for the whole batch, not for a piece.
    if one_context || num_queries > most_queries {
        return point(coords);
    }
    let matrix: f64 = pairs.iter().map(|&(_, context)| f64::from(context)).sum();
    let mut total = LeafMetrics::ZERO;
    total.coverage |= CoverageFlags::EXTRAPOLATED;
    let mut slowest_alone = 0.0_f32;
    for &(queries, context) in pairs {
        let context = f64::from(context);
        let requests = (matrix / context).min(REQUEST_AXIS[REQUEST_AXIS.len() - 1]);
        let mut share = point(&Coords::new([f64::from(num_queries), context, requests]));
        share.scale((f64::from(queries) / f64::from(num_queries)) as f32);
        total.add(share);
        let alone = point(&Coords::new([f64::from(queries), context, 1.0]));
        total.coverage |= alone.coverage;
        slowest_alone = slowest_alone.max(alone.m.time_ms);
    }
    total.m.time_ms = total.m.time_ms.max(slowest_alone);
    total
}

const REQUEST_AXIS: [f64; 4] = [1.0, 4.0, 16.0, 64.0];

pub(crate) fn canonical_pairs(
    num_queries: u32,
    context: u32,
    num_requests: u32,
) -> Option<Vec<(u32, u32)>> {
    if num_requests == 0 || num_requests > num_queries {
        return None;
    }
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

pub(crate) fn infeasible_mask(grid: &SweepGrid) -> Vec<bool> {
    grid.expand(|coordinates| {
        canonical_pairs(
            coordinates[0] as u32,
            coordinates[1] as u32,
            coordinates[2] as u32,
        )
        .is_none()
    })
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaCompressedMqaLogitsPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
    pub max_logits_bytes: u64,
    pub compress_ratio: u32,
    pub num_heads: Dim,
    pub head_dim: Dim,
    #[compute_dtype]
    pub q_dtype: DType,
    #[kv_dtype]
    pub k_dtype: DType,
    pub k_scale_dtype: DType,
    pub weight_dtype: DType,
    pub output_dtype: DType,
    pub clean_logits: bool,
}

/// (query, compressed key) pairs of the batch: a query scores every key before it.
fn key_pairs(config: &DsaCompressedMqaLogitsPrefillKernelConfig, input: &DsaCompressedPrefillKernelInput) -> f64 {
    input
        .query_context_pairs
        .iter()
        .map(|&(queries, context)| causal_rows::compressed(queries, context, config.compress_ratio, None))
        .sum()
}

/// Keys the batch's launches read, each key once per launch. The launches are
/// those of vLLM's splitter, as the runner makes them
/// (`dsa_compressed_prefill_workload.py`): requests are taken together while
/// their logits and keys fit the buffers, and a request too large for the
/// logits buffer runs its queries in slices. In a launch the last query of each
/// request scores every key the request's other queries score.
fn keys_read(config: &DsaCompressedMqaLogitsPrefillKernelConfig, input: &DsaCompressedPrefillKernelInput) -> f64 {
    let ratio = u64::from(config.compress_ratio);
    let most_logits = config.max_logits_bytes / u64::from(config.output_dtype.size_bytes());
    let most_keys = 40 * u64::from(config.max_model_len) / ratio;
    let requests: Vec<(u64, u64)> =
        input.query_context_pairs.iter().map(|&(queries, context)| (queries.into(), context.into())).collect();
    let mut read = 0;
    let mut rest = requests.as_slice();
    while !rest.is_empty() {
        let (mut taken, mut queries, mut keys) = (0, 0, 0);
        for &(more, context) in rest {
            let (all_queries, all_keys) = (queries + more, keys + context / ratio);
            if taken > 0 && (all_keys > most_keys || all_queries * all_keys > most_logits) {
                break;
            }
            (taken, queries, keys) = (taken + 1, all_queries, all_keys);
        }
        let (launch, later) = rest.split_at(taken);
        rest = later;
        if keys == 0 {
            continue;
        }
        let slice = (most_logits / keys).max(1);
        for start in (0..queries).step_by(slice as usize) {
            let mut before = 0;
            for &(own, context) in launch {
                // The request's queries `before..before + own` that this slice runs.
                let last = (start + slice).min(before + own);
                if last > start.max(before) {
                    read += (context - own + last - before) / ratio;
                }
                before += own;
            }
        }
    }
    read as f64
}

/// The bytes of the batch as the profiler counts them, when it fetches `keys`
/// keys with their scales: q, those keys, one logit per (query, key) pair, and
/// each query's head weights and row bounds.
fn logical_bytes(
    config: &DsaCompressedMqaLogitsPrefillKernelConfig,
    input: &DsaCompressedPrefillKernelInput,
    keys: f64,
) -> f64 {
    let heads = f64::from(config.num_heads.get());
    let head_dim = f64::from(config.head_dim.get());
    let queries: f64 = input.query_context_pairs.iter().map(|&(queries, _)| f64::from(queries)).sum();
    let size = |dtype: DType| f64::from(dtype.size_bytes());
    queries * (size(config.q_dtype) * heads * head_dim + size(config.weight_dtype) * heads + 8.0)
        + keys * (size(config.k_dtype) * head_dim + size(config.k_scale_dtype))
        + key_pairs(config, input) * size(config.output_dtype)
}

pub struct DsaCompressedMqaLogitsPrefillSpec;

impl KernelSpec for DsaCompressedMqaLogitsPrefillSpec {
    type Config = DsaCompressedMqaLogitsPrefillKernelConfig;
    type Input = DsaCompressedPrefillKernelInput;

    const KIND: KernelKind = "dsa_compressed_mqa_logits_prefill";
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
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("q_dtype", config.q_dtype.as_str())
                .with("k_dtype", config.k_dtype.as_str())
                .with("k_scale_dtype", config.k_scale_dtype.as_str())
                .with("weight_dtype", config.weight_dtype.as_str())
                .with("output_dtype", config.output_dtype.as_str())
                .with("clean_logits", config.clean_logits)
        })
    }

    fn cell_input(cell: &ArgsPayload) -> Option<Self::Input> {
        Some(DsaCompressedPrefillKernelInput { query_context_pairs: causal_rows::cell_pairs(cell) })
    }
}

impl DsaCompressedMqaLogitsPrefillSpec {
    /// Past the grid the launches keep their rate over the bytes their queries
    /// read, a key counted for every query that scores it. On H200 the largest
    /// measured points sit closer to their neighbor's rate than to its TFLOPS,
    /// and the 64-request edge already runs in the chunked regime that more
    /// requests stay in.
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        OffGrid::Rate {
            work: logical_bytes(config, input, key_pairs(config, input)),
            bytes: logical_bytes(config, input, keys_read(config, input)),
        }
    }
}

register_kernel!(
    DsaCompressedMqaLogitsPrefillKernel,
    DsaCompressedMqaLogitsPrefillSpec
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SweepCoords;

    #[test]
    fn one_large_request_stays_one_semantic_input() {
        let input = DsaCompressedPrefillKernelInput {
            query_context_pairs: vec![(8192, 1_048_576)],
        };
        assert_eq!(&*input.coords(), &[8192.0, 1_048_576.0, 1.0]);
    }

    #[test]
    fn a_mixed_batch_is_its_requests_shares_and_no_faster_than_the_slowest() {
        // Defect caught: one mean context, which priced 2000 short rows as long as the one beside them.
        let price = |pairs: &[(u32, u32)]| {
            let input = DsaCompressedPrefillKernelInput { query_context_pairs: pairs.to_vec() };
            // A table whose time is its rows times their context, over a start of 100 per 65536 tokens of context.
            let mut table = |at: &Coords| {
                let mut leaf = LeafMetrics::ZERO;
                leaf.m.time_ms = (at[0] * at[1] / 65536.0 + at[1] / 655.36) as f32;
                leaf
            };
            price_batch(&input, 8192, &input.coords(), &mut table).m.time_ms
        };
        let share = |queries: f32, total: f32, context: f32| queries / total * (total * context / 65536.0 + context / 655.36);
        assert!((price(&[(1500, 32768), (548, 65536)]) - share(1500.0, 2048.0, 32768.0) - share(548.0, 2048.0, 65536.0)).abs() < 0.1);
        assert!((price(&[(2000, 2048), (1, 65536)]) - 101.0).abs() < 0.1);
        // Equal contexts read one point.
        assert!((price(&[(1024, 65536); 2]) - 2148.0).abs() < 0.1);
    }

    #[test]
    fn logical_bytes_match_the_profiler() {
        // dsa_compressed_mqa_logits_prefill_deepgemm.py `moved_bytes`: one
        // launch, launches split by query slices, and requests split by keys.
        let config: DsaCompressedMqaLogitsPrefillKernelConfig =
            serde_json::from_value(serde_json::json!({"gpu_name": "NVIDIA H200", "max_model_len": 1048576, "max_num_batched_tokens": 8192, "max_logits_bytes": 536870912, "compress_ratio": 4, "num_heads": 64, "head_dim": 128, "q_dtype": "fp8_e4m3", "k_dtype": "fp8_e4m3", "k_scale_dtype": "fp32", "weight_dtype": "fp32", "output_dtype": "fp32", "clean_logits": false, "backends": ["vllm_deepgemm_fp8"]}))
            .unwrap();
        for (pairs, expected) in [
            (vec![(4, 512); 4], 211_024.0),
            (vec![(2000, 2048), (1, 100000), (3000, 1048576), (6, 6)], 3_396_502_408.0),
            (vec![(8192, 65536); 3], 1_724_227_584.0),
        ] {
            let input = DsaCompressedPrefillKernelInput { query_context_pairs: pairs };
            assert_eq!(logical_bytes(&config, &input, keys_read(&config, &input)), expected);
        }
    }
}
