//! Varlen sparse-MLA prefill over one complete request batch.
//!
//! `flashinfer_trtllm_fp8` issues one FlashInfer decode launch for the whole
//! ragged batch. `vllm_flashmla_upconvert_bf16` is vLLM's FLASHMLA_SPARSE
//! prefill path over the same FP8 cache: gather + upconvert every request's
//! whole context to a BF16 workspace, FlashMLA's BF16 sparse prefill, then the
//! output copy, timed as one boundary. FlashMLA needs 64 or 128 heads and
//! `selected_k` a multiple of its top-k tile; the profiler rejects other
//! shapes (`ProfilerNotImplemented`), which fails the build.
//! Keep every request's `(query_rows, context_len)` pair in `Input` and in the
//! profiler payload: merging requests changes the per-row causal valid counts.
//! The cache projects that topology to total query rows, request count, and the
//! endpoint context of an equal-chunk canonical batch that reads as many cache
//! rows per query row. This preserves every canonical and one-request row, while
//! accounting for the fact that a request's rows span
//! `context - queries + 1 ..= context` rather than all seeing the endpoint.
//! `vllm_flashmla_upconvert_bf16` also gathers every request's whole context,
//! which this endpoint does not carry in a batch of short and long requests.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::causal_rows;
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// The most requests a profiled canonical batch splits into. The production
/// launch has no request dimension (one row per query token), so this bounds
/// only the grid; past it the launch holds the edge's rate (`off_grid`).
const MAX_REQUESTS: usize = 64;

/// The most query rows one TRTLLM-gen launch takes: each row is a batch entry,
/// the batch is the launch grid's z extent (FlashInfer
/// `trtllm/fmha/fmhaKernels.cuh`, `numCtasZ = params.mBatchSize`), and CUDA caps
/// z at 65535. More rows fail the launch.
pub const MAX_LAUNCH_QUERY_ROWS: u32 = 65_535;

/// vLLM FLASHMLA_SPARSE prefill backend (gather + upconvert + FlashMLA).
pub const FLASHMLA_UPCONVERT_BACKEND: &str = "vllm_flashmla_upconvert_bf16";

/// Bytes of one fp8_ds_mla cache row: 512 e4m3, 4 fp32 scales, 64 bf16 RoPE.
const FP8_DS_MLA_ROW_BYTES: f64 = 656.0;

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaSparseMlaPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub num_heads: Dim,
    pub num_kv_heads: Dim,
    pub selected_k: u32,
    pub latent_dim: Dim,
    pub rope_dim: Dim,
    pub value_dim: Dim,
    pub softmax_scale_denominator: u32,
    #[compute_dtype]
    pub q_dtype: DType,
    #[kv_dtype]
    pub cache_dtype: DType,
    pub index_dtype: String,
    pub output_dtype: DType,
    pub index_distribution: String,
    pub cache_layout: String,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaSparseMlaPrefillKernelInput {
    pub query_context_pairs: Vec<(u32, u32)>,
}

impl DsaSparseMlaPrefillKernelInput {
    /// Query rows, requests, and the endpoint context at which an equal split
    /// of those rows reads as many cache rows as this batch. A query row reads
    /// the rows before it, at most `selected_k`, so the cap applies to each
    /// request before the batch is averaged: half the rows at 1024 tokens and
    /// half at 65536 read a mean of 1280 rows, not 2048 (B200: 293 us, and
    /// 407 us for two requests of 65536). When every row reads `selected_k`,
    /// the endpoint is that of the mean context.
    fn work(&self, selected_k: u32) -> (u32, u32, f64) {
        assert!(!self.query_context_pairs.is_empty());

        let (mut num_queries, mut context_sum, mut read_sum) = (0_u32, 0_f64, 0_f64);
        for &(queries, context) in &self.query_context_pairs {
            assert!(queries > 0 && queries <= context);
            num_queries = num_queries
                .checked_add(queries)
                .expect("total query rows must fit u32");
            context_sum += causal_rows::capped(queries, context, u32::MAX);
            read_sum += causal_rows::capped(queries, context, selected_k);
        }

        let num_requests = self.query_context_pairs.len() as u32;
        let rows = f64::from(num_queries) / f64::from(num_requests);
        let cap = f64::from(selected_k);
        // What one request of the equal split reads less than `rows * cap`.
        let short = rows * cap - read_sum / f64::from(num_requests);
        let endpoint = if short <= 0.0 {
            context_sum / f64::from(num_queries) + (rows - 1.0) / 2.0
        } else if short >= rows * (rows - 1.0) / 2.0 {
            // Every row is below the cap.
            cap + (rows - 1.0) / 2.0 - short / rows
        } else {
            // The first `ramp` rows are below it, by 1, 2, ..., `ramp`.
            let ramp = ((8.0 * short + 1.0).sqrt() - 1.0) / 2.0;
            cap - ramp + rows - 1.0
        };
        (num_queries, num_requests, endpoint)
    }
}

impl SweepCoords for DsaSparseMlaPrefillKernelInput {
    fn coords(&self) -> Coords {
        // The cap is in the Config; `cache_coords` owns the real projection.
        let (num_queries, num_requests, context) = self.work(u32::MAX);
        Coords::new([f64::from(num_queries), f64::from(num_requests), context])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["num_queries", "num_requests", "causal_equivalent_context"]
    }
}

fn canonical_pairs(num_queries: u32, num_requests: u32, context: u32) -> Option<Vec<(u32, u32)>> {
    if num_requests == 0 || num_requests > num_queries || num_requests as usize > MAX_REQUESTS {
        return None;
    }
    let base = num_queries / num_requests;
    let remainder = num_queries % num_requests;
    let pairs = (0..num_requests)
        .map(|request| (base + u32::from(request < remainder), context))
        .collect::<Vec<_>>();
    pairs
        .iter()
        .all(|&(queries, _)| queries <= context)
        .then_some(pairs)
}

/// `(row reads, rows)` of the cache: every query row's selected rows, and the
/// different rows among them. The simulator does not know which rows an
/// indexer selects: it assumes the `selected_k` most recent ones, as the
/// profiled `recent_contiguous` rows do.
fn cache_rows(config: &DsaSparseMlaPrefillKernelConfig, input: &DsaSparseMlaPrefillKernelInput) -> (f64, f64) {
    input.query_context_pairs.iter().fold((0.0, 0.0), |(reads, rows), &(queries, context)| {
        (
            reads + causal_rows::capped(queries, context, config.selected_k),
            rows + causal_rows::recent_rows(queries, context, config.selected_k),
        )
    })
}

/// The bytes of this launch as the profiler counts them, when it fetches
/// `cache_rows` rows of the cache: q, the per-row top-k indices, those cache
/// rows, the output, and the max/lse
/// rows. Every term but the cache read scales with query rows. The FlashMLA
/// backend counts as its runner does: BF16 q and workspace reads, a 4-byte
/// `topk_length` per row, the gather of every context token (fp8_ds_mla read
/// plus BF16 write), and the output copy.
fn logical_bytes(
    config: &DsaSparseMlaPrefillKernelConfig,
    input: &DsaSparseMlaPrefillKernelInput,
    backend: &str,
    cache_rows: f64,
) -> f64 {
    if backend == FLASHMLA_UPCONVERT_BACKEND {
        return flashmla_logical_bytes(config, input, cache_rows);
    }
    let heads = f64::from(config.num_heads.get());
    let score_dim = f64::from(config.latent_dim.get() + config.rope_dim.get());
    let value_dim = f64::from(config.value_dim.get());
    let queries: f64 = input.query_context_pairs.iter().map(|&(queries, _)| f64::from(queries)).sum();
    let per_query = f64::from(config.q_dtype.size_bytes()) * heads * score_dim
        + 4.0 * f64::from(config.selected_k)
        + f64::from(config.output_dtype.size_bytes()) * heads * value_dim
        + 8.0 * heads;
    queries * per_query + f64::from(config.cache_dtype.size_bytes()) * cache_rows * score_dim
}

fn flashmla_logical_bytes(
    config: &DsaSparseMlaPrefillKernelConfig,
    input: &DsaSparseMlaPrefillKernelInput,
    cache_rows: f64,
) -> f64 {
    let heads = f64::from(config.num_heads.get());
    let score_dim = f64::from(config.latent_dim.get() + config.rope_dim.get());
    let value_dim = f64::from(config.value_dim.get());
    let (mut queries, mut context_rows) = (0.0, 0.0);
    for &(request_queries, context) in &input.query_context_pairs {
        queries += f64::from(request_queries);
        context_rows += f64::from(context);
    }
    let per_query = 2.0 * heads * score_dim
        + 4.0 * f64::from(config.selected_k)
        + 4.0
        + 2.0 * heads * value_dim
        + 8.0 * heads
        + 4.0 * heads * value_dim;
    queries * per_query
        + 2.0 * cache_rows * score_dim
        + context_rows * (FP8_DS_MLA_ROW_BYTES + 2.0 * score_dim)
}

pub struct DsaSparseMlaPrefillSpec;

impl KernelSpec for DsaSparseMlaPrefillSpec {
    type Config = DsaSparseMlaPrefillKernelConfig;
    type Input = DsaSparseMlaPrefillKernelInput;

    const KIND: KernelKind = "dsa_sparse_mla_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.max_model_len > 0, "max_model_len must be positive");
        anyhow::ensure!(config.softmax_scale_denominator > 0, "softmax_scale_denominator must be positive");
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::values([1, 8, 24, 64, 128, 256, 512, 1024, 1536, 2048, 8192]),
            Axis::values([1, 2, 4, 8, 16, 64]),
            Axis::values([
                1, 32, 128, 192, 256, 512, 1024, 2048, 4096, 8192, 65536, 1048576,
            ])
            .into_iter()
            .filter(|&context| context <= f64::from(config.max_model_len))
            .collect(),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear(Extrapolation::Sum)
    }

    fn cache_coords(config: &Self::Config, input: &Self::Input) -> Coords {
        let (num_queries, num_requests, context) = input.work(config.selected_k);
        Coords::new([f64::from(num_queries), f64::from(num_requests), context])
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_3d(|num_queries, num_requests, context| {
            canonical_pairs(num_queries as u32, num_requests as u32, context as u32).is_none()
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_3d(|num_queries, num_requests, context| {
            let pairs = canonical_pairs(num_queries as u32, num_requests as u32, context as u32)
                .unwrap_or_else(|| vec![(1, 1)]);
            ArgsPayload::new()
                .with("backend", backend)
                .with("query_context_pairs", serde_json::json!(pairs))
                .with("num_heads", config.num_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("selected_k", config.selected_k)
                .with("latent_dim", config.latent_dim.get())
                .with("rope_dim", config.rope_dim.get())
                .with("value_dim", config.value_dim.get())
                .with(
                    "softmax_scale",
                    1.0 / f64::from(config.softmax_scale_denominator),
                )
                .with("q_dtype", config.q_dtype.as_str())
                .with("cache_dtype", config.cache_dtype.as_str())
                .with("index_dtype", config.index_dtype.clone())
                .with("output_dtype", config.output_dtype.as_str())
                .with("index_distribution", config.index_distribution.clone())
                .with("cache_layout", config.cache_layout.clone())
        })
    }

    fn cell_input(cell: &ArgsPayload) -> Option<Self::Input> {
        Some(DsaSparseMlaPrefillKernelInput { query_context_pairs: causal_rows::cell_pairs(cell) })
    }
}

impl DsaSparseMlaPrefillSpec {
    /// Past the grid the launch keeps its rate over the bytes its rows read,
    /// a cache row counted for every query row that reads it: one row per query
    /// token with no request dimension, it streams the cache rows each row
    /// selects, from L2 when another row fetched them. B200 measurements up to
    /// 65535 rows and 512 requests stay within 7% of the edge's rate while its
    /// TFLOPS moves by 30%.
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        let (reads, rows) = cache_rows(config, input);
        OffGrid::Rate {
            work: logical_bytes(config, input, backend, reads),
            bytes: logical_bytes(config, input, backend, rows),
        }
    }
}

register_kernel!(DsaSparseMlaPrefillKernel, DsaSparseMlaPrefillSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn config() -> DsaSparseMlaPrefillKernelConfig {
        DsaSparseMlaPrefillKernelConfig {
            backends: vec!["flashinfer_trtllm_fp8"],
            gpu_name: "NVIDIA B200".to_string(),
            max_model_len: 1_048_576,
            num_heads: 16.into(),
            num_kv_heads: 1.into(),
            selected_k: 2048,
            latent_dim: 512.into(),
            rope_dim: 64.into(),
            value_dim: 512.into(),
            softmax_scale_denominator: 16,
            q_dtype: DType::Fp8E4m3,
            cache_dtype: DType::Fp8E4m3,
            index_dtype: "int32".to_string(),
            output_dtype: DType::Bf16,
            index_distribution: "recent_contiguous".to_string(),
            cache_layout: "hnd_paged_mqa_fp8_latent_rope".to_string(),
        }
    }

    #[test]
    fn ragged_batch_uses_causal_equivalent_context() {
        let input = DsaSparseMlaPrefillKernelInput {
            query_context_pairs: vec![(8, 128), (16, 256)],
        };
        assert_eq!(input.coords()[0], 24.0);
        assert_eq!(input.coords()[1], 2.0);
        assert!((input.coords()[2] - 212.666_666_666_666_66).abs() < 1e-6);
    }

    #[test]
    fn the_cap_applies_to_each_request_before_the_batch_is_averaged() {
        // Defect caught: a long request's context past `selected_k` making up for a short one's.
        let config = config();
        let endpoint = |pairs: &[(u32, u32)]| {
            DsaSparseMlaPrefillSpec::cache_coords(&config, &DsaSparseMlaPrefillKernelInput { query_context_pairs: pairs.to_vec() })[2]
        };
        for (long, short) in [(65536, 1024), (100_000, 2048), (8192, 1500)] {
            let mixed = [(1024, short), (1024, long)];
            let reads: f64 = mixed.iter().map(|&(q, c)| causal_rows::capped(q, c, 2048)).sum();
            let context = endpoint(&mixed).round() as u32;
            let equal = 2.0 * causal_rows::capped(1024, context, 2048);
            assert!((equal / reads - 1.0).abs() < 1e-3, "{mixed:?} reads {reads}, two requests of {context} read {equal}");
        }
        // A batch of one shape is its own equal split.
        for (queries, context) in [(1024, 1024), (1024, 2048), (1024, 2500), (1024, 3071), (1024, 65536), (1, 1)] {
            let point = endpoint(&[(queries, context), (queries, context)]);
            assert!((point - f64::from(context)).abs() < 1e-6, "{context} -> {point}");
        }
    }

    #[test]
    fn one_request_keeps_the_canonical_context_coordinate() {
        let input = DsaSparseMlaPrefillKernelInput {
            query_context_pairs: vec![(2048, 8192)],
        };
        assert_eq!(&*input.coords(), &[2048.0, 1.0, 8192.0]);
    }

    #[test]
    fn rounded_spec5_prefill_keeps_every_query_row() {
        let input = DsaSparseMlaPrefillKernelInput {
            query_context_pairs: vec![(8196, 16384)],
        };
        assert_eq!(&*input.coords(), &[8196.0, 1.0, 16384.0]);
    }

    #[test]
    fn canonical_payload_matches_python_schema() {
        let config = config();
        let grid = SweepGrid::new(vec![
            Axis::values([24]),
            Axis::values([2]),
            Axis::values([192]),
        ]);
        let payload =
            &DsaSparseMlaPrefillSpec::enumerate(&config, &grid, "flashinfer_trtllm_fp8")[0];
        let fields = payload.fields();

        assert_eq!(fields.len(), 15);
        assert_eq!(
            fields.get("query_context_pairs"),
            Some(&serde_json::json!([[12, 192], [12, 192]]))
        );
        assert_eq!(fields.get("softmax_scale"), Some(&Value::from(0.0625)));
        assert_eq!(fields.get("q_dtype"), Some(&Value::from("fp8_e4m3")));
        assert_eq!(fields.get("output_dtype"), Some(&Value::from("bf16")));
    }

    #[test]
    fn sweep_keeps_the_measured_b200_ramp_anchors() {
        let grid = DsaSparseMlaPrefillSpec::sweep_grid(&config());
        assert_eq!(
            grid.axes()[0],
            [1.0, 8.0, 24.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 1536.0, 2048.0, 8192.0]
        );
        assert_eq!(grid.axes()[1], [1.0, 2.0, 4.0, 8.0, 16.0, 64.0]);
        assert_eq!(
            grid.axes()[2],
            [
                1.0, 32.0, 128.0, 192.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 65536.0,
                1048576.0
            ]
        );
    }

    #[test]
    fn logical_bytes_match_the_profiler() {
        // profiling/runners/attention/dsa_sparse_mla_attention.py `_logical_bytes`
        // with q_bytes=1, cache_bytes=1, 16 heads, one (2, 3) request, whose
        // rows read 2+3 rows of the cache, 3 different ones:
        // 1*2*16*576 + 4*2*2048 + 3*576 + 2*2*16*512 + 8*2*16.
        let input = DsaSparseMlaPrefillKernelInput {
            query_context_pairs: vec![(2, 3)],
        };
        assert_eq!(cache_rows(&config(), &input), (5.0, 3.0));
        assert_eq!(
            logical_bytes(&config(), &input, "flashinfer_trtllm_fp8", 3.0),
            18432.0 + 16384.0 + 1728.0 + 32768.0 + 256.0
        );
    }

    #[test]
    fn flashmla_logical_bytes_match_the_profiler() {
        // profiling/runners/attention/dsa_sparse_mla_prefill_flashmla.py
        // `_logical_bytes`, 16 heads, one (2, 3) request: BF16 q, indices,
        // topk_length, BF16 workspace reads of the 3 different rows, output,
        // max/lse, the output copy, and the gather of 3 context tokens.
        let input = DsaSparseMlaPrefillKernelInput {
            query_context_pairs: vec![(2, 3)],
        };
        let expected = 2.0 * 2.0 * 16.0 * 576.0
            + 4.0 * 2.0 * 2048.0
            + 4.0 * 2.0
            + 2.0 * 3.0 * 576.0
            + 2.0 * 2.0 * 16.0 * 512.0
            + 8.0 * 2.0 * 16.0
            + 4.0 * 2.0 * 16.0 * 512.0
            + 3.0 * (656.0 + 2.0 * 576.0);
        assert_eq!(
            logical_bytes(&config(), &input, FLASHMLA_UPCONVERT_BACKEND, 3.0),
            expected
        );
    }

    #[test]
    fn impossible_request_topology_is_masked() {
        let config = config();
        let grid = SweepGrid::new(vec![
            Axis::values([1]),
            Axis::values([2]),
            Axis::values([1]),
        ]);
        assert_eq!(
            DsaSparseMlaPrefillSpec::infeasible_mask(&config, &grid),
            vec![true]
        );
    }
}
