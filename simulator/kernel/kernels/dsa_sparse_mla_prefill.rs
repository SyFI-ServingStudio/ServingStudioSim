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
//!
//! `vllm_nvfp4_gather_flash_attention` is vLLM's prefill over an NVFP4 cache: gather
//! the rows every request reads into one FP8 workspace, remap the top-k ids to it,
//! FlashAttention's one-CTA kernel, zero the empty rows. It has a grid of its own
//! ([`gather_grid`]) over the query rows and the rows gathered beyond them:
//!
//! - The attention kernel runs all `selected_k` slots, masked or not: B200, 2,048
//!   queries, 373.9 us at a 2,048-token context against 371.9 us for the whole
//!   sequence at 4,096. So the causal ramp is not a coordinate.
//! - The gather grows with the summed contexts, however many requests they are of:
//!   371.9 us at 4,096 rows, 383.3 at 65,536, 395.4 at 131,070, and 390.7 for two
//!   requests of 90,000 together.
//! - One CTA takes one query row, so the time steps with each wave of SMs, about
//!   26 us at `selected_k` 2,048.
//!
//! One workspace holds [`gather_workspace_rows`]; a batch that needs more runs as
//! several launches, which [`KernelSpec::price`] adds. A sliding window is a config
//! with the window as `selected_k` and, per request, the span its queries reach
//! (`min(context, queries + window - 1)`) as the context.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::interp::LeafMetrics;
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::causal_rows;
use crate::kernels::engine::{sm_count, BackendGrid, Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// The most requests a profiled canonical batch splits into. The production
/// launch has no request dimension (one row per query token), so this bounds
/// only the grid.
const MAX_REQUESTS: usize = 64;

/// The most query rows one TRTLLM-gen launch takes: each row is a batch entry,
/// the batch is the launch grid's z extent (FlashInfer
/// `trtllm/fmha/fmhaKernels.cuh`, `numCtasZ = params.mBatchSize`), and CUDA caps
/// z at 65535. More rows fail the launch.
pub const MAX_LAUNCH_QUERY_ROWS: u32 = 65_535;

/// vLLM FLASHMLA_SPARSE prefill backend (gather + upconvert + FlashMLA).
pub const FLASHMLA_UPCONVERT_BACKEND: &str = "vllm_flashmla_upconvert_bf16";

/// vLLM's prefill over an NVFP4 cache (gather to FP8 + FlashAttention).
pub const NVFP4_GATHER_BACKEND: &str = "vllm_nvfp4_gather_flash_attention";

/// The paged cache with NVFP4 latents and FP8 RoPE values (vLLM `nvfp4_ds_mla`).
pub const NVFP4_LATENT_CACHE_LAYOUT: &str = "paged_mqa_nvfp4_latent_fp8_rope";

/// Refuses another cache than the one the NVFP4 sparse-MLA backends read.
pub(crate) fn ensure_nvfp4_cache(backend: &str, cache_dtype: DType, cache_layout: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        cache_dtype == DType::Nvfp4E2m1 && cache_layout == NVFP4_LATENT_CACHE_LAYOUT,
        "{backend} reads an nvfp4_e2m1 cache laid out as {NVFP4_LATENT_CACHE_LAYOUT}, not {} as {cache_layout}",
        cache_dtype.as_str()
    );
    Ok(())
}

/// Rows one gather workspace holds (vLLM `_nvfp4_fa4_chunk_max_kv`).
pub fn gather_workspace_rows(max_model_len: u32) -> u32 {
    max_model_len.max(max_model_len.saturating_mul(4).min(524_288))
}

/// The batch's launches: requests in order, each launch with as many as its
/// workspace holds (vLLM `split_prefill_chunks`).
fn gather_launches(pairs: &[(u32, u32)], workspace_rows: u32) -> Vec<&[(u32, u32)]> {
    let (mut launches, mut start, mut rows) = (Vec::new(), 0, 0_u64);
    for (index, &(_, context)) in pairs.iter().enumerate() {
        if index > start && rows + u64::from(context) > u64::from(workspace_rows) {
            launches.push(&pairs[start..index]);
            (start, rows) = (index, 0);
        }
        rows += u64::from(context);
    }
    launches.push(&pairs[start..]);
    launches
}

/// Waves of query rows the gather backend's grid brackets: 2,072 rows on B200's
/// 148 SMs, where one more adds 7%.
const GATHER_WAVES: u32 = 14;

/// Query rows and rows gathered beyond them. Every cell is one request of
/// `queries + beyond` rows, which is a launch at any size.
fn gather_grid(config: &DsaSparseMlaPrefillKernelConfig) -> SweepGrid {
    let sms = sm_count(&config.gpu_name).expect("validate_config checks the SM count");
    let workspace = gather_workspace_rows(config.max_model_len);
    let beyond = [0, 2048, 8192, 32768, 65536, 131072, 262144, 524288].into_iter().filter(|&rows| rows < workspace).chain([workspace]);
    SweepGrid::new(vec![
        Axis::sorted([Axis::values([1, 4096, 8192]), Axis::wave_edges(sms, GATHER_WAVES)]),
        Axis::values(beyond),
    ])
}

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

impl DsaSparseMlaPrefillKernelConfig {
    fn gathers_nvfp4(&self) -> bool {
        self.backends.contains(&NVFP4_GATHER_BACKEND)
    }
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

/// The context points the kernel is measured at, up to `max_model_len`.
const CONTEXTS: [u32; 12] = [1, 32, 128, 192, 256, 512, 1024, 2048, 4096, 8192, 65536, 1048576];

/// A gather backend's launch in the kind's coordinates, its context the mean of the
/// requests' own: the rows gathered are what count, not how many of them a row reads.
fn gather_coords(pairs: &[(u32, u32)]) -> Coords {
    assert!(!pairs.is_empty() && pairs.iter().all(|&(queries, context)| queries > 0 && queries <= context));
    let sum = |size: fn(&(u32, u32)) -> u32| pairs.iter().map(|pair| f64::from(size(pair))).sum::<f64>();
    let requests = pairs.len() as f64;
    Coords::new([sum(|pair| pair.0), requests, sum(|pair| pair.1) / requests])
}

fn payload(config: &DsaSparseMlaPrefillKernelConfig, backend: &'static str, pairs: &[(u32, u32)]) -> ArgsPayload {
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
}

pub struct DsaSparseMlaPrefillSpec;

impl KernelSpec for DsaSparseMlaPrefillSpec {
    type Config = DsaSparseMlaPrefillKernelConfig;
    type Input = DsaSparseMlaPrefillKernelInput;

    const KIND: KernelKind = "dsa_sparse_mla_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.max_model_len > 0, "max_model_len must be positive");
        anyhow::ensure!(config.softmax_scale_denominator > 0, "softmax_scale_denominator must be positive");
        if config.gathers_nvfp4() {
            anyhow::ensure!(config.backends.len() == 1, "{NVFP4_GATHER_BACKEND} reads another cache than the other backends, got {:?}", config.backends);
            ensure_nvfp4_cache(NVFP4_GATHER_BACKEND, config.cache_dtype, &config.cache_layout)?;
            // vLLM `_supports_nvfp4_fa4_prefill` and `_can_use_nvfp4_fa4_prefill`.
            anyhow::ensure!(
                config.num_heads.get() <= 64 && config.selected_k > 0 && config.selected_k % 128 == 0,
                "{NVFP4_GATHER_BACKEND} needs at most 64 heads and selected_k a multiple of 128, got {} and {}",
                config.num_heads.get(),
                config.selected_k
            );
            sm_count(&config.gpu_name)?;
        }
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::values([1, 8, 24, 64, 128, 256, 512, 1024, 1536, 2048, 8192]),
            Axis::values([1, 2, 4, 8, 16, 64]),
            causal_rows::context_axis(&CONTEXTS, config.max_model_len),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear(Extrapolation::Sum)
    }

    fn cache_coords(config: &Self::Config, input: &Self::Input) -> Coords {
        if config.gathers_nvfp4() {
            return gather_coords(&input.query_context_pairs);
        }
        let (num_queries, num_requests, mut context) = input.work(config.selected_k);
        // The FlashMLA backend first copies every context token, so there a longer context is more work.
        if !config.backends.contains(&FLASHMLA_UPCONVERT_BACKEND) {
            let last = causal_rows::last_context(&CONTEXTS, config.max_model_len);
            context = causal_rows::within_axis(context, last, num_queries.div_ceil(num_requests), config.selected_k);
        }
        Coords::new([f64::from(num_queries), f64::from(num_requests), context])
    }

    /// A gather backend's batch is as many launches as workspaces it fills.
    fn price(config: &Self::Config, input: &Self::Input, coords: &Coords, point: &mut impl FnMut(&Coords) -> LeafMetrics) -> LeafMetrics {
        if !config.gathers_nvfp4() {
            return point(coords);
        }
        let mut total = LeafMetrics::ZERO;
        for launch in gather_launches(&input.query_context_pairs, gather_workspace_rows(config.max_model_len)) {
            total.add(point(&gather_coords(launch)));
        }
        total
    }

    fn backend_grid(config: &Self::Config, backend: &'static str) -> Option<BackendGrid> {
        (backend == NVFP4_GATHER_BACKEND).then(|| {
            let grid = gather_grid(config);
            let rows = grid.expand_2d(|queries, beyond| {
                let queries = queries as u32;
                payload(config, backend, &[(queries, queries + beyond as u32)])
            });
            BackendGrid::new(grid, &["num_queries", "rows_beyond_queries"], CacheKind::Cache2DLinear(Extrapolation::Sum), Vec::new(), rows)
        })
    }

    fn backend_coords(_config: &Self::Config, kind_coords: &Coords) -> Coords {
        let [queries, requests, context] = [kind_coords[0], kind_coords[1], kind_coords[2]];
        Coords::new([queries, (requests * context).round() - queries])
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
            payload(config, backend, &pairs)
        })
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
    fn a_context_past_the_axis_keeps_its_end_once_every_row_reads_its_cap() {
        // Defect caught: a launch that reads the same rows priced as more work because its context is longer.
        let context = |backend: &'static str, max_model_len: u32, pairs: &[(u32, u32)]| {
            let config = DsaSparseMlaPrefillKernelConfig { backends: vec![backend], max_model_len, ..config() };
            DsaSparseMlaPrefillSpec::cache_coords(&config, &DsaSparseMlaPrefillKernelInput { query_context_pairs: pairs.to_vec() })[2]
        };
        assert_eq!(context("flashinfer_trtllm_fp8", 131_072, &[(8192, 131_072)]), 65536.0);
        // Axis to 4096: the first of 2049 rows ending there reads its 2048, the first of 2050 does not.
        assert_eq!(context("flashinfer_trtllm_fp8", 6000, &[(2049, 6000)]), 4096.0);
        assert_eq!(context("flashinfer_trtllm_fp8", 6000, &[(2050, 6000)]), 6000.0);
        assert_eq!(context(FLASHMLA_UPCONVERT_BACKEND, 131_072, &[(8192, 131_072)]), 131_072.0);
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

    fn nvfp4_config(selected_k: u32) -> DsaSparseMlaPrefillKernelConfig {
        DsaSparseMlaPrefillKernelConfig {
            backends: vec![NVFP4_GATHER_BACKEND],
            max_model_len: 131_072,
            num_heads: 64.into(),
            selected_k,
            cache_dtype: DType::Nvfp4E2m1,
            cache_layout: NVFP4_LATENT_CACHE_LAYOUT.to_string(),
            ..config()
        }
    }

    #[test]
    fn the_gather_backend_brackets_each_wave_and_ends_at_its_workspace() {
        // Defect caught: a line drawn across the step between two waves of query rows, or a grid too large to measure.
        let own = DsaSparseMlaPrefillSpec::backend_grid(&nvfp4_config(2048), NVFP4_GATHER_BACKEND).unwrap();
        let [queries, beyond] = own.grid.axes() else { panic!("two axes") };
        assert!(queries.windows(2).all(|pair| pair[0] < pair[1]));
        for edge in [148.0, 149.0, 444.0, 445.0, 1924.0, 1925.0, 2072.0, 2073.0] {
            assert!(queries.contains(&edge), "{edge}");
        }
        assert_eq!(*beyond, [0.0, 2048.0, 8192.0, 32768.0, 65536.0, 131_072.0, 262_144.0, 524_288.0]);
        assert_eq!(own.specs.len(), 31 * 8);
        // One request a cell, which the runner accepts past 524,288 rows too.
        let cell = own.specs[beyond.len() * queries.iter().position(|&rows| rows == 2072.0).unwrap() + 7].as_ref().unwrap();
        assert_eq!(
            serde_json::to_value(cell.fields()).unwrap(),
            serde_json::json!({
                "backend": NVFP4_GATHER_BACKEND, "query_context_pairs": [[2072, 526_360]], "num_heads": 64, "num_kv_heads": 1,
                "selected_k": 2048, "latent_dim": 512, "rope_dim": 64, "value_dim": 512, "softmax_scale": 0.0625,
                "q_dtype": "fp8_e4m3", "cache_dtype": "nvfp4_e2m1", "index_dtype": "int32", "output_dtype": "bf16",
                "index_distribution": "recent_contiguous", "cache_layout": "paged_mqa_nvfp4_latent_fp8_rope",
            })
        );
        assert!(DsaSparseMlaPrefillSpec::backend_grid(&config(), "flashinfer_trtllm_fp8").is_none());
    }

    #[test]
    fn a_batch_past_the_workspace_is_priced_as_its_launches() {
        // Defect caught: one launch over rows no workspace holds, or a gathered row lost from a mixed batch.
        let read = |pairs: &[(u32, u32)], config: &DsaSparseMlaPrefillKernelConfig| {
            let input = DsaSparseMlaPrefillKernelInput { query_context_pairs: pairs.to_vec() };
            let mut points = Vec::new();
            let coords = DsaSparseMlaPrefillSpec::cache_coords(config, &input);
            DsaSparseMlaPrefillSpec::price(config, &input, &coords, &mut |at| {
                points.push(DsaSparseMlaPrefillSpec::backend_coords(config, at).to_vec());
                LeafMetrics::ZERO
            });
            points
        };
        let config = nvfp4_config(2048);
        assert_eq!(gather_workspace_rows(131_072), 524_288);
        assert_eq!(gather_workspace_rows(1_048_576), 1_048_576);
        assert_eq!(read(&[(2048, 2048)], &config), [[2048.0, 0.0]]);
        assert_eq!(read(&[(1000, 1500), (24, 100_000), (1024, 7)].map(|(q, c)| (q, q.max(c))), &config), [[2048.0, 100_476.0]]);
        // Four full requests fill the workspace; the fifth is a second launch.
        assert_eq!(read(&[(100, 131_072); 5], &config), [[400.0, 523_888.0], [100.0, 130_972.0]]);
        // A 128-token window reaches queries + 127 rows.
        assert_eq!(read(&[(2048, 2175)], &nvfp4_config(128)), [[2048.0, 127.0]]);
    }

    #[test]
    fn the_gather_backend_refuses_what_its_runner_refuses() {
        let valid = |config: &DsaSparseMlaPrefillKernelConfig| DsaSparseMlaPrefillSpec::validate_config(config).is_ok();
        for selected_k in [128, 2048, 2176] {
            assert!(valid(&nvfp4_config(selected_k)));
        }
        assert!(!valid(&nvfp4_config(2000)));
        assert!(!valid(&DsaSparseMlaPrefillKernelConfig { num_heads: 128.into(), ..nvfp4_config(2048) }));
        assert!(!valid(&DsaSparseMlaPrefillKernelConfig { cache_dtype: DType::Fp8E4m3, ..nvfp4_config(2048) }));
        assert!(!valid(&DsaSparseMlaPrefillKernelConfig { cache_layout: "hnd_paged_mqa_fp8_latent_rope".into(), ..nvfp4_config(2048) }));
        assert!(!valid(&DsaSparseMlaPrefillKernelConfig { backends: vec!["flashinfer_trtllm_fp8", NVFP4_GATHER_BACKEND], ..nvfp4_config(2048) }));
    }
}
