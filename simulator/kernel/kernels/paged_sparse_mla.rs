//! FP8 sparse MLA read in place from paged caches, one call per attention layer.
//!
//! The query rows of the whole call pick the kernel, so they are one axis. The other is
//! the context, which decides how many keys a row reads: up to its window and its selected
//! compressed keys. Past that a longer context only spreads the keys over more memory.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::interp::LeafMetrics;
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// SGLang's `SM120_DECODE_MAX_TOKENS` (`kernels/ops/attention/flash_mla_sm120.py`): up to
/// here the split-key decode kernel runs, on a query padded to `padded_query_heads`.
const DECODE_KERNEL_MAX_ROWS: u32 = 64;

/// How a call's query rows are spread over its requests, which decides the shapes measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PagedQueryRows {
    /// Every request has `rows`: a verify or draft step of up to `max_requests` requests.
    PerRequest { rows: u32, max_requests: u32 },
    /// A prefill chunk of up to `max_rows` rows, measured as one request.
    OneRequest { max_rows: u32 },
}

impl PagedQueryRows {
    /// Rows of the call, with a point on each side of the change of kernel.
    fn axis(self) -> Vec<f64> {
        match self {
            Self::PerRequest { rows, max_requests } => {
                let last_decode = DECODE_KERNEL_MAX_ROWS / rows;
                let requests = Axis::sorted([
                    Axis::values([1, 2, 4, 6, 16, 32, 64]),
                    Axis::values([last_decode, last_decode + 1].into_iter().filter(|&requests| requests > 0)),
                ]);
                Axis::through(requests, max_requests).into_iter().map(|requests| requests * f64::from(rows)).collect()
            }
            Self::OneRequest { max_rows } => Axis::through(
                Axis::values([1, DECODE_KERNEL_MAX_ROWS, DECODE_KERNEL_MAX_ROWS + 1, 128, 512, 2048, 8192]),
                max_rows,
            ),
        }
    }

    /// `(requests, rows of each)` of a call of `rows` rows.
    fn split(self, rows: u32) -> (u32, u32) {
        match self {
            Self::PerRequest { rows: each, .. } => (rows / each, each),
            Self::OneRequest { .. } => (1, rows),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwaVisibility {
    /// A row sees the last window of tokens up to itself.
    Causal,
    /// Every row sees the last window of cached tokens and all rows of its request.
    Block,
}

impl SwaVisibility {
    fn as_str(self) -> &'static str {
        match self {
            Self::Causal => "causal",
            Self::Block => "block",
        }
    }
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PagedSparseMlaKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub query_rows: PagedQueryRows,
    pub max_model_len: u32,
    /// Query heads on this GPU.
    pub num_heads: Dim,
    /// Heads the engine pads the query to for the decode kernel; `num_heads` where it does not.
    pub padded_query_heads: Dim,
    pub head_dim: Dim,
    pub value_dim: Dim,
    pub swa_window: u32,
    pub swa_index_capacity: u32,
    pub swa_visibility: SwaVisibility,
    /// Tokens of the sliding-window cache, all of which the page split scans.
    pub swa_pool_tokens: u32,
    /// Source tokens per compressed key; 0 for a window-only layer.
    pub compress_ratio: u32,
    pub extra_index_capacity: u32,
    pub page_size: u32,
    #[compute_dtype]
    pub q_dtype: DType,
    #[kv_dtype]
    pub cache_dtype: DType,
}

impl PagedSparseMlaKernelConfig {
    /// Cached tokens before a request's first row that the kernel is measured at. The keys
    /// of a row grow up to the window, then up to the compressed keys it can select.
    fn context_axis(&self) -> Vec<f64> {
        let first = match self.query_rows {
            PagedQueryRows::PerRequest { .. } => self.swa_window,
            PagedQueryRows::OneRequest { .. } => 0,
        };
        if self.compress_ratio == 0 {
            // A window that crosses a page boundary reads two pages, and nothing grows after.
            return Axis::sorted([Axis::values([first, self.swa_window, self.page_size])]);
        }
        let full = self.extra_index_capacity * self.compress_ratio;
        let points = Axis::sorted([Axis::values([first, self.swa_window, full, 65_536, 1_048_576])]);
        Axis::through(points, self.max_model_len)
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PagedSparseMlaKernelInput {
    /// Per request, its query rows and its cached tokens before the first of them.
    pub rows_context_pairs: Vec<(u32, u32)>,
}

impl PagedSparseMlaKernelInput {
    fn rows(&self) -> f64 {
        assert!(!self.rows_context_pairs.is_empty(), "an attention call has at least one request");
        self.rows_context_pairs.iter().map(|&(rows, _)| f64::from(rows)).sum()
    }
}

impl SweepCoords for PagedSparseMlaKernelInput {
    /// The mean row. [`KernelSpec::price`] reads each request's context on its own.
    fn coords(&self) -> Coords {
        let rows = self.rows();
        let context: f64 = self.rows_context_pairs.iter().map(|&(rows, context)| f64::from(rows) * f64::from(context)).sum();
        Coords::new([rows, context / rows])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["query_rows", "context_before"]
    }
}

pub struct PagedSparseMlaSpec;

impl KernelSpec for PagedSparseMlaSpec {
    type Config = PagedSparseMlaKernelConfig;
    type Input = PagedSparseMlaKernelInput;

    const KIND: KernelKind = "paged_sparse_mla";
    /// The trend past the last row count starts at the first one, in the decode kernel. For the deployments' grids, which all end in
    /// the prefill kernel, that is no jump. A grid that ends at 64 rows or fewer cannot tell what the prefill kernel would cost:
    /// predicted from 6 to 24 rows, 96 rows came out 3.5 times too slow. No step has more context than `max_model_len`, where the
    /// trend is 4.5 times too slow because the time no longer grows.
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // The runner's `CallShape` checks the rest of the shape.
        let (rows, requests) = match config.query_rows {
            PagedQueryRows::PerRequest { rows, max_requests } => (rows, max_requests),
            PagedQueryRows::OneRequest { max_rows } => (max_rows, 1),
        };
        anyhow::ensure!(rows > 0 && requests > 0, "query_rows must be positive, got {:?}", config.query_rows);
        anyhow::ensure!(
            (config.compress_ratio == 0) == (config.extra_index_capacity == 0),
            "compress_ratio {} and extra_index_capacity {} are zero together",
            config.compress_ratio,
            config.extra_index_capacity
        );
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![config.query_rows.axis(), config.context_axis()])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    /// Requests of unlike contexts share one launch: each row is priced at the call's
    /// size and its own context. The mean context would let a long request hide that a
    /// short one has few keys.
    fn price(
        config: &Self::Config,
        input: &Self::Input,
        _coords: &Coords,
        point: &mut impl FnMut(&Coords) -> LeafMetrics,
    ) -> LeafMetrics {
        let rows = input.rows();
        // A window-only row reads the same keys at every context past the axis.
        let longest = if config.compress_ratio == 0 { f64::from(config.page_size) } else { f64::INFINITY };
        let mut total = LeafMetrics::ZERO;
        for &(own, context) in &input.rows_context_pairs {
            let mut share = point(&Coords::new([rows, f64::from(context).min(longest)]));
            share.scale((f64::from(own) / rows) as f32);
            total.add(share);
        }
        total
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|rows, context_before| {
            let rows = rows as u32;
            let (num_requests, rows_per_request) = config.query_rows.split(rows);
            let heads = if rows <= DECODE_KERNEL_MAX_ROWS { &config.padded_query_heads } else { &config.num_heads };
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_requests", num_requests)
                .with("rows_per_request", rows_per_request)
                .with("context_before", context_before as u32)
                .with("num_heads", config.num_heads.get())
                .with("query_heads", heads.get())
                .with("head_dim", config.head_dim.get())
                .with("value_dim", config.value_dim.get())
                .with("swa_window", config.swa_window)
                .with("swa_index_capacity", config.swa_index_capacity)
                .with("swa_visibility", config.swa_visibility.as_str())
                .with("swa_pool_tokens", config.swa_pool_tokens)
                .with("compress_ratio", config.compress_ratio)
                .with("extra_index_capacity", config.extra_index_capacity)
                .with("page_size", config.page_size)
                .with("q_dtype", config.q_dtype.as_str())
                .with("cache_dtype", config.cache_dtype.as_str())
        })
    }
}

register_kernel!(PagedSparseMlaKernel, PagedSparseMlaSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::interp::Metrics4;

    fn config(query_rows: PagedQueryRows, compress_ratio: u32) -> PagedSparseMlaKernelConfig {
        PagedSparseMlaKernelConfig {
            backends: vec!["sglang_flashinfer_sm120"],
            gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".to_string(),
            query_rows,
            max_model_len: 1_048_576,
            num_heads: 16.into(),
            padded_query_heads: 64.into(),
            head_dim: 512.into(),
            value_dim: 512.into(),
            swa_window: 128,
            swa_index_capacity: 192,
            swa_visibility: SwaVisibility::Block,
            swa_pool_tokens: 49_664,
            compress_ratio,
            extra_index_capacity: if compress_ratio == 0 { 0 } else { 512 },
            page_size: 256,
            q_dtype: DType::Bf16,
            cache_dtype: DType::Fp8E4m3,
        }
    }

    const VERIFY: PagedQueryRows = PagedQueryRows::PerRequest { rows: 7, max_requests: 16 };
    const CHUNK: PagedQueryRows = PagedQueryRows::OneRequest { max_rows: 2048 };

    fn axes(config: &PagedSparseMlaKernelConfig) -> Vec<Vec<f64>> {
        PagedSparseMlaSpec::validate_config(config).unwrap();
        PagedSparseMlaSpec::sweep_grid(config).axes().to_vec()
    }

    /// Catches a grid that interpolates between the decode and the prefill kernel.
    #[test]
    fn no_step_lies_between_the_two_kernels() {
        // 9 requests of 7 rows are 63, 10 are 70.
        assert_eq!(axes(&config(VERIFY, 1))[0], [7.0, 14.0, 28.0, 42.0, 63.0, 70.0, 112.0]);
        assert_eq!(axes(&config(CHUNK, 2))[0], [1.0, 64.0, 65.0, 128.0, 512.0, 2048.0]);
        let few = PagedQueryRows::PerRequest { rows: 7, max_requests: 4 };
        assert_eq!(axes(&config(few, 1))[0], [7.0, 14.0, 28.0]);
    }

    #[test]
    fn the_context_axis_has_the_points_where_a_row_stops_reading_more_keys() {
        assert_eq!(axes(&config(VERIFY, 0))[1], [128.0, 256.0]);
        assert_eq!(axes(&config(VERIFY, 1))[1], [128.0, 512.0, 65_536.0, 1_048_576.0]);
        assert_eq!(axes(&config(CHUNK, 2))[1], [0.0, 128.0, 1024.0, 65_536.0, 1_048_576.0]);
    }

    /// Catches rows for a query the engine would not pad: only the decode kernel needs it.
    #[test]
    fn rows_carry_the_python_args_and_the_padded_heads() {
        let config = config(PagedQueryRows::PerRequest { rows: 6, max_requests: 16 }, 0);
        let grid = PagedSparseMlaSpec::sweep_grid(&config);
        let rows = PagedSparseMlaSpec::enumerate(&config, &grid, "sglang_flashinfer_sm120");
        let heads: Vec<u64> = rows.iter().step_by(2).map(|row| row.uint("query_heads")).collect();
        assert_eq!(heads, [64, 64, 64, 64, 64, 16, 16]);
        assert_eq!(
            serde_json::to_value(rows.last().unwrap().fields()).unwrap(),
            serde_json::json!({
                "backend": "sglang_flashinfer_sm120", "num_requests": 16, "rows_per_request": 6,
                "context_before": 256, "num_heads": 16, "query_heads": 16, "head_dim": 512,
                "value_dim": 512, "swa_window": 128, "swa_index_capacity": 192,
                "swa_visibility": "block", "swa_pool_tokens": 49_664, "compress_ratio": 0,
                "extra_index_capacity": 0, "page_size": 256, "q_dtype": "bf16",
                "cache_dtype": "fp8_e4m3",
            })
        );
    }

    #[test]
    fn each_request_is_priced_at_its_own_context_and_the_whole_calls_rows() {
        let input = PagedSparseMlaKernelInput { rows_context_pairs: vec![(7, 200), (7, 900_000)] };
        let read = |compress_ratio| {
            let mut read = Vec::new();
            let config = config(VERIFY, compress_ratio);
            let total = PagedSparseMlaSpec::price(&config, &input, &input.coords(), &mut |at| {
                read.push(at.as_slice().to_vec());
                LeafMetrics { m: Metrics4 { time_ms: 2.0, ..Metrics4::ZERO }, ..LeafMetrics::ZERO }
            });
            assert_eq!(total.m.time_ms, 2.0);
            read
        };
        assert_eq!(read(1), [[14.0, 200.0], [14.0, 900_000.0]]);
        assert_eq!(read(0), [[14.0, 200.0], [14.0, 256.0]]);
    }
}
