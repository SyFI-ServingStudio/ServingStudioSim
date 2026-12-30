//! One index layer's prefill selection on a dense score matrix.
//!
//! The engine runs the requests of a batch one after another, so a batch costs the sum of
//! its requests, each read from the table on its own.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::interp::LeafMetrics;
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::dense_indexer_select::{validate, DenseIndexSelection};
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DenseIndexerSelectPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// The most query rows one request has here: the prefill chunk, or fewer in layers that
    /// run only a request's last rows.
    pub max_query_rows: u32,
    /// The longest context a request can have.
    pub max_context_len: u32,
    pub num_heads: Dim,
    pub head_dim: Dim,
    pub compress_ratio: u32,
    pub top_k: u32,
    pub candidate_blocks: u32,
    pub block_size: u32,
    pub selection: DenseIndexSelection,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DenseIndexerSelectPrefillKernelInput {
    /// Per request, its query rows and its tokens up to and including the last of them.
    pub query_context_pairs: Vec<(u32, u32)>,
}

impl SweepCoords for DenseIndexerSelectPrefillKernelInput {
    /// The mean request: what a batch of equal requests reads. [`KernelSpec::price`] reads
    /// each request of any other batch.
    fn coords(&self) -> Coords {
        let pairs = &self.query_context_pairs;
        assert!(!pairs.is_empty(), "an index layer runs at least one request");
        let requests = pairs.len() as f64;
        let (rows, context) = pairs.iter().fold((0.0, 0.0), |(rows, context), &(queries, tokens)| {
            assert!(0 < queries && queries <= tokens, "{queries} query rows in a context of {tokens}");
            (rows + f64::from(queries), context + f64::from(tokens))
        });
        Coords::new([rows / requests, context / requests])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["num_queries", "context_len"]
    }
}

const QUERY_ROWS: [u32; 8] = [1, 32, 128, 512, 1024, 2048, 4096, 8192];
/// Up to 2,048 tokens these are also the row points, so a first chunk, whose rows are its
/// context, is interpolated between measured rows.
const CONTEXTS: [u32; 9] = [256, 512, 1024, 2048, 4096, 16_384, 65_536, 262_144, 1_048_576];

pub struct DenseIndexerSelectPrefillSpec;

impl KernelSpec for DenseIndexerSelectPrefillSpec {
    type Config = DenseIndexerSelectPrefillKernelConfig;
    type Input = DenseIndexerSelectPrefillKernelInput;

    const KIND: KernelKind = "dense_indexer_select_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        validate(config.head_dim.get(), config.compress_ratio, config.max_context_len)?;
        anyhow::ensure!(
            (1..=config.max_context_len).contains(&config.max_query_rows),
            "max_query_rows must be 1 to max_context_len {}, got {}",
            config.max_context_len,
            config.max_query_rows
        );
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::through(Axis::values(QUERY_ROWS), config.max_query_rows),
            Axis::through(Axis::values(CONTEXTS), config.max_context_len),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn price(
        _config: &Self::Config,
        input: &Self::Input,
        _coords: &Coords,
        point: &mut impl FnMut(&Coords) -> LeafMetrics,
    ) -> LeafMetrics {
        let mut total = LeafMetrics::ZERO;
        for &(queries, context) in &input.query_context_pairs {
            total.add(point(&Coords::new([f64::from(queries), f64::from(context)])));
        }
        total
    }

    /// A request's query rows are part of its context.
    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|queries, context| queries > context)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_queries, context_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_queries", num_queries as u32)
                .with("context_len", context_len as u32)
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("compress_ratio", config.compress_ratio)
                .with("top_k", config.top_k)
                .with("candidate_blocks", config.candidate_blocks)
                .with("block_size", config.block_size)
                .with("selection", config.selection.as_str())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(DenseIndexerSelectPrefillKernel, DenseIndexerSelectPrefillSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::interp::Metrics4;

    fn config(max_query_rows: u32) -> DenseIndexerSelectPrefillKernelConfig {
        DenseIndexerSelectPrefillKernelConfig {
            backends: vec!["sglang_torch_topk"],
            gpu_name: "NVIDIA B200".to_string(),
            max_query_rows,
            max_context_len: 1_048_576,
            num_heads: 32.into(),
            head_dim: 128.into(),
            compress_ratio: 1,
            top_k: 512,
            candidate_blocks: 2048,
            block_size: 8,
            selection: DenseIndexSelection::PublishBlocks,
            dtype: DType::Mxfp4E2m1,
        }
    }

    #[test]
    fn the_axes_end_at_the_first_point_past_the_configs_limits() {
        let axes = |rows| DenseIndexerSelectPrefillSpec::sweep_grid(&config(rows)).axes().to_vec();
        assert_eq!(axes(2048)[0], [1.0, 32.0, 128.0, 512.0, 1024.0, 2048.0]);
        assert_eq!(axes(128)[0], [1.0, 32.0, 128.0]);
        assert_eq!(axes(128)[1].last(), Some(&1_048_576.0));
    }

    /// Catches a batch priced as one launch of its mean: the engine runs one per request.
    #[test]
    fn a_batch_costs_the_sum_of_its_requests() {
        let input = DenseIndexerSelectPrefillKernelInput { query_context_pairs: vec![(100, 1000), (10, 50_000)] };
        let mut read = Vec::new();
        let total = DenseIndexerSelectPrefillSpec::price(&config(2048), &input, &input.coords(), &mut |at| {
            read.push(at.as_slice().to_vec());
            LeafMetrics { m: Metrics4 { time_ms: 2.0, ..Metrics4::ZERO }, ..LeafMetrics::ZERO }
        });
        assert_eq!(read, [[100.0, 1000.0], [10.0, 50_000.0]]);
        assert_eq!(total.m.time_ms, 4.0);
    }

    /// Catches a payload the Python `DenseIndexerSelectPrefillArgs` would not find.
    #[test]
    fn rows_carry_the_python_args() {
        let config = config(128);
        let grid = DenseIndexerSelectPrefillSpec::sweep_grid(&config);
        let rows = DenseIndexerSelectPrefillSpec::enumerate(&config, &grid, "sglang_torch_topk");
        assert_eq!(
            serde_json::to_value(rows.last().unwrap().fields()).unwrap(),
            serde_json::json!({
                "backend": "sglang_torch_topk", "num_queries": 128, "context_len": 1_048_576,
                "num_heads": 32, "head_dim": 128, "compress_ratio": 1, "top_k": 512,
                "candidate_blocks": 2048, "block_size": 8, "selection": "publish_blocks",
                "dtype": "mxfp4_e2m1",
            })
        );
    }
}
