//! One index layer's whole decode selection on a dense score matrix.
//!
//! The slot table and the top-k span the whole request-to-token table
//! (`context_capacity`), while the scoring skips the columns past a row's context. The
//! time is therefore linear in the keys a row sees, and requests of unlike contexts cost
//! what the same number of requests with their mean context cost.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::dense_indexer_select::{validate, DenseIndexSelection};
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DenseIndexerSelectDecodeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query rows of each request: 1, or the verified tokens of a speculative step.
    pub rows_per_request: u32,
    /// The most requests one step runs.
    pub max_requests: u32,
    /// Columns of the engine's request-to-token table.
    pub context_capacity: u32,
    /// The longest context this layer runs the selection at. An engine that picks the
    /// selection by context length reaches less than its capacity with some of them.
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
pub struct DenseIndexerSelectDecodeKernelInput {
    /// Per request, its tokens up to and including its last query row.
    pub context_lens: Vec<u32>,
}

impl SweepCoords for DenseIndexerSelectDecodeKernelInput {
    fn coords(&self) -> Coords {
        assert!(!self.context_lens.is_empty(), "an index layer runs at least one request");
        let requests = self.context_lens.len() as f64;
        let total: f64 = self.context_lens.iter().map(|&context| f64::from(context)).sum();
        Coords::new([requests, total / requests])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["batch_size", "mean_context_len"]
    }
}

/// The top-k over the whole table takes 2.8 times as long for 4 requests as for 2 on an
/// SM120 GPU, so 3 is measured too.
const REQUESTS: [u32; 10] = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256];
/// Measured contexts. 16,384 tokens is where the engine changes the selection.
const CONTEXTS: [u32; 6] = [256, 8192, 16_384, 65_536, 262_144, 1_048_576];

pub struct DenseIndexerSelectDecodeSpec;

impl KernelSpec for DenseIndexerSelectDecodeSpec {
    type Config = DenseIndexerSelectDecodeKernelConfig;
    type Input = DenseIndexerSelectDecodeKernelInput;

    const KIND: KernelKind = "dense_indexer_select_decode";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        validate(config.head_dim.get(), config.compress_ratio, config.max_context_len)?;
        anyhow::ensure!(
            config.max_context_len <= config.context_capacity,
            "max_context_len {} exceeds the {} columns of context_capacity",
            config.max_context_len,
            config.context_capacity
        );
        anyhow::ensure!(
            (1..=config.max_context_len).contains(&config.rows_per_request),
            "rows_per_request must be 1 to max_context_len {}, got {}",
            config.max_context_len,
            config.rows_per_request
        );
        anyhow::ensure!(config.max_requests > 0, "max_requests must be positive");
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::through(Axis::values(REQUESTS), config.max_requests),
            // No request is longer than the table.
            Axis::through(Axis::values(CONTEXTS), config.max_context_len)
                .into_iter()
                .map(|context| context.min(f64::from(config.context_capacity)))
                .collect(),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    /// A request's query rows are part of its context.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|_, context| context < f64::from(config.rows_per_request))
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|batch_size, context_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("batch_size", batch_size as u32)
                .with("next_n", config.rows_per_request)
                .with("context_len", context_len as u32)
                .with("context_capacity", config.context_capacity)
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

register_kernel!(DenseIndexerSelectDecodeKernel, DenseIndexerSelectDecodeSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(max_context_len: u32) -> DenseIndexerSelectDecodeKernelConfig {
        DenseIndexerSelectDecodeKernelConfig {
            backends: vec!["sglang_torch_topk"],
            gpu_name: "NVIDIA B200".to_string(),
            rows_per_request: 7,
            max_requests: 16,
            context_capacity: 1_048_845,
            max_context_len,
            num_heads: 32.into(),
            head_dim: 128.into(),
            compress_ratio: 2,
            top_k: 512,
            candidate_blocks: 2048,
            block_size: 8,
            selection: DenseIndexSelection::AllKeys,
            dtype: DType::Mxfp4E2m1,
        }
    }

    /// Catches a grid that measures contexts the selection never runs at.
    #[test]
    fn the_axes_end_at_the_first_point_past_the_configs_limits() {
        let axes = |config| DenseIndexerSelectDecodeSpec::sweep_grid(&config).axes().to_vec();
        assert_eq!(axes(config(16_384)), [vec![1.0, 2.0, 3.0, 4.0, 8.0, 16.0], vec![256.0, 8192.0, 16_384.0]]);
        assert_eq!(axes(config(1_048_576))[1].last(), Some(&1_048_576.0));
        let short = DenseIndexerSelectDecodeKernelConfig { context_capacity: 33_037, ..config(32_768) };
        assert_eq!(axes(short)[1], [256.0, 8192.0, 16_384.0, 33_037.0]);
        assert!(DenseIndexerSelectDecodeSpec::validate_config(&config(1_048_846)).is_err());
    }

    /// Catches a payload the Python `DenseIndexerSelectDecodeArgs` would not find.
    #[test]
    fn rows_carry_the_python_args() {
        let config = config(16_384);
        let grid = DenseIndexerSelectDecodeSpec::sweep_grid(&config);
        let rows = DenseIndexerSelectDecodeSpec::enumerate(&config, &grid, "sglang_torch_topk");
        assert_eq!(rows.len(), 18);
        assert_eq!(
            serde_json::to_value(rows[17].fields()).unwrap(),
            serde_json::json!({
                "backend": "sglang_torch_topk", "batch_size": 16, "next_n": 7,
                "context_len": 16_384, "context_capacity": 1_048_845, "num_heads": 32,
                "head_dim": 128, "compress_ratio": 2, "top_k": 512, "candidate_blocks": 2048,
                "block_size": 8, "selection": "all_keys", "dtype": "mxfp4_e2m1",
            })
        );
    }
}
