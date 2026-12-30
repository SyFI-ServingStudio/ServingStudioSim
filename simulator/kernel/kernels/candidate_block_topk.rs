//! vLLM's candidate block selection (`model_executor/kernels/attention/dsa/
//! candidate_blocks.py` `select_candidate_blocks`): the highest logit of every
//! `block_size` keys of a row, then the row's `candidate_blocks` best blocks.
//! The engine issues all launches of the call together.
//!
//! The logits matrix is not always as wide as the rows it holds, so the config
//! says how its width follows the input ([`CandidateRows`]). The grid, shared
//! with [`candidate_block_mask`](super::candidate_block_mask), has a point on
//! both sides of every row and block count where `torch.topk` changes algorithm.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

/// The rows of a candidate call and the width of their logits matrix.
#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateRows {
    /// Decode: every row holds `context_len` keys of a matrix `row_width` wide,
    /// the longest context the engine allows.
    Decode { row_width: u32 },
    /// Prefill: a causal tail in a matrix as wide as its context.
    Prefill,
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CandidateBlockKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub block_size: u32,
    pub candidate_blocks: u32,
    #[compute_dtype]
    pub logits_dtype: DType,
    pub rows: CandidateRows,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct CandidateBlockKernelInput {
    pub num_queries: u32,
    /// Keys the longest row can see. In prefill this is also the matrix width.
    pub context_len: u32,
}

/// Row counts on both sides of `torch.topk`'s multi-block rule (aten
/// `TensorTopK.cu` `should_use_multiblock`): 20, 40, 80, 199, 799 and 4000 rows.
const PREFILL_ROW_POINTS: [u32; 19] =
    [1, 8, 20, 21, 40, 41, 80, 81, 199, 200, 512, 799, 800, 1400, 2048, 4000, 4001, 8192, 16384];
const DECODE_ROW_POINTS: [u32; 19] =
    [1, 4, 8, 16, 20, 21, 32, 40, 41, 48, 64, 80, 81, 128, 199, 200, 256, 384, 512];
/// Its block counts for those rows, 400, 800, 3000, 5000, 8000, 10000 and 20000,
/// and 2048, the first count DeepSelect takes; in keys of 8-key blocks.
const PREFILL_WIDTH_POINTS: [u32; 26] = [
    8, 128, 512, 1024, 2048, 3192, 3200, 6392, 6400, 8192, 16376, 16384, 23992, 24000, 39992, 40000,
    63992, 64000, 79992, 80000, 131072, 159992, 160000, 262144, 524288, 1048576,
];
const DECODE_CONTEXT_POINTS: [u32; 12] =
    [128, 1024, 4096, 8192, 16384, 32768, 65536, 98304, 131072, 262144, 524288, 1048576];

/// fp32 bytes of the largest prefill matrix on the grid. vLLM splits a matrix
/// over 512 MiB (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`); 4x that keeps every corner
/// of a cell such a matrix can fall in.
const MAX_PREFILL_LOGITS_BYTES: f64 = 4.0 * 512.0 * 1024.0 * 1024.0;

pub(crate) fn sweep_grid(config: &CandidateBlockKernelConfig) -> SweepGrid {
    match config.rows {
        CandidateRows::Prefill => SweepGrid::new(vec![
            Axis::values(PREFILL_ROW_POINTS),
            Axis::values(PREFILL_WIDTH_POINTS),
        ]),
        CandidateRows::Decode { row_width } => SweepGrid::new(vec![
            Axis::values(DECODE_ROW_POINTS),
            Axis::values(DECODE_CONTEXT_POINTS.into_iter().filter(|&context| context < row_width).chain([row_width])),
        ]),
    }
}

pub(crate) fn infeasible_mask(config: &CandidateBlockKernelConfig, grid: &SweepGrid) -> Vec<bool> {
    grid.expand_2d(|num_queries, context_len| {
        config.rows == CandidateRows::Prefill
            && num_queries * context_len * f64::from(DType::Fp32.size_bytes()) > MAX_PREFILL_LOGITS_BYTES
    })
}

pub(crate) fn validate_config(config: &CandidateBlockKernelConfig) -> anyhow::Result<()> {
    // The width points are the block counts above only at 8 keys per block.
    anyhow::ensure!(
        config.block_size == 8,
        "candidate blocks were measured at 8 keys per block, got {}",
        config.block_size
    );
    Ok(())
}

pub(crate) fn enumerate(config: &CandidateBlockKernelConfig, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
    grid.expand_2d(|num_queries, context_len| {
        let (num_keys, span_mode) = match config.rows {
            CandidateRows::Decode { row_width } => (row_width, "uniform"),
            CandidateRows::Prefill => (context_len as u32, "single_causal_tail"),
        };
        ArgsPayload::new()
            .with("backend", backend)
            .with("num_queries", num_queries as u32)
            .with("num_keys", num_keys)
            .with("context_len", context_len as u32)
            .with("block_size", config.block_size)
            .with("candidate_blocks", config.candidate_blocks)
            .with("logits_dtype", config.logits_dtype.as_str())
            .with("span_mode", span_mode)
    })
}

pub struct CandidateBlockTopkSpec;

impl KernelSpec for CandidateBlockTopkSpec {
    type Config = CandidateBlockKernelConfig;
    type Input = CandidateBlockKernelInput;

    const KIND: KernelKind = "candidate_block_topk";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        sweep_grid(config)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        infeasible_mask(config, grid)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        validate_config(config)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        enumerate(config, grid, backend)
    }
}

register_kernel!(CandidateBlockTopkKernel, CandidateBlockTopkSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(rows: CandidateRows) -> CandidateBlockKernelConfig {
        CandidateBlockKernelConfig {
            backends: vec!["vllm_torch_topk"],
            gpu_name: "NVIDIA B200".to_string(),
            block_size: 8,
            candidate_blocks: 2048,
            logits_dtype: DType::Fp32,
            rows,
        }
    }

    /// Catches a payload the Python args schema refuses, and a decode row
    /// measured in a matrix only as wide as its keys.
    #[test]
    fn decode_rows_keep_the_full_matrix_and_prefill_rows_do_not() {
        let grid = SweepGrid::new(vec![Axis::values([48]), Axis::values([8192])]);
        let fields = |rows| {
            let payload = CandidateBlockTopkSpec::enumerate(&config(rows), &grid, "vllm_torch_topk").remove(0);
            serde_json::to_value(payload.fields()).unwrap()
        };
        let mut want = serde_json::json!({
            "backend": "vllm_torch_topk", "num_queries": 48, "num_keys": 131072, "context_len": 8192,
            "block_size": 8, "candidate_blocks": 2048, "logits_dtype": "fp32", "span_mode": "uniform",
        });
        assert_eq!(fields(CandidateRows::Decode { row_width: 131072 }), want);
        want["num_keys"] = 8192.into();
        want["span_mode"] = "single_causal_tail".into();
        assert_eq!(fields(CandidateRows::Prefill), want);
    }

    /// Catches a decode grid that ends before, or runs past, the matrix.
    #[test]
    fn decode_contexts_end_at_the_matrix_width() {
        for (width, points) in [(131072, 9), (1048576, 12), (100000, 9)] {
            let grid = CandidateBlockTopkSpec::sweep_grid(&config(CandidateRows::Decode { row_width: width }));
            assert_eq!(grid.axes()[1].last(), Some(&f64::from(width)));
            assert_eq!(grid.axes()[1].len(), points);
        }
    }

    /// Catches a hole beside a matrix vLLM can build: every grid cell around a
    /// matrix of at most 512 MiB has its four corners.
    #[test]
    fn every_matrix_within_the_engine_budget_has_all_its_corners() {
        let config = config(CandidateRows::Prefill);
        let grid = CandidateBlockTopkSpec::sweep_grid(&config);
        let mask = CandidateBlockTopkSpec::infeasible_mask(&config, &grid);
        let (rows, widths) = (&grid.axes()[0], &grid.axes()[1]);
        for i in 1..rows.len() {
            for j in 1..widths.len() {
                if rows[i - 1] * widths[j - 1] < f64::from(1_u32 << 27) {
                    assert!(!mask[i * widths.len() + j], "{} x {}", rows[i], widths[j]);
                }
            }
        }
        assert!(mask.iter().filter(|&&masked| !masked).count() <= 500);
    }
}
