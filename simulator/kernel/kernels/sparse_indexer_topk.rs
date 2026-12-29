//! Row-level top-k over sparse-indexer logits, decode and prefill alike.
//!
//! Reads the `dsa_persistent_topk_decode` rows (same args, same backends) on
//! its own grid. A prefill chunk selects one top-k per new token, so it is the
//! same call with `batch_size` = tokens, `next_n` = 1 and `context_len` = the
//! compressed keys a row sees; this grid therefore reaches 16384 rows, where
//! the decode grid stops at 256.
//!
//! The radix select's work follows the score distribution, so the op passes
//! `context_mode: "uniform_random"` (independent normal scores, like a live
//! indexer's): on B200 the increasing `uniform` template, whose valid values
//! crowd together when a row is short of its padded width, was 20% slow at
//! 1024 rows of 8192 and 10% fast at 1024 rows of 30000 against normal scores,
//! which match the fork's own selection call within 3% on a long prefill
//! chunk. The row stride only spaces the rows once the values are random, so
//! the op passes the model's compressed context range instead of the
//! deployment width.
//!
//! The backend is the op's choice, never the faster of two: vLLM's indexer
//! dispatch (`model_executor/layers/indexer_topk.py:215-254`, mirrored by
//! the Qwen4Exp QSA indexer `ops/qsa_indexer.py:471-499` of the alignment
//! fork) runs `cooperative_topk` for at most 64 rows on SM90+ outside SM12x
//! and `persistent_topk` otherwise. A config naming `vllm_cuda_cooperative`
//! masks every cell past 64 rows.
//!
//! The persistent kernel's cliff sits at one row per SM (B200, 148 SMs, 8192
//! logits: 37 requests of 4 rows 6.2 µs, 38 requests 9.8 µs), so the batch
//! axis comes from a rows axis that brackets the 132- and 148-SM waves,
//! divided by `next_n` both ways. A context of 513 holds one candidate past
//! top-512 and runs faster than longer rows (152 rows: 4.1 µs, against 6.3 µs
//! at 600), so 600 opens the long-row plateau.

use crate::bridge::{ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::dsa_persistent_topk_decode::{
    DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeSpec,
};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::SweepCoords;

/// The cooperative backend and its row ceiling (`cooperative_topk.cu:63`).
pub const COOPERATIVE_BACKEND: &str = "vllm_cuda_cooperative";
pub const COOPERATIVE_MAX_ROWS: u32 = 64;

/// 132/133 and 148/149 bracket the one-row-per-SM wave of H100 (132 SMs) and
/// B200 (148 SMs). The axis is fixed, so a GPU with another SM count adds its
/// pair here.
const ROWS_AXIS: [u32; 31] = [
    1, 2, 4, 8, 12, 16, 17, 24, 32, 48, 64, 65, 96, 128, 132, 133, 148, 149, 192, 256, 384, 512,
    768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384,
];
const CONTEXT_AXIS: [u32; 14] = [
    0, 1, 128, 511, 512, 513, 600, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];
const MAX_ROWS: u32 = 16384;

/// Requests whose rows land on each side of every rows-axis point.
fn batch_axis(next_n: u32) -> Vec<u32> {
    let mut batches: Vec<u32> = ROWS_AXIS
        .iter()
        .flat_map(|&rows| [(rows / next_n).max(1), rows.div_ceil(next_n)])
        .filter(|&batch| batch * next_n <= MAX_ROWS)
        .collect();
    batches.sort_unstable();
    batches.dedup();
    batches
}

/// `cooperative_topk` rejects more than 64 rows (`cooperative_topk.cu:63`); the
/// other backends take any number.
pub(crate) fn runs_rows(backend: &str, next_n: u32, spec: &ArgsPayload) -> bool {
    backend != COOPERATIVE_BACKEND
        || spec.fields()["batch_size"]
            .as_u64()
            .is_some_and(|batch| batch * u64::from(next_n) <= u64::from(COOPERATIVE_MAX_ROWS))
}

pub(crate) fn validate_next_n(next_n: u32) -> anyhow::Result<()> {
    anyhow::ensure!(
        (1..=MAX_ROWS).contains(&next_n),
        "next_n ({next_n}) must be in 1..={MAX_ROWS}: it is the rows of one request"
    );
    Ok(())
}

/// `batch_size` requests of `context_len` keys each.
#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct DsaPersistentTopkDecodeKernelInput {
    pub batch_size: u32,
    pub context_len: u32,
}

pub struct SparseIndexerTopkSpec;

impl KernelSpec for SparseIndexerTopkSpec {
    type Config = DsaPersistentTopkDecodeKernelConfig;
    type Input = DsaPersistentTopkDecodeKernelInput;

    const KIND: KernelKind = "sparse_indexer_topk";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn profile_kind() -> KernelKind {
        DsaPersistentTopkDecodeSpec::KIND
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::values(batch_axis(config.next_n)),
            Axis::values(CONTEXT_AXIS),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let min_context = f64::from(config.next_n.saturating_sub(1));
        let max_context = f64::from(config.max_model_len.get());
        grid.expand_2d(|_, context| context < min_context || context > max_context)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        validate_next_n(config.next_n)
    }

    fn backend_runs(config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        runs_rows(backend, config.next_n, spec)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        DsaPersistentTopkDecodeSpec::enumerate(config, grid, backend)
    }
}

impl SparseIndexerTopkSpec {
    /// Rows are independent: a call past the grid runs as full-edge pieces,
    /// each no larger than the feasible edge (64 rows for the cooperative
    /// backend).
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        let most_rows = if backend == COOPERATIVE_BACKEND { COOPERATIVE_MAX_ROWS } else { MAX_ROWS };
        // At least one request, so that the pieces end; a backend that cannot run even that has no cell to answer from.
        let max_batch = (most_rows / config.next_n).max(1);
        if input.batch_size <= max_batch {
            return OffGrid::Trend;
        }
        let mut pieces = Vec::new();
        let mut batch = input.batch_size;
        while batch > 0 {
            let piece = batch.min(max_batch);
            pieces.push(DsaPersistentTopkDecodeKernelInput {
                batch_size: piece,
                context_len: input.context_len,
            });
            batch -= piece;
        }
        OffGrid::Launches(pieces)
    }
}

register_kernel!(SparseIndexerTopkKernel, SparseIndexerTopkSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::DType;
    use crate::Dim;

    fn config(backend: &'static str, next_n: u32) -> DsaPersistentTopkDecodeKernelConfig {
        DsaPersistentTopkDecodeKernelConfig {
            backends: vec![backend],
            gpu_name: "NVIDIA B200".into(),
            next_n,
            max_model_len: Dim::param("max_model_len", 65536),
            top_k: 512,
            logits_row_stride: Dim::param("logits_row_stride", 65536),
            logits_dtype: DType::Fp32,
            index_dtype: "int32".into(),
            context_mode: "uniform_random".into(),
        }
    }

    /// The rows a query reports are the ones the price reads: the cooperative backend answers 100 requests as calls of 64 and 36 from the
    /// cells it runs, not from the grid's masked 96 and 128. Neither that input nor a context past the
    /// config's range is one launch the profiler can run.
    #[test]
    fn a_rows_query_follows_the_backend_and_the_config_range() {
        let entry = inventory::iter::<crate::kernels::engine::KernelQueryEntry>.into_iter().find(|entry| entry.kind == SparseIndexerTopkSpec::KIND).unwrap();
        let inputs = [(100, 4096), (64, 4096), (1, 131_072)].map(|(batch_size, context_len)| serde_json::json!({ "batch_size": batch_size, "context_len": context_len }));
        let report = (entry.rows)(serde_json::to_value(config(COOPERATIVE_BACKEND, 1)).unwrap(), None, &inputs).unwrap();
        let read = |input: usize, field: &str| report["inputs"][input][field].clone();
        assert_eq!((read(0, "launches"), read(0, "extrapolated"), read(0, "profilable")), (2.into(), true.into(), false.into()));
        let batches: Vec<_> = read(0, "rows").as_array().unwrap().iter().map(|row| report["rows"][row.as_u64().unwrap() as usize]["coords"][0].as_f64().unwrap()).collect();
        assert_eq!(batches, [32.0, 48.0, 64.0]);
        assert_eq!((read(1, "launches"), read(1, "extrapolated"), read(1, "profilable")), (1.into(), false.into(), true.into()));
        assert_eq!((read(2, "extrapolated"), read(2, "profilable")), (true.into(), false.into()));
        assert!(!read(2, "rows").as_array().unwrap().is_empty());
    }

    #[test]
    fn a_config_that_breaks_the_rules_is_refused_before_its_grid_is_made() {
        let bridge = crate::bridge::PerfApiBridge::new_uninit_for_test();
        let error = SparseIndexerTopkKernel::build("topk".into(), config("vllm_cuda", 0), &bridge).err().unwrap();
        assert!(matches!(error, crate::bridge::BuildError::InvalidConfig { .. }), "{error}");
        let recording = crate::bridge::PerfApiBridge::structure_only();
        recording.enable_config_records();
        assert!(matches!(SparseIndexerTopkKernel::build("topk".into(), config("vllm_cuda", 0), &recording), Err(crate::bridge::BuildError::InvalidConfig { .. })));
    }

    fn feasible(cfg: &DsaPersistentTopkDecodeKernelConfig) -> Vec<(f64, f64)> {
        let grid = SparseIndexerTopkSpec::sweep_grid(cfg);
        let mask = SparseIndexerTopkSpec::infeasible_mask(cfg, &grid);
        grid.expand_2d(|b, c| (b, c))
            .into_iter()
            .zip(mask)
            .zip(SparseIndexerTopkSpec::enumerate(cfg, &grid, cfg.backends[0]))
            .filter(|((_, m), spec)| !m && SparseIndexerTopkSpec::backend_runs(cfg, cfg.backends[0], spec))
            .map(|(cell, _)| cell)
            .map(|(p, _)| p)
            .collect()
    }

    #[test]
    fn grid_stays_under_the_point_ceiling_and_reads_the_decode_rows() {
        assert_eq!(
            SparseIndexerTopkSpec::profile_kind(),
            "dsa_persistent_topk_decode"
        );
        let cfg = config("vllm_cuda", 1);
        assert!(feasible(&cfg).len() <= 500);
        let grid = SparseIndexerTopkSpec::sweep_grid(&cfg);
        assert_eq!(
            SparseIndexerTopkSpec::enumerate(&cfg, &grid, "vllm_cuda")[0]
                .fields()
                .len(),
            10
        );
    }

    #[test]
    fn batch_axis_brackets_each_rows_point_for_any_verify_width() {
        let four = batch_axis(4);
        for batch in [37, 38, 33, 34, 4096] {
            assert!(four.contains(&batch), "next_n 4 misses batch {batch}");
        }
        assert_eq!(batch_axis(1), ROWS_AXIS.to_vec());
        assert!(SparseIndexerTopkSpec::sweep_grid(&config("vllm_cuda", 4)).axes()[0].len() <= 35);
    }

    /// Catches cooperative calls split at the persistent edge (16384 rows),
    /// whose pieces would land on masked, never-profiled cells.
    #[test]
    fn cooperative_off_grid_pieces_stay_on_feasible_cells() {
        for next_n in [1, 3, 4] {
            let cfg = config(COOPERATIVE_BACKEND, next_n);
            let input = DsaPersistentTopkDecodeKernelInput {
                batch_size: 100,
                context_len: 4096,
            };
            let OffGrid::Launches(pieces) =
                SparseIndexerTopkSpec::off_grid(&cfg, &SparseIndexerTopkSpec::sweep_grid(&cfg), &input, COOPERATIVE_BACKEND)
            else {
                panic!("next_n {next_n}: 100 requests must split");
            };
            assert_eq!(pieces.iter().map(|p| p.batch_size).sum::<u32>(), 100);
            let feasible = feasible(&cfg);
            for piece in &pieces {
                assert!(piece.batch_size * next_n <= COOPERATIVE_MAX_ROWS);
            }
            let edge = f64::from(pieces[0].batch_size);
            assert!(
                feasible.iter().any(|&(b, _)| b == edge),
                "edge {edge} not on the grid"
            );
        }
    }

    #[test]
    fn cooperative_masks_past_its_row_ceiling() {
        let rows = |cfg: &DsaPersistentTopkDecodeKernelConfig| {
            feasible(cfg)
                .iter()
                .map(|&(b, _)| b * f64::from(cfg.next_n))
                .fold(0.0, f64::max)
        };
        assert_eq!(rows(&config(COOPERATIVE_BACKEND, 4)), 64.0);
        assert_eq!(rows(&config(COOPERATIVE_BACKEND, 1)), 64.0);
        assert_eq!(rows(&config("vllm_cuda", 4)), 16384.0);
        assert!(feasible(&config("vllm_cuda", 4))
            .iter()
            .all(|&(_, c)| c >= 3.0));
    }

    /// Regression: a verify width over the cooperative ceiling cut a call into pieces of 0 requests, forever.
    #[test]
    fn a_verify_width_no_cooperative_call_holds_still_ends() {
        let cfg = config(COOPERATIVE_BACKEND, 65);
        assert!(feasible(&cfg).is_empty());
        let input = DsaPersistentTopkDecodeKernelInput { batch_size: 300, context_len: 4096 };
        let OffGrid::Launches(pieces) = SparseIndexerTopkSpec::off_grid(&cfg, &SparseIndexerTopkSpec::sweep_grid(&cfg), &input, COOPERATIVE_BACKEND) else {
            panic!("300 requests must split");
        };
        assert_eq!(pieces.len(), 300);
        assert!(SparseIndexerTopkSpec::validate_config(&config("vllm_cuda", 0)).is_err());
        assert!(SparseIndexerTopkSpec::validate_config(&config("vllm_cuda", MAX_ROWS + 1)).is_err());
    }

    /// The cooperative ceiling is its own: a persistent candidate beside it keeps all its rows.
    #[test]
    fn a_ceiling_of_one_backend_does_not_cut_the_other() {
        let mut both = config("vllm_cuda", 1);
        both.backends.push(COOPERATIVE_BACKEND);
        let grid = SparseIndexerTopkSpec::sweep_grid(&both);
        for (backend, most) in [("vllm_cuda", 16384), (COOPERATIVE_BACKEND, 64)] {
            let runs = SparseIndexerTopkSpec::enumerate(&both, &grid, backend).into_iter()
                .filter(|spec| SparseIndexerTopkSpec::backend_runs(&both, backend, spec))
                .filter_map(|spec| spec.fields()["batch_size"].as_u64()).max();
            assert_eq!(runs, Some(most), "{backend}");
        }
    }
}
