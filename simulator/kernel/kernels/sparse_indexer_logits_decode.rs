//! Sparse-indexer decode scoring: every query row of a decode or verify step
//! scores its request's compressed keys (ReLU-weighted MQA over the indexer
//! heads) into a padded logits row. The top-k that follows is its own kind.
//!
//! `logits_width` is the padded row the framework allocates, about
//! `max_model_len / compress_ratio` columns. It is a swept `Input` axis (and so
//! a DB key column) rather than `Config` identity: the kernel fills the
//! padding too, which measured 1.7x at 256 requests from 4800 to 32800 columns
//! on B200, and the width is a deployment value, so the grid sweeps it and any
//! deployment interpolates.
//!
//! Time is a sawtooth in the batch: the launch packs 1, 2, 4 or 8 column tiles
//! per program once `batch · ⌈width/64⌉` programs reach 16384, 32768 or 131072
//! (fork `ops/qsa_indexer.py:279-288`), so time rises with the batch and drops
//! at each switch (B200, 700 keys, width 32768: 9.0 µs at 28 requests, 5.9 µs
//! at 32). At power-of-two widths the switches fall on powers of two, so the
//! batch axis holds each power of two and the batch just below it. At another
//! width they fall between batch points, so [`KernelSpec::price`] reads the two
//! profiled widths around it at equal programs, where the switches coincide.
//! Time is flat in the keys up to about 1024 and linear past 2048.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::interp::LeafMetrics;
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SparseIndexerLogitsDecodeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub next_n: u32,
    pub num_heads: Dim,
    pub head_dim: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct SparseIndexerLogitsDecodeKernelInput {
    pub batch_size: u32,
    /// Compressed keys visible to every request.
    pub num_keys: u32,
    /// Padded logits row width in columns.
    pub logits_width: u32,
}

const BATCH_AXIS: [u32; 16] = [
    1, 2, 4, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512,
];
const KEYS_AXIS: [u32; 8] = [1, 1024, 2048, 4096, 8192, 16384, 32768, 65536];
const WIDTH_AXIS: [u32; 5] = [1024, 4096, 16384, 32768, 65536];

/// Programs, one per request and 64 columns, from which the launch packs more
/// column tiles into each (fork `_decode_tiles_per_program`).
const PACKING_SWITCHES: [u32; 3] = [16384, 32768, 131072];

fn column_tiles(logits_width: u32) -> u32 {
    logits_width.div_ceil(64)
}

/// The batch at `width` that launches `programs` programs, held to the whole
/// batches of `width` that pack their tiles as `programs` does.
fn batch_with_programs(programs: u32, width: u32) -> f64 {
    let tiles = column_tiles(width);
    let from = PACKING_SWITCHES.iter().rev().find(|&&switch| switch <= programs);
    let until = PACKING_SWITCHES.iter().find(|&&switch| switch > programs);
    let first = from.map_or(1, |switch| switch.div_ceil(tiles));
    let last = until.map_or(u32::MAX, |switch| switch.div_ceil(tiles) - 1);
    let last = last.min(BATCH_AXIS[BATCH_AXIS.len() - 1]);
    (f64::from(programs) / f64::from(tiles)).max(f64::from(first)).min(f64::from(last))
}

pub struct SparseIndexerLogitsDecodeSpec;

impl KernelSpec for SparseIndexerLogitsDecodeSpec {
    type Config = SparseIndexerLogitsDecodeKernelConfig;
    type Input = SparseIndexerLogitsDecodeKernelInput;

    const KIND: KernelKind = "sparse_indexer_logits_decode";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::values(BATCH_AXIS),
            Axis::values(KEYS_AXIS),
            Axis::values(WIDTH_AXIS),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear(Extrapolation::Sum)
    }

    /// Between two profiled widths: both read at the input's program count, so on
    /// its side of every packing switch, and weighted so that their batches
    /// average to the input's, and the scored keys with them. The work has no
    /// steps and is read at the input itself. Keys the narrower
    /// width cannot hold are scored for most of the time, which the switches do
    /// not move: those read one point.
    fn price(
        _config: &Self::Config,
        input: &Self::Input,
        coords: &Coords,
        point: &mut impl FnMut(&Coords) -> LeafMetrics,
    ) -> LeafMetrics {
        let above = WIDTH_AXIS.partition_point(|&width| width < input.logits_width);
        let between = above > 0 && above < WIDTH_AXIS.len() && WIDTH_AXIS[above] != input.logits_width;
        if !between || input.batch_size > BATCH_AXIS[BATCH_AXIS.len() - 1] {
            return point(coords);
        }
        let (narrow, wide) = (WIDTH_AXIS[above - 1], WIDTH_AXIS[above]);
        let programs = input.batch_size * column_tiles(input.logits_width);
        if input.num_keys > narrow {
            return point(coords);
        }
        let mut time_at = |width: u32| {
            let batch = batch_with_programs(programs, width);
            point(&Coords::new([batch, f64::from(input.num_keys), f64::from(width)])).m.time_ms
        };
        let batch_at = |width: u32| f64::from(programs) / f64::from(column_tiles(width));
        let (most, least) = (batch_at(narrow), batch_at(wide));
        let share = ((most - f64::from(input.batch_size)) / (most - least)) as f32;
        // A width of as many tiles as the wider one is all the wider one's.
        let narrow_ms = if share < 1.0 { time_at(narrow) * (1.0 - share) } else { 0.0 };
        let time_ms = narrow_ms + time_at(wide) * share;
        let mut total = point(coords);
        total.m.time_ms = time_ms;
        total
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_3d(|_batch, keys, width| keys > width)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_3d(|batch_size, num_keys, logits_width| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("batch_size", batch_size as u32)
                .with("num_keys", num_keys as u32)
                .with("logits_width", logits_width as u32)
                .with("next_n", config.next_n)
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

impl SparseIndexerLogitsDecodeSpec {
    /// Requests are independent programs: a batch past the grid runs as
    /// full-edge pieces.
    fn off_grid(
        _config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        let max_batch = BATCH_AXIS[BATCH_AXIS.len() - 1];
        if input.batch_size <= max_batch {
            return OffGrid::Trend;
        }
        let mut pieces = Vec::new();
        let mut batch = input.batch_size;
        while batch > 0 {
            let piece = batch.min(max_batch);
            pieces.push(SparseIndexerLogitsDecodeKernelInput {
                batch_size: piece,
                ..input.clone()
            });
            batch -= piece;
        }
        OffGrid::Launches(pieces)
    }
}

register_kernel!(
    SparseIndexerLogitsDecodeKernel,
    SparseIndexerLogitsDecodeSpec
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::interp::CoverageFlags;
    use crate::kernels::engine::price_of_points;

    fn config() -> SparseIndexerLogitsDecodeKernelConfig {
        SparseIndexerLogitsDecodeKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".into(),
            next_n: 4,
            num_heads: Dim::param("num_heads", 4),
            head_dim: Dim::param("head_dim", 128),
            dtype: DType::Fp8E4m3,
        }
    }

    /// 49152 columns are 768 tiles: 21 requests launch 16128 programs, 22 launch
    /// 16896 and pack two tiles in each. Catches a price that mixes the two
    /// sides of the switch (31 | 32 requests at 32768 columns, 15 | 16 at 65536).
    #[test]
    fn price_reads_both_widths_on_the_inputs_side_of_the_packing_switch() {
        let read = |batch_size, num_keys, logits_width| {
            let input = SparseIndexerLogitsDecodeKernelInput { batch_size, num_keys, logits_width };
            let mut points = Vec::new();
            let leaf = SparseIndexerLogitsDecodeSpec::price(&config(), &input, &input.coords(), &mut |at: &Coords| {
                points.push((at[0], at[2]));
                let mut leaf = LeafMetrics::ZERO;
                leaf.m.time_ms = at[0] as f32;
                leaf
            });
            (points, leaf.m.time_ms)
        };
        assert_eq!(read(21, 1024, 49152).0[..2], [(31.0, 32768.0), (15.0, 65536.0)]);
        assert_eq!(read(22, 1024, 49152).0[..2], [(33.0, 32768.0), (16.5, 65536.0)]);
        // Away from a switch the two batches average to the input's.
        let (points, batch) = read(24, 1024, 49152);
        assert_eq!(points[..2], [(36.0, 32768.0), (18.0, 65536.0)]);
        assert!((batch - 24.0).abs() < 1e-4);
        // 4064 columns are 64 tiles, as 4096 are.
        assert_eq!(read(1, 1, 4064).0, [(1.0, 4096.0), (1.0, 4064.0)]);
        // A profiled width, and keys the narrower width cannot hold, read one point.
        assert_eq!(read(24, 1024, 32768).0, [(24.0, 32768.0)]);
        assert_eq!(read(24, 40960, 49152).0, [(24.0, 49152.0)]);
    }

    /// One request with 2048 columns weighs two requests of the narrower width with
    /// one of the wider: a miss of either is a miss of the price, not 0 ms.
    #[test]
    fn price_keeps_a_miss_of_either_width() {
        let input = SparseIndexerLogitsDecodeKernelInput { batch_size: 1, num_keys: 1, logits_width: 2048 };
        let price = |missing: Option<usize>| {
            let mut read = 0;
            price_of_points::<SparseIndexerLogitsDecodeSpec>(&config(), &input, &input.coords(), &mut |_| {
                read += 1;
                if missing == Some(read) { LeafMetrics::MISS } else { LeafMetrics::ZERO }
            })
            .coverage
        };
        assert!(price(None).is_empty());
        for missing in [1, 2] {
            assert!(price(Some(missing)).contains(CoverageFlags::NO_COVERAGE));
        }
    }

    #[test]
    fn grid_masks_keys_past_the_row_and_emits_python_args() {
        let cfg = config();
        let grid = SparseIndexerLogitsDecodeSpec::sweep_grid(&cfg);
        let mask = SparseIndexerLogitsDecodeSpec::infeasible_mask(&cfg, &grid);
        let feasible = mask.iter().filter(|&&m| !m).count();
        assert_eq!(feasible, 432);
        let specs = SparseIndexerLogitsDecodeSpec::enumerate(&cfg, &grid, "vllm_triton");
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "backend",
                "batch_size",
                "dtype",
                "head_dim",
                "logits_width",
                "next_n",
                "num_heads",
                "num_keys"
            ]
        );
    }
}
