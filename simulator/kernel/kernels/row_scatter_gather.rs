//! One-root scatter / gather of unequal bf16 row blocks: the root (rank 0)
//! sends each of the other `num_gpus - 1` GPUs its own block of rows
//! (`scatter`), or receives each peer's block (`gather`). The root's own rows
//! never move. Profiled as one NCCL grouped point-to-point call
//! (`batch_isend_irecv`), the pattern a context-parallel chunk owner uses to
//! hand each rank its segment of hidden rows and collect the output rows.
//!
//! One kind with a `direction` config field, as `moe_alltoall` does: both legs
//! are the same grouped call with sends and receives swapped and share one
//! args schema.
//!
//! Cache axes `(total_peer_tokens, peer_imbalance)`, where `peer_imbalance =
//! max peer rows · peers / total` runs from 1 (equal split) to `peers` (one
//! peer takes everything). Unlike the naive DP/EP collectives' `(total,
//! ragged_max)` axes, NCCL point-to-point makes no separate call for an equal
//! split, so there is no zero line; and a load-aware split is near-equal, which
//! in `(total, max)` axes sits on the edge of the feasible triangle where a
//! bilinear cell loses corners. The ratio makes every cell feasible: each
//! `(total, imbalance)` cell names one split (`canonical_peer_tokens`).
//! Peers may carry zero rows.

use common::Fabric;
use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// Which way the rows travel relative to the root.
#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowScatterGatherDirection {
    /// Root sends each peer its block.
    Scatter,
    /// Root receives each peer's block.
    Gather,
}

impl RowScatterGatherDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scatter => "scatter",
            Self::Gather => "gather",
        }
    }
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RowScatterGatherKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// GPUs in the group including the root.
    pub num_gpus: u32,
    pub hidden_size: Dim,
    #[compute_dtype]
    pub dtype: DType,
    pub direction: RowScatterGatherDirection,
    pub fabric: Fabric,
    /// Largest row count summed over the peers; bounds the total axis.
    pub max_total_tokens: u32,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RowScatterGatherKernelInput {
    /// Rows the root exchanges with each non-root GPU, ranks 1.. in order
    /// (`num_gpus - 1` entries, zeros allowed).
    pub peer_tokens: Vec<u32>,
}

impl SweepCoords for RowScatterGatherKernelInput {
    fn coords(&self) -> Coords {
        let total = self.peer_tokens.iter().copied().sum::<u32>();
        let maximum = self.peer_tokens.iter().copied().max().unwrap_or(0);
        let imbalance = if total == 0 {
            1.0
        } else {
            f64::from(maximum) * self.peer_tokens.len() as f64 / f64::from(total)
        };
        Coords::new([f64::from(total), imbalance])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["total_peer_tokens", "peer_imbalance"]
    }
}

/// Total-row points; the axis stops at (and includes) `max_total_tokens`.
const TOTAL_TOKEN_POINTS: [u32; 13] = [
    1, 4, 16, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];
/// Imbalance points below the all-on-one-peer end, which is `peers` itself.
const IMBALANCE_POINTS: [f64; 6] = [1.0, 1.25, 1.5, 2.0, 3.0, 4.0];

fn grid(peers: u32, max_total_tokens: u32) -> SweepGrid {
    let mut totals: Vec<f64> = TOTAL_TOKEN_POINTS
        .into_iter()
        .filter(|&tokens| tokens < max_total_tokens)
        .map(f64::from)
        .collect();
    totals.push(f64::from(max_total_tokens));
    let mut imbalance: Vec<f64> = IMBALANCE_POINTS
        .into_iter()
        .filter(|&ratio| ratio < f64::from(peers))
        .collect();
    imbalance.push(f64::from(peers));
    SweepGrid::new(vec![totals, imbalance])
}

/// The peer split profiled at `(total, imbalance)`: peer 0 carries
/// `round(imbalance · total / peers)` rows (at least the equal share, at most
/// everything) and the rest is spread as evenly as it fits. With fewer rows
/// than peers the trailing peers carry zero.
pub fn canonical_peer_tokens(peers: u32, total: u32, imbalance: f64) -> Vec<u32> {
    assert!(peers >= 1, "a split over no peers");
    let equal_share = total.div_ceil(peers);
    let maximum = ((imbalance * f64::from(total) / f64::from(peers)).round() as u32)
        .clamp(equal_share, total);
    let mut tokens = vec![0; peers as usize];
    tokens[0] = maximum;
    let mut remaining = total - maximum;
    for peer in 1..peers as usize {
        let left = peers as usize - peer;
        let count = remaining.div_ceil(left as u32).min(maximum);
        tokens[peer] = count;
        remaining -= count;
    }
    debug_assert_eq!(remaining, 0);
    tokens
}

pub struct RowScatterGatherSpec;

impl KernelSpec for RowScatterGatherSpec {
    type Config = RowScatterGatherKernelConfig;
    type Input = RowScatterGatherKernelInput;

    const KIND: KernelKind = "row_scatter_gather";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.num_gpus >= 2, "scatter/gather needs a root and a peer, got {} GPUs", config.num_gpus);
        // The byte counts, the profiler's and `off_grid`'s, are of 2-byte rows.
        anyhow::ensure!(config.dtype == DType::Bf16, "row_scatter_gather is measured for bf16 only, not {}", config.dtype.as_str());
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        grid(config.num_gpus - 1, config.max_total_tokens)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        let peers = config.num_gpus - 1;
        grid.expand_2d(|total, imbalance| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with(
                    "peer_tokens",
                    canonical_peer_tokens(peers, total as u32, imbalance),
                )
                .with("hidden_size", config.hidden_size.get())
                .with("dtype", config.dtype.as_str())
                .with("direction", config.direction.as_str())
                .with("fabric", config.fabric.as_str())
        })
    }
}

impl RowScatterGatherSpec {
    /// Past the total axis the transfer is bandwidth-bound: hold the edge
    /// cell's achieved bandwidth at the same imbalance. The weighted fit's total
    /// slope mixes the one-peer rows (one link) into equal splits (seven links)
    /// and over-predicted 1.5-1.8x at 1.5-2x the grid. The bytes are the
    /// profiler's own count, `sum(peer_tokens) · hidden · 2`.
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        let total: u64 = input.peer_tokens.iter().map(|&t| u64::from(t)).sum();
        OffGrid::Bandwidth(total as f64 * config.hidden_size.get() as f64 * 2.0)
    }
}

register_kernel!(RowScatterGatherKernel, RowScatterGatherSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> RowScatterGatherKernelConfig {
        RowScatterGatherKernelConfig {
            backends: vec!["nccl"],
            gpu_name: "NVIDIA B200".to_string(),
            num_gpus: 8,
            hidden_size: Dim::from(4096),
            dtype: DType::Bf16,
            direction: RowScatterGatherDirection::Scatter,
            fabric: Fabric::Nvlink,
            max_total_tokens: 8192,
        }
    }

    /// Every grid cell must name a split whose own coordinates land back on
    /// that cell (else the cache stores a row under the wrong coordinate),
    /// except where the total is too small for the imbalance to be expressed.
    #[test]
    fn canonical_splits_land_on_their_cells() {
        let grid = grid(7, 8192);
        assert_eq!(grid.axes()[0].len(), 10);
        assert_eq!(grid.axes()[1], vec![1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 7.0]);
        for &total in &grid.axes()[0] {
            for &imbalance in &grid.axes()[1] {
                let peer_tokens = canonical_peer_tokens(7, total as u32, imbalance);
                assert_eq!(peer_tokens.iter().sum::<u32>(), total as u32);
                let coords = RowScatterGatherKernelInput { peer_tokens }.coords();
                assert_eq!(coords[0], total);
                if total >= 1024.0 {
                    assert!(
                        (coords[1] - imbalance).abs() < 0.01,
                        "{total} {imbalance} -> {}",
                        coords[1]
                    );
                }
            }
        }
    }

    /// The CP case: an equal 7 x 1024 split sits at imbalance 1 inside the
    /// grid, a load-aware split with idle peers stays inside [1, peers], and
    /// all-zero peers give a finite coordinate.
    #[test]
    fn equal_ragged_and_empty_splits_have_in_range_coords() {
        let equal = RowScatterGatherKernelInput {
            peer_tokens: vec![1024; 7],
        };
        assert_eq!(&*equal.coords(), &[7168.0, 1.0]);
        let ragged = RowScatterGatherKernelInput {
            peer_tokens: vec![2000, 0, 500, 1024, 300, 0, 10],
        };
        let coords = ragged.coords();
        assert_eq!(coords[0], 3834.0);
        assert!((coords[1] - 2000.0 * 7.0 / 3834.0).abs() < 1e-9);
        let empty = RowScatterGatherKernelInput {
            peer_tokens: vec![0; 7],
        };
        assert_eq!(&*empty.coords(), &[0.0, 1.0]);
        assert_eq!(canonical_peer_tokens(7, 4, 1.0), vec![1, 1, 1, 1, 0, 0, 0]);
        assert_eq!(
            canonical_peer_tokens(7, 1024, 7.0),
            vec![1024, 0, 0, 0, 0, 0, 0]
        );
    }

    /// Beyond the grid the bytes must be the profiler's count (all peer rows at
    /// bf16), or holding the edge bandwidth scales the wrong quantity.
    #[test]
    fn off_grid_holds_bandwidth_over_all_peer_bytes() {
        let input = RowScatterGatherKernelInput {
            peer_tokens: vec![2000, 0, 3000, 1000, 2000, 2000, 2000],
        };
        match RowScatterGatherSpec::off_grid(&cfg(), &RowScatterGatherSpec::sweep_grid(&cfg()), &input, "nccl") {
            OffGrid::Bandwidth(bytes) => assert_eq!(bytes, 12000.0 * 4096.0 * 2.0),
            _ => panic!("expected the edge-bandwidth policy"),
        }
    }

    /// Payload fields must equal Python `RowScatterGatherArgs` plus backend.
    #[test]
    fn enumerate_emits_python_args() {
        let mut config = cfg();
        config.direction = RowScatterGatherDirection::Gather;
        let grid = RowScatterGatherSpec::sweep_grid(&config);
        let payloads = RowScatterGatherSpec::enumerate(&config, &grid, "nccl");
        assert_eq!(payloads.len(), 70);
        let fields = payloads[0].fields();
        let mut names: Vec<&str> = fields.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "backend",
                "direction",
                "dtype",
                "fabric",
                "hidden_size",
                "num_gpus",
                "peer_tokens"
            ]
        );
        assert_eq!(fields["direction"], serde_json::json!("gather"));
        assert_eq!(
            fields["peer_tokens"],
            serde_json::json!([1, 0, 0, 0, 0, 0, 0])
        );
    }
}
