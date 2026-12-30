//! Copy-engine batched copy: one `cuMemcpyBatchAsync` of `num_pieces` pieces
//! of `piece_bytes` each, no SMs.
//!
//! The KV pool mover's byte path (`pp-impl/ssengine/kvpool/mover.py`
//! `Driver.batch`): one call at the CUDA 12.8 ABI, one attribute (source in
//! stream order) for every copy, on a stream of its own. `route` is static
//! identity, one cache per route: `peer_pull` / `peer_push` (HBM to a peer's
//! HBM over NVLink, issued on the receiving / sending GPU) and `h2d` / `d2h`
//! (pinned host memory on the GPU's NUMA node). The measured time is what the
//! issuer waits: the driver call until the stream has finished it.
//!
//! The cost is a fixed part (driver call, completion), a part per piece (the
//! copy engine's descriptor rate, which dominates pieces of tens of KB) and a
//! part per byte (the link). Over `(num_pieces, piece_bytes)` that is
//! `a + b·N + c·N·P`, which bilinear interpolation reproduces exactly, and
//! `N·P` is the batch's bytes, so the grid extends by the product
//! ([`Extrapolation::Product`]): past the grid in pieces it adds the edge's
//! per-piece time, past it in piece size the edge's per-byte time.
//!
//! Grid: pieces `1 .. 4096` and piece sizes `1 KiB .. 4 MiB`, powers of two
//! (169 points per route); the largest point is a 16 GiB batch. Piece sizes
//! reach 4 MiB so that the per-byte slope the product extends past the grid
//! comes from cells whose time is well above the run-to-run noise, also at a
//! few pieces.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

/// Where a batch's pieces sit and which GPU's stream issues it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CopyRoute {
    /// A peer GPU's HBM to this GPU's, issued here (a pull).
    PeerPull,
    /// This GPU's HBM to a peer GPU's, issued here (a push).
    PeerPush,
    /// Pinned host memory to this GPU's HBM.
    H2d,
    /// This GPU's HBM to pinned host memory.
    D2h,
}

impl CopyRoute {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PeerPull => "peer_pull",
            Self::PeerPush => "peer_push",
            Self::H2d => "h2d",
            Self::D2h => "d2h",
        }
    }
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CopyEngineBatchKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub route: CopyRoute,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct CopyEngineBatchKernelInput {
    /// Copies in the one batch call.
    pub num_pieces: u64,
    /// Bytes of each copy.
    pub piece_bytes: u64,
}

pub struct CopyEngineBatchSpec;

impl KernelSpec for CopyEngineBatchSpec {
    type Config = CopyEngineBatchKernelConfig;
    type Input = CopyEngineBatchKernelInput;

    const KIND: KernelKind = "copy_engine_batch";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::pow2(0, 12), Axis::pow2(10, 22)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_pieces, piece_bytes| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("route", config.route.as_str())
                .with("num_pieces", num_pieces as u64)
                .with("piece_bytes", piece_bytes as u64)
        })
    }
}

register_kernel!(CopyEngineBatchKernel, CopyEngineBatchSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn cfg(route: CopyRoute) -> CopyEngineBatchKernelConfig {
        CopyEngineBatchKernelConfig {
            backends: vec!["cuda_driver"],
            gpu_name: "NVIDIA B200".to_string(),
            route,
        }
    }

    /// The route is serialized as the Python runner's route string; a
    /// mismatch would key every row under a route the runner rejects.
    #[test]
    fn routes_serialize_as_the_runner_reads_them() {
        for route in [
            CopyRoute::PeerPull,
            CopyRoute::PeerPush,
            CopyRoute::H2d,
            CopyRoute::D2h,
        ] {
            assert_eq!(
                serde_json::to_value(route).unwrap(),
                Value::from(route.as_str())
            );
        }
    }

    /// Payload fields are exactly Python `CopyEngineBatchArgs` plus backend,
    /// and the grid is the documented 13 x 13 rectangle.
    #[test]
    fn enumerate_emits_the_python_args() {
        let c = cfg(CopyRoute::H2d);
        let grid = CopyEngineBatchSpec::sweep_grid(&c);
        let payloads = CopyEngineBatchSpec::enumerate(&c, &grid, "cuda_driver");
        assert_eq!(payloads.len(), 13 * 13);
        let fields = payloads[0].fields();
        assert_eq!(fields.len(), 4);
        assert_eq!(fields.get("route"), Some(&Value::from("h2d")));
        assert_eq!(fields.get("num_pieces"), Some(&Value::from(1u64)));
        assert_eq!(fields.get("piece_bytes"), Some(&Value::from(1024u64)));
        let last = payloads.last().unwrap().fields();
        assert_eq!(last.get("num_pieces"), Some(&Value::from(4096u64)));
        assert_eq!(last.get("piece_bytes"), Some(&Value::from(1u64 << 22)));
    }

    #[test]
    fn input_coords_are_pieces_then_piece_bytes() {
        let input = CopyEngineBatchKernelInput {
            num_pieces: 300,
            piece_bytes: 18_432,
        };
        assert_eq!(&*input.coords(), &[300.0, 18_432.0]);
    }
}
