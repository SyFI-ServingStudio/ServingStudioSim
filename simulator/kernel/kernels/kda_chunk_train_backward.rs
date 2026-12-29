//! `kda_chunk_train_backward`: the chunked training backward of KDA (Kimi Delta Attention), one call.
//!
//! Reads the forward's query / key / value / beta / per-channel gate, the output gradient, and the gradient of each segment's
//! final state (dht, received from the later ranks under CP). Writes the gradients of query / key / value / beta / gate and of
//! each segment's initial state (dh0, sent to the earlier ranks). This is FLA's `chunk_kda_bwd`: recompute w/u/A inside each
//! chunk, then scan the states backward across chunks.
//!
//! The payload fields (backend, num_sequences, sequence_length, num_heads, head_dim, dtype) match the Python `KdaChunkTrainBackwardArgs`.
//!
//! A training batch has no decode rows and equal-length segments (under CP zigzag a rank holds two equal blocks), so the Input is
//! (segments, segment length). The backward state scan (sequence_length / 64 chunks) is the critical path; segments run in parallel.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KdaChunkTrainBackwardKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// KDA heads on this rank (CP does not shard heads; 64 in GLM-5.3-Flash).
    pub num_heads: Dim,
    /// Head dim, K = V (128).
    pub head_dim: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct KdaChunkTrainBackwardKernelInput {
    /// Equal-length segments in this call (varlen packing).
    pub num_sequences: u32,
    /// Tokens per segment.
    pub sequence_length: u32,
}

pub struct KdaChunkTrainBackwardSpec;

impl KernelSpec for KdaChunkTrainBackwardSpec {
    type Config = KdaChunkTrainBackwardKernelConfig;
    type Input = KdaChunkTrainBackwardKernelInput;

    const KIND: KernelKind = "kda_chunk_train_backward";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 1 .. 8 segments of 64 (one chunk) .. 65536 tokens.
        // Why 8: at 2^20 total tokens (segments × length) the autograd backward of cuDNN KDA runs out of memory on a B200 (180 GB).
        // q/k/v/gate with their gradients, the output and its gradient are 10 buffers of 2^20 × 64 heads × 128 × 2 B = 16 GiB, and the
        // forward's fp32 state per chunk is 2^14 chunks × 64 heads × 128 × 128 × 4 B = 64 GiB; the backward needs all of it. 8 × 65536 =
        // 2^19 fits. Training stays far below 2^20 per call: GLM-5.3-Flash 128k / 256k at CP8 is 2 segments (zigzag) × 8192 / 16384
        // tokens per rank, and 256k without CP is 1 segment × 2^18. Beyond the grid, extrapolate by the product of the two axes.
        SweepGrid::new(vec![Axis::pow2(0, 3), Axis::pow2(6, 16)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        // Total chunks = segments × length / 64, so the product of the axes is the work.
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_sequences, sequence_length| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_sequences", num_sequences as u32)
                .with("sequence_length", sequence_length as u32)
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(KdaChunkTrainBackwardKernel, KdaChunkTrainBackwardSpec);

#[cfg(test)]
mod tests {
    use super::{KdaChunkTrainBackwardKernelConfig, KdaChunkTrainBackwardKernelInput, KdaChunkTrainBackwardSpec};
    use crate::bridge::DType;
    use crate::kernels::engine::KernelSpec;
    use crate::{Dim, SlotInput, SweepCoords};

    fn config() -> KdaChunkTrainBackwardKernelConfig {
        KdaChunkTrainBackwardKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), num_heads: Dim::lit(64), head_dim: Dim::lit(128), dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = KdaChunkTrainBackwardSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 2);
        assert_eq!(grid.axes()[0].len(), 4);
        assert_eq!(grid.axes()[1].len(), 11);
    }

    #[test]
    fn input_projects_to_both_axes_and_converts_to_slot_input() {
        let input = KdaChunkTrainBackwardKernelInput { num_sequences: 2, sequence_length: 8192 };
        assert_eq!(&*input.coords(), &[2.0, 8192.0]);
        assert!(matches!(SlotInput::from(input), SlotInput::KdaChunkTrainBackward(_)));
    }

    /// These payload fields are the contract with the Python `KdaChunkTrainBackwardArgs`.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = KdaChunkTrainBackwardSpec::enumerate(&config, &KdaChunkTrainBackwardSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_sequences", "sequence_length", "num_heads", "head_dim", "dtype"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
