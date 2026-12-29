//! The move of requests' recurrent states to the cache block they enter, every request and state in one launch: vLLM's
//! `precopy_mamba_align_fused_kernel`. A request that stays in its block costs a program that exits early; one that is copied adds the
//! bytes of its states, so the two axes add.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RecurrentStateCopyKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Layers with one window state and one matrix state.
    pub num_layers: u32,
    pub window_state_bytes: u32,
    pub matrix_state_bytes: u32,
    /// Layers with a window state only.
    pub extra_window_layers: u32,
    pub extra_window_state_bytes: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct RecurrentStateCopyKernelInput {
    pub num_requests: u32,
    pub num_copied_requests: u32,
}

pub struct RecurrentStateCopySpec;

impl KernelSpec for RecurrentStateCopySpec {
    type Config = RecurrentStateCopyKernelConfig;
    type Input = RecurrentStateCopyKernelInput;

    const KIND: KernelKind = "recurrent_state_copy";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::values([1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256]), Axis::values([0, 1, 2, 4, 8, 16, 32])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|num_requests, num_copied_requests| num_copied_requests > num_requests)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_requests, num_copied_requests| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_requests", num_requests as u32)
                .with("num_copied_requests", num_copied_requests as u32)
                .with("num_layers", config.num_layers)
                .with("window_state_bytes", config.window_state_bytes)
                .with("matrix_state_bytes", config.matrix_state_bytes)
                .with("extra_window_layers", config.extra_window_layers)
                .with("extra_window_state_bytes", config.extra_window_state_bytes)
        })
    }
}

register_kernel!(RecurrentStateCopyKernel, RecurrentStateCopySpec);
