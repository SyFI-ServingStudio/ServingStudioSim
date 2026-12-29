//! All-to-all of partial attention outputs with their softmax statistics: when
//! a sequence's KV cache is split over a group, every rank sends each rank the
//! partial outputs of that rank's rows and heads. The weighted sum that follows
//! is not included.

use common::Fabric;
use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PartialOutputAllToAllKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    /// Value elements of one block: one head's width.
    pub value_elements: Dim,
    /// fp32 softmax statistics of one block.
    pub stats_elements: u32,
    #[compute_dtype]
    pub value_dtype: DType,
    pub fabric: Fabric,
    /// Most blocks one rank sends each peer; bounds the grid.
    pub max_blocks_per_peer: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct PartialOutputAllToAllKernelInput {
    /// Blocks each rank sends every rank, itself included: query rows x heads.
    pub blocks_per_peer: u32,
}

pub struct PartialOutputAllToAllSpec;

/// The smallest measured exchange; a smaller one costs the same launch.
const MIN_BLOCKS: u32 = 16;

impl KernelSpec for PartialOutputAllToAllSpec {
    type Config = PartialOutputAllToAllKernelConfig;
    type Input = PartialOutputAllToAllKernelInput;
    const KIND: KernelKind = "partial_output_all_to_all";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.num_gpus >= 2, "an all-to-all needs at least 2 GPUs, got {}", config.num_gpus);
        // `decode_cp_a2a_alltoall` takes an even count of at least 2 (`flashinfer_direct_exchange.py`).
        anyhow::ensure!(config.stats_elements >= 2 && config.stats_elements % 2 == 0, "stats_elements must be even and at least 2, got {}", config.stats_elements);
        anyhow::ensure!(config.value_dtype == DType::Bf16, "partial_output_all_to_all is measured for bf16 values, not {}", config.value_dtype.as_str());
        anyhow::ensure!(config.fabric == Fabric::Nvlink, "partial_output_all_to_all is measured over nvlink only, not {}", config.fabric.as_str());
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        let last = config.max_blocks_per_peer.max(MIN_BLOCKS).next_power_of_two();
        let blocks = std::iter::successors(Some(MIN_BLOCKS), |blocks| blocks.checked_mul(2)).take_while(|&blocks| blocks <= last);
        SweepGrid::new(vec![blocks.map(f64::from).collect()])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|blocks| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("blocks_per_peer", blocks as u32)
                .with("value_elements", config.value_elements.get())
                .with("stats_elements", config.stats_elements)
                .with("value_dtype", config.value_dtype.as_str())
                .with("fabric", config.fabric.as_str())
        })
    }
}

register_kernel!(PartialOutputAllToAllKernel, PartialOutputAllToAllSpec);
