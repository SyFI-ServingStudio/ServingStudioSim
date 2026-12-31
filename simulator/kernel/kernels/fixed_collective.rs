//! Equal-count byte collectives on one node's group of GPUs. Each point measures
//! one complete NCCL operation over all the participating ranks.

use common::Fabric;
use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::SweepGrid;
use crate::{KernelConfig, SweepCoords};

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FixedCollectiveOp {
    AllToAll,
    AllGather,
    Broadcast,
}

impl FixedCollectiveOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AllToAll => "all_to_all",
            Self::AllGather => "all_gather",
            Self::Broadcast => "broadcast",
        }
    }
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FixedCollectiveKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    pub operation: FixedCollectiveOp,
    pub fabric: Fabric,
    /// Known application payloads to price at their measured sizes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_bytes_per_peer: Vec<u64>,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct FixedCollectiveKernelInput {
    /// Size of one peer block. An all-to-all rank sends num_gpus distinct
    /// blocks (including itself); gather and broadcast replicate one block.
    pub bytes_per_peer: u64,
}

pub struct FixedCollectiveSpec;

impl KernelSpec for FixedCollectiveSpec {
    type Config = FixedCollectiveKernelConfig;
    type Input = FixedCollectiveKernelInput;
    const KIND: KernelKind = "fixed_collective";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.num_gpus >= 2, "a collective needs at least 2 GPUs, got {}", config.num_gpus);
        // The runners launch one node's rank group (`fixed_collective.py`).
        for &backend in &config.backends {
            let measured = match backend {
                "sglang_nccl" => config.operation == FixedCollectiveOp::AllGather
                    && matches!(config.fabric, Fabric::Nvlink | Fabric::Pcie | Fabric::PcieP2p),
                _ => config.fabric == Fabric::Nvlink,
            };
            anyhow::ensure!(measured, "fixed_collective/{backend} does not measure {} over {}", config.operation.as_str(), config.fabric.as_str());
        }
        anyhow::ensure!(!config.extra_bytes_per_peer.contains(&0), "a collective grid payload must be positive");
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        // Whole-cache broadcasts can exceed 4 GiB. The other operations'
        // inputs are activation or cache shards from a single step.
        let last = match config.operation {
            FixedCollectiveOp::Broadcast => 35,
            _ => 28,
        };
        let mut sizes = vec![1.0];
        for exp in 8..last {
            let size = 1u64 << exp;
            sizes.extend([size as f64, (size + size / 2) as f64]);
        }
        sizes.push((1u64 << last) as f64);
        sizes.extend(config.extra_bytes_per_peer.iter().map(|&bytes| bytes as f64));
        sizes.sort_unstable_by(f64::total_cmp);
        sizes.dedup();
        SweepGrid::new(vec![sizes])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|size| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("operation", config.operation.as_str())
                .with("bytes_per_peer", size as u64)
                .with("fabric", config.fabric.as_str())
        })
    }
}

register_kernel!(FixedCollectiveKernel, FixedCollectiveSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_sglangs_all_gather_is_measured_over_pcie() {
        let check = |backend, operation, fabric| {
            FixedCollectiveSpec::validate_config(&FixedCollectiveKernelConfig {
                backends: vec![backend],
                gpu_name: "NVIDIA B200".into(),
                num_gpus: 4,
                operation,
                fabric,
                extra_bytes_per_peer: Vec::new(),
            })
        };
        for fabric in [Fabric::Nvlink, Fabric::Pcie, Fabric::PcieP2p] {
            assert!(check("sglang_nccl", FixedCollectiveOp::AllGather, fabric).is_ok());
        }
        assert!(check("sglang_nccl", FixedCollectiveOp::AllToAll, Fabric::Pcie).is_err());
        assert!(check("nccl", FixedCollectiveOp::AllGather, Fabric::Pcie).is_err());
    }

    #[test]
    fn whole_prefix_broadcast_enumerates_sizes_beyond_four_gibibytes() {
        let cfg = FixedCollectiveKernelConfig {
            backends: vec!["nccl"],
            gpu_name: "NVIDIA B200".into(),
            num_gpus: 8,
            operation: FixedCollectiveOp::Broadcast,
            fabric: Fabric::Nvlink,
            extra_bytes_per_peer: Vec::new(),
        };
        let grid = FixedCollectiveSpec::sweep_grid(&cfg);
        let args = FixedCollectiveSpec::enumerate(&cfg, &grid, "nccl");
        let last = args.last().unwrap().fields();
        assert_eq!(last["bytes_per_peer"], 1_u64 << 35);
        assert_eq!(last["operation"], "broadcast");
    }
}
