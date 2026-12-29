//! Ragged all-gatherv of quantized activations (NVFP4 or MXFP8), their block
//! scales and top-k routing for naive DP/EP MoE that quantizes and routes
//! before dispatch.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::moe_ep_all_gather::{
    canonical_tokens, collective_grid_with_totals, extra_total_off_the_zero_line,
    MoeEpCollectiveKernelInput,
};
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoeEpQuantizedAllGatherKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    pub hidden_size: Dim,
    pub top_k: Dim,
    #[compute_dtype]
    pub activation_dtype: DType,
    pub fabric: String,
    /// Largest token count summed over the group; bounds the total-token axis.
    pub max_total_tokens: u32,
    /// Extra total-token grid points chosen by the arch: the totals its
    /// equal-split steps exchange between the shared grid's points, measured
    /// on the equal-split line rather than interpolated. Pricing is unchanged.
    /// Empty (the default, and absent from the serialized config, so existing
    /// identities are unchanged) keeps the shared grid.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_total_tokens: Vec<u32>,
}

pub struct MoeEpQuantizedAllGatherSpec;

impl KernelSpec for MoeEpQuantizedAllGatherSpec {
    type Config = MoeEpQuantizedAllGatherKernelConfig;
    type Input = MoeEpCollectiveKernelInput;

    const KIND: KernelKind = "moe_ep_quantized_all_gather";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // PyNcclCommunicator accepts any world size but disables itself at one rank, where no collective runs.
        anyhow::ensure!(config.num_gpus >= 2, "EP all-gather needs >= 2 ranks, got {}", config.num_gpus);
        // The formats the runner packs (`_QUANTIZED_SCALE_GROUP` of `moe_ep_collectives_vllm_pynccl.py`).
        anyhow::ensure!(
            matches!(config.activation_dtype, DType::Nvfp4E2m1 | DType::Mxfp8E4m3),
            "the quantized EP all-gather is measured for nvfp4_e2m1 and mxfp8_e4m3, not {}",
            config.activation_dtype.as_str()
        );
        // One node over NVLink, or the job's nodes over InfiniBand (vllm_pynccl).
        anyhow::ensure!(matches!(config.fabric.as_str(), "nvlink" | "infiniband"), "fabric must be nvlink or infiniband, got {:?}", config.fabric);
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        collective_grid_with_totals(config.max_total_tokens, &config.extra_total_tokens)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|total, ragged_max| {
            canonical_tokens(config.num_gpus, total as u32, ragged_max as u32).is_none()
                || extra_total_off_the_zero_line(total as u32, ragged_max as u32)
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|total, ragged_max| {
            let per_rank_tokens =
                canonical_tokens(config.num_gpus, total as u32, ragged_max as u32)
                    .unwrap_or_else(|| vec![total as u32; config.num_gpus as usize]);
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("per_rank_tokens", per_rank_tokens)
                .with("hidden_size", config.hidden_size.get())
                .with("top_k", config.top_k.get())
                .with("activation_dtype", config.activation_dtype.as_str())
                .with("fabric", config.fabric.clone())
        })
    }
}

register_kernel!(MoeEpQuantizedAllGatherKernel, MoeEpQuantizedAllGatherSpec);
