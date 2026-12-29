//! MoE dispatch that NVFP4-quantizes each rank's bf16 activations while it
//! all-gathers them with their block scales and top-k routing (one launch in
//! place of the activation quantization plus `moe_ep_quantized_all_gather`).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::moe_ep_all_gather::{
    canonical_tokens, collective_grid, MoeEpCollectiveKernelInput,
};
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoeEpQuantizeAndAllGatherKernelConfig {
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
}

pub struct MoeEpQuantizeAndAllGatherSpec;

impl KernelSpec for MoeEpQuantizeAndAllGatherSpec {
    type Config = MoeEpQuantizeAndAllGatherKernelConfig;
    type Input = MoeEpCollectiveKernelInput;

    const KIND: KernelKind = "moe_ep_quantize_and_all_gather";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // The fixed exchange's limits (runner `moe_ep_mnnvl_lamport.py`, `spec_error`): 2 to 8 ranks on MNNVL memory, NVFP4 rows.
        anyhow::ensure!((2..=8).contains(&config.num_gpus), "the fixed exchange runs 2 to 8 ranks, not {}", config.num_gpus);
        anyhow::ensure!(
            config.activation_dtype == DType::Nvfp4E2m1,
            "the fixed exchange gathers nvfp4_e2m1 activations, not {}",
            config.activation_dtype.as_str()
        );
        anyhow::ensure!(config.fabric == "nvlink", "the fixed exchange needs NVLink-mapped memory, not {:?}", config.fabric);
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        collective_grid(config.max_total_tokens)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|total, ragged_max| {
            canonical_tokens(config.num_gpus, total as u32, ragged_max as u32).is_none()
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

register_kernel!(
    MoeEpQuantizeAndAllGatherKernel,
    MoeEpQuantizeAndAllGatherSpec
);
