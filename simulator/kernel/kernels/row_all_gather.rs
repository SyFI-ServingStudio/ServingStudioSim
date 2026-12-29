//! Ragged all-gather of bf16 rows: every rank of a group contributes its rows
//! and receives every rank's rows (all-gatherv semantics). Used where a group
//! gathers activations ahead of a sharded op, e.g. an attention-TP group
//! gathering its members' inputs.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, BackendGrid, register_kernel};
use crate::kernels::moe_ep_all_gather::{
    canonical_tokens, collective_grid_with_totals, extra_total_off_the_zero_line,
    runs_split, split_ratio_coords, split_ratio_grid, MoeEpCollectiveKernelInput,
};
use crate::sweep::{Coords, SweepGrid};
use crate::{Dim, KernelConfig};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RowAllGatherKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    pub hidden_size: Dim,
    #[compute_dtype]
    pub dtype: DType,
    pub fabric: String,
    /// Largest row count summed over the group; bounds the total-row axis.
    pub max_total_tokens: u32,
    /// Totals the arch gathers in equal splits besides the shared sweep's
    /// (a full chunk's), each profiled at its equal split.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_total_tokens: Vec<u32>,
}

pub struct RowAllGatherSpec;

fn spec(
    config: &RowAllGatherKernelConfig,
    backend: &'static str,
    per_rank_tokens: Vec<u32>,
) -> ArgsPayload {
    ArgsPayload::new()
        .with("backend", backend)
        .with("num_gpus", config.num_gpus)
        .with("per_rank_tokens", per_rank_tokens)
        .with("hidden_size", config.hidden_size.get())
        .with("dtype", config.dtype.as_str())
        .with("fabric", config.fabric.clone())
}

impl KernelSpec for RowAllGatherSpec {
    type Config = RowAllGatherKernelConfig;
    type Input = MoeEpCollectiveKernelInput;

    const KIND: KernelKind = "row_all_gather";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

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

    fn backend_grid(config: &Self::Config, backend: &'static str) -> Option<BackendGrid> {
        split_ratio_grid(
            backend,
            config.num_gpus,
            config.max_total_tokens,
            &config.extra_total_tokens,
            |per_rank_tokens| spec(config, backend, per_rank_tokens),
        )
    }

    fn backend_coords(config: &Self::Config, kind_coords: &Coords) -> Coords {
        split_ratio_coords(config.num_gpus, kind_coords)
    }

    fn backend_runs(config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        runs_split(backend, config.hidden_size.get(), spec)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!((2..=8).contains(&config.num_gpus), "row_all_gather is measured on 2 to 8 GPUs, not {}", config.num_gpus);
        anyhow::ensure!(config.dtype == DType::Bf16, "row_all_gather is measured for bf16, not {}", config.dtype.as_str());
        anyhow::ensure!(config.fabric == "nvlink", "row_all_gather is measured over nvlink, not {}", config.fabric);
        Ok(())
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
            spec(config, backend, per_rank_tokens)
        })
    }
}

register_kernel!(RowAllGatherKernel, RowAllGatherSpec);
