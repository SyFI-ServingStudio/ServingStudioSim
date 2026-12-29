//! DeepGEMM's fused non-gated ReLU² + post-expert RMSNorm expert-parallel MoE layer
//! (`deep_gemm.fp8_fp4_mega_moe(..., activation="relu2", post_expert_norm_scales=...)`).
//!
//! One `sm100_fp8_fp4_mega_moe_impl` launch per GPU runs the whole MoE layer of
//! one EP rank: NVLink dispatch over symmetric memory, non-gated `relu2` MXFP8 x
//! MXFP4 routed expert GEMMs (L1 has `intermediate_size` rows), per-expert FP32
//! output RMSNorm before weighted top-k combine, and replicated BF16 non-gated
//! `relu2` shared expert(s) of width `shared_intermediate_size` with FP32 output
//! RMSNorm fused into the same launch.
//!
//! Separate from `mega_moe` (clamped SwiGLU, MXFP8 shared experts, no post-expert
//! norm) because the L1 shape, FLOPs, shared-expert width/dtype, and post-expert
//! RMSNorm contract all differ.
//!
//! `max_tokens_per_rank` bounds the token sweep axis only and is not a profiler key.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::expert_demand::ExpertDemand;
use crate::expert_placement::SlotPlacement;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::mega_moe::token_points;
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MegaMoeRelu2PostnormKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// GPUs in the expert-parallel group; the kernel synchronizes all of them.
    pub ep_size: u32,
    pub hidden_size: Dim,
    /// One non-gated routed expert's intermediate width (L1 rows = `intermediate_size`).
    pub intermediate_size: Dim,
    /// One fused non-gated shared expert's intermediate width (0 when `num_shared_experts == 0`).
    pub shared_intermediate_size: Dim,
    /// Physical routed slots over the whole group, redundant (EPLB) slots
    /// included; each GPU holds `num_experts / ep_size`.
    pub num_experts: u32,
    pub num_shared_experts: u32,
    pub top_k: u32,
    /// MXFP8 routed activations (UE8M0 scale per 32).
    pub activation_dtype: DType,
    /// MXFP4 routed weights; the tensor-core format the backend gates on.
    #[compute_dtype]
    pub weight_dtype: DType,
    /// Shared expert weight and activation format (BF16).
    pub shared_weight_dtype: DType,
    /// Largest per-rank token count the deployment runs (the symmetric
    /// buffer's capacity). Bounds the token axis only.
    pub max_tokens_per_rank: u32,
    /// Where the routed rows come from (over the logical experts).
    pub expert_demand: ExpertDemand,
    /// How the logical experts sit on the `num_experts` physical slots.
    pub placement: SlotPlacement,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MegaMoeRelu2PostnormKernelInput {
    /// Tokens entering the layer on each rank (the busiest rank when they differ).
    pub num_tokens: u32,
}

pub struct MegaMoeRelu2PostnormSpec;

impl KernelSpec for MegaMoeRelu2PostnormSpec {
    type Config = MegaMoeRelu2PostnormKernelConfig;
    type Input = MegaMoeRelu2PostnormKernelInput;

    const KIND: KernelKind = "mega_moe_relu2_postnorm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![config
            .expert_demand
            .token_axis(token_points(config.max_tokens_per_rank))])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(
            config.ep_size >= 1,
            "mega_moe_relu2_postnorm needs ep_size >= 1"
        );
        anyhow::ensure!(
            config.num_experts % config.ep_size == 0,
            "num_experts {} must divide by ep_size {}",
            config.num_experts,
            config.ep_size
        );
        anyhow::ensure!(
            config.top_k >= 1 && config.top_k <= config.num_experts,
            "top_k {} must be in 1..=num_experts",
            config.top_k
        );
        anyhow::ensure!(
            config.max_tokens_per_rank >= 1,
            "max_tokens_per_rank must be positive"
        );
        // DeepGEMM's symmetric buffer and scale layouts tile both widths by 128
        // (the runner's `mega_moe_relu2_postnorm.py`).
        anyhow::ensure!(
            config.hidden_size.get() > 0 && config.hidden_size.get() % 128 == 0,
            "hidden_size {} must be a positive multiple of 128",
            config.hidden_size.get()
        );
        anyhow::ensure!(
            config.intermediate_size.get() > 0 && config.intermediate_size.get() % 128 == 0,
            "intermediate_size {} must be a positive multiple of 128",
            config.intermediate_size.get()
        );
        if config.num_shared_experts == 0 {
            anyhow::ensure!(
                config.shared_intermediate_size.get() == 0,
                "shared_intermediate_size must be 0 when num_shared_experts == 0"
            );
        } else {
            let shared_inter = config.shared_intermediate_size.get();
            anyhow::ensure!(
                shared_inter > 0,
                "shared_intermediate_size must be positive when num_shared_experts > 0"
            );
            let total_shared = u64::from(shared_inter) * u64::from(config.num_shared_experts);
            anyhow::ensure!(
                total_shared % u64::from(config.intermediate_size.get()) == 0,
                "total shared intermediate size {} must be a multiple of intermediate_size {}",
                total_shared,
                config.intermediate_size.get()
            );
        }
        let slots = config
            .placement
            .num_slots(config.expert_demand.num_experts());
        anyhow::ensure!(
            slots == config.num_experts as usize,
            "{:?} over {} experts gives {slots} slots, config has {}",
            config.placement,
            config.expert_demand.num_experts(),
            config.num_experts
        );
        config.expert_demand.prepare().map(|_| ())
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        let global: Vec<u32> = grid.expand_1d(|num_tokens| num_tokens as u32 * config.ep_size);
        let mut slots = config
            .expert_demand
            .per_slot_batches(
                config.top_k,
                &global,
                config.placement,
                config.ep_size as usize,
            )
            .expect("validate_config proved this source readable")
            .into_iter();
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("ep_size", config.ep_size)
                .with("num_tokens", num_tokens as u32)
                .with("hidden_size", config.hidden_size.get())
                .with("intermediate_size", config.intermediate_size.get())
                .with(
                    "shared_intermediate_size",
                    config.shared_intermediate_size.get(),
                )
                .with("num_experts", config.num_experts)
                .with("num_shared_experts", config.num_shared_experts)
                .with("top_k", config.top_k)
                .with("activation_dtype", config.activation_dtype.as_str())
                .with("weight_dtype", config.weight_dtype.as_str())
                .with("shared_weight_dtype", config.shared_weight_dtype.as_str())
                .with(
                    "per_slot_rows",
                    slots.next().expect("one histogram per grid point"),
                )
        })
    }
}

register_kernel!(MegaMoeRelu2PostnormKernel, MegaMoeRelu2PostnormSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sweep::Axis;
    use serde_json::Value;

    fn ep8_relu2_config(max_tokens_per_rank: u32) -> MegaMoeRelu2PostnormKernelConfig {
        MegaMoeRelu2PostnormKernelConfig {
            backends: vec!["deepgemm_sm100"],
            gpu_name: "NVIDIA B200".to_string(),
            ep_size: 8,
            hidden_size: 8192.into(),
            intermediate_size: 4096.into(),
            shared_intermediate_size: 8192.into(),
            num_experts: 256,
            num_shared_experts: 1,
            top_k: 8,
            activation_dtype: DType::Mxfp8E4m3,
            weight_dtype: DType::Mxfp4E2m1,
            shared_weight_dtype: DType::Bf16,
            max_tokens_per_rank,
            expert_demand: ExpertDemand::popularity(
                &crate::routing::RoutingDistribution::uniform(256),
                2,
            ),
            placement: SlotPlacement::Contiguous,
        }
    }

    /// Catches key drift between Rust ArgsPayload and Python MegaMoeRelu2PostnormArgs
    /// or leaking `max_tokens_per_rank` into the DB row key.
    #[test]
    fn enumerate_emits_exact_python_args_without_capacity() {
        let config = ep8_relu2_config(8192);
        assert!(MegaMoeRelu2PostnormSpec::validate_config(&config).is_ok());
        let payloads = MegaMoeRelu2PostnormSpec::enumerate(
            &config,
            &SweepGrid::new(vec![Axis::values([128])]),
            "deepgemm_sm100",
        );
        let fields = payloads[0].fields();
        let mut names: Vec<&str> = fields.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "activation_dtype",
                "backend",
                "ep_size",
                "hidden_size",
                "intermediate_size",
                "num_experts",
                "num_shared_experts",
                "num_tokens",
                "per_slot_rows",
                "shared_intermediate_size",
                "shared_weight_dtype",
                "top_k",
                "weight_dtype",
            ]
        );
        let rows: Vec<u64> = fields["per_slot_rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(rows.len(), 256);
        assert_eq!(rows.iter().sum::<u64>(), 128 * 8 * 8);
        assert_eq!(fields["shared_intermediate_size"], Value::from(8192_u32));
        assert_eq!(fields["shared_weight_dtype"], Value::from("bf16"));
        assert_eq!(fields["weight_dtype"], Value::from("mxfp4_e2m1"));
    }

    /// Catches shared_intermediate_size that DeepGEMM's SymmBuffer cannot represent
    /// as an integer multiple of routed intermediate_size.
    #[test]
    fn config_rejects_inconsistent_shared_intermediate() {
        let mut config = ep8_relu2_config(8192);
        config.shared_intermediate_size = 6144.into();
        assert!(MegaMoeRelu2PostnormSpec::validate_config(&config).is_err());

        config.num_shared_experts = 0;
        assert!(MegaMoeRelu2PostnormSpec::validate_config(&config).is_err());

        config.shared_intermediate_size = 0.into();
        assert!(MegaMoeRelu2PostnormSpec::validate_config(&config).is_ok());
    }

    /// Catches grids exceeding the 500-feasible-coordinate design ceiling.
    #[test]
    fn sweep_grid_stays_within_feasible_coordinate_ceiling() {
        let config = ep8_relu2_config(8192);
        let grid = MegaMoeRelu2PostnormSpec::sweep_grid(&config);
        let count = grid.expand_1d(|_| ()).len();
        assert!(count > 0 && count <= 500, "unexpected grid size: {count}");
    }
}
