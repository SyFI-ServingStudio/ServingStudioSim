//! DeepGEMM's fused expert-parallel MoE layer (`deep_gemm.fp8_fp4_mega_moe`,
//! `deep_gemm.nvfp4_mega_moe`).
//!
//! One mega MoE launch per GPU runs the whole routed MoE of one EP rank:
//! dispatch over NVLink from every peer's symmetric buffer, gate/up GEMM,
//! clamped SwiGLU, down GEMM, combine back to the source ranks, and the fused
//! shared expert. DeepInfer calls the fp8xfp4 kernel once per MoE layer
//! (`v4_modules/mlp.py` `mega_moe_forward`); vLLM's `MEGA_MOE_NVFP4` experts
//! call the NVFP4 one (NVFP4 routed weights and dispatch, bf16 shared expert).
//!
//! The query is the busiest rank's token count `n_max` and the group's total
//! `T`. The ranks need not carry equal counts: a data-parallel step with one
//! prefilling rank and seven decoding ones is the common case. Under skew the
//! dispatch is every receiver pulling its rows from the heavy rank (that
//! rank's egress grows with `n_max`), the combine pushes them back (its
//! ingress grows with `n_max`) and reduces locally, the shared expert runs on
//! each rank's own tokens, the expert GEMMs follow the group total `T`, and
//! every rank waits inside the kernel for the slowest. The cache is therefore
//! 2D over `n_max` and the fill of the other ranks,
//! `s = (T - n_max) / ((ep_size - 1) * n_max)` in `[0, 1]`: `s = 1` is the
//! equal split (every rank at `n_max`), `s = 0` one busy rank and idle peers.
//! A grid cell `(n_max, s)` is profiled at rank 0 = `n_max` and the remaining
//! `T - n_max` tokens spread as evenly as `n_max` allows
//! ([`canonical_tokens`], the naive DP/EP collectives' split).
//!
//! The key also carries the rows every physical slot of the group receives
//! (`per_slot_rows`), drawn at the group total `T` from the deployment's
//! expert demand and placed by its [`SlotPlacement`]: a rank's work is its
//! slots' M blocks (`ceil(rows / block_m)` per slot, DeepGEMM
//! `scheduler/mega_moe.cuh`) plus the shared expert on its own tokens.
//!
//! `max_tokens_per_rank` (the symmetric buffer's capacity, a kernel template
//! argument) only bounds the token axis; it is not a profiler key because an
//! A/B at fixed token count showed no timing effect.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::{CacheKind, Extrapolation};
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::kernels::moe_ep_all_gather::canonical_tokens;
use crate::timing::sweep::{Axis, Coords, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MegaMoeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// GPUs in the expert-parallel group; the kernel synchronizes all of them.
    pub ep_size: u32,
    pub hidden_size: Dim,
    /// One routed expert's intermediate width (the shared expert's is
    /// `num_shared_experts` times it).
    pub intermediate_size: Dim,
    /// Physical routed slots over the whole group, redundant (EPLB) slots
    /// included; each GPU holds `num_experts / ep_size`.
    pub num_experts: u32,
    pub num_shared_experts: u32,
    pub top_k: u32,
    /// Dispatched activations: MXFP8 (UE8M0 scale per 32) or NVFP4 (E4M3
    /// scale per 16, FP32 scale per token).
    pub activation_dtype: DType,
    /// Routed weights, MXFP4 or NVFP4; the tensor-core format the backend
    /// gates on.
    #[compute_dtype]
    pub weight_dtype: DType,
    /// Shared expert weights: MXFP8 (DeepInfer) or bf16 (vLLM NVFP4).
    pub shared_dtype: DType,
    /// Largest per-rank token count the deployment runs (the symmetric
    /// buffer's capacity). Bounds the token axis only.
    pub max_tokens_per_rank: u32,
    /// Where the routed rows come from (over the logical experts).
    pub expert_demand: ExpertDemand,
    /// How the logical experts sit on the `num_experts` physical slots.
    pub placement: SlotPlacement,
    /// Where the skewed cells' (fill < 1) routed rows come from; `None` is
    /// `expert_demand`. A config standing for one layer passes the model's
    /// layer fold here: its equal-split line stays the layer's own, and the
    /// skewed cells are one row set every layer shares.
    #[serde(default)]
    pub skew_demand: Option<ExpertDemand>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MegaMoeKernelInput {
    /// Tokens entering the layer on the busiest rank.
    pub num_tokens: u32,
    /// Tokens entering the layer over the whole EP group. 0 means every rank
    /// has `num_tokens`.
    #[serde(default)]
    pub group_tokens: u32,
}

impl MegaMoeKernelInput {
    /// Every rank at `num_tokens`.
    pub fn uniform(num_tokens: u32) -> Self {
        Self {
            num_tokens,
            group_tokens: 0,
        }
    }

    /// The busiest rank and the group total of per-rank counts.
    pub fn from_ranks(per_rank_tokens: impl IntoIterator<Item = u32>) -> Self {
        let (num_tokens, group_tokens) = per_rank_tokens
            .into_iter()
            .fold((0, 0), |(max, sum), tokens| (max.max(tokens), sum + tokens));
        Self {
            num_tokens,
            group_tokens,
        }
    }
}

/// The config-free view reports the busiest rank and the group total;
/// `MegaMoeSpec::cache_coords` projects them onto `(n_max, s)` with the
/// group size.
impl SweepCoords for MegaMoeKernelInput {
    fn coords(&self) -> Coords {
        Coords::new([f64::from(self.num_tokens), f64::from(self.group_tokens)])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["num_tokens", "skew_fill"]
    }
}

/// The other ranks' fill `s = (T - n_max) / ((ep_size - 1) * n_max)`,
/// clamped to `[0, 1]`; 1 (the equal split) when the group has one rank, the
/// busiest rank is idle, or `group_tokens` is 0 (unset).
pub fn skew_fill(ep_size: u32, num_tokens: u32, group_tokens: u32) -> f64 {
    if ep_size <= 1 || num_tokens == 0 || group_tokens == 0 {
        return 1.0;
    }
    let others = f64::from(group_tokens.saturating_sub(num_tokens));
    (others / (f64::from(ep_size - 1) * f64::from(num_tokens))).clamp(0.0, 1.0)
}

/// The fill axis: one busy rank (0) to the equal split (1), dense near 0
/// where a prefilling rank meets decoding ones.
pub const SKEW_FILLS: [f64; 7] = [0.0, 1.0 / 128.0, 1.0 / 32.0, 1.0 / 8.0, 0.25, 0.5, 1.0];

/// The per-rank counts profiled at grid cell `(num_tokens, fill)`: rank 0 at
/// `num_tokens`, the rest of `T = num_tokens + round(fill * (ep - 1) *
/// num_tokens)` spread as evenly as `num_tokens` allows. `None` is the equal
/// split.
pub fn rank_split(ep_size: u32, num_tokens: u32, fill: f64) -> Option<Vec<u32>> {
    let total = group_total(ep_size, num_tokens, fill);
    if total >= num_tokens * ep_size {
        return None;
    }
    canonical_tokens(ep_size, total, num_tokens)
}

/// The group total of grid cell `(num_tokens, fill)`.
fn group_total(ep_size: u32, num_tokens: u32, fill: f64) -> u32 {
    let others = (fill * f64::from(ep_size.saturating_sub(1)) * f64::from(num_tokens)).round();
    num_tokens + others as u32
}

pub struct MegaMoeSpec;

/// Small-batch head of the token axis, below `Axis::token_axis`'s 32.
const SMALL_TOKENS: [u32; 5] = [1, 2, 4, 8, 16];
/// Points past `Axis::token_axis`'s 65536, for deployments whose per-rank
/// budget exceeds it.
const LARGE_TOKENS: [u32; 2] = [98304, 131072];

/// The generic per-rank token axis, cut after the first point at or above
/// `max_tokens_per_rank` so the deployment's largest batch interpolates.
pub(crate) fn token_points(max_tokens_per_rank: u32) -> Vec<f64> {
    let full = Axis::chain([
        Axis::values(SMALL_TOKENS),
        Axis::token_axis(),
        Axis::values(LARGE_TOKENS),
    ]);
    let cut = full
        .iter()
        .position(|&tokens| tokens >= f64::from(max_tokens_per_rank))
        .map_or(full.len(), |index| index + 1);
    full[..cut].to_vec()
}

impl KernelSpec for MegaMoeSpec {
    type Config = MegaMoeKernelConfig;
    type Input = MegaMoeKernelInput;

    const KIND: KernelKind = "mega_moe";

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            config
                .expert_demand
                .token_axis(token_points(config.max_tokens_per_rank)),
            SKEW_FILLS.to_vec(),
        ])
    }

    /// Past the token axis the two loads add (the busiest rank's own rows and
    /// the group's GEMM rows), so the slopes are fitted per axis.
    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Weighted)
    }

    fn cache_coords(config: &Self::Config, input: &Self::Input) -> Coords {
        Coords::new([
            f64::from(input.num_tokens),
            skew_fill(config.ep_size, input.num_tokens, input.group_tokens),
        ])
    }

    /// One rank has no peers to fill: only the equal-split line exists.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        if config.ep_size > 1 {
            return Vec::new();
        }
        grid.expand_2d(|_, fill| fill < 1.0)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // ep_size 1: one GPU holds every expert (DeepGEMM's single-process mode).
        anyhow::ensure!(config.ep_size >= 1, "mega_moe needs ep_size >= 1");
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
            matches!(config.shared_dtype, DType::Mxfp8E4m3 | DType::Bf16),
            "mega_moe fuses an mxfp8_e4m3 or bf16 shared expert, not {}",
            config.shared_dtype.as_str()
        );
        anyhow::ensure!(
            config.max_tokens_per_rank >= 1,
            "max_tokens_per_rank must be positive"
        );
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
        if let Some(skew) = &config.skew_demand {
            anyhow::ensure!(
                skew.num_experts() == config.expert_demand.num_experts(),
                "skew_demand covers {} experts, expert_demand {}",
                skew.num_experts(),
                config.expert_demand.num_experts()
            );
            skew.prepare()?;
        }
        config.expert_demand.prepare().map(|_| ())
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        // Each cell's histogram at its group total; drawn for the whole grid
        // at once (see `ExpertDemand::per_slot_batches`).
        let ep = config.ep_size;
        let cells: Vec<(u32, Option<Vec<u32>>, u32)> = grid.expand_2d(|num_tokens, fill| {
            let num_tokens = num_tokens as u32;
            let split = rank_split(ep, num_tokens, fill);
            let total = split
                .as_ref()
                .map_or(num_tokens * ep, |ranks| ranks.iter().sum());
            (num_tokens, split, total)
        });
        // The equal-split cells draw from `expert_demand`, the skewed ones from
        // `skew_demand` when set; each source folds its cells' totals at once.
        let skew = config.skew_demand.as_ref().unwrap_or(&config.expert_demand);
        let draw = |demand: &ExpertDemand, skewed: bool| {
            let totals: Vec<u32> = cells
                .iter()
                .filter(|(_, split, _)| split.is_some() == skewed)
                .map(|&(_, _, total)| total)
                .collect();
            demand
                .per_slot_batches(config.top_k, &totals, config.placement, ep as usize)
                .expect("validate_config proved this source readable")
                .into_iter()
        };
        let (mut equal, mut skewed) = (draw(&config.expert_demand, false), draw(skew, true));
        let slots: Vec<Vec<u32>> = cells
            .iter()
            .map(|(_, split, _)| {
                if split.is_some() { skewed.next() } else { equal.next() }
                    .expect("one histogram per cell")
            })
            .collect();
        cells
            .into_iter()
            .zip(slots)
            .map(|((num_tokens, split, _), rows)| {
                let payload = ArgsPayload::new()
                    .with("backend", backend)
                    .with("ep_size", ep)
                    .with("num_tokens", num_tokens)
                    .with("hidden_size", config.hidden_size.get())
                    .with("intermediate_size", config.intermediate_size.get())
                    .with("num_experts", config.num_experts)
                    .with("num_shared_experts", config.num_shared_experts)
                    .with("top_k", config.top_k)
                    .with("activation_dtype", config.activation_dtype.as_str())
                    .with("weight_dtype", config.weight_dtype.as_str())
                    .with("per_slot_rows", rows)
                    .with("shared_dtype", config.shared_dtype.as_str());
                // The equal split leaves the per-rank list out (one call, one key).
                match split {
                    Some(ranks) => payload.with("per_rank_tokens", ranks),
                    None => payload,
                }
            })
            .collect()
    }
}

register_kernel!(MegaMoeKernel, MegaMoeSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn dsv41_flash_ep4(max_tokens_per_rank: u32) -> MegaMoeKernelConfig {
        MegaMoeKernelConfig {
            backends: vec!["deepgemm_sm100"],
            gpu_name: "NVIDIA B200".to_string(),
            ep_size: 4,
            hidden_size: 5120.into(),
            intermediate_size: 2304.into(),
            num_experts: 416,
            num_shared_experts: 1,
            top_k: 6,
            activation_dtype: DType::Mxfp8E4m3,
            weight_dtype: DType::Mxfp4E2m1,
            shared_dtype: DType::Mxfp8E4m3,
            max_tokens_per_rank,
            expert_demand: ExpertDemand::popularity(
                &crate::timing::routing::RoutingDistribution::uniform(384),
                2,
            ),
            placement: SlotPlacement::Eplb { num_redundant: 32 },
            skew_demand: None,
        }
    }

    /// The capacity must not leak into the profiler key (the A/B found no
    /// effect), and every Python arg must be emitted under its own name.
    #[test]
    fn enumerate_emits_python_args_without_capacity() {
        let config = dsv41_flash_ep4(5760);
        let payloads = MegaMoeSpec::enumerate(
            &config,
            &SweepGrid::new(vec![Axis::values([140]), Axis::values([1])]),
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
                "shared_dtype",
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
        assert_eq!(rows.len(), 416);
        assert_eq!(rows.iter().sum::<u64>(), 140 * 4 * 6);
        assert_eq!(fields["num_tokens"], Value::from(140_u32));
        assert_eq!(fields["weight_dtype"], Value::from("mxfp4_e2m1"));
    }

    /// A grid that stopped below the deployment's largest batch would
    /// extrapolate its most expensive calls.
    #[test]
    fn token_axis_covers_capacity_with_one_point_beyond() {
        let points = token_points(5760);
        assert_eq!(points.first(), Some(&1.0));
        assert_eq!(points.last(), Some(&5888.0));
        assert!(points.iter().filter(|&&p| p >= 5760.0).count() == 1);
        assert_eq!(token_points(65536).last(), Some(&65536.0));
        assert_eq!(token_points(1_000_000).last(), Some(&131072.0));
        assert!(token_points(1_000_000).len() <= 500);
    }

    /// The equal split must keep the key the 1D cache profiled (no
    /// per-rank list), and a skewed cell must route exactly its own group
    /// total from rank 0 at `n_max`.
    #[test]
    fn skewed_cells_carry_their_split_and_group_histogram() {
        let config = dsv41_flash_ep4(5760);
        let payloads = MegaMoeSpec::enumerate(
            &config,
            &SweepGrid::new(vec![Axis::values([1024]), vec![0.0, 0.25, 1.0]]),
            "deepgemm_sm100",
        );
        let rows_sum = |p: &ArgsPayload| -> u64 {
            p.fields()["per_slot_rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .sum()
        };
        assert_eq!(payloads[0].fields()["per_rank_tokens"], serde_json::json!([1024, 0, 0, 0]));
        assert_eq!(rows_sum(&payloads[0]), 1024 * 6);
        // 0.25 * 3 * 1024 = 768 tokens over the three peers.
        assert_eq!(
            payloads[1].fields()["per_rank_tokens"],
            serde_json::json!([1024, 256, 256, 256])
        );
        assert_eq!(rows_sum(&payloads[1]), 1792 * 6);
        assert!(!payloads[2].fields().contains_key("per_rank_tokens"));
        assert_eq!(rows_sum(&payloads[2]), 4096 * 6);
    }

    /// A layer config's skewed cells draw from `skew_demand` (the layer
    /// fold); its equal-split cells keep the layer's own demand.
    #[test]
    fn skewed_cells_draw_from_the_skew_demand() {
        let grid = SweepGrid::new(vec![Axis::values([1024]), vec![0.0, 0.25, 1.0]]);
        let own = dsv41_flash_ep4(5760);
        let mut hot = vec![1.0f32; 384];
        hot[..8].iter_mut().for_each(|ratio| *ratio = 50.0);
        let mut folded = own.clone();
        folded.skew_demand = Some(ExpertDemand::popularity(
            &crate::timing::routing::RoutingDistribution::from_profile(&hot),
            2,
        ));
        let rows = |config: &MegaMoeKernelConfig| -> Vec<Value> {
            MegaMoeSpec::enumerate(config, &grid, "deepgemm_sm100")
                .iter()
                .map(|p| p.fields()["per_slot_rows"].clone())
                .collect()
        };
        let (own_rows, folded_rows) = (rows(&own), rows(&folded));
        assert_eq!(own_rows[2], folded_rows[2]);
        assert_ne!(own_rows[0], folded_rows[0]);
        assert_ne!(own_rows[1], folded_rows[1]);
    }

    /// The query's fill is the cell's: uniform counts read the equal-split
    /// line, one busy rank reads 0, and an unset total reads the equal split.
    #[test]
    fn rank_counts_project_onto_the_fill_axis() {
        let config = dsv41_flash_ep4(5760);
        let coords = |input: MegaMoeKernelInput| MegaMoeSpec::cache_coords(&config, &input).to_vec();
        assert_eq!(coords(MegaMoeKernelInput::from_ranks([64; 4])), [64.0, 1.0]);
        assert_eq!(coords(MegaMoeKernelInput::uniform(64)), [64.0, 1.0]);
        assert_eq!(coords(MegaMoeKernelInput::from_ranks([8192, 0, 0, 0])), [8192.0, 0.0]);
        assert_eq!(
            coords(MegaMoeKernelInput::from_ranks([8, 8192, 8, 8])),
            [8192.0, 24.0 / (3.0 * 8192.0)]
        );
        for fill in SKEW_FILLS {
            let ranks = rank_split(4, 1024, fill).unwrap_or_else(|| vec![1024; 4]);
            let input = MegaMoeKernelInput::from_ranks(ranks);
            assert!((coords(input)[1] - fill).abs() < 1e-12, "fill {fill}");
        }
    }

    /// A one-GPU group has no peers: only its equal-split line is profiled.
    #[test]
    fn single_rank_groups_profile_only_the_equal_split() {
        let mut config = dsv41_flash_ep4(4096);
        config.ep_size = 1;
        config.num_experts = 416;
        let grid = MegaMoeSpec::sweep_grid(&config);
        let mask = MegaMoeSpec::infeasible_mask(&config, &grid);
        let feasible = mask.iter().filter(|&&m| !m).count();
        assert_eq!(feasible, grid.axes()[0].len());
        assert!(mask.len() <= 500 * SKEW_FILLS.len());
    }

    #[test]
    fn config_rejects_slots_the_placement_does_not_make() {
        let mut config = dsv41_flash_ep4(4096);
        config.placement = SlotPlacement::Contiguous;
        assert!(MegaMoeSpec::validate_config(&config).is_err());
        config.num_experts = 384;
        assert!(MegaMoeSpec::validate_config(&config).is_ok());
    }

    #[test]
    fn config_rejects_experts_not_divisible_by_group() {
        let mut config = dsv41_flash_ep4(4096);
        config.num_experts = 414;
        assert!(MegaMoeSpec::validate_config(&config).is_err());
    }
}
