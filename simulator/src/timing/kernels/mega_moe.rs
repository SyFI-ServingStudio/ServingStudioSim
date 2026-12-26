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
//! The ranks need not carry equal counts: a data-parallel step with one
//! prefilling rank and seven decoding ones is the common case, and a
//! CUDA-graph-padded step enters every rank with the same row count while
//! only the real tokens are routed. Three numbers fix the launch:
//!
//! - `n_max`, the most rows any rank enters with: its dispatch egress, its
//!   combine ingress and its fused shared expert (which runs on every entered
//!   row, padding included) grow with it;
//! - `T`, the tokens routed over the group: the expert GEMMs' rows;
//! - `n_min`, the fewest rows any rank enters with. Each rank's launch is
//!   its own template instance: the host picks `BLOCK_M` (and the
//!   decode-shaped variant, evict-first weight loads, for `BLOCK_M <= 64`)
//!   from that rank's entered rows (`get_block_m_for_nvfp4_mega_moe`; EP8
//!   GLM: 16 up to 32 rows, 32 at 64, 64 at 128, 128 at 256, 192 at 768),
//!   and the rank tiles every expert's *received* rows (about
//!   `T x top_k / ep`, independent of its own count) in `BLOCK_M` blocks
//!   (`sm100_nvfp4_mega_moe.cuh`: `ceil_div(..., BLOCK_M)` per expert). The
//!   ranks meet at NVLink barriers before the pull and after the workspace
//!   clean, and the combine needs every rank's expert outputs, so a lightly
//!   loaded rank tiling a large `T` in 16-row blocks sets the launch time.
//!   EP8 GLM, `n_max = 4096`, `T ~ 16.4k`: 0.57 ms spread; one rank at 0, 1
//!   or 8 rows 1.23-1.27 ms; at 64 rows 0.75-0.80; at 256 or more within
//!   10% of spread (Slurm 25827).
//!
//! The cache is 3D over `(n_max, s, u)`: the other ranks' routed fill
//! `s = (T - n_max) / ((ep_size - 1) * n_max)` in `[0, 1]` (1 is the equal
//! split, 0 one busy rank), and the least-loaded rank against the spread
//! share, `u` in `[0, 2]` ([`light_rank_fill`]: 0 an idle rank, 1 the spread
//! split, 2 every rank entering `n_max` rows). A grid cell is profiled with
//! rank 0 at `n_max` and the rest of `T` spread as evenly as `n_max` allows
//! ([`canonical_tokens`], the naive DP/EP collectives' split), except:
//!
//! - `u = 2`: every rank enters `n_max` rows and routes its spread share
//!   (`token_layout: padded`, vLLM's DP padding under a CUDA graph);
//! - `u < 1`: the last rank enters and routes `n_min(u)` rows, the middle
//!   ranks spread the rest ([`cell_split`]).
//!
//! Cells no split reaches (a light rank at or above the share it would
//! undercut, a light rank at `s = 1`) are masked; `u = 2` at `s = 1` is the
//! equal split itself. The equal split leaves the per-rank list out.
//!
//! The key also carries the rows every physical slot of the group receives
//! (`per_slot_rows`), drawn at the group total `T` from the deployment's
//! expert demand and placed by its [`SlotPlacement`].
//!
//! `max_tokens_per_rank` (the symmetric buffer's capacity, a kernel template
//! argument) only bounds the token axis; it is not a profiler key because an
//! A/B at fixed token count showed no timing effect.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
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
    /// Rows the busiest rank enters the layer with (padding included).
    pub num_tokens: u32,
    /// Tokens routed over the whole EP group (padding excluded). 0 means
    /// every rank routes `num_tokens`.
    #[serde(default)]
    pub group_tokens: u32,
    /// Rows the least-loaded rank enters with. `None` is the spread split
    /// (every other rank at its even share of `group_tokens`).
    #[serde(default)]
    pub min_tokens: Option<u32>,
}

impl MegaMoeKernelInput {
    /// Every rank at `num_tokens`.
    pub fn uniform(num_tokens: u32) -> Self {
        Self {
            num_tokens,
            group_tokens: 0,
            min_tokens: Some(num_tokens),
        }
    }

    /// Every rank enters with exactly its own (routed) count.
    pub fn from_ranks(per_rank_tokens: impl IntoIterator<Item = u32>) -> Self {
        let (num_tokens, group_tokens, min_tokens) = per_rank_tokens.into_iter().fold(
            (0, 0, u32::MAX),
            |(max, sum, min), tokens| (max.max(tokens), sum + tokens, min.min(tokens)),
        );
        Self {
            num_tokens,
            group_tokens,
            min_tokens: Some(if min_tokens == u32::MAX { 0 } else { min_tokens }),
        }
    }

    /// Rank `r` enters the layer with `entered[r]` rows and routes
    /// `routed[r]` of them (at most its entered rows): a CUDA-graph step
    /// enters every rank at the graph size, and an idle rank's dummy batch is
    /// entered but routed nowhere (vLLM marks its rows `is_padding`).
    pub fn from_rank_rows(entered: &[u32], routed: &[u32]) -> Self {
        debug_assert_eq!(entered.len(), routed.len());
        Self {
            num_tokens: entered.iter().copied().max().unwrap_or(0),
            group_tokens: routed.iter().sum(),
            min_tokens: Some(entered.iter().copied().min().unwrap_or(0)),
        }
    }
}

/// The config-free view reports the busiest rank, the group total and the
/// least-loaded rank (NaN when unset); `MegaMoeSpec::cache_coords` projects
/// them onto `(n_max, s, u)` with the group size.
impl SweepCoords for MegaMoeKernelInput {
    fn coords(&self) -> Coords {
        Coords::new([
            f64::from(self.num_tokens),
            f64::from(self.group_tokens),
            self.min_tokens.map_or(f64::NAN, f64::from),
        ])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["num_tokens", "skew_fill", "light_rank_fill"]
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

/// The other ranks' even share of the routed tokens, `floor((T - n_max) /
/// (ep_size - 1))`: the least-loaded rank of the spread split.
fn spread_share(ep_size: u32, num_tokens: u32, group_tokens: u32) -> u32 {
    group_tokens.saturating_sub(num_tokens) / ep_size.saturating_sub(1).max(1)
}

/// The least-loaded rank's position `u` in `[0, 2]` against the spread
/// split's share `m = floor((T - n_max) / (ep_size - 1))`:
///
/// - `n_min <= m`: `u = ln(1 + n_min) / ln(1 + m)`, so 0 is an idle rank and 1
///   the spread split. Log-scaled because a rank's `BLOCK_M` steps with its
///   own row count (16 up to 32 rows, 32 at 64, 64 at 128, 128 at 256 on EP8
///   GLM), not in proportion to the share;
/// - `n_min > m` (rows entered but not routed, a CUDA-graph step or an idle
///   rank's dummy batch): `u = 1 + (n_min - m) / (n_max - m)`, so 2 is every
///   rank entering `n_max` rows.
pub fn light_rank_fill(ep_size: u32, num_tokens: u32, group_tokens: u32, min_tokens: u32) -> f64 {
    let share = spread_share(ep_size, num_tokens, group_tokens);
    let min_tokens = min_tokens.min(num_tokens);
    if min_tokens <= share {
        if share == 0 {
            return 1.0;
        }
        return f64::from(min_tokens).ln_1p() / f64::from(share).ln_1p();
    }
    1.0 + f64::from(min_tokens - share) / f64::from(num_tokens - share)
}

/// `n_min` at light-rank fill `u <= 1` and share `m`: the inverse of
/// [`light_rank_fill`].
fn light_rank_tokens(share: u32, fill: f64) -> u32 {
    ((f64::from(share).ln_1p() * fill).exp_m1().round() as u32).min(share)
}

/// The fill axis: one busy rank (0) to the equal split (1), dense near 0
/// where a prefilling rank meets decoding ones.
pub const SKEW_FILLS: [f64; 6] = [0.0, 1.0 / 32.0, 1.0 / 8.0, 0.25, 0.5, 1.0];

/// The least-loaded rank's axis ([`light_rank_fill`]): an idle rank, two
/// light ranks, the spread split and every rank padded to `n_max`. At a
/// share of 1024 the light points are 31 and 180 rows.
pub const LIGHT_RANK_FILLS: [f64; 5] = [0.0, 0.5, 0.75, 1.0, 2.0];

/// What grid cell `(num_tokens, fill, light_fill)` profiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellSplit {
    /// Per-rank routed tokens, rank 0 at `num_tokens`; `None` is the equal
    /// split.
    pub routed: Option<Vec<u32>>,
    /// Every rank enters with `num_tokens` rows (the rest routed nowhere).
    pub padded: bool,
}

/// The per-rank counts profiled at grid cell `(num_tokens, fill,
/// light_fill)`, or `None` for a cell no split reaches: a light rank at the
/// equal split or below a share it cannot undercut, and `u` strictly between
/// 1 and 2. At the equal split `u = 2` repeats the equal-split key.
pub fn cell_split(ep_size: u32, num_tokens: u32, fill: f64, light_fill: f64) -> Option<CellSplit> {
    let total = group_total(ep_size, num_tokens, fill);
    let Some(spread) =
        canonical_tokens(ep_size, total, num_tokens).filter(|_| total < num_tokens * ep_size)
    else {
        // The equal split is also the padded plane's edge (every rank enters
        // and routes `n_max`): the same launch, so the same key.
        return (light_fill == 1.0 || light_fill == 2.0).then_some(CellSplit {
            routed: None,
            padded: false,
        });
    };
    if light_fill == 1.0 || light_fill == 2.0 {
        return Some(CellSplit {
            routed: Some(spread),
            padded: light_fill == 2.0,
        });
    }
    if light_fill > 1.0 || ep_size < 3 {
        return None;
    }
    let share = spread_share(ep_size, num_tokens, total);
    let least = light_rank_tokens(share, light_fill);
    let middle = ep_size - 2;
    let rest = total - num_tokens - least;
    if least >= share || rest > num_tokens * middle {
        return None;
    }
    let mut routed = vec![num_tokens];
    routed.extend((0..middle).map(|rank| rest / middle + u32::from(rank < rest % middle)));
    routed.push(least);
    Some(CellSplit {
        routed: Some(routed),
        padded: false,
    })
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
    cut_at_capacity(
        Axis::chain([
            Axis::values(SMALL_TOKENS),
            Axis::token_axis(),
            Axis::values(LARGE_TOKENS),
        ]),
        max_tokens_per_rank,
    )
}

/// The mega MoE's busiest-rank axis: about two points per octave, so the
/// 3D grid stays under 500 feasible cells with a corpus demand's verify-width
/// multiples added.
const MEGA_TOKENS: [u32; 25] = [
    1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 12288,
    16384, 24576, 32768, 65536, 98304, 131072,
];

fn mega_token_points(max_tokens_per_rank: u32) -> Vec<f64> {
    cut_at_capacity(Axis::values(MEGA_TOKENS), max_tokens_per_rank)
}

fn cut_at_capacity(full: Vec<f64>, max_tokens_per_rank: u32) -> Vec<f64> {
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
                .token_axis(mega_token_points(config.max_tokens_per_rank)),
            SKEW_FILLS.to_vec(),
            LIGHT_RANK_FILLS.to_vec(),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear
    }

    fn cache_coords(config: &Self::Config, input: &Self::Input) -> Coords {
        let ep = config.ep_size;
        let total = if input.group_tokens == 0 {
            input.num_tokens * ep
        } else {
            input.group_tokens
        };
        let fill = skew_fill(ep, input.num_tokens, input.group_tokens);
        let light = match input.min_tokens {
            _ if ep <= 1 => 1.0,
            Some(min_tokens) => light_rank_fill(ep, input.num_tokens, total, min_tokens),
            None => 1.0,
        };
        Coords::new([f64::from(input.num_tokens), fill, light])
    }

    /// One rank has no peers: only its equal-split line exists.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let ep = config.ep_size;
        grid.expand_3d(|num_tokens, fill, light_fill| {
            if ep <= 1 {
                return fill < 1.0 || light_fill != 1.0;
            }
            cell_split(ep, num_tokens as u32, fill, light_fill).is_none()
        })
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
        // An unreachable cell (dropped by `infeasible_mask`) stands in as the
        // equal split.
        let cells: Vec<(u32, CellSplit, u32)> = grid.expand_3d(|num_tokens, fill, light_fill| {
            let num_tokens = num_tokens as u32;
            let split = cell_split(ep, num_tokens, fill, light_fill).unwrap_or(CellSplit {
                routed: None,
                padded: false,
            });
            let total = split
                .routed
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
                .filter(|(_, split, _)| split.routed.is_some() == skewed)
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
                if split.routed.is_some() { skewed.next() } else { equal.next() }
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
                // The equal split leaves the per-rank list out (one call, one key);
                // only a padded cell names its layout (the ragged one is the default).
                match (split.routed, split.padded) {
                    (Some(ranks), true) => payload
                        .with("per_rank_tokens", ranks)
                        .with("token_layout", "padded"),
                    (Some(ranks), false) => payload.with("per_rank_tokens", ranks),
                    (None, _) => payload,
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
            &SweepGrid::new(vec![Axis::values([140]), Axis::values([1]), Axis::values([1])]),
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
            &SweepGrid::new(vec![Axis::values([1024]), vec![0.0, 0.25, 1.0], vec![1.0]]),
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
        let grid = SweepGrid::new(vec![Axis::values([1024]), vec![0.0, 0.25, 1.0], vec![1.0]]);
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

    /// The query's coordinates are the cell's: uniform counts read the
    /// equal split, one busy rank with idle peers reads the spread split at
    /// fill 0, a padded step reads the padded plane, and every profiled
    /// cell's own counts project back onto it (the light rank to within its
    /// rounding to whole rows).
    #[test]
    fn rank_counts_project_onto_the_cell_axes() {
        let config = dsv41_flash_ep4(5760);
        let coords = |input: MegaMoeKernelInput| MegaMoeSpec::cache_coords(&config, &input).to_vec();
        assert_eq!(coords(MegaMoeKernelInput::from_ranks([64; 4])), [64.0, 1.0, 1.0]);
        assert_eq!(coords(MegaMoeKernelInput::uniform(64)), [64.0, 1.0, 1.0]);
        assert_eq!(coords(MegaMoeKernelInput::from_ranks([8192, 0, 0, 0])), [8192.0, 0.0, 1.0]);
        // An idle rank's dummy rows, entered but not routed, sit just past
        // the spread split.
        let dummy = coords(MegaMoeKernelInput::from_rank_rows(&[8192, 4, 4, 4], &[8192, 0, 0, 0]));
        assert_eq!(dummy[..2], [8192.0, 0.0]);
        assert!((dummy[2] - (1.0 + 4.0 / 8192.0)).abs() < 1e-12);
        assert_eq!(
            coords(MegaMoeKernelInput::from_rank_rows(&[256; 4], &[256, 128, 64, 8])),
            [256.0, 200.0 / 768.0, 2.0]
        );
        let unset = MegaMoeKernelInput {
            num_tokens: 1024,
            group_tokens: 1024 + 3 * 256,
            min_tokens: None,
        };
        assert_eq!(coords(unset), [1024.0, 0.25, 1.0]);
        for fill in SKEW_FILLS {
            for light in LIGHT_RANK_FILLS {
                let Some(split) = cell_split(4, 1024, fill, light) else {
                    continue;
                };
                // The equal split stands for its own padded edge.
                if split.routed.is_none() && light == 2.0 {
                    continue;
                }
                let input = match split.routed {
                    None => MegaMoeKernelInput::uniform(1024),
                    Some(ranks) if split.padded => {
                        MegaMoeKernelInput::from_rank_rows(&[1024; 4], &ranks)
                    }
                    Some(ranks) => MegaMoeKernelInput::from_ranks(ranks),
                };
                let got = coords(input);
                assert!((got[1] - fill).abs() < 1e-12, "fill {fill} light {light}: {got:?}");
                assert!((got[2] - light).abs() < 0.02, "fill {fill} light {light}: {got:?}");
            }
        }
    }

    /// The light cell keeps rank 0 at `n_max` and the group total, a padded
    /// cell is the spread split entered at `n_max` rows, and the cells no
    /// split reaches are masked.
    #[test]
    fn light_and_padded_cells_keep_the_group_total() {
        let light = cell_split(8, 4096, 0.25, 0.5).unwrap();
        let ranks = light.routed.clone().unwrap();
        assert_eq!(ranks[0], 4096);
        // Share 1024: (1 + 1024)^0.5 - 1 = 31.0 rows.
        assert_eq!(*ranks.last().unwrap(), 31);
        assert_eq!(ranks.iter().sum::<u32>(), group_total(8, 4096, 0.25));
        assert!(!light.padded);
        let padded = cell_split(8, 4096, 0.25, 2.0).unwrap();
        assert!(padded.padded);
        assert_eq!(padded.routed, canonical_tokens(8, group_total(8, 4096, 0.25), 4096));
        assert_eq!(
            cell_split(8, 4096, 1.0, 1.0),
            Some(CellSplit { routed: None, padded: false })
        );
        assert_eq!(cell_split(8, 4096, 1.0, 0.0), None);
        assert_eq!(
            cell_split(8, 4096, 1.0, 2.0),
            Some(CellSplit { routed: None, padded: false })
        );
        // One busy rank: its peers are already idle.
        assert_eq!(cell_split(8, 4096, 0.0, 0.5), None);
        assert!(cell_split(8, 4096, 0.0, 2.0).unwrap().padded);
        // Two ranks: no rank is left to take the light rank's tokens.
        assert_eq!(cell_split(2, 4096, 0.25, 0.0), None);
    }

    /// The deployment grids stay within the 500-cell ceiling, with a corpus
    /// demand's verify-width multiples (8 to 64 rows) on the token axis.
    #[test]
    fn grid_stays_under_the_design_ceiling() {
        for ep in [4, 8] {
            let mut config = dsv41_flash_ep4(8192);
            config.ep_size = ep;
            let grid = SweepGrid::new(vec![
                Axis::chain([
                    mega_token_points(8192),
                    (1..=8).map(|multiple| f64::from(8 * multiple)).collect(),
                ]),
                SKEW_FILLS.to_vec(),
                LIGHT_RANK_FILLS.to_vec(),
            ]);
            let mask = MegaMoeSpec::infeasible_mask(&config, &grid);
            let feasible = mask.iter().filter(|&&m| !m).count();
            assert!(feasible <= 500, "ep {ep}: {feasible}");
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

    /// 2026-11-28 repro: run 20261128_6_pd_dpp_mega mbt16384 priced a DP
    /// prefill rank at 16,370 tokens (group 65,466, least rank 16,363) at the
    /// 8,192-token row, 1.606 ms, against 3.086 ms measured. The token axis is
    /// cut at `max_tokens_per_rank = 8192`; the bracketing cell's
    /// `(fill = 1, light = 0.75)` corner is masked, which sent the trilinear
    /// lookup into its convex fallback and held the edge. On the real grid,
    /// mask and coordinates, the lookup must now extend 4096 -> 8192.
    #[test]
    fn past_the_capacity_cut_the_token_axis_extrapolates() {
        use crate::timing::bridge::KernelMetrics;
        use crate::timing::cache::BackendCache;
        use crate::timing::cache::interp::CoverageFlags;

        let config = dsv41_flash_ep4(8192);
        let grid = MegaMoeSpec::sweep_grid(&config);
        assert_eq!(grid.axes()[0].last(), Some(&8192.0));
        let mask = MegaMoeSpec::infeasible_mask(&config, &grid);
        // Linear in tokens through the measured EP4 full-fill rows.
        let slope = (1.606 - 0.868) / 4096.0;
        let time = |tokens: f64| 0.868 + slope * (tokens - 4096.0);
        let cells = grid.expand_3d(|tokens, _, _| tokens);
        let samples: Vec<KernelMetrics> = cells
            .iter()
            .zip(&mask)
            .map(|(&tokens, &masked)| {
                if masked {
                    KernelMetrics::non_finite()
                } else {
                    KernelMetrics {
                        time_ms: time(tokens),
                        tflops: Some(1.0),
                        memory_bandwidth_gbps: Some(1.0),
                        algbw_gbps: None,
                        busbw_gbps: None,
                        energy_j: 0.0,
                    }
                }
            })
            .collect();
        let (cache, _) = BackendCache::fit(
            MegaMoeSpec::KIND,
            "deepgemm_sm100",
            MegaMoeSpec::cache_kind("deepgemm_sm100"),
            &grid,
            &samples,
        )
        .unwrap();
        let input = MegaMoeKernelInput {
            num_tokens: 16370,
            group_tokens: 65466,
            min_tokens: Some(16363),
        };
        let coords = MegaMoeSpec::cache_coords(&config, &input);
        assert!(!cache.contains(&coords));
        let leaf = cache.eval(&coords);
        assert!(leaf.coverage.contains(CoverageFlags::EXTRAPOLATED));
        let expected = time(16370.0) as f32;
        assert!(
            (leaf.m.time_ms - expected).abs() < 0.01,
            "got {} ms, want ~{expected} ms (the 8192 row is 1.606 ms)",
            leaf.m.time_ms
        );
    }
}
