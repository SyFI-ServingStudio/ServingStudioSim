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
//!
//! A group wider than one profiling node (`profiled_ep_size < ep_size`, e.g.
//! EP64) is measured on a rig of `profiled_ep_size` ranks ([`rig_cell`]). The
//! cache axes stay the true group's `(n_max, s, u)`; each cell's true per-rank
//! split and its true-width slot histogram are reduced to the rig: rig rank 0
//! sends the busiest rank's `n_max` tokens and receives the busiest receiving
//! rank's slot rows exactly; the other rig ranks send the true group's token
//! total scaled to the rig's width (so a rig receiver gets the true group's
//! mean rows) and receive representative true ranks' rows. The key then
//! describes the rig (`ep_size` the rig width, `num_experts` the rig's slots).
//! That a rig prices the wide group's launch is a model assumption, not
//! validated: an 8-GPU node cannot run the 64-rank kernel. Below a skew of
//! `1/9` (EP64 on an 8-rank rig) rank 0's own tokens already exceed the
//! scaled total, so the rig's receivers get more rows than the true ones.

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
    /// GPUs the profiler runs the group on: `ep_size`, or a rig of the
    /// profiling node's width ([`profiled_ep_size`]) for a wider group.
    pub profiled_ep_size: u32,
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

/// The fill of the group `[n_max, .., n_max, 0]`, the largest at which a rank
/// can still be idle: between it and the equal split only the light rank's own
/// tokens are left. Without a grid point there, a light rank above fill 0.5
/// has no measured upper neighbour (the equal split has no light rank) and
/// reads the fill-0.5 cell, which routes fewer tokens. `None` when
/// [`SKEW_FILLS`] already ends there (three ranks) or no split has a light rank
/// beside a middle one.
pub fn light_corner_fill(ep_size: u32) -> Option<f64> {
    (ep_size > 3).then(|| f64::from(ep_size - 2) / f64::from(ep_size - 1))
}

/// [`SKEW_FILLS`] with the group's [`light_corner_fill`].
fn skew_fills(ep_size: u32) -> Vec<f64> {
    let mut fills = SKEW_FILLS.to_vec();
    if let Some(corner) = light_corner_fill(ep_size) {
        fills.insert(fills.len() - 1, corner);
    }
    fills
}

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

/// GPUs on one profiling node: the widest EP group the profiler runs as
/// itself. A wider group is measured on a rig this wide.
pub const PROFILER_NODE_GPUS: u32 = 8;

/// The width the profiler measures an `ep_size` group on.
pub fn profiled_ep_size(ep_size: u32) -> u32 {
    ep_size.min(PROFILER_NODE_GPUS)
}

/// Largest-remainder rounding of `heights` to integers summing to `total`
/// (ties to the lower index). All-zero heights share `total` evenly.
fn apportion(heights: &[u64], total: u64) -> Vec<u64> {
    let even = heights.iter().all(|&h| h == 0);
    let weight = |h: u64| if even { 1.0 } else { h as f64 };
    let sum: f64 = heights.iter().map(|&h| weight(h)).sum();
    let exact: Vec<f64> = heights
        .iter()
        .map(|&h| weight(h) * total as f64 / sum)
        .collect();
    let mut out: Vec<u64> = exact.iter().map(|x| x.floor() as u64).collect();
    let mut order: Vec<usize> = (0..heights.len()).collect();
    order.sort_by(|&a, &b| {
        (exact[b] - exact[b].floor())
            .total_cmp(&(exact[a] - exact[a].floor()))
            .then(a.cmp(&b))
    });
    let short = total - out.iter().sum::<u64>();
    for &i in order.iter().take(short as usize) {
        out[i] += 1;
    }
    out
}

/// Evenly spaced quantile picks (`(2j + 1) / 2n`) of `count` items out of
/// `len` sorted ones.
fn quantile_picks(len: usize, count: usize) -> impl Iterator<Item = usize> {
    (0..count).map(move |j| ((2 * j + 1) * len) / (2 * count))
}

/// One profiled rig cell standing for a wider group's cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RigCell {
    /// Tokens each rig rank routes, rank 0 the most.
    pub routed: Vec<u32>,
    /// Rows each rig slot receives, rank-major.
    pub per_slot_rows: Vec<u32>,
}

/// The rig for one cell of a group wider than the rig: the true per-rank
/// routed tokens `group` (rank 0 the busiest, `group.len()` ranks) and the
/// true-width slot histogram `slots` drawn at their total.
///
/// Tokens: rig rank 0 routes `group[0]`; the other rig ranks route the rest
/// of `sum(group) * rig / ep` (the true group's total scaled to the rig, so a
/// rig receiver gets a true receiver's mean rows), shaped like the true
/// peers at evenly spaced quantiles with the least-loaded peer last, each at
/// most `group[0]`. When rank 0 alone exceeds the scaled total (a skew below
/// `(ep / rig - 1) / (ep - 1)`, 1/9 for EP64 on 8) the peers route nothing.
///
/// Rows: rig rank 0 receives the true busiest receiving rank's slot rows
/// exactly. The other rig ranks receive the rest of `top_k` rows per rig
/// token, shaped like true ranks at evenly spaced quantiles of their rows and
/// kept at or below rank 0's rows when the rest allows it. A slot holds at
/// most one row per rig token; when the busiest rank's rows need more rig
/// tokens than that, every rig rank's tokens grow by the same factor.
pub fn rig_cell(group: &[u32], slots: &[u32], rig: usize, top_k: u32) -> RigCell {
    let ep = group.len();
    assert!(rig >= 2 && rig < ep, "a rig is narrower than its group");
    let local = slots.len() / ep;
    assert!(local >= top_k as usize, "a rank holds at least top_k slots");
    let n_max = group[0];
    let total: u64 = group.iter().map(|&t| u64::from(t)).sum();
    let mut routed = vec![n_max];
    let scaled = (total * rig as u64).div_ceil(ep as u64);
    let peers_total = scaled.saturating_sub(u64::from(n_max));
    let mut peers: Vec<u64> = group[1..].iter().map(|&t| u64::from(t)).collect();
    peers.sort_unstable_by(|a, b| b.cmp(a));
    let mut shape: Vec<u64> = quantile_picks(peers.len() - 1, rig - 2)
        .map(|i| peers[i])
        .collect();
    shape.push(*peers.last().expect("a peer"));
    let mut peer_tokens = apportion(&shape, peers_total);
    // A peer above rank 0 would be the busiest sender instead.
    let cap = u64::from(n_max);
    if cap * peer_tokens.len() as u64 >= peers_total {
        cap_and_spill(&mut peer_tokens, cap);
    }
    routed.extend(peer_tokens.iter().map(|&t| t as u32));

    let ranks: Vec<&[u32]> = slots.chunks(local).collect();
    let sums: Vec<u64> = ranks
        .iter()
        .map(|r| r.iter().map(|&x| u64::from(x)).sum())
        .collect();
    let busiest = (0..ep)
        .max_by(|&a, &b| sums[a].cmp(&sums[b]).then(b.cmp(&a)))
        .expect("non-empty group");
    let busy = ranks[busiest];
    let busy_sum = sums[busiest];
    let max_slot = u64::from(*busy.iter().max().expect("local slots"));
    let rig_total: u64 = routed.iter().map(|&t| u64::from(t)).sum();
    let need = (max_slot as f64 / rig_total as f64)
        .max(busy_sum as f64 / (u64::from(top_k) * rig_total) as f64);
    if need > 1.0 {
        for tokens in &mut routed {
            *tokens = (f64::from(*tokens) * need).ceil() as u32;
        }
        // The equal split grows to exactly the bound it needs.
        if routed.iter().all(|&t| t == routed[0]) {
            let bound = max_slot
                .div_ceil(rig as u64)
                .max(busy_sum.div_ceil(u64::from(top_k) * rig as u64))
                .max(u64::from(n_max));
            routed.iter_mut().for_each(|t| *t = bound as u32);
        }
    }
    let rig_total: u64 = routed.iter().map(|&t| u64::from(t)).sum();
    let slot_cap = rig_total;

    let mut others: Vec<usize> = (0..ep).filter(|&r| r != busiest).collect();
    others.sort_by_key(|&r| sums[r]);
    let picked: Vec<usize> = quantile_picks(others.len(), rig - 1)
        .map(|j| others[j])
        .collect();
    let mut rows = apportion(
        &picked.iter().map(|&r| sums[r]).collect::<Vec<_>>(),
        u64::from(top_k) * rig_total - busy_sum,
    );
    // A rig rank above the busiest would make it the critical receiver
    // instead; kept when the rest fits under it.
    if busy_sum * rows.len() as u64 >= rows.iter().sum::<u64>() {
        loop {
            let Some(i) = (0..rows.len()).find(|&i| rows[i] > busy_sum) else { break };
            let j = (0..rows.len()).min_by_key(|&j| rows[j]).expect("rig ranks");
            rows[i] -= 1;
            rows[j] += 1;
        }
    }
    let mut per_slot_rows: Vec<u32> = busy.to_vec();
    for (&rank, &total) in picked.iter().zip(&rows) {
        let shape: Vec<u64> = ranks[rank].iter().map(|&x| u64::from(x)).collect();
        let mut reduced = apportion(&shape, total);
        cap_and_spill(&mut reduced, slot_cap);
        per_slot_rows.extend(reduced.into_iter().map(|x| x as u32));
    }
    RigCell { routed, per_slot_rows }
}

/// Clip every entry to `cap` and share the clipped excess evenly over the
/// entries still below it (the caller guarantees it fits).
fn cap_and_spill(values: &mut [u64], cap: u64) {
    loop {
        let excess: u64 = values.iter().map(|&x| x.saturating_sub(cap)).sum();
        if excess == 0 {
            return;
        }
        values.iter_mut().for_each(|x| *x = (*x).min(cap));
        let room: Vec<usize> = (0..values.len()).filter(|&e| values[e] < cap).collect();
        for (&e, add) in room.iter().zip(apportion(&vec![0; room.len()], excess)) {
            values[e] += add;
        }
    }
}

impl MegaMoeKernelConfig {
    /// The same call under forced-balance routing: every token's `top_k`
    /// slots drawn uniformly over the same physical slots, so the same total
    /// routed rows (`SlotPlacement::ForcedBalance` with the same redundant
    /// slots). It is the balanced reference a routed call's time is compared
    /// with ([`crate::unison::op::compound::mega_moe_balanced::MegaMoeBalancedReference`]). Forced balance
    /// ignores the demand, so both demands are uniform: one reference serves
    /// every layer, and a forced-balance run reads the same profile rows.
    pub fn with_balanced_routing(&self) -> Self {
        let num_experts = self.expert_demand.num_experts();
        Self {
            expert_demand: ExpertDemand::uniform(num_experts as u32),
            placement: SlotPlacement::ForcedBalance {
                num_redundant: (self.placement.num_slots(num_experts) - num_experts) as u32,
            },
            skew_demand: None,
            ..self.clone()
        }
    }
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
/// 3D grid stays under 500 feasible cells (600 with the corner) with a corpus demand's verify-width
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
            skew_fills(config.ep_size),
            LIGHT_RANK_FILLS.to_vec(),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear
    }

    /// Configs profiled before the corner joined the axis lack its rows; they
    /// keep their fill-0.5 price there, flagged as a masked-cell lookup.
    fn optional_plane(config: &Self::Config) -> Option<(usize, f64)> {
        light_corner_fill(config.ep_size).map(|corner| (1, corner))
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
        anyhow::ensure!(
            config.profiled_ep_size == config.ep_size
                || (2..config.ep_size).contains(&config.profiled_ep_size),
            "profiled_ep_size {} must equal ep_size {} or be a rig of 2..ep_size ranks",
            config.profiled_ep_size,
            config.ep_size
        );
        anyhow::ensure!(
            config.profiled_ep_size == config.ep_size
                || config.num_experts / config.ep_size >= config.top_k,
            "a rig needs at least top_k = {} slots per rank",
            config.top_k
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
        let rig = config.profiled_ep_size;
        let rig_slots = config.num_experts / ep * rig;
        cells
            .into_iter()
            .zip(slots)
            .map(|((num_tokens, split, _), rows)| {
                // A wider group: its cell measured on the rig (`rig_cell`).
                let (num_tokens, split, rows) = if rig == ep {
                    (num_tokens, split, rows)
                } else {
                    let group = split
                        .routed
                        .clone()
                        .unwrap_or_else(|| vec![num_tokens; ep as usize]);
                    let cell = rig_cell(&group, &rows, rig as usize, config.top_k);
                    let unequal = cell.routed.iter().any(|&t| t != cell.routed[0]);
                    let split = CellSplit {
                        routed: unequal.then(|| cell.routed.clone()),
                        padded: split.padded && unequal,
                    };
                    (cell.routed[0], split, cell.per_slot_rows)
                };
                let payload = ArgsPayload::new()
                    .with("backend", backend)
                    .with("ep_size", rig)
                    .with("num_tokens", num_tokens)
                    .with("hidden_size", config.hidden_size.get())
                    .with("intermediate_size", config.intermediate_size.get())
                    .with("num_experts", rig_slots)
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
            profiled_ep_size: 4,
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
        for fill in skew_fills(4) {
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

    /// Catches a grid whose top fill below the equal split leaves out groups
    /// with one idle rank: such a group must read measured cells only.
    #[test]
    fn a_full_group_with_one_idle_rank_sits_on_the_corner_plane() {
        for ep in [4u32, 8, 64] {
            let mut config = dsv41_flash_ep4(5760);
            config.ep_size = ep;
            let mut ranks = vec![512; ep as usize];
            ranks[1] = 0;
            let coords = MegaMoeSpec::cache_coords(&config, &MegaMoeKernelInput::from_ranks(ranks));
            let (axis, corner) = MegaMoeSpec::optional_plane(&config).unwrap();
            assert_eq!(coords.to_vec(), [512.0, corner, 0.0]);
            let grid = MegaMoeSpec::sweep_grid(&config);
            assert!(grid.axes()[axis].windows(2).all(|w| w[0] < w[1]));
            assert!(grid.axes()[axis].contains(&corner));
            for light in LIGHT_RANK_FILLS {
                assert!(cell_split(ep, 512, corner, light).is_some(), "ep {ep} light {light}");
            }
        }
        for ep in [1, 2, 3] {
            assert_eq!(light_corner_fill(ep), None);
            assert_eq!(skew_fills(ep), SKEW_FILLS);
        }
    }

    /// Catches the corner plane moving any price of a config whose corner rows
    /// were never profiled: the grid it is fitted on, its mask, its rows and
    /// every lookup must be those of the axis without the corner, to the bit.
    #[test]
    fn a_config_without_corner_rows_prices_exactly_as_before() {
        use crate::timing::bridge::KernelMetrics;
        use crate::timing::cache::BackendCache;
        use crate::timing::kernels::engine::OptionalPlane;

        const BACKEND: &str = "deepgemm_sm100";
        for ep in [4u32, 8, 64] {
            let config = if ep == 64 {
                m4_ep64_r64(2048)
            } else {
                let mut config = dsv41_flash_ep4(2048);
                (config.ep_size, config.profiled_ep_size) = (ep, ep);
                config
            };
            let before = SweepGrid::new(vec![
                config.expert_demand.token_axis(mega_token_points(2048)),
                SKEW_FILLS.to_vec(),
                LIGHT_RANK_FILLS.to_vec(),
            ]);
            let full = MegaMoeSpec::sweep_grid(&config);
            let (axis, corner) = MegaMoeSpec::optional_plane(&config).unwrap();
            let plane = OptionalPlane::new(&full, axis, corner);
            assert_eq!(plane.grid.axes(), before.axes());
            let mask = MegaMoeSpec::infeasible_mask(&config, &before);
            assert_eq!(plane.without(MegaMoeSpec::infeasible_mask(&config, &full)), mask);
            let fields = |specs: Vec<ArgsPayload>| -> Vec<_> {
                specs.iter().map(|spec| spec.fields().clone()).collect()
            };
            let rows = fields(MegaMoeSpec::enumerate(&config, &before, BACKEND));
            let kept = plane.without(MegaMoeSpec::enumerate(&config, &full, BACKEND));
            assert_eq!(fields(kept), rows);

            let fit = |grid: &SweepGrid, mask: &[bool]| {
                let samples: Vec<KernelMetrics> = grid
                    .expand(|c| c[0].sqrt() * (1.0 + 0.7 * c[1]) + 0.3 * c[2])
                    .iter()
                    .zip(mask)
                    .map(|(&time_ms, &masked)| {
                        let mut sample = KernelMetrics::non_finite();
                        if !masked {
                            sample.time_ms = time_ms;
                            sample.tflops = Some(1.0);
                            sample.memory_bandwidth_gbps = Some(1.0);
                            sample.energy_j = 0.0;
                        }
                        sample
                    })
                    .collect();
                let kind = MegaMoeSpec::cache_kind(BACKEND);
                BackendCache::fit(MegaMoeSpec::KIND, BACKEND, kind, grid, &samples).unwrap().0
            };
            let (old, new) = (fit(&before, &mask), fit(&plane.grid, &mask));
            for most in [7u32, 100, 700, 2048] {
                for others in 0..=most.min(40) {
                    let mut ranks = vec![most; ep as usize];
                    ranks[1..].iter_mut().for_each(|rank| *rank = most - others);
                    ranks[1] = others.min(most);
                    let input = MegaMoeKernelInput::from_ranks(ranks);
                    let coords = MegaMoeSpec::cache_coords(&config, &input);
                    let (a, b) = (old.eval(&coords), new.eval(&coords));
                    assert_eq!(a.m.time_ms.to_bits(), b.m.time_ms.to_bits());
                    assert_eq!(a.coverage, b.coverage);
                }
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

    /// The deployment grids stay within the 500-cell ceiling (600 with the
    /// optional corner plane), with a corpus demand's verify-width multiples (8 to 64 rows) on the token axis.
    #[test]
    fn grid_stays_under_the_design_ceiling() {
        for ep in [4, 8] {
            let mut config = dsv41_flash_ep4(8192);
            config.ep_size = ep;
            config.profiled_ep_size = ep;
            let grid = SweepGrid::new(vec![
                Axis::chain([
                    mega_token_points(8192),
                    (1..=8).map(|multiple| f64::from(8 * multiple)).collect(),
                ]),
                skew_fills(ep),
                LIGHT_RANK_FILLS.to_vec(),
            ]);
            let mask = MegaMoeSpec::infeasible_mask(&config, &grid);
            let feasible = mask.iter().filter(|&&m| !m).count();
            let (axis, corner) = MegaMoeSpec::optional_plane(&config).unwrap();
            let optional = grid
                .expand(|coords| coords[axis] == corner)
                .iter()
                .zip(&mask)
                .filter(|&(&on_plane, &masked)| on_plane && !masked)
                .count();
            assert!(feasible - optional <= 500, "ep {ep}: {feasible} - {optional}");
            assert!(feasible <= 600, "ep {ep}: {feasible}");
        }
    }

    /// A one-GPU group has no peers: only its equal-split line is profiled.
    #[test]
    fn single_rank_groups_profile_only_the_equal_split() {
        let mut config = dsv41_flash_ep4(4096);
        config.ep_size = 1;
        config.profiled_ep_size = 1;
        config.num_experts = 416;
        let grid = MegaMoeSpec::sweep_grid(&config);
        let mask = MegaMoeSpec::infeasible_mask(&config, &grid);
        let feasible = mask.iter().filter(|&&m| !m).count();
        assert_eq!(feasible, grid.axes()[0].len());
    }

    fn m4_ep64_r64(max_tokens_per_rank: u32) -> MegaMoeKernelConfig {
        let mut config = dsv41_flash_ep4(max_tokens_per_rank);
        config.ep_size = 64;
        config.profiled_ep_size = profiled_ep_size(64);
        config.hidden_size = 7168.into();
        config.intermediate_size = 5120.into();
        config.top_k = 4;
        config.num_experts = 448;
        config.activation_dtype = DType::Nvfp4E2m1;
        config.weight_dtype = DType::Nvfp4E2m1;
        let mut hot = vec![1.0f32; 384];
        hot[..16].iter_mut().for_each(|ratio| *ratio = 20.0);
        config.expert_demand = ExpertDemand::popularity(
            &crate::timing::routing::RoutingDistribution::from_profile(&hot),
            1,
        );
        config.placement = SlotPlacement::Eplb { num_redundant: 64 };
        config
    }

    /// The balanced reference keeps the call (shape, slots, backends, rig)
    /// and only swaps the routing: uniform demands, forced balance over the
    /// same E + R slots.
    #[test]
    fn balanced_routing_keeps_the_slots_and_drops_the_demand() {
        let mut routed = m4_ep64_r64(2048);
        routed.skew_demand = Some(routed.expert_demand.clone());
        let balanced = routed.with_balanced_routing();
        assert_eq!(
            balanced.placement,
            SlotPlacement::ForcedBalance { num_redundant: 64 }
        );
        assert_eq!(balanced.num_experts, routed.num_experts);
        assert_eq!(balanced.profiled_ep_size, routed.profiled_ep_size);
        assert!(balanced.skew_demand.is_none());
        assert_eq!(balanced.expert_demand.num_experts(), 384);
        MegaMoeSpec::validate_config(&balanced).unwrap();
        let grid = MegaMoeSpec::sweep_grid(&balanced);
        assert!(!MegaMoeSpec::enumerate(&balanced, &grid, "deepgemm_sm100").is_empty());
    }

    fn rows_of(payload: &ArgsPayload) -> Vec<u64> {
        payload.fields()["per_slot_rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect()
    }

    /// A group wider than the profiling node is keyed as an 8-rank rig with
    /// (E + R) / ep slots per rank: the true busiest receiver's slot rows
    /// lead unchanged, the rig's rows match its tokens, and no rig rank or
    /// slot exceeds what the rig can send. The equal split keeps one key.
    #[test]
    fn wide_group_equal_split_is_keyed_as_a_rig_holding_the_busiest_rank() {
        let config = m4_ep64_r64(8192);
        MegaMoeSpec::validate_config(&config).unwrap();
        let tokens = [1u32, 64, 4096];
        let payloads = MegaMoeSpec::enumerate(
            &config,
            &SweepGrid::new(vec![Axis::values(tokens), vec![1.0], vec![1.0]]),
            "deepgemm_sm100_upstream_nvfp4_gs",
        );
        let groups = config
            .expert_demand
            .per_slot_batches(4, &tokens.map(|t| t * 64), config.placement, 64)
            .unwrap();
        for ((payload, group), &t) in payloads.iter().zip(&groups).zip(&tokens) {
            let fields = payload.fields();
            assert_eq!(fields["ep_size"], Value::from(8_u32));
            assert_eq!(fields["num_experts"], Value::from(56_u32));
            assert!(!fields.contains_key("per_rank_tokens"));
            let rig_tokens = fields["num_tokens"].as_u64().unwrap();
            assert!(rig_tokens >= u64::from(t));
            let rows = rows_of(payload);
            assert_eq!(rows.len(), 56);
            assert_eq!(rows.iter().sum::<u64>(), 4 * 8 * rig_tokens);
            let busiest = group
                .chunks(7)
                .max_by_key(|r| r.iter().map(|&x| u64::from(x)).sum::<u64>())
                .unwrap();
            let lead: Vec<u64> = busiest.iter().map(|&x| u64::from(x)).collect();
            assert_eq!(rows[..7], lead[..]);
            let lead_sum: u64 = lead.iter().sum();
            assert!(rows.chunks(7).all(|r| r.iter().sum::<u64>() <= lead_sum));
            assert!(rows.iter().all(|&x| x <= 8 * rig_tokens));
        }
    }

    /// A skewed EP64 cell keeps the true busiest sender's tokens on rig rank
    /// 0, scales the group's total to the rig's width (a rig receiver gets a
    /// true receiver's mean rows), keeps the least-loaded peer last, and
    /// routes `top_k` rows per rig token.
    #[test]
    fn wide_group_skewed_cell_scales_the_group_total_to_the_rig() {
        let config = m4_ep64_r64(8192);
        let payloads = MegaMoeSpec::enumerate(
            &config,
            &SweepGrid::new(vec![Axis::values([2048]), vec![0.0, 0.5], vec![0.5, 1.0, 2.0]]),
            "deepgemm_sm100_upstream_nvfp4_gs",
        );
        let ranks = |p: &ArgsPayload| -> Vec<u64> {
            serde_json::from_value(p.fields()["per_rank_tokens"].clone()).unwrap()
        };
        // fill 0 (light 1): one busy rank; the rig's peers route nothing.
        let busy = &payloads[1];
        assert_eq!(ranks(busy), [2048, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(rows_of(busy).iter().sum::<u64>(), 4 * 2048);
        // fill 0.5, light 1: group 2048 + 63 * 1024; rig total = group * 8 / 64.
        let spread = &payloads[4];
        let rig = ranks(spread);
        assert_eq!(rig[0], 2048);
        assert_eq!(rig.iter().sum::<u64>(), (2048 + 63 * 1024_u64).div_ceil(8));
        assert!(rig[1..].iter().all(|&t| t <= 2048));
        assert_eq!(rows_of(spread).iter().sum::<u64>(), 4 * rig.iter().sum::<u64>());
        // fill 0.5, light 0.5: the light peer is the rig's last rank.
        let light = ranks(&payloads[3]);
        assert!(light[7] < light[1], "{light:?}");
        // fill 0.5, padded: every rank enters rank 0's rows.
        assert_eq!(payloads[5].fields()["token_layout"], Value::from("padded"));
        assert_eq!(payloads[5].fields()["num_tokens"], Value::from(rig[0]));
    }

    /// An EP64 query reads the true group's cell axes, not the rig's.
    #[test]
    fn wide_group_queries_project_with_the_true_group_size() {
        let config = m4_ep64_r64(8192);
        let mut ranks = vec![512_u32; 64];
        ranks[0] = 2048;
        let coords = MegaMoeSpec::cache_coords(&config, &MegaMoeKernelInput::from_ranks(ranks));
        assert_eq!(coords.to_vec(), [2048.0, 0.25, 1.0]);
    }

    #[test]
    fn apportion_keeps_the_total_and_shares_zero_heights_evenly() {
        assert_eq!(apportion(&[1, 1, 1], 4), vec![2, 1, 1]);
        assert_eq!(apportion(&[0, 0], 3), vec![2, 1]);
        assert_eq!(apportion(&[3, 1], 8), vec![6, 2]);
    }

    #[test]
    fn config_rejects_a_rig_not_narrower_than_the_group() {
        let mut config = m4_ep64_r64(8192);
        MegaMoeSpec::validate_config(&config).unwrap();
        config.profiled_ep_size = 64;
        MegaMoeSpec::validate_config(&config).unwrap();
        config.profiled_ep_size = 128;
        assert!(MegaMoeSpec::validate_config(&config).is_err());
        config.profiled_ep_size = 1;
        assert!(MegaMoeSpec::validate_config(&config).is_err());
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
                        exposed_time_ms: None,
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
