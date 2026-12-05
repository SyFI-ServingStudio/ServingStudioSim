//! DeepGEMM's fused expert-parallel MoE layer (`deep_gemm.fp8_fp4_mega_moe`).
//!
//! One `sm100_fp8_fp4_mega_moe_impl` launch per GPU runs the whole routed MoE
//! of one EP rank: dispatch over NVLink from every peer's symmetric buffer,
//! gate/up GEMM, clamped SwiGLU, down GEMM, combine back to the source ranks,
//! and the fused shared expert. DeepInfer calls it once per MoE layer
//! (`v4_modules/mlp.py` `mega_moe_forward`).
//!
//! The query is the per-rank token count. The key also carries the rows every
//! physical slot of the group receives (`per_slot_rows`), drawn from the
//! deployment's expert demand and placed by its [`SlotPlacement`]: a rank's
//! work is its slots' M blocks (`ceil(rows / block_m)` per slot, DeepGEMM
//! `scheduler/mega_moe.cuh`) plus the shared expert on its own tokens, and
//! the combine waits for every peer, so the slowest rank sets the layer's
//! time. The tile (`get_block_m_for_mega_moe`) follows from `ep_size`,
//! `num_experts`, `top_k` and the token count only, all in the key.
//!
//! `max_tokens_per_rank` (the symmetric buffer's capacity, a kernel template
//! argument) only bounds the token axis; it is not a profiler key because an
//! A/B at fixed token count showed no timing effect.
//!
//! A group wider than one profiling node (`profiled_ep_size < ep_size`) is
//! measured on a rig of `profiled_ep_size` ranks that holds the true group's
//! busiest rank. The key then describes the rig: `ep_size` is the rig width,
//! `num_experts` is `profiled_ep_size` times the true per-rank expert count,
//! the first rank's slots are the true busiest rank's folded rows, and the
//! other rig ranks are representative true ranks scaled to the rig's row
//! total (see [`rig_histogram`]). The cache stays keyed by the true per-rank
//! token count, so the simulator prices the rig rows through the same 1-D
//! cache, FLOPs and bytes included.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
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
    /// MXFP8 activations (UE8M0 scale per 32).
    pub activation_dtype: DType,
    /// MXFP4 routed weights; the tensor-core format the backend gates on.
    #[compute_dtype]
    pub weight_dtype: DType,
    /// Largest per-rank token count the deployment runs (the symmetric
    /// buffer's capacity). Bounds the token axis only.
    pub max_tokens_per_rank: u32,
    /// GPUs the profiler runs the group on: `ep_size`, or the profiling
    /// node's width ([`PROFILER_NODE_GPUS`]) for a wider group, whose busiest
    /// rank is then measured on a rig this wide.
    pub profiled_ep_size: u32,
    /// Where the routed rows come from (over the logical experts).
    pub expert_demand: ExpertDemand,
    /// How the logical experts sit on the `num_experts` physical slots.
    pub placement: SlotPlacement,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MegaMoeKernelInput {
    /// Tokens entering the layer on each rank (the busiest rank when they differ).
    pub num_tokens: u32,
}

impl MegaMoeKernelConfig {
    /// The same call with every token's `top_k` distinct slots drawn uniformly
    /// over all physical slots ([`SlotPlacement::ForcedBalance`], DeepInfer's
    /// forced load balance): equal expected rows on every slot and rank, the
    /// same total routed rows (`ep_size · num_tokens · top_k`). It is the
    /// balanced reference a routed call's time is compared with
    /// ([`crate::op::moe::MegaMoeBalancedReference`]). Forced balance ignores the
    /// demand, so it is set to uniform: one reference serves every layer, and
    /// a forced-balance run reads the same profile rows.
    pub fn with_balanced_routing(&self) -> Self {
        let num_experts = self.expert_demand.num_experts();
        Self {
            expert_demand: ExpertDemand::uniform(num_experts as u32),
            placement: SlotPlacement::ForcedBalance {
                num_redundant: (self.placement.num_slots(num_experts) - num_experts) as u32,
            },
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

/// GPUs on one profiling node: the widest EP group the MegaMoE profiler runs
/// as itself. A wider group is measured on a rig this wide.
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

/// The rig key for one true-width group histogram at `tokens` per rank:
/// `(rig tokens per rank, rig per-slot rows)`.
///
/// The rig keeps the true busiest rank (most rows) exactly as its first rank.
/// Each rig source rank sends one row per token to an expert, so an expert
/// holds at most `rig * rig_tokens` rows and the rig as a whole receives
/// `top_k * rig * rig_tokens`; `rig_tokens` grows past `tokens` only when the
/// busiest rank needs it. The other rig ranks are the true ranks at evenly
/// spaced quantiles of the remaining ranks' rows, scaled to the rows the rig
/// has left, each kept at or below the busiest rank and each expert at or
/// below the per-expert bound.
pub(crate) fn rig_histogram(
    group: &[u32],
    ep_size: usize,
    rig: usize,
    top_k: u32,
    tokens: u32,
) -> (u32, Vec<u32>) {
    let local = group.len() / ep_size;
    let ranks: Vec<&[u32]> = group.chunks(local).collect();
    let sums: Vec<u64> = ranks
        .iter()
        .map(|r| r.iter().map(|&x| u64::from(x)).sum())
        .collect();
    let busiest = (0..ep_size)
        .max_by(|&a, &b| sums[a].cmp(&sums[b]).then(b.cmp(&a)))
        .expect("non-empty group");
    let busy = ranks[busiest];
    let busy_sum = sums[busiest];
    let per_rig_token = u64::from(top_k) * rig as u64;
    let max_expert = u64::from(*busy.iter().max().expect("local experts"));
    let rig_tokens = u64::from(tokens)
        .max(max_expert.div_ceil(rig as u64))
        .max(busy_sum.div_ceil(per_rig_token));
    let expert_cap = rig as u64 * rig_tokens;

    let mut others: Vec<usize> = (0..ep_size).filter(|&r| r != busiest).collect();
    others.sort_by_key(|&r| sums[r]);
    let picked: Vec<usize> = (0..rig - 1)
        .map(|j| others[((2 * j + 1) * others.len()) / (2 * (rig - 1))])
        .collect();
    let mut rows = apportion(
        &picked.iter().map(|&r| sums[r]).collect::<Vec<_>>(),
        per_rig_token * rig_tokens - busy_sum,
    );
    // A rig rank above the busiest would make it the critical rank instead.
    loop {
        let Some(i) = (0..rows.len()).find(|&i| rows[i] > busy_sum) else { break };
        let j = (0..rows.len()).min_by_key(|&j| rows[j]).expect("rig ranks");
        rows[i] -= 1;
        rows[j] += 1;
    }
    let mut out: Vec<u32> = busy.to_vec();
    for (&rank, &total) in picked.iter().zip(&rows) {
        let shape: Vec<u64> = ranks[rank].iter().map(|&x| u64::from(x)).collect();
        let mut reduced = apportion(&shape, total);
        loop {
            let excess: u64 = reduced.iter().map(|&x| x.saturating_sub(expert_cap)).sum();
            if excess == 0 {
                break;
            }
            reduced.iter_mut().for_each(|x| *x = (*x).min(expert_cap));
            let room: Vec<usize> = (0..local).filter(|&e| reduced[e] < expert_cap).collect();
            for (e, add) in room.iter().zip(apportion(&vec![0; room.len()], excess)) {
                reduced[*e] += add;
            }
        }
        out.extend(reduced.into_iter().map(|x| x as u32));
    }
    (rig_tokens as u32, out)
}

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
        SweepGrid::new(vec![config
            .expert_demand
            .token_axis(token_points(config.max_tokens_per_rank))])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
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
        // The group's histogram at the group's token count; drawn for the
        // whole axis at once (see `ExpertDemand::per_slot_batches`).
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
        let rig = config.profiled_ep_size;
        let rig_experts = config.num_experts / config.ep_size * rig;
        grid.expand_1d(|num_tokens| {
            let group = slots.next().expect("one histogram per grid point");
            let (num_tokens, per_slot_rows) = if rig == config.ep_size {
                (num_tokens as u32, group)
            } else {
                rig_histogram(
                    &group,
                    config.ep_size as usize,
                    rig as usize,
                    config.top_k,
                    num_tokens as u32,
                )
            };
            ArgsPayload::new()
                .with("backend", backend)
                .with("ep_size", rig)
                .with("num_tokens", num_tokens)
                .with("hidden_size", config.hidden_size.get())
                .with("intermediate_size", config.intermediate_size.get())
                .with("num_experts", rig_experts)
                .with("num_shared_experts", config.num_shared_experts)
                .with("top_k", config.top_k)
                .with("activation_dtype", config.activation_dtype.as_str())
                .with("weight_dtype", config.weight_dtype.as_str())
                .with("per_slot_rows", per_slot_rows)
        })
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
            max_tokens_per_rank,
            profiled_ep_size: 4,
            expert_demand: ExpertDemand::popularity(
                &crate::timing::routing::RoutingDistribution::uniform(384),
                2,
            ),
            placement: SlotPlacement::Eplb { num_redundant: 32 },
        }
    }

    /// The capacity must not leak into the profiler key (the A/B found no
    /// effect), and every Python arg must be emitted under its own name.
    #[test]
    fn enumerate_emits_python_args_without_capacity() {
        let config = dsv41_flash_ep4(5760);
        let payloads = MegaMoeSpec::enumerate(
            &config,
            &SweepGrid::new(vec![Axis::values([140])]),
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

    /// A group wider than the profiling node is keyed as the rig: the true
    /// busiest rank leads unchanged, the rig's rows match its width, and no
    /// rig rank or expert exceeds what the rig can send.
    #[test]
    fn wide_group_is_keyed_as_a_rig_holding_the_busiest_rank() {
        let mut config = dsv41_flash_ep4(8192);
        config.ep_size = 32;
        config.num_experts = 384;
        config.placement = SlotPlacement::Contiguous;
        config.profiled_ep_size = 8;
        MegaMoeSpec::validate_config(&config).unwrap();
        let tokens = [1u32, 64, 4096];
        let payloads = MegaMoeSpec::enumerate(
            &config,
            &SweepGrid::new(vec![Axis::values(tokens)]),
            "deepgemm_sm100",
        );
        let groups = config
            .expert_demand
            .per_slot_batches(6, &tokens.map(|t| t * 32), SlotPlacement::Contiguous, 32)
            .unwrap();
        for ((payload, group), &t) in payloads.iter().zip(&groups).zip(&tokens) {
            let fields = payload.fields();
            assert_eq!(fields["ep_size"], Value::from(8_u32));
            assert_eq!(fields["num_experts"], Value::from(96_u32));
            let rig_tokens = fields["num_tokens"].as_u64().unwrap();
            assert!(rig_tokens >= u64::from(t));
            let rows: Vec<u64> = fields["per_slot_rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            assert_eq!(rows.len(), 96);
            assert_eq!(rows.iter().sum::<u64>(), 6 * 8 * rig_tokens);
            let sums: Vec<u64> = group
                .chunks(12)
                .map(|r| r.iter().map(|&x| u64::from(x)).sum())
                .collect();
            let first_max = sums.iter().position(|s| s == sums.iter().max().unwrap()).unwrap();
            let busiest = &group[first_max * 12..(first_max + 1) * 12];
            let lead: Vec<u64> = busiest.iter().map(|&x| u64::from(x)).collect();
            assert_eq!(rows[..12], lead[..]);
            let lead_sum: u64 = lead.iter().sum();
            assert!(rows.chunks(12).all(|r| r.iter().sum::<u64>() <= lead_sum));
            assert!(rows.iter().all(|&x| x <= 8 * rig_tokens));
        }
    }

    #[test]
    fn apportion_keeps_the_total_and_shares_zero_heights_evenly() {
        assert_eq!(apportion(&[1, 1, 1], 4), vec![2, 1, 1]);
        assert_eq!(apportion(&[0, 0], 3), vec![2, 1]);
        assert_eq!(apportion(&[3, 1], 8), vec![6, 2]);
    }

    /// The balanced reference keeps the slot count and draws every layer the
    /// same way, whatever the layer's demand, and is its own reference.
    #[test]
    fn balanced_reference_is_forced_balance_over_the_same_slots() {
        let config = dsv41_flash_ep4(5760);
        let balanced = config.with_balanced_routing();
        assert_eq!(
            balanced.placement,
            SlotPlacement::ForcedBalance { num_redundant: 32 }
        );
        assert!(MegaMoeSpec::validate_config(&balanced).is_ok());
        let mut skewed = config.clone();
        skewed.expert_demand = ExpertDemand::Popularity {
            layerwise_global_ppm: vec![(0..384)
                .map(|e| if e < 8 { 50_000 } else { 1563 })
                .collect()],
        };
        assert_eq!(skewed.with_balanced_routing(), balanced);
        assert_eq!(balanced.with_balanced_routing(), balanced);
        let mut contiguous = config;
        contiguous.placement = SlotPlacement::Contiguous;
        contiguous.num_experts = 384;
        assert_eq!(
            contiguous.with_balanced_routing().placement,
            SlotPlacement::ForcedBalance { num_redundant: 0 }
        );
    }

    /// A wide group's reference keeps the rig: forced balance over the true
    /// group's slots, keyed on the same `profiled_ep_size`-rank rig.
    #[test]
    fn wide_group_reference_keys_through_the_rig() {
        let mut config = dsv41_flash_ep4(8192);
        config.ep_size = 32;
        config.num_experts = 384;
        config.placement = SlotPlacement::Contiguous;
        config.profiled_ep_size = 8;
        let balanced = config.with_balanced_routing();
        assert_eq!(balanced.profiled_ep_size, 8);
        assert_eq!(balanced.placement, SlotPlacement::ForcedBalance { num_redundant: 0 });
        MegaMoeSpec::validate_config(&balanced).unwrap();
        let payloads = MegaMoeSpec::enumerate(
            &balanced,
            &SweepGrid::new(vec![Axis::values([64u32, 4096])]),
            "deepgemm_sm100",
        );
        for payload in &payloads {
            let fields = payload.fields();
            assert_eq!(fields["ep_size"], Value::from(8_u32));
            assert_eq!(fields["num_experts"], Value::from(96_u32));
            assert_eq!(fields["per_slot_rows"].as_array().unwrap().len(), 96);
        }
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
