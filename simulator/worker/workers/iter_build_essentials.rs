//! Shared infrastructure construction for whole-iteration worker recipes.
//!
//! Concrete `build_*_worker` files choose the semantic composition — KV,
//! admission lifecycle, selection policy, execution adapter, shell. This helper
//! only owns the repeated allocation → KV-capacity registration → sampler →
//! cost-buffer choreography, and it takes plain model *facts* rather than a
//! model handle so it stays free of any L4 trait bound. That is what lets an
//! `IterwiseUnifiedModel` recipe and a `SpeculativeUnifiedModel` recipe share
//! it: neither trait is named here, and the caller — not this file — decides
//! which execution adapter wraps the returned `CostBuffers`.

use std::path::PathBuf;
use std::sync::Arc;

use common::{PoolId, SharedRequests, WorkerId};
use contract::kv_layout::KvCacheLayout;
use crate::log::KvSampler;
use crate::log::PrefixCacheLogger;
use kernel::{CostManifest, CostManifestDoc};
use crate::worker::admission::bounded_future::BoundedFuture;
use crate::worker::admission::fresh_reads::FreshReads;
use crate::worker::admission::handoffs::Handoffs;
use crate::worker::admission::placement::SessionPlacement;
use crate::worker::admission::request_steps::RankPrompts;
use crate::worker::admission::{
    Deadline, LoadBalance, MicrobatchBudget, PendingOrder, PrefillSplit, StartedOrder,
};
use crate::worker::config::{KvAdmissionConfig, PrefillChunkAlignment};
use crate::worker::cost_buffers::CostBuffers;
use crate::worker::gpu_cluster::{KvPoolFacts, SharedGpuCluster};
use crate::worker::kv::{
    KvAccounting, KvAccountingOptions, KvCacheStore, RetainedScale, SharedKvAccounting,
    SharedTiersReports, TierBytes, TierStateOptions,
};
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::WorkerConfig;

pub(super) struct IterBuildEssentials {
    pub(super) context: WorkerContext,
    pub(super) allocation_base: u16,
    pub(super) sampler: Option<KvSampler>,
    /// Reusable cost/slot buffers, already wired to this worker's cost log. The
    /// recipe hands them to whichever execution adapter it selected.
    pub(super) cost: CostBuffers,
    /// Where the KV store leaves its tiers' end-of-run report.
    pub(super) tiers_reports: SharedTiersReports,
}

/// One KV partition's accounting: the arch's layout against the worker's
/// per-GPU budget over the partition's `num_attn_shards` GPUs, before a family
/// sets any slice aside for its own cadence, such as PD decode's pull backlog.
/// Every worker family sizes its KV here.
pub(crate) fn resolve_kv_accounting(
    layout: &KvCacheLayout,
    num_attn_shards: u16,
    config: &WorkerConfig,
) -> SharedKvAccounting {
    let budget_bytes = config
        .attn_kv_bytes
        .saturating_mul(u64::from(num_attn_shards.max(1)));
    let options = KvAccountingOptions {
        overhead: config.kv_overhead,
        part_padding: config.kv_part_padding.clone(),
        block_tokens: config.kv_block_tokens,
        resume_points: config.prefix_resume_points,
        resume_interval: config.prefix_resume_interval,
        state_retention: config.state_retention,
        max_in_flight_tokens: config.kv_max_in_flight_tokens.or_else(|| {
            config
                .max_batch_tokens
                .map(|tokens| tokens.saturating_mul(2))
        }),
        prefix_caching: config.prefix_cache.enabled(),
    };
    layout
        .check_placement(num_attn_shards)
        .unwrap_or_else(|error| panic!("the arch's KV cache layout is misplaced: {error:#}"));
    let accounting = KvAccounting::resolve(layout, options, budget_bytes)
        .unwrap_or_else(|error| panic!("cannot account the arch's KV cache layout: {error:#}"));
    Arc::new(accounting.over_attention_shards(num_attn_shards))
}

/// The KV store of `num_partitions` partitions under `accounting`, with the
/// worker's prefix cache resolved into its units.
pub(crate) fn kv_cache_store(
    accounting: SharedKvAccounting,
    num_partitions: usize,
    num_attn_shards: u16,
    config: &WorkerConfig,
    sampler: Option<KvSampler>,
    prefix_cache_logger: Option<PrefixCacheLogger>,
) -> KvCacheStore {
    kv_cache_store_with_retained_scale(
        accounting,
        num_partitions,
        num_attn_shards,
        config,
        sampler,
        prefix_cache_logger,
        RetainedScale::ONE,
    )
}

/// [`kv_cache_store`] whose retained entries cost `retained_scale` of what
/// `accounting` charges them (balanced pipeline retention).
pub(crate) fn kv_cache_store_with_retained_scale(
    accounting: SharedKvAccounting,
    num_partitions: usize,
    num_attn_shards: u16,
    config: &WorkerConfig,
    sampler: Option<KvSampler>,
    prefix_cache_logger: Option<PrefixCacheLogger>,
    retained_scale: RetainedScale,
) -> KvCacheStore {
    let prefix_cache = config
        .prefix_cache
        .resolve_units(&accounting, num_attn_shards)
        .with_retained_scale(retained_scale);
    KvCacheStore::new(
        num_partitions,
        accounting,
        prefix_cache,
        sampler,
        prefix_cache_logger,
    )
    // A decode run elsewhere hands each round's output back: under
    // `external_decode`, or as a PD decode's write-back to the prefill head.
    // Either way a round adds its pass's end and the decode's end. (A decode
    // worker with a write-back holds its rounds for the head instead of
    // retaining them, so the count acts on nothing there.)
    .with_external_decode(config.external_decode || config.pd_writeback)
}

/// `kv_store` with a model's HiSparse host tier (`kv_host_offload`), the
/// context tokens one KV partition's host memory holds, and the bytes each
/// GPU's prefix tiers store and read per token; unchanged without one.
/// The GPU side -- what the GPU keeps of a token and the fixed device buffer
/// per request -- is in the arch's `KvCacheLayout` and charged by its
/// accounting. Only full-footprint admission checks a host tier, so any other
/// admission is refused here rather than silently over-admitting. Under a
/// `load_once` prefill the store reserves each prefilling request's latent
/// (`KvCacheStore::with_prefill_latent`) and the prefix tiers hold and move
/// a token's latent beside what HBM keeps of it (`tier_bytes`, per GPU of a
/// partition of `attn_shards` GPUs): the host copy a round's prefill reads.
pub(crate) fn with_hisparse_host_tier(
    kv_store: KvCacheStore,
    tier_bytes: TierBytes,
    offload: Option<contract::KvHostOffload>,
    attn_shards: u16,
    config: &WorkerConfig,
) -> (KvCacheStore, TierBytes) {
    let Some(offload) = offload else {
        return (kv_store, tier_bytes);
    };
    assert!(
        matches!(
            config.kv_admission,
            crate::worker::config::KvAdmissionConfig::FullFootprint
        ),
        "a host-tier (HiSparse) KV cache supports only full-footprint KV admission"
    );
    let kv_store = kv_store
        .with_host_tier(crate::worker::kv::HostKvTier::from_bytes(
            offload.host_bytes_per_partition,
            offload.host_bytes_per_token,
        ))
        .with_prefill_latent(offload.prefill_latent_bytes_per_token);
    let tier_bytes = TierBytes {
        per_token: tier_bytes.per_token
            + offload
                .prefill_latent_bytes_per_token
                .div_ceil(u64::from(attn_shards.max(1))),
        ..tier_bytes
    };
    (kv_store, tier_bytes)
}

/// `kv_store` with the config's host tiers behind each partition's prefix
/// cache, each GPU storing and reading `tier_bytes`, reads staged through
/// loading areas when the config has one, and the tiers' end-of-run report
/// left in `tiers_reports`. Without tiers the store is unchanged but for the
/// report. A loading area stages a read's KV tokens and, for a hybrid layout,
/// its recurrent states (`kv + states x state_tokens`): a full-attention layout
/// stages its KV alone.
pub(crate) fn with_host_tiers(
    kv_store: KvCacheStore,
    tier_bytes: TierBytes,
    config: &WorkerConfig,
    tiers_reports: SharedTiersReports,
) -> KvCacheStore {
    let area = config.prefix_tier_loading_area;
    let kv_store = kv_store.with_prefix_tiers(
        &config.prefix_tiers,
        tier_bytes,
        TierStateOptions {
            compression_ratio: config.tier_state_compression_ratio,
            anchors_in_place: config.recurrent_state_anchors_in_place,
            keep_prefix_copies: config.prefix_tier_keep_prefix_copies,
        },
    );
    let kv_store = if area > 0.0 {
        kv_store.with_loading_area(area)
    } else {
        kv_store
    };
    if config.prefix_tier_warm_start {
        kv_store.with_tier_warm_start()
    } else {
        kv_store
    }
    .with_tiers_reports(tiers_reports)
}

/// The token boundary non-final prefill chunks end on, if any: the layout's
/// checkpoint block when it keeps a resumable recurrent state, prefix caching
/// is on, and the worker aligns chunks (vLLM's Mamba `align` mode).
pub(crate) fn prefill_chunk_end_quantum(
    accounting: &KvAccounting,
    config: &WorkerConfig,
) -> Option<u32> {
    let aligns = match config.prefill_chunk_alignment {
        Some(alignment) => alignment == PrefillChunkAlignment::Checkpoint,
        None => accounting.aligns_chunks_by_default(),
    };
    accounting
        .checkpoint_block_tokens()
        .filter(|_| aligns && config.prefix_cache.enabled())
}

/// One rank's queue, or the shared one: the pending order with the config's
/// force-schedule bound and prefill rank.
pub(crate) fn prompt_queue(config: &WorkerConfig) -> Deadline<PendingOrder> {
    let mut queue = Deadline::new(PendingOrder::with_prefill_aging(
        config.pending_order,
        config.pending_order_aging,
    ));
    if let Some(schedule) = config.force_schedule {
        queue = queue.with_force_schedule(schedule);
    }
    if let Some(rank) = config.prefill_rank {
        queue = queue.with_rank(rank);
    }
    queue
}

pub(in crate::worker) fn rank_prompts(config: &WorkerConfig, ranks: usize) -> Vec<RankPrompts> {
    (0..ranks)
        .map(|_| RankPrompts {
            queue: prompt_queue(config),
            started: Vec::new(),
        })
        .collect()
}

/// A prefill rank orders started prompts too.
pub(crate) fn started_order(config: &WorkerConfig) -> StartedOrder {
    match config.prefill_rank {
        Some(_) => StartedOrder::Ranked,
        None => config.started_order,
    }
}

pub(in crate::worker) fn fresh_reads(config: &WorkerConfig, ranks: usize) -> FreshReads {
    let mut reads = FreshReads::new(ranks);
    if let Some(read_wait) = config.prefix_tier_read_wait {
        reads.set_read_wait(read_wait);
    }
    reads
}

pub(crate) fn session_placement(config: &WorkerConfig, ranks: usize) -> SessionPlacement {
    let mut placement = SessionPlacement::new(LoadBalance::for_dp(ranks, config.dp_placement));
    if config.sticky_sessions() {
        placement.set_sticky_sessions();
    }
    if let Some(slack) = config.cross_prefix_affinity_slack {
        placement.set_soft_cross_affinity(slack);
    }
    placement
}

/// `None`: each request reserves its whole footprint.
pub(in crate::worker) fn bounded_future(
    config: &WorkerConfig,
    ranks: usize,
) -> Option<BoundedFuture> {
    match config.kv_admission {
        KvAdmissionConfig::FullFootprint => None,
        KvAdmissionConfig::BoundedFuture(bounded) => {
            assert_eq!(
                ranks, 1,
                "bounded-future KV admission is validated only for one attention partition"
            );
            Some(BoundedFuture::new(bounded))
        }
    }
}

/// The prefill budget of a worker without a pipeline.
pub(crate) fn iteration_budget(config: &WorkerConfig) -> MicrobatchBudget {
    assert_eq!(
        config.microbatch_budget.split,
        PrefillSplit::Greedy,
        "an even split needs a pipeline"
    );
    config.microbatch_budget
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_iter_build_essentials(
    id: WorkerId,
    pool_tag: &'static str,
    requests: SharedRequests,
    config: &WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: &SharedGpuCluster,
    gpus_per_replica: u16,
    cost_manifest: CostManifest,
    kv_accounting: &KvAccounting,
    num_partitions: usize,
) -> IterBuildEssentials {
    let num_partitions = num_partitions.max(1);

    let allocation_base =
        cluster
            .borrow_mut()
            .allocate(pool.0, id.0, gpus_per_replica, gpu_name, pool_tag);

    let facts = KvPoolFacts::of(kv_accounting, config.max_model_len);
    let tiers_reports = facts.tiers.clone();
    {
        let mut cluster = cluster.borrow_mut();
        for partition in 0..num_partitions as u16 {
            cluster.register_kv_pool(pool_tag, pool.0, id.0, partition, facts.clone());
        }
    }

    let sampler = cost_log_dir
        .as_deref()
        .map(|dir| KvSampler::open(dir, pool_tag, id, num_partitions, config.kv_log_stride));
    // Every iter-family worker evaluates one whole iteration, so its manifest is
    // the degenerate single-`iter` document.
    let cost = CostBuffers::new(
        cost_log_dir,
        config.cost_log,
        pool_tag,
        id,
        &CostManifestDoc::single("iter", cost_manifest),
        config.gpu_time_multiplier,
    )
    .with_prefill_gpu_time_multiplier(config.prefill_gpu_time_multiplier);
    let context = WorkerContext {
        id,
        pool,
        requests,
        log_output_token_times: config.log_output_token_times,
        log_stage_transitions: config.log_stage_transitions,
    };

    IterBuildEssentials {
        context,
        allocation_base,
        sampler,
        cost,
        tiers_reports,
    }
}

/// The most requests a PD decode rank decodes, pulls or prefills again at once:
/// every one of them is in every step once it decodes, so no more than one
/// step's token budget holds (`decodes_per_step`). vLLM would take more in and
/// let them share its steps' budget by turns; here the rest wait in the rank's
/// queue.
pub(super) fn pd_rank_cap(
    config: &WorkerConfig,
    decodes_per_step: u32,
    max_running_requests: Option<u32>,
) -> u32 {
    [config.pd_decode_rank_cap, max_running_requests]
        .into_iter()
        .flatten()
        .fold(decodes_per_step, u32::min)
}

/// The receiving side of a PD decode worker whose first GPU is
/// `allocation_base`: one comm group per attention DP rank, and the queue
/// `config` sets.
#[allow(clippy::too_many_arguments)]
pub(super) fn pd_handoffs(
    id: WorkerId,
    pool_tag: &'static str,
    config: &WorkerConfig,
    cluster: SharedGpuCluster,
    ranks: u16,
    allocation_base: u16,
    num_attn_shards: u16,
    rank_cap: u32,
) -> Handoffs {
    let receive_group_ids = (0..ranks)
        .map(|rank| {
            cluster.borrow_mut().register_comm_group(
                allocation_base + rank * num_attn_shards,
                num_attn_shards,
                pool_tag,
                id.0,
            )
        })
        .collect();
    let handoffs = Handoffs::new(cluster, receive_group_ids)
        .with_rank_cap(rank_cap)
        .with_handoff_queue(config.pd_handoff_queue);
    if config.pd_writeback {
        handoffs.with_writeback()
    } else {
        handoffs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::kv::{TierSpec, TierWrites};

    /// A one-partition store with a DRAM tier and a loading area of `area`,
    /// its tiers storing `state` bytes per context.
    fn staged(area: f64, state: u64) -> KvCacheStore {
        let config = WorkerConfig {
            prefix_tiers: vec![TierSpec {
                name: "dram",
                capacity_gb: 1e-3,
                read_gb_per_s: 1e-3,
                writes: TierWrites::EveryContext,
                policy: crate::worker::PrefixCachePolicy::Lru,
            }],
            prefix_tier_loading_area: area,
            ..WorkerConfig::default()
        };
        let kv_store = kv_cache_store(
            KvAccounting::tokens_for_test(1_000),
            1,
            1,
            &config,
            None,
            None,
        );
        with_host_tiers(
            kv_store,
            TierBytes {
                per_token: 545,
                state,
            },
            &config,
            SharedTiersReports::default(),
        )
    }

    #[test]
    fn a_loading_area_stages_reads_with_or_without_recurrent_state() {
        assert!(staged(0.1, 1_000).stages_tier_reads());
        // Full attention: the tiers store KV alone, and its reads stage the same way.
        assert!(staged(0.1, 0).stages_tier_reads());
        assert!(!staged(0.0, 0).stages_tier_reads());
    }
}
