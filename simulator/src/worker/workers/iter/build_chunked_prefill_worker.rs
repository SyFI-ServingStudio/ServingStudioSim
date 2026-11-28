//! Multi-partition hard-capped chunked-prefill worker recipe.
//!
//! When the arch's layout keeps a resumable recurrent state and prefix caching
//! is on, vLLM runs it in its Mamba `align` cache mode, which only checkpoints
//! state at block boundaries and therefore ends every non-final prefill chunk
//! on one. The lifecycle gets that block as its chunk-end quantum to match,
//! unless the selector asks for `plain` chunking.
//!
//! Host tiers, if the config has any, sit behind each attention DP rank's
//! prefix cache, one set per rank, each GPU storing and reading its share of
//! the layout's bytes; reads stage through loading areas when the config has
//! one. With tiers or `external_decode` sessions stick to their rank, and
//! with `external_decode` a request completes at its first token and its
//! decode elsewhere hands the context back. Not vLLM.

use std::path::PathBuf;
use std::sync::Arc;

use crate::arch::contract::IterwiseUnifiedModel;
use crate::common::{PoolId, SharedRequests, WorkerId};
use crate::log::{PrefillDelayerLogger, PrefixCacheLogger};
use crate::worker::admission::{
    ChunkEndAlignment, ChunkedPrefillAdmission, LoadBalance, PendingOrder, PrefillDelayer,
};
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::TierBytes;
use crate::worker::shared::back_stash::{back_window, model_probe, BackStash};
use crate::worker::types::WorkerConfig;

use super::iter_batch_worker::{ChunkedPrefillWorker, IterBatchWorker};
use crate::worker::workers::iter_build_essentials::{
    kv_cache_store, prefill_chunk_end_quantum, prepare_iter_build_essentials,
    resolve_kv_accounting, with_hisparse_host_tier, with_host_tiers,
};

/// The config's per-rank scheduling options on a chunked lifecycle: chunk-end
/// alignment, prefill budget, started order, force-schedule bound, ranked
/// order, sticky sessions under host tiers or `external_decode`, the tier
/// read-wait bound, and `external_decode`. Shared with the speculative recipe,
/// so a speculating engine schedules prompts by the same rules.
pub(super) fn with_chunked_scheduling<D>(
    admission: ChunkedPrefillAdmission<PendingOrder, D>,
    chunk_end_alignment: Option<ChunkEndAlignment>,
    config: &WorkerConfig,
    id: WorkerId,
) -> ChunkedPrefillAdmission<PendingOrder, D> {
    let admission = match chunk_end_alignment {
        Some(alignment) => admission.with_chunk_end_alignment(alignment),
        None => admission,
    }
    .with_microbatch_budget(config.microbatch_budget)
    .with_budget_tally(id.0)
    .with_started_order(config.started_order);
    let mut admission = match config.force_schedule {
        Some(schedule) => admission.with_force_schedule(schedule),
        None => admission,
    };
    if let Some(rank) = config.prefill_rank {
        admission = admission.with_prefill_rank(rank);
    }
    if config.sticky_sessions() {
        admission = admission.with_sticky_sessions();
    }
    if let Some(slack) = config.cross_prefix_affinity_slack {
        admission = admission.with_soft_cross_affinity(slack);
    }
    if let Some(read_wait) = config.prefix_tier_read_wait {
        admission = admission.with_read_wait(read_wait);
    }
    if config.external_decode {
        admission = admission.with_external_decode();
    }
    admission
}

/// The colocated lifecycle's fresh-admission gates: SGLang's prefill delayer
/// (`config.prefill_delayer`, its per-rank `max_running_requests` defaulting
/// to `default_max_running`), `prefill_max_requests`, and the phase-switch
/// knobs (shared prefill budget, decode-starvation bound). A PD decode pool
/// prefills nothing and takes neither.
pub(super) fn with_prefill_gates<D>(
    admission: ChunkedPrefillAdmission<PendingOrder, D>,
    config: &WorkerConfig,
    default_max_running: Option<u32>,
    num_partitions: usize,
    log: (Option<&std::path::Path>, &'static str, WorkerId),
) -> ChunkedPrefillAdmission<PendingOrder, D> {
    let mut admission = admission;
    if let Some(delayer) = config.prefill_delayer {
        let max_running = delayer
            .max_running_requests
            .or(default_max_running)
            .expect("prefill delayer needs max_running_requests");
        let (log_dir, pool_tag, id) = log;
        tracing::info!(
            worker = id.0,
            pool_tag,
            max_running,
            ?delayer,
            "prefill delayer"
        );
        admission = admission.with_prefill_delayer(PrefillDelayer::new(
            delayer,
            max_running,
            config.prefill_max_requests,
            num_partitions,
            id.0,
            PrefillDelayerLogger::open_opt(log_dir, pool_tag, id),
        ));
    }
    if let Some(cap) = config.prefill_max_requests {
        admission = admission.with_prefill_max_requests(cap);
    }
    if config.phase_switch != Default::default() {
        admission = admission.with_phase_switch(config.phase_switch);
    }
    admission
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_chunked_prefill_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> ChunkedPrefillWorker<M> {
    let max_batch_tokens = config
        .max_batch_tokens
        .expect("chunked-prefill worker requires max_batch_tokens");
    let prefix_cache_logger = PrefixCacheLogger::open_opt(cost_log_dir.as_deref(), pool_tag, id);
    let delayer_log_dir = cost_log_dir.clone();
    let num_partitions = model.num_attn_dp_groups().max(1) as usize;
    let kv_cache_layout = model.kv_cache_layout();
    let kv_accounting = resolve_kv_accounting(&kv_cache_layout, model.num_attn_shards(), &config);
    let chunk_end_quantum = prefill_chunk_end_quantum(&kv_accounting, &config);
    tracing::info!(
        worker = id.0,
        pool_tag,
        kv_capacity_units = kv_accounting.capacity_units(),
        kv_bytes_per_unit = kv_accounting.bytes_per_unit(),
        chunk_end_quantum,
        max_batch_tokens,
        "chunked prefill KV"
    );
    let essentials = prepare_iter_build_essentials(
        id,
        pool_tag,
        requests,
        &config,
        cost_log_dir,
        pool,
        gpu_name,
        &cluster,
        model.gpus_per_replica(),
        model.cost_log_manifest(),
        &kv_accounting,
        num_partitions,
    );
    let kv_store = kv_cache_store(
        kv_accounting,
        num_partitions,
        model.num_attn_shards(),
        &config,
        essentials.sampler,
        prefix_cache_logger,
    );
    let (kv_store, tier_bytes) = with_hisparse_host_tier(
        kv_store,
        TierBytes::of_layout(&kv_cache_layout).per_gpu(model.num_attn_shards()),
        model.kv_host_offload(),
        model.num_attn_shards(),
        &config,
    );
    let kv_store = with_host_tiers(kv_store, tier_bytes, &config, essentials.tiers_reports);
    let balance = LoadBalance::for_dp(num_partitions, config.dp_placement);
    let admission = ChunkedPrefillAdmission::new(
        (0..num_partitions)
            .map(|_| (PendingOrder::new(config.pending_order), ()))
            .collect(),
        max_batch_tokens,
        config.batch_policy,
        config.kv_admission,
        balance,
    );
    let admission = with_chunked_scheduling(
        admission,
        chunk_end_quantum.map(ChunkEndAlignment::on_blocks),
        &config,
        id,
    );
    let admission = with_prefill_gates(
        admission,
        &config,
        None,
        num_partitions,
        (delayer_log_dir.as_deref(), pool_tag, id),
    );
    let admission = match config.back_batching {
        Some(spec) => admission.with_back_stash(BackStash::new(
            spec,
            model
                .back_pass_window()
                .unwrap_or_else(|| back_window(&model.kv_cache_layout())),
            num_partitions,
            model_probe(Arc::clone(&model), num_partitions),
        )),
        None => admission,
    };

    let execution = UnifiedIterExecution::new(Arc::clone(&model), essentials.cost);
    // DSA context parallel, as on `speculative`: long chunks' DSA layers run
    // over every rank, which hold DSA copies of the request.
    let (kv_store, admission, execution) = match config.dsa_cp {
        None => (kv_store, admission, execution),
        Some(dsa_cp) => {
            let facts = model.dsa_context_parallel().unwrap_or_else(|| {
                panic!("worker dsa_cp needs an arch compiled with dsa_context_parallel: true")
            });
            assert_eq!(
                usize::from(facts.ranks),
                num_partitions,
                "DSA context parallel runs over every attention DP rank"
            );
            assert_eq!(
                num_partitions, 8,
                "dsa_cp: cp8_* spans 8 attention DP ranks"
            );
            (
                kv_store
                    .with_dsa_cp_copy(&facts.copy_layout, f64::from(dsa_cp.copy_reserve_ppm) / 1e6),
                admission.with_dsa_cp(dsa_cp),
                execution.with_dsa_cp_split(dsa_cp.split, dsa_cp.scope),
            )
        }
    };

    IterBatchWorker::from_components(essentials.context, kv_store, admission, execution)
}
