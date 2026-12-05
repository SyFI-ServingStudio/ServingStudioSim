//! Production pipeline-head recipe.

use std::path::PathBuf;
use std::sync::Arc;

use crate::arch::contract::IterwiseUnifiedModel;
use crate::arch::kv_layout::{KvCacheLayout, PipelineKvShares};
use crate::common::{PoolId, SharedRequests, WorkerId};
use crate::log::PrefixCacheLogger;
use crate::worker::admission::{
    ChunkEndAlignment, LoadBalance, PendingOrder, PipelinedChunkedPrefillAdmission,
};
use crate::worker::config::DpPlacement;
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::{BalancedRetention, RetainedScale};
use crate::worker::shared::back_stash::{back_window, BackProbe, BackStash};
use crate::worker::types::WorkerConfig;
use crate::worker::workers::iter_build_essentials::{
    kv_cache_store_with_retained_scale, prefill_chunk_end_quantum, prepare_iter_build_essentials,
    resolve_kv_accounting, with_host_tiers,
};

use super::pipeline_head_worker::{PipelineHeadWorker, PipelineLayout};
use super::PipelineHead;

/// `stage_model` is stage 0's layers. KV capacity comes from
/// `kv_cache_layout`, not the stage model: every stage holds the same
/// requests, so the stage with the most KV per token bounds the pipeline. With
/// prefix caching on and a resumable recurrent state in the layout (vLLM's
/// Mamba `align` mode), every non-final chunk ends on the layout's block.
/// Host tiers, if the config has any, sit behind the prefix cache, each GPU
/// storing and reading `layout.tier_bytes`, with reads staged through loading
/// areas when the config has one. With `external_decode` a request completes
/// at its first token and its decode elsewhere hands the context back.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pipeline_head_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    stage_model: Arc<M>,
    layout: PipelineLayout,
    kv_cache_layout: &KvCacheLayout,
    kv_shares: &PipelineKvShares,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> PipelineHead<M> {
    build_pipeline_head_worker_with_back(
        id,
        pool_tag,
        stage_model,
        layout,
        kv_cache_layout,
        kv_shares,
        requests,
        config,
        cost_log_dir,
        pool,
        gpu_name,
        cluster,
        None,
    )
}

/// [`build_pipeline_head_worker`] with the whole pipeline's back-pass probe,
/// used when `config.back_batching` is set (see
/// [`crate::worker::shared::back_stash`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pipeline_head_worker_with_back<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    stage_model: Arc<M>,
    layout: PipelineLayout,
    kv_cache_layout: &KvCacheLayout,
    kv_shares: &PipelineKvShares,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
    back_probe: Option<BackProbe>,
) -> PipelineHead<M> {
    let max_batch_tokens = config
        .max_batch_tokens
        .expect("pipeline head requires max_batch_tokens");
    // A stage spans `gpus` GPUs in `partitions` attention-DP ranks, one KV
    // partition (queue, budget) each, spread over the rank's attention shards.
    let gpus = stage_model.gpus_per_replica();
    let partitions = usize::from(stage_model.num_attn_dp_groups().max(1));
    let attn_shards = stage_model.num_attn_shards();
    let prefix_cache_logger = PrefixCacheLogger::open_opt(cost_log_dir.as_deref(), pool_tag, id);
    let kv_accounting = resolve_kv_accounting(kv_cache_layout, attn_shards, &config);
    let chunk_end_quantum = prefill_chunk_end_quantum(&kv_accounting, &config);
    tracing::info!(
        worker = id.0,
        pool_tag,
        kv_capacity_units = kv_accounting.capacity_units(),
        kv_bytes_per_unit = kv_accounting.bytes_per_unit(),
        chunk_end_quantum,
        max_batch_tokens,
        "pipeline head KV, sized by the most constrained stage"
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
        gpus,
        stage_model.cost_log_manifest(),
        &kv_accounting,
        partitions,
    );
    let send_gid =
        cluster
            .borrow_mut()
            .register_comm_group(essentials.allocation_base, gpus, pool_tag, id.0);
    let balanced = config.balanced_retention.map(|spec| {
        let balanced =
            BalancedRetention::resolve(kv_cache_layout, kv_shares, kv_accounting.options(), spec)
                .unwrap_or_else(|error| panic!("balanced retention: {error:#}"));
        tracing::info!(worker = id.0, ?balanced, "pipeline head balanced retention");
        balanced
    });
    let kv_store = kv_cache_store_with_retained_scale(
        kv_accounting,
        partitions,
        attn_shards,
        &config,
        essentials.sampler,
        prefix_cache_logger,
        balanced.map_or(RetainedScale::ONE, |balanced| balanced.scale()),
    );
    let mut kv_store = with_host_tiers(
        kv_store,
        layout.tier_bytes,
        &config,
        essentials.tiers_reports,
        pool_tag,
        id,
    );
    // Late binding chooses no rank at arrival: the per-rank queues stay
    // empty and one shared queue in the pending order serves every rank.
    // A context then belongs to the stage, so its ranks share their host
    // tiers' space (the stage's GPUs share their hosts' DRAM and SSD).
    let late_binding = partitions > 1 && config.dp_placement == DpPlacement::LateBinding;
    if late_binding {
        kv_store.share_tier_space();
    }
    let balance = match late_binding {
        true => LoadBalance::Single,
        false => LoadBalance::for_dp(partitions, config.dp_placement),
    };
    let admission = PipelinedChunkedPrefillAdmission::new(
        (0..partitions)
            .map(|_| (PendingOrder::new(config.pending_order), ()))
            .collect(),
        max_batch_tokens,
        balance,
    );
    let admission = match late_binding {
        true => admission.with_late_binding(PendingOrder::new(config.pending_order), (), id.0),
        false => admission,
    };
    let mut admission = match chunk_end_quantum {
        Some(quantum) => admission.with_chunk_end_alignment(ChunkEndAlignment::on_blocks(quantum)),
        None => admission,
    }
    .with_microbatch_budget(config.microbatch_budget, layout.depth)
    .with_budget_tally(id.0)
    .with_started_order(config.started_order);
    if config.balance_decode_microbatches {
        admission = admission.with_balanced_decodes(layout.depth);
    }
    if let Some(schedule) = config.force_schedule {
        admission = admission.with_force_schedule(schedule);
    }
    if let Some(rank) = config.prefill_rank {
        admission = admission.with_prefill_rank(rank);
    }
    if let Some(read_wait) = config.prefix_tier_read_wait {
        admission = admission.with_read_wait(read_wait);
    }
    if config.external_decode {
        admission = admission.with_external_decode();
    }
    if late_binding && config.dp_even_rank_split {
        admission = admission.with_even_rank_split();
    }
    if partitions > 1
        && !late_binding
        && (!config.prefix_tiers.is_empty() || config.external_decode)
    {
        admission = admission.with_sticky_sessions();
    }
    if let Some(spec) = config.back_batching {
        let probe = back_probe.expect("back batching on a pipeline needs the pipeline's probe");
        admission = admission.with_back_stash(BackStash::new(
            spec,
            stage_model
                .back_pass_window()
                .unwrap_or_else(|| back_window(kv_cache_layout)),
            1,
            probe,
        ));
    }
    if let Some(balanced) = balanced {
        admission = admission.with_balanced_retention(balanced, id.0);
    }

    let head = PipelineHeadWorker::from_components(
        essentials.context,
        kv_store,
        admission,
        UnifiedIterExecution::new(stage_model, essentials.cost),
        // The head's in-flight window; `depth` itself stays the stage count.
        PipelineLayout {
            depth: layout.depth + config.pipeline_extra_in_flight,
            ..layout
        },
        send_gid,
    );
    match config.back_batching.is_some() && config.pipeline_split_back {
        true => head.with_split_back(),
        false => head,
    }
}
