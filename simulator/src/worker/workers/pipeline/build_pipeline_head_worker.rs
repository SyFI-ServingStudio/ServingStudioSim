//! Production pipeline-head recipe.

use std::path::PathBuf;
use std::sync::Arc;

use crate::arch::contract::IterwiseUnifiedModel;
use crate::arch::kv_layout::{KvCacheLayout, PipelineKvShares};
use crate::common::{PoolId, SharedRequests, WorkerId};
use crate::log::PrefixCacheLogger;
use crate::worker::admission::{ChunkEndAlignment, PendingOrder, PipelinedChunkedPrefillAdmission};
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::{BalancedRetention, RetainedScale, StageHandoffBytes};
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
/// at its first token and its decode elsewhere hands the context back. With
/// `pd_handoff` (the prefill pool of a `pd` deployment) a request is handed
/// off at its first token, each stage sending its own layers' slice of the
/// context (`kv_shares.stages`), and the head holds the context until the
/// decode side's pull lands; with `pd_writeback` the decode then sends each
/// finished session round's whole context back here over `cluster`.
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
    assert_eq!(
        stage_model.gpus_per_replica(),
        1,
        "a pipeline stage runs on one GPU"
    );
    let prefix_cache_logger = PrefixCacheLogger::open_opt(cost_log_dir.as_deref(), pool_tag, id);
    let kv_accounting = resolve_kv_accounting(kv_cache_layout, 1, &config);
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
        1,
        stage_model.cost_log_manifest(),
        &kv_accounting,
        1,
    );
    let send_gid =
        cluster
            .borrow_mut()
            .register_comm_group(essentials.allocation_base, 1, pool_tag, id.0);
    let balanced = config.balanced_retention.clone().map(|spec| {
        let balanced =
            BalancedRetention::resolve(kv_cache_layout, kv_shares, kv_accounting.options(), spec)
                .unwrap_or_else(|error| panic!("balanced retention: {error:#}"));
        tracing::info!(worker = id.0, ?balanced, "pipeline head balanced retention");
        balanced
    });
    let kv_store = kv_cache_store_with_retained_scale(
        kv_accounting,
        1,
        1,
        &config,
        essentials.sampler,
        prefix_cache_logger,
        balanced
            .as_ref()
            .map_or(RetainedScale::ONE, |balanced| balanced.scale()),
    );
    let kv_store = with_host_tiers(
        kv_store,
        layout.tier_bytes,
        &config,
        essentials.tiers_reports,
    );
    let admission = PipelinedChunkedPrefillAdmission::new(
        PendingOrder::new(config.pending_order),
        (),
        max_batch_tokens,
    );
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
    if let Some(release) = config.pd_handoff {
        assert!(
            config.back_batching.is_none(),
            "a PD prefill head hands requests off at their prompt's exit; back batching \
             defers that exit, which the hand-off does not follow"
        );
        let stage_bytes = StageHandoffBytes::of_stages(&kv_shares.stages);
        assert_eq!(
            stage_bytes.depth(),
            usize::from(layout.depth),
            "a PD prefill head needs every stage's KV layout"
        );
        admission = admission.with_pd_handoff(release, stage_bytes);
        if config.pd_writeback_pool {
            assert!(
                config.pd_writeback && config.shared_dram_pool.is_some(),
                "a shared-pool write-back needs a write-back and a shared DRAM pool"
            );
            admission = admission.with_pd_pool_writeback(cluster.clone());
        } else if config.pd_writeback && config.pd_writeback_dram {
            admission = admission.with_pd_dram_writeback(cluster.clone());
        } else if config.pd_writeback {
            admission = admission.with_pd_writeback(cluster.clone());
        }
        if config.pd_writeback_delta {
            assert!(
                config.pd_writeback && !config.pd_writeback_pool,
                "a delta write-back trims a sticky write-back"
            );
            admission = admission.with_pd_delta_writeback();
        }
        assert!(
            !config.pd_writeback_dram || (config.pd_writeback && !config.pd_writeback_pool),
            "a DRAM-landing write-back is a sticky write-back"
        );
        // A write-back landing in HBM waits on HBM's loading area: by default
        // the head keeps its pending KV out of it (`pd_handoff.rs`). One
        // landing in DRAM or the pool waits on nothing.
        let hbm_writeback =
            config.pd_writeback && !config.pd_writeback_pool && !config.pd_writeback_dram;
        if config.pd_max_pending_kv_fraction.is_some() || hbm_writeback {
            admission = admission.with_pd_pending_limit(
                kv_store.pending_kv_limit(0, config.pd_max_pending_kv_fraction),
            );
        }
    } else {
        assert!(
            !config.pd_writeback,
            "a PD write-back returns a context to the prefill head that handed it off"
        );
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
