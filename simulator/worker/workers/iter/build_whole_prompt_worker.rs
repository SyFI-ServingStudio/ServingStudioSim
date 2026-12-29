//! Builds the worker behind `barebone` and `hp_unified`: one KV partition per
//! attention-DP group of the model.

use std::path::PathBuf;
use std::sync::Arc;

use common::{PoolId, SharedRequests, WorkerId};
use contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::log::PrefixCacheLogger;
use crate::worker::admission::request_steps::running_cap;
use crate::worker::admission::{EnqueueSequence, LoadBalance, PendingOrder};
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::types::{IterBatchPlan, WorkerConfig};

use super::whole_prompt_worker::WholePromptWorker;
use crate::worker::workers::iter_build_essentials::{
    kv_cache_store, prepare_iter_build_essentials, resolve_kv_accounting,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_whole_prompt_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> WholePromptWorker<M> {
    let prefix_cache_logger = cost_log_dir
        .as_deref()
        .map(|dir| PrefixCacheLogger::open(dir, pool_tag, id));
    let num_partitions = model.num_attn_dp_groups().max(1) as usize;
    let kv_accounting =
        resolve_kv_accounting(&model.kv_cache_layout(), model.num_attn_shards(), &config);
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
    let balance = match config.balance {
        LoadBalance::Single if num_partitions > 1 => LoadBalance::RoundRobin { next: 0 },
        configured => configured,
    };
    let kv_store = kv_cache_store(
        kv_accounting,
        num_partitions,
        model.num_attn_shards(),
        &config,
        essentials.sampler,
        prefix_cache_logger,
    );

    let max_running_requests = running_cap(config.max_num_seqs);
    WholePromptWorker {
        context: essentials.context,
        kv_store,
        execution: UnifiedIterExecution::new(model, essentials.cost),
        queue: PendingOrder::new(config.pending_order),
        enqueue_sequence: EnqueueSequence::default(),
        balance,
        max_batch_tokens: config.max_batch_tokens.unwrap_or(u32::MAX),
        max_running_requests,
        batch_plan: IterBatchPlan::default(),
        input: UnifiedArchInput::default(),
        iterations: 0,
        compute_end: None,
    }
}
