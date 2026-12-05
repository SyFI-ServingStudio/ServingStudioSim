//! Production PD-decode composition recipe.

use std::path::PathBuf;
use std::sync::Arc;

use crate::arch::contract::IterwiseUnifiedModel;
use crate::common::{PoolId, SharedRequests, WorkerId};
use crate::worker::admission::{FifoOrder, LoadBalance, LocalPrefillDecodeAdmission};
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::KvCacheStore;
use crate::worker::types::WorkerConfig;
use crate::worker::workers::iter_build_essentials::{
    kv_cache_store, prepare_iter_build_essentials, resolve_kv_accounting,
};

use super::pull_decode_worker::{PdDecodeWorker, PullDecodeWorker, PULL_BUDGET_FRACTION};

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pd_decode_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> PdDecodeWorker<M> {
    let num_partitions = model.num_attn_dp_groups().max(1) as usize;
    let num_attn_shards = model.num_attn_shards().max(1);
    let partition_accounting =
        resolve_kv_accounting(&model.kv_cache_layout(), model.num_attn_shards(), &config);
    // A slice of the partition holds pulled KV until it enters a decode
    // partition; the rest is the decode store's.
    let pull_budget_units =
        ((partition_accounting.capacity_units() as f64 * PULL_BUDGET_FRACTION) as u64).max(1);
    let pull_budget_tokens = partition_accounting
        .tokens_fitting(pull_budget_units)
        .max(1);
    let kv_accounting = Arc::new(partition_accounting.reserving(pull_budget_units));

    let prefix_log = if config.short_append_max_tokens.is_some() {
        crate::log::PrefixCacheLogger::open_opt(cost_log_dir.as_deref(), pool_tag, id)
    } else {
        None
    };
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
    let receive_groups = (0..num_partitions as u16)
        .map(|partition| {
            cluster.borrow_mut().register_comm_group(
                essentials.allocation_base + partition * num_attn_shards,
                num_attn_shards,
                pool_tag,
                id.0,
            )
        })
        .collect();
    let balance = match config.balance {
        LoadBalance::Single if num_partitions > 1 => LoadBalance::RoundRobin { next: 0 },
        configured => configured,
    };
    let kv_store = if config.short_append_max_tokens.is_some() {
        kv_cache_store(
            Arc::clone(&kv_accounting),
            num_partitions,
            num_attn_shards,
            &config,
            essentials.sampler,
            prefix_log,
        )
    } else {
        KvCacheStore::without_prefix_cache(
            num_partitions,
            Arc::clone(&kv_accounting),
            essentials.sampler,
        )
    };
    let local_admission =
        LocalPrefillDecodeAdmission::new(FifoOrder::new(), (), None, balance).with_pd_stages();

    PullDecodeWorker::from_components(
        essentials.context,
        kv_store,
        UnifiedIterExecution::new(model, essentials.cost),
        local_admission,
        cluster,
        receive_groups,
        pull_budget_tokens,
        kv_accounting,
    )
}
