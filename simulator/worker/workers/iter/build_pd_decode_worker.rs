//! Builds the PD decode worker of a model that does not speculate: the engine
//! `build_chunked_prefill_worker` builds, with `Handoffs` beside it. See
//! `build_pd_speculative_decode_worker` for the speculating one.

use std::path::PathBuf;
use std::sync::Arc;

use common::{PoolId, SharedRequests, WorkerId};
use contract::IterwiseUnifiedModel;
use crate::worker::admission::request_steps::LifecycleStages;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::types::WorkerConfig;

use super::build_chunked_prefill_worker::chunked_prefill_parts;
use super::build_pd_speculative_decode_worker::pd_handoffs;
use super::chunked_prefill_worker::PdDecodeWorker;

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
    assert!(
        !config.external_decode,
        "external_decode models a decode outside the simulation; a pd decode pool is the decode"
    );
    let parts = chunked_prefill_parts(
        id,
        pool_tag,
        model,
        requests,
        &config,
        cost_log_dir,
        pool,
        gpu_name,
        &cluster,
        LifecycleStages::PD,
    );
    let handoffs = pd_handoffs(
        id,
        pool_tag,
        &config,
        cluster,
        parts.engine.kv_store.num_partitions() as u16,
        parts.allocation_base,
        parts.num_attn_shards,
        parts.kv_accounting,
        parts.engine.prompts.max_running_requests,
    );
    PdDecodeWorker {
        engine: parts.engine,
        handoffs,
    }
}
