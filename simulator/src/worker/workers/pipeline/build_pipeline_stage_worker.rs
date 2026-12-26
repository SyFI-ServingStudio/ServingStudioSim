//! Production pipeline follower-stage recipe.

use std::path::PathBuf;
use std::sync::Arc;

use crate::arch::contract::IterwiseUnifiedModel;
use crate::common::{PoolId, SharedRequests, WorkerId};
use crate::timing::CostManifestDoc;
use crate::worker::cost_buffers::CostBuffers;
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::WorkerConfig;

use super::pipeline_stage_worker::PipelineStageWorker;
use super::{register_rank_send_groups, PipelineStage};

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pipeline_stage_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    stage_model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> PipelineStage<M> {
    // A stage runs on its model's GPUs (one per attention-DP rank and shard).
    let gpus = stage_model.gpus_per_replica();
    let (communication_group_id, allocation_base) = {
        let mut cluster = cluster.borrow_mut();
        let allocation_base = cluster.allocate(pool.0, id.0, gpus, gpu_name, pool_tag);
        (
            cluster.register_comm_group(allocation_base, gpus, pool_tag, id.0),
            allocation_base,
        )
    };
    let rank_send_gids = register_rank_send_groups(
        &cluster,
        communication_group_id,
        allocation_base,
        gpus,
        stage_model.num_attn_dp_groups(),
        config.pd_handoff.is_some(),
        pool_tag,
        id,
    );
    // Followers cost the same whole-stage iteration as the head.
    let cost = CostBuffers::new(
        cost_log_dir,
        config.cost_log,
        pool_tag,
        id,
        &CostManifestDoc::single("iter", stage_model.cost_log_manifest()),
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
    PipelineStageWorker::from_components(
        context,
        UnifiedIterExecution::new(stage_model, cost),
        cluster,
        communication_group_id,
    )
    .with_rank_send_gids(rank_send_gids)
}
