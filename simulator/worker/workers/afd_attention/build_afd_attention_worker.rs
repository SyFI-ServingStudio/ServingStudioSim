//! Production AFD-attention composition recipe.

use std::path::PathBuf;
use std::sync::Arc;

use common::{PoolId, SharedRequests, WorkerId};
use contract::AttnLayerwiseModel;
use crate::worker::admission::{EnqueueSequence, SessionStartOrder};
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::types::WorkerConfig;

use super::attention_build_essentials::prepare_attention_build_essentials;
use super::attention_slot_pipeline::AttentionSlotPipeline;
use super::slot_attention_worker::SlotAttentionWorker;

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_afd_attention_worker<M: AttnLayerwiseModel>(
    id: WorkerId,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
    cost_log_dir: Option<PathBuf>,
    pool_tag: &'static str,
) -> SlotAttentionWorker<M> {
    let essentials = prepare_attention_build_essentials(
        id,
        model,
        requests,
        config,
        pool,
        gpu_name,
        cluster,
        cost_log_dir,
        pool_tag,
    );
    SlotAttentionWorker {
        context: essentials.context,
        queue: SessionStartOrder::new(),
        enqueue_sequence: EnqueueSequence::default(),
        pipeline: AttentionSlotPipeline::from_components(
            essentials.kv_store,
            essentials.execution,
            essentials.cluster,
            essentials.receive_group_id,
        ),
    }
}
