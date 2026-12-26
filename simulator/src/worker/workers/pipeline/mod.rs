//! Pipeline-parallel family: a head stage that owns admission and KV for the
//! whole pipeline, and follower stages that only pull and compute.

mod build_pipeline_head_worker;
mod build_pipeline_stage_worker;
mod pipeline_head_worker;
mod pipeline_stage_worker;

pub(crate) use build_pipeline_head_worker::build_pipeline_head_worker;
pub(crate) use build_pipeline_stage_worker::build_pipeline_stage_worker;
pub use pipeline_head_worker::{PipelineHeadWorker, PipelineLayout};
pub use pipeline_stage_worker::PipelineStageWorker;

use std::rc::Rc;

use crate::common::WorkerId;
use crate::worker::admission::MicrobatchAdmission;
use crate::worker::admission::{PendingOrder, PipelinedChunkedPrefillAdmission};
use crate::worker::execution::{IterModelExecution, PipelineStageExecution};
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::IterWorkerKv;

/// The comm groups a pipeline stage sends from. L6 reads them once per stage
/// when it builds the pipeline.
pub trait PipelineSendGroup {
    /// The whole stage: its activations to the next stage.
    fn send_group(&self) -> u16;
    /// Per attention-DP rank, that rank's GPUs: as a PD prefill, the stage's
    /// slice of a context the rank holds goes to the decode from there.
    fn rank_send_groups(&self) -> Rc<[u16]>;
}

/// [`PipelineSendGroup::rank_send_groups`] of the stage on GPUs `[base,
/// base + gpus)`, whose whole-stage group is `stage_gid`: one group per rank of
/// a PD prefill (`hands_off`) with several, else the stage's own.
#[allow(clippy::too_many_arguments)]
fn register_rank_send_groups(
    cluster: &SharedGpuCluster,
    stage_gid: u16,
    base: u16,
    gpus: u16,
    ranks: u16,
    hands_off: bool,
    pool_tag: &'static str,
    id: WorkerId,
) -> Rc<[u16]> {
    if !hands_off || ranks <= 1 {
        return Rc::from([stage_gid]);
    }
    let shards = gpus / ranks;
    (0..ranks)
        .map(|rank| {
            cluster
                .borrow_mut()
                .register_comm_group(base + rank * shards, shards, pool_tag, id.0)
        })
        .collect()
}

impl<K, A, E> PipelineSendGroup for PipelineHeadWorker<K, A, E>
where
    K: IterWorkerKv,
    A: MicrobatchAdmission<K>,
    E: IterModelExecution<K, Input = crate::arch::contract::UnifiedArchInput>
        + PipelineStageExecution,
{
    fn send_group(&self) -> u16 {
        self.send_gid()
    }

    fn rank_send_groups(&self) -> Rc<[u16]> {
        self.rank_send_gids()
    }
}

impl<E: PipelineStageExecution> PipelineSendGroup for PipelineStageWorker<E> {
    fn send_group(&self) -> u16 {
        self.send_gid()
    }

    fn rank_send_groups(&self) -> Rc<[u16]> {
        self.rank_send_gids()
    }
}
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::kv::KvCacheStore;

/// Production pipeline head: KV sized for the stage with the most KV per
/// token, pipelined chunked prefill and decode admission, and stage-0
/// execution.
pub type PipelineHead<M> = PipelineHeadWorker<
    KvCacheStore,
    PipelinedChunkedPrefillAdmission<PendingOrder>,
    UnifiedIterExecution<M>,
>;
/// Production follower stage.
pub type PipelineStage<M> = PipelineStageWorker<UnifiedIterExecution<M>>;
