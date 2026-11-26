//! Pipeline-parallel family: a head stage that owns admission and KV for the
//! whole pipeline, and follower stages that only pull and compute.

mod build_pipeline_head_worker;
mod build_pipeline_stage_worker;
mod pipeline_head_worker;
mod pipeline_stage_worker;

pub(crate) use build_pipeline_head_worker::{
    build_pipeline_head_worker, build_pipeline_head_worker_with_back,
};
pub(crate) use build_pipeline_stage_worker::build_pipeline_stage_worker;
pub use pipeline_head_worker::{PipelineHeadWorker, PipelineLayout};
pub use pipeline_stage_worker::PipelineStageWorker;

use crate::worker::admission::MicrobatchAdmission;
use crate::worker::admission::{PendingOrder, PipelinedChunkedPrefillAdmission};
use crate::worker::execution::{IterModelExecution, PipelineStageExecution};
use crate::worker::kv::IterWorkerKv;

/// The comm group a pipeline stage sends from: its activations to the next
/// stage, and, as a PD prefill, its slice of a handed-off context to the
/// decode rank. L6 reads it once per stage when it builds the pipeline.
pub trait PipelineSendGroup {
    fn send_group(&self) -> u16;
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
}

impl<E: PipelineStageExecution> PipelineSendGroup for PipelineStageWorker<E> {
    fn send_group(&self) -> u16 {
        self.send_gid()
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
