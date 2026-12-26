//! Model input construction and cost-evaluation axis.

use crate::common::{SharedRequests, Time};
use crate::worker::kv::{IterWorkerKv, PrefixKv, SlotPipelineKv};
use crate::worker::shared::advance_scope::AdvanceScope;
use crate::worker::types::IterBatchPlan;

mod attention_layer_execution;
mod dsa_cp_split;
mod ffn_task_execution;
mod speculative_iter_execution;
mod unified_iter_execution;

pub use attention_layer_execution::AttentionLayerExecutionAdapter;
pub use ffn_task_execution::FfnSectionExecutionAdapter;
pub use speculative_iter_execution::SpeculativeIterExecution;
pub use unified_iter_execution::UnifiedIterExecution;

pub trait IterModelExecution<K: IterWorkerKv> {
    type Input: Default;

    fn build_iteration_input(
        &self,
        kv_store: &K,
        requests: &SharedRequests,
        batch_plan: &IterBatchPlan,
        out: &mut Self::Input,
    );
    fn evaluate_iteration(&mut self, input: &Self::Input, iteration: u64, now: Time) -> Time;
}

pub trait AttentionLayerExecution {
    type Input: Default;

    fn num_layers(&self) -> u16;
    fn attn_to_ffn_bytes_per_token(&self) -> u64;
    fn build_slot_input<K: SlotPipelineKv + PrefixKv>(
        &self,
        scope: AdvanceScope<'_>,
        kv_store: &K,
        requests: &SharedRequests,
        output: &mut Self::Input,
    ) -> u64;
    fn evaluate_attention_layer(
        &mut self,
        layer: u16,
        slot: u8,
        input: &Self::Input,
        iteration: u64,
        now: Time,
    ) -> Time;
}

pub trait FfnTaskExecution {
    type Input: Default;

    fn ffn_to_attn_bytes_per_token(&self) -> u64;
    fn build_task_input(&self, tokens: u64, output: &mut Self::Input);
    fn evaluate_ffn_task(
        &mut self,
        kind: crate::worker::types::FfnTaskKind,
        slot: u8,
        iteration: u64,
        input: &Self::Input,
        start: Time,
    ) -> Time;
}

/// Costs one pipeline stage on a microbatch the head stage already lowered.
///
/// A follower stage owns no KV and forms no batch, so it cannot build its own
/// input; it evaluates its layers on the carried one.
pub trait PipelineStageExecution {
    fn evaluate_stage(
        &mut self,
        input: &crate::arch::contract::UnifiedArchInput,
        microbatch: u64,
        start: Time,
    ) -> Time;

    /// Bytes this stage sends to the next for `input`, when the model gives
    /// them ([`IterwiseUnifiedModel::pipeline_send_bytes`]); `None` keeps the
    /// size the microbatch carries.
    ///
    /// [`IterwiseUnifiedModel::pipeline_send_bytes`]: crate::arch::contract::IterwiseUnifiedModel::pipeline_send_bytes
    fn stage_send_bytes(&self, input: &crate::arch::contract::UnifiedArchInput) -> Option<u64>;
}
