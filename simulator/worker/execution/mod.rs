//! Model input construction and cost-evaluation axis.

use crate::worker::kv::KvCacheStore;
use common::{SharedRequests, Time};
use crate::worker::types::IterBatchPlan;

mod attention_layer_execution;
mod dsa_cp_split;
mod ffn_task_execution;
mod speculative_iter_execution;
mod unified_iter_execution;

pub use attention_layer_execution::AttentionLayerExecution;
pub use ffn_task_execution::FfnTaskExecution;
pub use speculative_iter_execution::SpeculativeIterExecution;
pub use unified_iter_execution::UnifiedIterExecution;

pub trait IterModelExecution {
    type Input: Default;

    fn build_iteration_input(
        &self,
        kv_store: &KvCacheStore,
        requests: &SharedRequests,
        batch_plan: &IterBatchPlan,
        out: &mut Self::Input,
    );
    fn evaluate_iteration(&mut self, input: &Self::Input, iteration: u64, now: Time) -> Time;
}
