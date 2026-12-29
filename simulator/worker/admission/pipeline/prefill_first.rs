//! An experiment, built only for tests: how much a third planner takes. A
//! microbatch carries prefill while any rank can run some, and decodes only
//! when none can. It waits, places and admits as [`PerRankQueues`] does.

use crate::worker::admission::PendingOrderPolicy;
use crate::worker::kv::{HandoffKv, SessionMigrationKv};
use crate::worker::shared::context::WorkerContext;
use common::Time;

use super::{Arrival, MicrobatchPlanner, PerRankQueues, PipelineLifecycle};

pub(crate) struct PrefillFirst<P: PendingOrderPolicy>(pub(crate) PerRankQueues<P>);

impl<P, K> MicrobatchPlanner<K> for PrefillFirst<P>
where
    P: PendingOrderPolicy,
    K: SessionMigrationKv + HandoffKv,
{
    fn accept(&mut self, kv_store: &K, arrival: Arrival) {
        self.0.accept(kv_store, arrival);
    }

    fn form(
        &mut self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &mut K,
        context: &WorkerContext,
        now: Time,
    ) {
        let queues = &mut self.0;
        queues.refresh(lifecycle, kv_store, now);
        let budget = queues.sizing.max_batch_tokens;
        for rank in 0..queues.num_ranks() {
            queues.schedule_prefill(lifecycle, kv_store, context, rank, budget, now);
        }
        if (0..queues.num_ranks()).any(|rank| kv_store.has_prefill_admit(rank)) {
            return;
        }
        for rank in 0..queues.num_ranks() {
            queues.sizing.schedule_decodes(lifecycle, kv_store, rank);
        }
    }

    fn queued(&self) -> usize {
        MicrobatchPlanner::<K>::queued(&self.0)
    }

    fn prefill_waiting(&self) -> bool {
        MicrobatchPlanner::<K>::prefill_waiting(&self.0)
    }
}
