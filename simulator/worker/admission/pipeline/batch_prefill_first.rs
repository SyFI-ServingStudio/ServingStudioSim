//! An experiment, built only for tests: another order of the same steps, over
//! either kind of queue. A microbatch carries prefill while any rank can run
//! some, and decodes only when none can. The choice is for the whole
//! microbatch, not for each rank as the single-worker `prefill_first` makes it.

use crate::worker::admission::PendingOrderPolicy;
use crate::worker::kv::{IterWorkerKv, SessionMigrationKv, TieredPrefixKv};
use crate::worker::shared::advance_scope::PartitionId;
use crate::worker::shared::context::WorkerContext;
use common::Time;

use super::{Arrival, MicrobatchPlanner, PerRankQueues, PipelineLifecycle, SharedQueue};

pub(crate) struct BatchPrefillFirst<Q>(pub(crate) Q);

fn any_prefill<K: IterWorkerKv>(kv_store: &K) -> bool {
    (0..kv_store.num_partitions() as PartitionId).any(|rank| kv_store.has_prefill_admit(rank))
}

impl<P, K> MicrobatchPlanner<K> for BatchPrefillFirst<PerRankQueues<P>>
where
    P: PendingOrderPolicy,
    K: TieredPrefixKv,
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
        let whole = vec![queues.sizing.max_batch_tokens; kv_store.num_partitions()];
        queues.schedule_prefill(lifecycle, kv_store, context, &whole, now);
        if !any_prefill(kv_store) {
            queues.sizing.schedule_decodes(lifecycle, kv_store);
        }
    }

    fn queued(&self) -> usize {
        MicrobatchPlanner::<K>::queued(&self.0)
    }

    fn prefill_waiting(&self) -> bool {
        MicrobatchPlanner::<K>::prefill_waiting(&self.0)
    }
}

impl<P, K> MicrobatchPlanner<K> for BatchPrefillFirst<SharedQueue<P>>
where
    P: PendingOrderPolicy,
    K: SessionMigrationKv,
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
        let queue = &mut self.0;
        queue.refresh(kv_store, now);
        let whole = vec![queue.sizing.max_batch_tokens; kv_store.num_partitions()];
        queue.schedule_prefill(lifecycle, kv_store, context, &whole, now);
        if !any_prefill(kv_store) {
            queue.sizing.schedule_decodes(lifecycle, kv_store);
        }
    }

    fn queued(&self) -> usize {
        MicrobatchPlanner::<K>::queued(&self.0)
    }

    fn prefill_waiting(&self) -> bool {
        MicrobatchPlanner::<K>::prefill_waiting(&self.0)
    }
}
