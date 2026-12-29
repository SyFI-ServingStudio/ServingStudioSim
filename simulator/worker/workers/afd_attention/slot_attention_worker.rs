//! `SlotAttentionWorker<M>` — the attention side of an AFD deployment.
//!
//! The worker owns L6 message dispatch and the queue of waiting requests, and
//! admits every request that fits KV at each tick. `AttentionSlotPipeline` owns
//! the slots, their KV and the exchange with the FFN pool. A request completes
//! at the FFN pool's Terminal task: `Release` only drops this worker's KV.
//!
//! Reading order: type and construction → `IterWorker` message dispatch → message
//! handlers → tick → admission.

use common::{RequestId, Time, WorkerId};
use contract::AttnLayerwiseModel;
use crate::worker::admission::request_steps::{new_candidate, record_admission, LifecycleStages};
use crate::worker::admission::{EnqueueSequence, PendingOrderPolicy, SessionStartOrder};
use crate::worker::iter_worker::IterWorker;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{AttnWorkerEvent, AttnWorkerMsg, WorkerStatus};

use super::attention_slot_pipeline::AttentionSlotPipeline;

pub struct SlotAttentionWorker<M: AttnLayerwiseModel> {
    pub(super) context: WorkerContext,
    /// Requests waiting for KV, the earliest session first.
    pub(super) queue: SessionStartOrder,
    pub(super) enqueue_sequence: EnqueueSequence,
    pub(super) pipeline: AttentionSlotPipeline<M>,
}

impl<M: AttnLayerwiseModel> IterWorker for SlotAttentionWorker<M> {
    type Msg = AttnWorkerMsg;
    type Event = AttnWorkerEvent;

    fn id(&self) -> WorkerId {
        self.context.id
    }

    fn enqueue(&mut self, msg: Self::Msg) {
        match msg {
            AttnWorkerMsg::Admit { req } => self.on_msg_admit(req),
            AttnWorkerMsg::Release { req, at } => self.on_msg_release(req, at),
            AttnWorkerMsg::ReadyNotification {
                slot,
                layer,
                send_gid,
                bytes,
            } => self.on_msg_ready_notification(slot as usize, layer, send_gid, bytes),
            AttnWorkerMsg::SlotFlushed { slot, layer } => {
                self.on_msg_slot_flushed(slot as usize, layer)
            }
        }
    }

    fn tick(&mut self, now: Time, events: &mut Vec<Self::Event>) -> Option<Time> {
        self.tick_inner(now, events)
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus {
            queued_requests: self.queue.len() as u32,
            active_requests: self.pipeline.active_slot_count(),
        }
    }
}

impl<M: AttnLayerwiseModel> SlotAttentionWorker<M> {
    /// The KV this worker's admitted and queued requests grow to; the pool
    /// places a new request where it is least.
    pub fn estimated_peak_kv(&self) -> u64 {
        self.pipeline.estimated_peak_kv() + self.queue.queued_kv_tokens()
    }
}

impl<M: AttnLayerwiseModel> SlotAttentionWorker<M> {
    fn on_msg_admit(&mut self, request: RequestId) {
        debug_assert!(
            !self.queue.contains(request),
            "AFD admits a request once; {request:?} is already queued"
        );
        let candidate = new_candidate(
            &mut self.enqueue_sequence,
            self.pipeline.kv(),
            &self.context,
            request,
            LifecycleStages::AFD.pending,
        );
        self.queue.push(candidate);
    }

    fn on_msg_release(&mut self, request: RequestId, now: Time) {
        if !self.pipeline.release_slotted_request(request, now) {
            debug_assert!(
                !self.queue.contains(request),
                "a pending AFD request cannot complete before slot placement"
            );
        }
    }

    fn on_msg_ready_notification(
        &mut self,
        slot: usize,
        layer: u16,
        send_group_id: u16,
        bytes: u64,
    ) {
        self.pipeline
            .on_msg_ready_notification(slot, layer, send_group_id, bytes);
    }

    fn on_msg_slot_flushed(&mut self, slot: usize, layer: u16) {
        self.pipeline.on_msg_slot_flushed(slot, layer);
    }

    fn tick_inner(&mut self, now: Time, events: &mut Vec<AttnWorkerEvent>) -> Option<Time> {
        if self.queue.is_empty() && !self.pipeline.has_pending_slot_work() {
            return None;
        }

        self.admit_fitting(now);
        self.pipeline.drive_slots(&self.context, now, events);
        self.pipeline.next_wakeup(now)
    }

    /// Give each queued request that fits KV its whole footprint and a slot,
    /// in queue order, until one does not fit.
    fn admit_fitting(&mut self, now: Time) {
        while let Some(candidate) = self.queue.peek() {
            if candidate.remaining_output_tokens == 0 {
                self.queue.pop();
                continue;
            }
            let kv_store = self.pipeline.kv_mut();
            let resolved = kv_store.preview_prefill_context(
                0,
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            );
            let footprint = kv_store.footprint(
                candidate.request_id,
                resolved.post_prefill_context_tokens(),
                candidate.remaining_output_tokens,
            );
            if !kv_store.fits(0, &footprint) {
                break;
            }
            self.queue.pop();
            kv_store.reserve_prefill_context(candidate.request_id, 0, resolved, footprint, now);
            record_admission(
                &self.context,
                candidate,
                resolved,
                LifecycleStages::AFD,
                now,
            );
            self.pipeline.place_request(candidate.request_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use common::{PoolId, SharedRequests};
    use crate::test_helpers::{prefilled_store, shared_with, test_cluster, FakeAttn};
    use crate::worker::build_afd_attention_worker;
    use crate::worker::gpu_cluster::SharedGpuCluster;
    use crate::worker::types::WorkerConfig;

    fn worker_with_config(
        store: SharedRequests,
        cluster: SharedGpuCluster,
        config: WorkerConfig,
    ) -> SlotAttentionWorker<FakeAttn> {
        build_afd_attention_worker(
            WorkerId(0),
            Arc::new(FakeAttn { ms: 1.0, layers: 2 }),
            store,
            config,
            PoolId(0),
            "test-gpu",
            cluster,
            None,
            "attn",
        )
    }

    fn worker(store: SharedRequests, cluster: SharedGpuCluster) -> SlotAttentionWorker<FakeAttn> {
        worker_with_config(store, cluster, WorkerConfig::default())
    }

    fn register_sender(cluster: &SharedGpuCluster) -> u16 {
        let mut cluster = cluster.borrow_mut();
        cluster.allocate(99, 99, 1, "ffn-gpu", "ffn");
        cluster.register_comm_group(0, 1, "ffn", 99)
    }

    fn run_iteration(
        worker: &mut SlotAttentionWorker<FakeAttn>,
        slot: u8,
        sender_group_id: u16,
        events: &mut Vec<AttnWorkerEvent>,
    ) {
        for layer in 0u16..2 {
            worker.enqueue(AttnWorkerMsg::ReadyNotification {
                slot,
                layer,
                send_gid: sender_group_id,
                bytes: 64,
            });
            for step in 0..20 {
                worker.tick(Time::from_ms((layer as u64 * 20 + step) as f64), events);
            }
            worker.enqueue(AttnWorkerMsg::SlotFlushed { slot, layer });
            worker.tick(Time::from_ms((layer as u64 * 20 + 20) as f64), events);
        }
    }

    #[test]
    fn prefilled_request_enters_decode_on_iteration_open() {
        let store = prefilled_store(&[(0, 8, 4)]);
        let mut worker = worker(Rc::clone(&store), test_cluster());
        worker.enqueue(AttnWorkerMsg::Admit { req: RequestId(0) });
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        assert_eq!(worker.pipeline.current_kv(RequestId(0)), Some(8));
        assert_eq!(worker.pipeline.request_slot(RequestId(0)), Some(0));
    }

    #[test]
    fn fresh_request_commits_after_last_attention_layer() {
        let store = shared_with(&[(0, 8, 4)]);
        let cluster = test_cluster();
        let sender_group_id = register_sender(&cluster);
        let mut worker = worker(Rc::clone(&store), Rc::clone(&cluster));
        worker.enqueue(AttnWorkerMsg::Admit { req: RequestId(0) });
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        assert_eq!(worker.pipeline.current_kv(RequestId(0)), None);
        let slot = worker.pipeline.request_slot(RequestId(0)).unwrap() as u8;

        run_iteration(&mut worker, slot, sender_group_id, &mut events);
        assert_eq!(worker.pipeline.current_kv(RequestId(0)), Some(8));
    }

    #[test]
    fn kv_full_head_stays_queued_until_release() {
        let store = prefilled_store(&[(0, 8, 4), (1, 8, 4)]);
        let config = WorkerConfig {
            attn_kv_bytes: 15,
            ..WorkerConfig::default()
        };
        let mut worker = worker_with_config(Rc::clone(&store), test_cluster(), config);
        worker.enqueue(AttnWorkerMsg::Admit { req: RequestId(0) });
        worker.enqueue(AttnWorkerMsg::Admit { req: RequestId(1) });
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        assert_eq!(worker.status().queued_requests, 1);
        assert_eq!(worker.pipeline.current_kv(RequestId(1)), None);

        worker.enqueue(AttnWorkerMsg::Release {
            req: RequestId(0),
            at: Time::from_ms(1.0),
        });
        worker.tick(Time::from_ms(1.0), &mut events);
        assert_eq!(worker.status().queued_requests, 0);
        assert_eq!(worker.pipeline.current_kv(RequestId(1)), Some(8));
    }

    #[test]
    fn least_kv_placement_spreads_equal_requests() {
        let store = prefilled_store(&[(0, 8, 4), (1, 8, 4)]);
        let mut worker = worker(Rc::clone(&store), test_cluster());
        for request in 0..2 {
            worker.enqueue(AttnWorkerMsg::Admit {
                req: RequestId(request),
            });
        }
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        assert_ne!(
            worker.pipeline.request_slot(RequestId(0)),
            worker.pipeline.request_slot(RequestId(1))
        );
    }

    #[test]
    fn release_drops_resident_kv_and_slot_membership() {
        let store = prefilled_store(&[(0, 8, 2)]);
        let mut worker = worker(Rc::clone(&store), test_cluster());
        worker.enqueue(AttnWorkerMsg::Admit { req: RequestId(0) });
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.enqueue(AttnWorkerMsg::Release {
            req: RequestId(0),
            at: Time::from_ms(1.0),
        });
        assert_eq!(worker.pipeline.current_kv(RequestId(0)), None);
        assert_eq!(worker.pipeline.request_slot(RequestId(0)), None);
        assert_eq!(worker.status().active_requests, 0);
    }
}
