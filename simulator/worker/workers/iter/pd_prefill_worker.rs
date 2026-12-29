//! `PdPrefillWorker`: computes prompts whole and holds each one's KV until a
//! decode worker has pulled it.
//!
//! The whole flow is here, one iteration at a time: settle the prompt that
//! ended, start the next, run it. One prompt runs per iteration, and none of
//! the outputs after the first.

use common::{PdStage, SessionInput, Time, WorkerId};
use contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::worker::admission::request_steps::{
    new_candidate, record_admission, record_chunk, LifecycleStages,
};
use crate::worker::admission::{AdmissionCandidate, EnqueueSequence, PendingOrder, PendingOrderPolicy};
use crate::worker::execution::{IterModelExecution, UnifiedIterExecution};
use crate::worker::iter_worker::IterWorker;
use crate::worker::kv::KvCacheStore;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{IterBatchPlan, PdPrefillEvent, PdPrefillMsg, WorkerStatus};

const STAGES: LifecycleStages = LifecycleStages::PD;
/// The worker's only KV partition.
const PARTITION: u16 = 0;

pub struct PdPrefillWorker<M: IterwiseUnifiedModel> {
    pub(super) context: WorkerContext,
    pub(super) kv_store: KvCacheStore,
    pub(super) execution: UnifiedIterExecution<M>,
    pub(super) queue: PendingOrder,
    pub(super) enqueue_sequence: EnqueueSequence,
    /// The comm group decode workers pull from.
    pub(super) send_group_id: u16,
    pub(super) batch_plan: IterBatchPlan,
    pub(super) input: UnifiedArchInput,
    pub(super) iterations: u64,
    /// When the batch on the GPU ends.
    pub(super) compute_end: Option<Time>,
}

impl<M: IterwiseUnifiedModel> PdPrefillWorker<M> {
    /// Start the head of the queue if its context fits; `false`: nothing runs.
    fn form_batch(&mut self, now: Time) -> bool {
        self.batch_plan.reset_decode_participation(1, false);
        let Some(candidate) = self.queue.peek() else {
            return false;
        };
        let resolved = self.kv_store.preview_prefill_context(
            PARTITION,
            candidate.fresh_prompt_tokens,
            candidate.session_input,
        );
        let footprint = self.kv_store.footprint(
            candidate.request_id,
            resolved.post_prefill_context_tokens(),
            candidate.remaining_output_tokens,
        );
        if !self.kv_store.fits(PARTITION, &footprint) {
            return false;
        }
        self.queue.pop(&mut ());
        self.kv_store.reserve_prefill_context(
            candidate.request_id,
            PARTITION,
            resolved,
            footprint,
            now,
        );
        record_admission(&self.context, candidate, resolved, STAGES, now);
        self.kv_store.drain_ready();
        self.iterations += 1;
        true
    }

    /// Run the batch just formed; returns when it ends.
    fn run_batch(&mut self, now: Time) -> Time {
        self.execution.build_iteration_input(
            &self.kv_store,
            &self.context.requests,
            &self.batch_plan,
            &mut self.input,
        );
        now + self
            .execution
            .evaluate_iteration(&self.input, self.iterations, now)
    }

    /// The prompt ended: emit its first token and hold its KV for the decode,
    /// or release it when that token was its last.
    fn settle(&mut self, events: &mut Vec<PdPrefillEvent>, now: Time) {
        let worker = self.context.id;
        let prefilled: Vec<_> = self.kv_store.prefill_admits(PARTITION).collect();
        self.kv_store.clear_prefill_admits(PARTITION);
        for req in prefilled {
            let complete = {
                let record = &mut self.context.requests.borrow_mut()[req];
                record_chunk(record, self.kv_store.prefill_tokens_to_compute(req), false);
                record.record_first_token(now, self.context.log_tokens());
                let complete = record.is_complete();
                let stage = if complete {
                    PdStage::Done
                } else {
                    PdStage::PrefillDoneAwaitPull
                };
                self.context.stamp_stage(record, now, stage as u16);
                complete
            };
            if complete {
                self.kv_store.release_retaining_prefix(req, PARTITION, now);
                events.push(PdPrefillEvent::RequestComplete { worker, req });
            } else {
                let kv_tokens = self.kv_store.post_prefill_context_tokens(req);
                self.kv_store.hold(PARTITION, req, kv_tokens);
                events.push(PdPrefillEvent::PrefillDone {
                    worker,
                    req,
                    send_gid: self.send_group_id,
                    kv_tokens,
                });
            }
        }
        self.kv_store.sample_submit(PARTITION, now);
    }
}

impl<M: IterwiseUnifiedModel> IterWorker for PdPrefillWorker<M> {
    type Msg = PdPrefillMsg;
    type Event = PdPrefillEvent;

    fn id(&self) -> WorkerId {
        self.context.id
    }

    fn enqueue(&mut self, msg: PdPrefillMsg) {
        match msg {
            PdPrefillMsg::Request(request) => {
                let candidate = new_candidate(
                    &mut self.enqueue_sequence,
                    &self.kv_store,
                    &self.context,
                    request,
                    STAGES.pending,
                );
                // The outputs are the decode worker's.
                let candidate = AdmissionCandidate {
                    remaining_output_tokens: 0,
                    ..candidate
                };
                self.queue.push(candidate, &mut ());
            }
            PdPrefillMsg::ReleaseKv { req, at } => self.kv_store.complete_handoff(req, at),
        }
    }

    fn tick(&mut self, now: Time, events: &mut Vec<PdPrefillEvent>) -> Option<Time> {
        if let Some(end) = self.compute_end {
            if now < end {
                return Some(end);
            }
            self.compute_end = None;
            self.settle(events, now);
        }
        if self.form_batch(now) {
            self.compute_end = Some(self.run_batch(now));
            return self.compute_end;
        }
        let status = self.status();
        (status.active_requests > 0 || status.queued_requests > 0).then_some(now)
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus {
            queued_requests: self.queue.len() as u32,
            active_requests: self.kv_store.status_active(PARTITION),
        }
    }

    fn retained_prefix_tokens(&self, session_input: SessionInput) -> u32 {
        self.kv_store.retained_prefix_tokens(session_input)
    }
}
