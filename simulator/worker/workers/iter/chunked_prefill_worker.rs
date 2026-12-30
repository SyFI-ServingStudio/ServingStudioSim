//! `ChunkedPrefillWorker`: serves requests from their first token to their
//! last, prefilling long prompts in chunks.
//!
//! The whole flow is here, one iteration at a time: settle the batch that
//! ended, form the next, run it. A worker of its own rather than a
//! configuration of a shared one; it calls the same functions and the same KV
//! store as the others, so what it shares is arithmetic and not order.
//!
//! Each attention DP rank is one engine with its own queue, started prompts
//! and prefill budget. A request keeps the rank it was placed on. Once a
//! prompt starts it leaves the queue and stays in its rank's started list, in
//! start order, until its last chunk.
//!
//! Decode and prefill share an iteration under `Mix`: running decodes take
//! their rows first, and under bounded-future admission a step that had to
//! retract admits nothing (vLLM). Under `SeparatePrefillPriority` a rank with
//! a chunk to run runs no decode, and decode room is checked only on
//! iterations without prefill (SGLang with `enable_mixed_chunk` off).
//!
//! With `external_decode` a request completes at its first token and its
//! decode elsewhere hands the context back (`external_decode.rs`). With back
//! batching a finished prompt emits its first token when its back pass has
//! run (`back_batching.rs`). Neither is vLLM.

use common::{IdMap, RequestId, SessionInput, Time, WorkerId};
use contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::worker::admission::back_batching::BackBatching;
use crate::worker::admission::bounded_future::{footprint_if_fits, BoundedFuture};
use crate::worker::admission::external_decode::ExternalDecode;
use crate::worker::admission::fresh_reads::{FreshReads, FreshSource, HeadPass};
use crate::worker::admission::handoffs::{Handoff, Handoffs};
use crate::worker::admission::placement::SessionPlacement;
use crate::worker::admission::request_steps::{
    finish_prefill, make_decode_room, starts_left, prefill_budgets, queue_new_request,
    record_admission, record_chunk, refresh_queue, LifecycleStages, RankPrompts,
};
use crate::worker::admission::started_order::{Admitted, FillPrefillBudget, FreshGate};
use crate::worker::admission::{
    advance_one_token, AdmissionCandidate, BudgetTally, ChunkEndAlignment, EnqueueSequence,
    MicrobatchBudget, Deadline, PendingOrder, PendingOrderPolicy, Queued, StartedOrder,
};
use crate::worker::config::BatchPolicy;
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::iter_worker::IterWorker;
use crate::worker::kv::KvCacheStore;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{
    IterBatchPlan, PdDecodeEvent, PdDecodeMsg, WorkerEventCommon, WorkerMsgCommon, WorkerStatus,
};

/// Every prompt that waits or still prefills, and what decides its next chunk.
pub(super) struct Prompts {
    pub(super) ranks: Vec<RankPrompts>,
    pub(super) started_order: StartedOrder,
    /// Requests out of their queue for a host-tier read.
    pub(super) reads: FreshReads,
    /// Admission by estimate with retraction; `None` reserves each request's
    /// whole footprint.
    pub(super) bounded: Option<BoundedFuture>,
    pub(super) budget: MicrobatchBudget,
    pub(super) max_batch_tokens: u32,
    /// Where chunks may end, when the engine can only checkpoint recurrent
    /// state on block boundaries.
    pub(super) chunk_end_alignment: Option<ChunkEndAlignment>,
    /// Rows every running decode adds to an iteration that prefills.
    pub(super) decode_rows: u32,
    /// The most requests one rank runs at once
    /// (`WorkerConfig::max_num_seqs`).
    pub(super) max_running_requests: Option<u32>,
    pub(super) stages: LifecycleStages,
    /// The admitted requests still prefilling, and whether each reprocesses a
    /// retracted one.
    pub(super) prefilling: IdMap<RequestId, bool>,
}

pub struct ChunkedPrefillWorker<M: IterwiseUnifiedModel> {
    pub(super) context: WorkerContext,
    pub(super) kv_store: KvCacheStore,
    pub(super) execution: UnifiedIterExecution<M>,
    pub(super) prompts: Prompts,
    pub(super) placement: SessionPlacement,
    pub(super) enqueue_sequence: EnqueueSequence,
    pub(super) batch_policy: BatchPolicy,
    pub(super) prefill_schedule: super::prefill_schedule::PrefillSchedule,
    /// Per-minute share of full-cap budgets, kept when the budget varies.
    pub(super) tally: Option<BudgetTally>,
    pub(super) external_decode: Option<ExternalDecode>,
    pub(super) back: Option<BackBatching>,
    pub(super) batch_plan: IterBatchPlan,
    pub(super) input: UnifiedArchInput,
    pub(super) iterations: u64,
    /// When the batch on the GPU ends.
    pub(super) compute_end: Option<Time>,
}

impl<M: IterwiseUnifiedModel> ChunkedPrefillWorker<M> {
    /// Place a new request on a rank and let it wait there.
    /// `waiting_elsewhere`: a rank's requests that wait outside its queue.
    fn accept(&mut self, request: RequestId, waiting_elsewhere: impl Fn(usize) -> u32) {
        if let Some(external_decode) = &mut self.external_decode {
            let record = &mut self.context.requests.borrow_mut()[request];
            external_decode.accept(request, &mut record.request.definition);
        }
        queue_new_request(
            &mut self.placement,
            &mut self.prompts.ranks,
            &mut self.enqueue_sequence,
            &self.kv_store,
            &self.context,
            request,
            self.prompts.stages,
            waiting_elsewhere,
        );
    }

    /// Choose what the next iteration computes; `false`: nothing can run.
    pub(super) fn form_batch(&mut self, now: Time) -> bool {
        let ranks = self.kv_store.num_partitions();
        self.prompts.refresh(&mut self.kv_store, now);
        self.batch_plan.reset_decode_participation(ranks, true);

        let mixes = self.batch_policy == BatchPolicy::Mix;
        let retracted = mixes && self.has_decode() && self.make_decode_room(now);
        let mut has_decode = self.has_decode();
        let budgets = prefill_budgets(
            &self.kv_store,
            &self.prompts.ranks,
            self.prompts.budget,
            self.prompts.max_batch_tokens,
            self.prompts.decode_rows,
            self.tally.as_mut(),
            now,
        );
        for (rank, budget) in budgets.into_iter().enumerate() {
            let rank = rank as u16;
            if self
                .prefill_schedule
                .defer(self.iterations, rank, &self.kv_store, has_decode)
            {
                let can_admit =
                    self.prompts
                        .can_try_fresh(&self.kv_store, rank, !retracted, budget);
                self.prompts.reads.start_reads_only(
                    rank,
                    &mut self.prompts.ranks[usize::from(rank)].queue,
                    &mut self.kv_store,
                    can_admit,
                    now,
                );
                continue;
            }
            self.prompts.fill_prefill(
                self.prompts.started_order,
                &mut self.kv_store,
                &self.context,
                rank,
                &mut !retracted,
                budget,
                now,
            );
            // Retraction puts a request back without trying fresh admission.
            if !retracted {
                self.prefill_schedule
                    .after_fill(rank, &self.prompts.ranks[usize::from(rank)]);
            }
        }

        let mut has_prefill = false;
        for rank in 0..ranks as u16 {
            if self.kv_store.has_prefill_admit(rank) {
                has_prefill = true;
                self.prompts.ranks[usize::from(rank)].note_prefill(&self.kv_store, rank);
                self.batch_plan.set_partition_runs_decode(rank, mixes);
            }
        }
        if !mixes && !has_prefill && has_decode {
            self.make_decode_room(now);
            has_decode = self.has_decode();
        }

        let mut runs = has_decode || has_prefill;
        let prompts_wait = self.prompts.wait();
        if !runs && !prompts_wait {
            if let Some(bounded) = &mut self.prompts.bounded {
                bounded.reset();
            }
        }
        if let Some(back) = &mut self.back {
            runs = back.plan(&self.kv_store, &mut self.batch_plan, runs, prompts_wait);
        }
        if runs {
            self.prefill_schedule.after_batch(has_prefill);
            self.iterations += 1;
        }
        runs
    }

    /// Retract decodes until the next decode step fits, each going back to its
    /// rank's queue. `false`: nothing retracted.
    fn make_decode_room(&mut self, now: Time) -> bool {
        make_decode_room(
            self.prompts.bounded.as_mut(),
            &mut self.prompts.ranks,
            &mut self.enqueue_sequence,
            &mut self.kv_store,
            &self.context,
            1,
            self.prompts.stages,
            now,
        )
    }

    /// Run the batch just formed; returns when it ends.
    fn run_batch(&mut self, now: Time) -> Time {
        self.execution
            .build_input(&self.kv_store, &self.batch_plan, &mut self.input);
        now + self
            .execution
            .evaluate_iteration(&self.input, self.iterations, now)
    }

    /// The batch ended: emit its tokens, then release what finished.
    pub(super) fn settle(&mut self, events: &mut Vec<WorkerEventCommon>, now: Time) {
        for rank in 0..self.kv_store.num_partitions() as u16 {
            for request in self.settle_rank(rank, now) {
                match &mut self.external_decode {
                    Some(external_decode) => {
                        external_decode.release(&mut self.kv_store, request, rank, now)
                    }
                    None => self.kv_store.release_retaining_prefix(request, rank, now),
                }
                events.push(WorkerEventCommon::RequestComplete {
                    worker: self.context.id,
                    req: request,
                });
            }
            self.kv_store.sample_submit(rank, now);
            if let Some(external_decode) = &mut self.external_decode {
                external_decode.hand_back(&mut self.kv_store, rank, now);
            }
        }
        if self.prefill_schedule.wave_ended(|| self.status()) {
            self.prefill_schedule.start_wave(self.iterations);
        }
    }

    /// Emit `rank`'s tokens of the batch that ended. Returns the requests that
    /// finished, whose KV the caller releases.
    fn settle_rank(&mut self, rank: u16, now: Time) -> Vec<RequestId> {
        let stages = self.prompts.stages;
        let mut finished = Vec::new();
        if self.batch_plan.partition_runs_decode(rank) {
            advance_one_token(
                &mut self.kv_store,
                rank,
                &self.context,
                &mut finished,
                stages.done,
                now,
            );
        }
        for (request, reprocessed) in self.settle_chunks(rank) {
            let complete = finish_prefill(
                &mut self.kv_store,
                &self.context,
                request,
                rank,
                reprocessed,
                stages,
                now,
            );
            if complete {
                finished.push(request);
            }
        }
        if let Some(bounded) = &mut self.prompts.bounded {
            for &request in &finished {
                bounded.leave(request);
            }
        }
        finished
    }

    /// Account `rank`'s chunks. Returns the prompts that emit their first
    /// token now, with whether each was reprocessed: those whose last chunk
    /// ran, or, with back batching, whose back pass did.
    fn settle_chunks(&mut self, rank: u16) -> Vec<(RequestId, bool)> {
        let mut done = match &mut self.back {
            Some(back) => back.take_flushed(rank),
            None => Vec::new(),
        };
        let chunks: Vec<RequestId> = self.kv_store.prefill_admits(rank).collect();
        for request in chunks {
            let reprocessed = self.prompts.prefilling[&request];
            let tokens = self
                .kv_store
                .resolved_prefill_context(request)
                .active_chunk()
                .1;
            self.kv_store.complete_prefill_chunk(request);
            record_chunk(
                &mut self.context.requests.borrow_mut()[request],
                tokens,
                reprocessed,
            );
            let left = self.kv_store.resolved_prefill_context(request);
            if left.remaining_prefill_tokens() > 0 {
                continue;
            }
            self.prompts.prefilling.remove(&request);
            let waits = self
                .back
                .as_mut()
                .is_some_and(|back| back.defers(request, rank, reprocessed));
            if !waits {
                done.push((request, reprocessed));
            }
        }
        self.kv_store.clear_prefill_admits(rank);
        done
    }

    /// When to look again after nothing could run.
    fn idle_until(&self, status: WorkerStatus, now: Time) -> Option<Time> {
        // A request whose host-tier read runs can do nothing before it lands.
        if status.active_requests > 0
            || status.queued_requests > self.prompts.reads.reading() as u32
        {
            Some(now)
        } else {
            self.kv_store.next_tier_landing()
        }
    }

    /// `waiting_elsewhere`: requests that wait outside the queues.
    fn status_with(&self, waiting_elsewhere: u32) -> WorkerStatus {
        let queued: usize = self.prompts.ranks.iter().map(|p| p.queue.len()).sum();
        WorkerStatus {
            queued_requests: (queued + self.prompts.reads.len()) as u32 + waiting_elsewhere,
            active_requests: (0..self.kv_store.num_partitions() as u16)
                .map(|rank| self.kv_store.status_active(rank))
                .sum(),
        }
    }

    fn has_decode(&self) -> bool {
        (0..self.kv_store.num_partitions() as u16).any(|rank| self.kv_store.has_live_decode(rank))
    }
}

impl<M: IterwiseUnifiedModel> IterWorker for ChunkedPrefillWorker<M> {
    type Msg = WorkerMsgCommon;
    type Event = WorkerEventCommon;

    fn id(&self) -> WorkerId {
        self.context.id
    }

    fn enqueue(&mut self, WorkerMsgCommon::Request(request): WorkerMsgCommon) {
        self.accept(request, |_| 0);
    }

    fn tick(&mut self, now: Time, events: &mut Vec<WorkerEventCommon>) -> Option<Time> {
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
        self.idle_until(self.status(), now)
    }

    fn status(&self) -> WorkerStatus {
        self.status_with(0)
    }

    fn retained_prefix_tokens(&self, session_input: SessionInput) -> u32 {
        self.kv_store.retained_prefix_tokens(session_input)
    }
}

impl Prompts {
    /// Both direct reads and fresh admission need room for a new request.
    fn can_try_fresh(&self, kv_store: &KvCacheStore, rank: u16, admits: bool, budget: u32) -> bool {
        admits && budget > 0 && starts_left(self.max_running_requests, kv_store, rank) > 0
    }

    /// Take in the reads landed by `now` and bring every queue up to it.
    fn refresh(&mut self, kv_store: &mut KvCacheStore, now: Time) {
        self.reads.land(kv_store, now);
        for (rank, prompts) in self.ranks.iter_mut().enumerate() {
            refresh_queue(&mut prompts.queue, kv_store, rank as u16, now);
        }
    }

    /// Whether a prompt is queued or has chunks left to schedule.
    fn wait(&self) -> bool {
        self.ranks.iter().any(|prompts| !prompts.is_empty())
    }
}

/// What the started-against-queued orders (`started_order.rs`) call. `Step`:
/// whether this iteration admits queued prompts at all.
impl FillPrefillBudget for Prompts {
    type Step = bool;

    fn queue(&self, rank: u16) -> &Deadline<PendingOrder> {
        &self.ranks[usize::from(rank)].queue
    }

    fn started_prefills_mut(&mut self, rank: u16) -> &mut Vec<AdmissionCandidate> {
        &mut self.ranks[usize::from(rank)].started
    }

    /// Admit queued prompts, best first, until one does not fit.
    fn admit_fresh_prompts(
        &mut self,
        kv_store: &mut KvCacheStore,
        context: &WorkerContext,
        rank: u16,
        admits: &mut bool,
        budget: u32,
        now: Time,
        gate: FreshGate,
    ) -> Admitted {
        if kv_store.stages_tier_reads() && gate.queues.takes_pending() {
            let queue = &mut self.ranks[usize::from(rank)].queue;
            self.reads.start_staged_reads(rank, queue, kv_store, now);
        }
        let mut pass = HeadPass::new(gate.queues);
        let mut finished = 0;
        let mut left = budget;
        while self.can_try_fresh(kv_store, rank, *admits, left) {
            let RankPrompts { queue, started } = &mut self.ranks[usize::from(rank)];
            let Some((source, candidate)) = self
                .reads
                .next_admissible(rank, queue, kv_store, &mut pass, now)
            else {
                break;
            };
            let resolved = kv_store.preview_prefill_context(
                rank,
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            );
            let remaining = resolved.remaining_prefill_tokens();
            let head_rank = source.rank_in(queue);
            let pending = source == FreshSource::Queued(Queued::Pending);
            let chunk = gate.first_chunk(pending, remaining, head_rank, finished, || {
                self.budget.chunk_tokens(
                    resolved,
                    left,
                    self.chunk_end_alignment,
                    self.max_batch_tokens,
                )
            });
            let Some(tokens) = chunk else {
                break;
            };
            let footprint = footprint_if_fits(
                self.bounded.as_ref(),
                kv_store,
                rank,
                candidate,
                resolved.post_prefill_context_tokens(),
                self.decode_rows,
            );
            let Some(footprint) = footprint else {
                break;
            };

            self.reads.take(rank, queue, source, candidate);
            if let Some(bounded) = &mut self.bounded {
                bounded.enter(candidate.request_id);
            }
            kv_store.reserve_chunked_prefill_context(
                candidate.request_id,
                rank,
                resolved,
                footprint,
                now,
            );
            record_admission(context, candidate, resolved, self.stages, now);
            let before = self
                .prefilling
                .insert(candidate.request_id, candidate.retracted);
            assert!(before.is_none(), "a request prefills once at a time");
            kv_store.schedule_prefill_chunk(candidate.request_id, rank, tokens);
            left -= tokens;
            if tokens < remaining {
                started.push(candidate);
            } else {
                finished += 1;
            }
        }
        pass.end(&mut self.ranks[usize::from(rank)].queue);
        Admitted {
            taken: budget - left,
            finished,
        }
    }

    fn schedule_started_chunk(
        &mut self,
        kv_store: &mut KvCacheStore,
        rank: u16,
        candidate: AdmissionCandidate,
        budget: u32,
    ) -> (u32, u32) {
        let tokens = self.budget.chunk_tokens(
            kv_store.resolved_prefill_context(candidate.request_id),
            budget,
            self.chunk_end_alignment,
            self.max_batch_tokens,
        );
        if tokens > 0 {
            kv_store.schedule_prefill_chunk(candidate.request_id, rank, tokens);
        }
        (tokens, tokens)
    }
}

/// A PD decode instance of the same engine: a prefill instance hands it
/// requests with their KV ([`Handoffs`]), each placed on a rank as a new
/// request is, pulled into that rank and entered into decode. A request sent
/// here directly, or retracted from decode, prefills here.
pub struct PdDecodeWorker<M: IterwiseUnifiedModel> {
    pub(super) engine: ChunkedPrefillWorker<M>,
    pub(super) handoffs: Handoffs,
}

impl<M: IterwiseUnifiedModel> PdDecodeWorker<M> {
    fn accept_handoff(&mut self, handoff: Handoff) {
        self.handoffs.accept(
            handoff,
            &mut self.engine.placement,
            &self.engine.prompts.ranks,
            &self.engine.kv_store,
            &self.engine.context,
        );
    }

    /// The batch ended: emit its tokens, then release what finished.
    fn settle(&mut self, events: &mut Vec<PdDecodeEvent>, now: Time) {
        for rank in 0..self.engine.kv_store.num_partitions() as u16 {
            for request in self.engine.settle_rank(rank, now) {
                self.handoffs.release(
                    &mut self.engine.kv_store,
                    &self.engine.context,
                    request,
                    rank,
                    events,
                    now,
                );
                events.push(PdDecodeEvent::RequestComplete {
                    worker: self.engine.context.id,
                    req: request,
                });
            }
            self.engine.kv_store.sample_submit(rank, now);
        }

        if self.engine.prefill_schedule.wave_ended(|| self.status()) {
            self.engine
                .prefill_schedule
                .start_wave(self.engine.iterations);
        }
    }
}

impl<M: IterwiseUnifiedModel> IterWorker for PdDecodeWorker<M> {
    type Msg = PdDecodeMsg;
    type Event = PdDecodeEvent;

    fn id(&self) -> WorkerId {
        self.engine.context.id
    }

    fn enqueue(&mut self, msg: PdDecodeMsg) {
        match msg {
            PdDecodeMsg::Request(request) => {
                let handoffs = &self.handoffs;
                self.engine
                    .accept(request, |rank| handoffs.waiting_on(rank));
            }
            PdDecodeMsg::Handoff {
                req,
                source,
                tokens,
                prefill_worker,
            } => self.accept_handoff(Handoff::at_prefill_end(req, source, tokens, prefill_worker)),
            PdDecodeMsg::EarlyHandoff {
                req,
                source,
                tokens,
                prefill_worker,
                reservable,
            } => self.accept_handoff(Handoff::early(
                req,
                source,
                tokens,
                prefill_worker,
                reservable,
            )),
            // The prefill holds the context again: free the one kept for it.
            PdDecodeMsg::WritebackLanded { req, at } => self.engine.kv_store.drop_handoff(req, at),
        }
    }

    fn tick(&mut self, now: Time, events: &mut Vec<PdDecodeEvent>) -> Option<Time> {
        if let Some(end) = self.engine.compute_end {
            if now < end {
                return Some(end);
            }
            self.engine.compute_end = None;
            self.settle(events, now);
        }
        self.handoffs.advance_into_decode(
            &mut self.engine.kv_store,
            &self.engine.context,
            self.engine.prompts.bounded.as_mut(),
            events,
            now,
        );
        if self.engine.form_batch(now) {
            self.engine.compute_end = Some(self.engine.run_batch(now));
            return self.engine.compute_end;
        }
        self.engine.idle_until(self.status(), now)
    }

    fn status(&self) -> WorkerStatus {
        self.engine.status_with(self.handoffs.waiting())
    }

    fn retained_prefix_tokens(&self, session_input: SessionInput) -> u32 {
        self.engine.kv_store.retained_prefix_tokens(session_input)
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use common::{PoolId, SessionInput, SharedRequests, UnifiedStage};
    use crate::test_helpers::{shared_with, test_cluster, FakeModel};
    use crate::worker::admission::{
        ForceSchedule, HitsFirst, LoadBudget, MicrobatchBudget, PendingOrderKind, ReadWait,
        ReadWaitPolicy, StartedOrder,
    };
    use crate::worker::config::{BoundedFutureKvAdmissionConfig, DpPlacement};
    use crate::worker::kv::PrefixCacheConfig;
    use crate::worker::types::{WorkerConfig, WorkerEventCommon, WorkerMsgCommon};
    use crate::worker::workers::iter::build_chunked_prefill_worker;
    use crate::worker::{BatchPolicy, DecodeRetractionPolicy, KvAdmissionConfig};

    #[test]
    fn the_workers_running_cap_bounds_what_starts() {
        let rows = [(0, 20, 3), (1, 20, 3), (2, 20, 3), (3, 20, 1)];
        let store = shared_with(&rows);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_num_seqs: Some(2),
                max_batch_tokens: Some(48),
                ..WorkerConfig::default()
            },
        );
        for (id, ..) in rows {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        let mut most = 0;
        for tick in 0..60 {
            worker.tick(Time::from_ms(f64::from(tick)), &mut Vec::new());
            most = most.max(worker.kv_store.status_active(0));
        }
        assert_eq!(most, 2);
        let store = store.borrow();
        assert!(rows
            .iter()
            .all(|&(id, ..)| store[RequestId(id)].lifecycle.completed));
    }

    #[test]
    fn chunked_prefill_exposes_two_real_8192_token_iterations() {
        let store = shared_with(&[(0, 16_384, 2)]);
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(8_192),
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));

        assert!(worker.form_batch(Time::ZERO));
        let mut first_input = Default::default();
        worker
            .execution
            .build_input(&worker.kv_store, &worker.batch_plan, &mut first_input);
        assert_eq!(first_input.groups[0].prefill_chunk_pairs, [(0, 8_192)]);
        worker.settle(&mut Vec::new(), Time::from_ms(1.0));
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            8_192
        );
        assert!(store.borrow()[RequestId(0)]
            .telemetry
            .first_output_time
            .is_none());

        assert!(worker.form_batch(Time::from_ms(1.0)));
        let mut second_input = Default::default();
        worker
            .execution
            .build_input(&worker.kv_store, &worker.batch_plan, &mut second_input);
        assert_eq!(second_input.groups[0].prefill_chunk_pairs, [(8_192, 8_192)]);
        worker.settle(&mut Vec::new(), Time::from_ms(2.0));
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            16_384
        );
        assert!(store.borrow()[RequestId(0)]
            .telemetry
            .first_output_time
            .is_some());
    }

    fn chunked_worker_with(
        store: SharedRequests,
        model: FakeModel,
        config: WorkerConfig,
    ) -> ChunkedPrefillWorker<FakeModel> {
        build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(model),
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    /// Form one iteration at `now`, then complete it 1 ms later.
    fn run_iteration(worker: &mut ChunkedPrefillWorker<FakeModel>, now: Time) {
        assert!(worker.form_batch(now));
        worker.settle(&mut Vec::new(), now + Time::from_ms(1.0));
    }

    // ---- prefill schedule interval (vLLM --prefill-schedule-interval) ------

    fn interval_worker(
        store: SharedRequests,
        max_batch_tokens: u32,
    ) -> ChunkedPrefillWorker<FakeModel> {
        chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(max_batch_tokens),
                prefill_schedule_interval: 4,
                ..WorkerConfig::default()
            },
        )
    }

    fn dp_interval_step(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        ms: f64,
    ) -> Vec<Vec<(u32, u32)>> {
        let pairs = formed_chunk_pairs(worker, Time::from_ms(ms));
        worker.settle(&mut Vec::new(), Time::from_ms(ms + 1.0));
        pairs
    }

    /// Run one iteration at `ms` and return the single group's prefill chunks.
    fn interval_step(worker: &mut ChunkedPrefillWorker<FakeModel>, ms: f64) -> Vec<(u32, u32)> {
        dp_interval_step(worker, ms).into_iter().next().unwrap()
    }

    #[test]
    fn a_new_prompt_waits_for_the_next_prefill_step_while_a_decode_runs() {
        let store = shared_with(&[(0, 10, 100), (1, 10, 2)]);
        let mut worker = interval_worker(Rc::clone(&store), 64);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        // Steps 1-3 decode request 0 alone.
        for ms in [1.0, 2.0, 3.0] {
            assert_eq!(interval_step(&mut worker, ms), [], "step at {ms} ms");
        }
        assert_eq!(interval_step(&mut worker, 4.0), [(0, 10)]);
    }

    #[test]
    fn with_nothing_decoding_a_prompt_is_not_throttled() {
        let store = shared_with(&[(0, 10, 1), (1, 10, 1)]);
        let mut worker = interval_worker(Rc::clone(&store), 64);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
        // Request 0 finished at its first token: step 1 has no decode.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        assert_eq!(interval_step(&mut worker, 1.0), [(0, 10)]);
    }

    #[test]
    fn a_waiting_request_lifts_the_throttle_and_a_started_prompt_is_throttled() {
        let store = shared_with(&[(0, 10, 100), (1, 10, 100), (2, 10, 100)]);
        // 11 tokens: one decode row plus one 10-token prompt fill a step.
        let mut worker = interval_worker(Rc::clone(&store), 11);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        for ms in [1.0, 2.0, 3.0] {
            assert_eq!(interval_step(&mut worker, ms), []);
        }
        // Step 4 admits request 1; request 2 is left waiting...
        assert_eq!(interval_step(&mut worker, 4.0), [(0, 10)]);
        // ...so step 5 is not throttled and starts it with what two decodes leave.
        assert_eq!(interval_step(&mut worker, 5.0), [(0, 9)]);
        // Nothing waits now: its last token waits for step 8.
        for ms in [6.0, 7.0] {
            assert_eq!(interval_step(&mut worker, ms), []);
        }
        assert_eq!(interval_step(&mut worker, 8.0), [(9, 1)]);
    }

    #[test]
    fn a_dp_engine_restarts_the_prefill_cadence_after_going_idle() {
        // Round-robin over two ranks: A -> 0, B -> 1, C -> 0, D -> 1.
        let store = shared_with(&[(0, 10, 3), (1, 10, 100), (2, 10, 1), (3, 10, 2)]);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::with_dp_groups(1.0, 2),
            WorkerConfig {
                max_batch_tokens: Some(64),
                prefill_schedule_interval: 4,
                dp_placement: DpPlacement::RoundRobin,
                ..WorkerConfig::default()
            },
        );
        // First wave: A prefills, decodes twice and finishes; three steps ran.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(dp_interval_step(&mut worker, 0.0), [vec![(0, 10)], vec![]]);
        dp_interval_step(&mut worker, 1.0);
        dp_interval_step(&mut worker, 2.0);
        assert!(store.borrow()[RequestId(0)].lifecycle.completed);

        // Second wave starts at step 0: B and C prefill at once.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert_eq!(
            dp_interval_step(&mut worker, 10.0),
            [vec![(0, 10)], vec![(0, 10)]]
        );
        // D lands on B's rank while B decodes: it waits for the wave's step 4,
        // not the lifetime step 4 (which would be the very next step).
        worker.enqueue(WorkerMsgCommon::Request(RequestId(3)));
        for ms in [11.0, 12.0, 13.0] {
            assert_eq!(
                dp_interval_step(&mut worker, ms),
                [vec![], vec![]],
                "step at {ms} ms"
            );
        }
        assert_eq!(dp_interval_step(&mut worker, 14.0), [vec![], vec![(0, 10)]]);
    }

    fn after_prefill_worker(
        store: SharedRequests,
        max_batch_tokens: u32,
        config: WorkerConfig,
    ) -> ChunkedPrefillWorker<FakeModel> {
        chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(max_batch_tokens),
                prefill_schedule_mode: crate::worker::config::PrefillScheduleMode::AfterPrefill,
                ..config
            },
        )
    }

    #[test]
    fn backlog_does_not_lift_the_decode_interval_after_prefill() {
        // Same setup as the vLLM backlog test above, interval 2: in SGLang a
        // waiting request does not lift the interval.
        let store = shared_with(&[(0, 10, 100), (1, 10, 100), (2, 10, 100)]);
        let mut worker = after_prefill_worker(
            Rc::clone(&store),
            11,
            WorkerConfig {
                prefill_schedule_interval: 2,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        // The prefill batch owes the next two rounds to decode.
        for ms in [1.0, 2.0] {
            assert_eq!(interval_step(&mut worker, ms), [], "round at {ms} ms");
        }
        assert_eq!(interval_step(&mut worker, 3.0), [(0, 10)]);
        // Request 2 is still waiting, but this prefill owes two rounds too.
        for ms in [4.0, 5.0] {
            assert_eq!(interval_step(&mut worker, ms), [], "round at {ms} ms");
        }
        assert_eq!(interval_step(&mut worker, 6.0), [(0, 9)]);
    }

    #[test]
    fn after_prefill_admits_when_nothing_decodes() {
        // Request 0 finishes at its first token: no decode to protect.
        let store = shared_with(&[(0, 10, 1), (1, 10, 100)]);
        let mut worker = after_prefill_worker(
            Rc::clone(&store),
            64,
            WorkerConfig {
                prefill_schedule_interval: 4,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        assert_eq!(interval_step(&mut worker, 1.0), [(0, 10)]);
    }

    #[test]
    fn after_prefill_requires_the_minimum_local_decode_count() {
        let run = |min_decodes: u32| {
            let store = shared_with(&[(0, 10, 100), (1, 10, 100)]);
            let mut worker = after_prefill_worker(
                Rc::clone(&store),
                64,
                WorkerConfig {
                    prefill_schedule_interval: 4,
                    prefill_schedule_min_decodes: min_decodes,
                    ..WorkerConfig::default()
                },
            );
            worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
            assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
            worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
            interval_step(&mut worker, 1.0)
        };
        // One request decoding: below a minimum of 2, prefill is not deferred.
        assert_eq!(run(2), [(0, 10)]);
        assert_eq!(run(1), []);
        assert_eq!(run(0), []);
    }

    #[test]
    fn shortest_prefill_aging_advances_by_scheduled_chunks() {
        // L (64 tokens) chunks 8 per step for 8 steps. W (7) arrives after one
        // chunk ran and N (5) after two: aged by chunk, W keys 7 + 8 = 15 and
        // N 5 + 16 = 21, so the older W starts first. (Charging L's whole
        // prompt when it was popped would key both at +64 and start N.)
        let store = shared_with(&[(0, 64, 100), (1, 7, 100), (2, 5, 100)]);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(8),
                pending_order: crate::worker::PendingOrderKind::ShortestPrefillFirst,
                pending_order_aging: 1.0,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 8)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        assert_eq!(interval_step(&mut worker, 1.0), [(8, 8)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        for (step, ms) in (2..8).zip(2..) {
            assert_eq!(interval_step(&mut worker, f64::from(ms)), [(8 * step, 8)]);
        }
        // L is done: W (7 tokens) starts first. Charging L's whole prompt at
        // pop would start N (5) here.
        let pairs = formed_chunk_pairs(&mut worker, Time::from_ms(8.0));
        assert_eq!(pairs[0].first(), Some(&(0, 7)));
    }

    #[test]
    fn a_continuation_chunk_restarts_the_decode_interval() {
        let mut worker = after_prefill_worker(
            shared_with(&[(0, 4, 20), (1, 10, 2)]),
            5,
            WorkerConfig {
                prefill_schedule_interval: 1,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 4)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        for (index, chunk) in [(0, (0, 4)), (1, (4, 4)), (2, (8, 2))] {
            let at = f64::from(index * 2 + 1);
            assert_eq!(interval_step(&mut worker, at), []);
            assert_eq!(interval_step(&mut worker, at + 1.0), [chunk]);
        }
    }

    #[test]
    fn dp_prefill_arms_every_rank_but_checks_the_threshold_locally() {
        use crate::worker::config::PrefillScheduleMode;
        let build = |min_decodes| {
            chunked_worker_with(
                shared_with(&[(0, 4, 20), (1, 4, 20), (2, 4, 20), (3, 4, 20)]),
                FakeModel::with_dp_groups(1.0, 2),
                WorkerConfig {
                    max_batch_tokens: Some(64),
                    prefill_schedule_mode: PrefillScheduleMode::AfterPrefill,
                    prefill_schedule_interval: 1,
                    prefill_schedule_min_decodes: min_decodes,
                    dp_placement: DpPlacement::RoundRobin,
                    ..WorkerConfig::default()
                },
            )
        };

        // Rank 0 alone prefills. Its peer has no local decode, but the
        // shared extend still protects rank 0's decode at threshold zero.
        let mut worker = build(0);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(dp_interval_step(&mut worker, 0.0), [vec![(0, 4)], vec![]]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        assert_eq!(dp_interval_step(&mut worker, 1.0), [vec![], vec![]]);
        assert_eq!(dp_interval_step(&mut worker, 2.0), [vec![], vec![(0, 4)]]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert_eq!(dp_interval_step(&mut worker, 3.0), [vec![], vec![]]);

        // Each rank has one decode. Their *sum* reaches the threshold,
        // but each rank can still prefill because its own count is below it.
        let mut worker = build(2);
        for id in 0..2 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        dp_interval_step(&mut worker, 0.0);
        for id in 2..4 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        assert_eq!(
            dp_interval_step(&mut worker, 1.0),
            [vec![(0, 4)], vec![(0, 4)]]
        );
    }

    #[test]
    fn retraction_alone_does_not_lift_the_prefill_interval() {
        // Two decodes fill the 24-token store after eight decode steps.
        // On step 9 one is retracted before the queue gets a chance to run.
        let store = shared_with(&[(0, 4, 20), (1, 4, 20)]);
        let mut worker = chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                batch_policy: BatchPolicy::Mix,
                prefill_schedule_interval: 3,
                ..bounded_future_config(64, 24)
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        for step in 0..=9 {
            run_iteration(&mut worker, Time::from_ms(f64::from(step)));
        }
        assert_eq!(worker.status().queued_requests, 1);
        assert!(worker
            .prefill_schedule
            .defer(worker.iterations, 0, &worker.kv_store, true));
    }

    #[test]
    fn separate_prefill_priority_suspends_decode_only_on_prefill_steps() {
        let mut worker = chunked_worker_with(
            shared_with(&[(0, 4, 10), (1, 4, 1)]),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(8),
                batch_policy: BatchPolicy::SeparatePrefillPriority,
                prefill_schedule_interval: 2,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        run_iteration(&mut worker, Time::ZERO);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        let decode = form_chunked_input(&mut worker, Time::from_ms(1.0));
        assert_eq!(decode.groups[0].decode_tokens, 1);
        assert!(decode.groups[0].prefill_chunk_pairs.is_empty());
        worker.settle(&mut Vec::new(), Time::from_ms(2.0));
        let prefill = form_chunked_input(&mut worker, Time::from_ms(2.0));
        assert_eq!(prefill.groups[0].decode_tokens, 0);
        assert_eq!(prefill.groups[0].prefill_chunk_pairs, [(0, 4)]);
    }

    #[test]
    fn only_the_rank_with_a_decode_defers_prefill() {
        let store = shared_with(&[(0, 10, 100), (1, 10, 2), (2, 10, 2)]);
        let mut worker = chunked_worker_with(
            store,
            FakeModel::with_dp_groups(1.0, 2),
            WorkerConfig {
                max_batch_tokens: Some(64),
                prefill_schedule_interval: 2,
                dp_placement: DpPlacement::RoundRobin,
                ..WorkerConfig::default()
            },
        );
        assert!(!worker.form_batch(Time::from_ms(0.0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(dp_interval_step(&mut worker, 1.0), [vec![(0, 10)], vec![]]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert_eq!(dp_interval_step(&mut worker, 2.0), [vec![], vec![(0, 10)]]);
        assert_eq!(dp_interval_step(&mut worker, 3.0), [vec![(0, 10)], vec![]]);
    }

    /// Form one iteration at `now`; returns each DP group's prefill chunks.
    fn formed_chunk_pairs(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        now: Time,
    ) -> Vec<Vec<(u32, u32)>> {
        assert!(worker.form_batch(now));
        let mut input: contract::UnifiedArchInput = Default::default();
        worker
            .execution
            .build_input(&worker.kv_store, &worker.batch_plan, &mut input);
        input
            .groups
            .into_iter()
            .map(|group| group.prefill_chunk_pairs)
            .collect()
    }

    /// 4-token prompts with `outputs` each, all queued at 0 ms under a 4-token
    /// budget with back batching: one prompt per 1 ms step. Returns the store
    /// and the requests completed at each millisecond after `steps` of them.
    fn back_batched_run(
        outputs: &[u32],
        flush: crate::worker::shared::back_stash::BackFlush,
        attn_kv_bytes: u64,
        steps: u32,
    ) -> (SharedRequests, Vec<(u32, u32)>) {
        use contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision};
        use crate::worker::shared::back_stash::{BackBatchingSpec, BackCap, BackRows};
        let requests: Vec<(u32, u32, u32)> =
            (0..).zip(outputs).map(|(id, &n)| (id, 4, n)).collect();
        let store = shared_with(&requests);
        let layout = KvCacheLayout::new()
            .with_part(KvCachePart::per_token("kv", 2, KvPrecision::FP8_E4M3))
            .with_part(KvCachePart::sliding_window(
                "swa",
                2,
                1,
                KvPrecision::FP8_E4M3,
            ));
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel {
                kv_layout: Some(layout),
                ..FakeModel::for_ms(1.0)
            },
            WorkerConfig {
                max_batch_tokens: Some(4),
                attn_kv_bytes,
                back_batching: Some(BackBatchingSpec {
                    flush,
                    rows: BackRows::PromptTail,
                    cap: BackCap::None,
                }),
                ..WorkerConfig::default()
            },
        );
        for &(id, _, _) in &requests {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        let mut completed = Vec::new();
        for ms in 0..=steps {
            let mut events = Vec::new();
            worker.tick(Time::from_ms(f64::from(ms)), &mut events);
            completed.extend(events.iter().map(|event| {
                let WorkerEventCommon::RequestComplete { req, .. } = event;
                (ms, req.0)
            }));
        }
        (store, completed)
    }

    fn first_token_ms(store: &SharedRequests, id: u32) -> Option<f64> {
        store.borrow()[RequestId(id)]
            .telemetry
            .first_output_time
            .map(|time| time.as_ms())
    }

    #[test]
    fn a_back_pass_emits_the_waiting_prompt_and_the_one_that_just_finished() {
        use crate::worker::shared::back_stash::BackFlush;
        // Request 0 finishes its prompt at 1 ms and waits; the back pass of the
        // second step carries it and request 1. One token each: both are done,
        // the one that waited first.
        let (store, completed) = back_batched_run(&[1, 1, 1, 1], BackFlush::Fixed(2), 1_000, 2);
        assert_eq!(first_token_ms(&store, 0), Some(2.0));
        assert_eq!(first_token_ms(&store, 1), Some(2.0));
        assert_eq!(completed, [(2, 0), (2, 1)]);
    }

    #[test]
    fn a_prompt_decodes_from_the_step_after_its_back_pass() {
        use crate::worker::shared::back_stash::BackFlush;
        let emitted = |steps| {
            let (store, completed) =
                back_batched_run(&[3, 3, 1, 1], BackFlush::Fixed(2), 1_000, steps);
            let store = store.borrow();
            let tokens = [0, 1].map(|id| store[RequestId(id)].progress.output_tokens_emitted);
            (tokens, completed)
        };
        // Waiting, request 0 does not decode beside request 1's prompt.
        assert_eq!(emitted(1), ([0, 0], vec![]));
        assert_eq!(emitted(2), ([1, 1], vec![]));
        assert_eq!(emitted(3), ([2, 2], vec![]));
        assert_eq!(emitted(4).0, [3, 3]);
        assert_eq!(emitted(4).1[..2], [(4, 0), (4, 1)]);
    }

    #[test]
    fn a_back_pass_runs_alone_when_the_waiting_prompt_holds_the_kv() {
        use crate::worker::shared::back_stash::BackFlush;
        let first_token = |attn_kv_bytes| {
            let (store, _) = back_batched_run(&[2, 2, 2], BackFlush::Fixed(16), attn_kv_bytes, 6);
            first_token_ms(&store, 0)
        };
        // Room for every prompt: the back pass waits for the last one.
        assert_eq!(first_token(1_000), Some(3.0));
        // Room for one: no prompt can start, so it runs at once, by itself.
        assert_eq!(first_token(20), Some(2.0));
    }

    /// A 5000-token prompt queued at 0 ms behind one 1000-token prompt arriving
    /// every ms, each filling an iteration under shortest-prefill-first;
    /// returns the long prompt's prefill tokens processed after 8 iterations.
    fn starved_spf_progress(force_schedule_after: Option<Time>) -> u32 {
        let mut requests = vec![(0, 5_000, 1)];
        requests.extend((1..=8).map(|id| (id, 1_000, 1)));
        let store = shared_with(&requests);
        for id in 1..=8 {
            store.borrow_mut()[RequestId(id)].request.core.arrival_time =
                Time::from_ms(f64::from(id - 1));
        }
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(1_000),
                pending_order: PendingOrderKind::ShortestPrefillFirst,
                force_schedule: force_schedule_after.map(|after| ForceSchedule {
                    after,
                    hits_first: HitsFirst::Off,
                }),
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        for step in 0..8_u32 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(step + 1)));
            run_iteration(&mut worker, Time::from_ms(f64::from(step)));
        }
        let progress = store.borrow()[RequestId(0)]
            .progress
            .prefill_tokens_processed;
        progress
    }

    #[test]
    fn a_request_waiting_past_the_force_bound_leaves_the_spf_queue_first() {
        assert_eq!(starved_spf_progress(None), 0, "SPF alone starves it");
        // Overdue at 3 ms: it starts then and, started, keeps its place.
        assert_eq!(starved_spf_progress(Some(Time::from_ms(3.0))), 5_000);
    }

    /// A 5000-token prompt starts alone under a 2048-token budget; a 500-token
    /// prompt then queues. Returns the next iteration's prefill chunks.
    fn chunks_after_a_short_prompt_queues_behind_a_long_one(
        started_order: StartedOrder,
    ) -> Vec<(u32, u32)> {
        let store = shared_with(&[(0, 5_000, 1), (1, 500, 1)]);
        let mut worker = chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(2_048),
                pending_order: PendingOrderKind::ShortestPrefillFirst,
                started_order,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        run_iteration(&mut worker, Time::ZERO);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        let mut chunks = formed_chunk_pairs(&mut worker, Time::from_ms(1.0)).remove(0);
        chunks.sort_unstable();
        chunks
    }

    #[test]
    fn srpt_runs_a_queued_prompt_shorter_than_the_started_one_first() {
        // vLLM order: the started prompt's 2952 tokens left fill the budget.
        assert_eq!(
            chunks_after_a_short_prompt_queues_behind_a_long_one(StartedOrder::StartOrder),
            [(2_048, 2_048)]
        );
        // srpt: the queued 500 go first; the started prompt takes the rest.
        assert_eq!(
            chunks_after_a_short_prompt_queues_behind_a_long_one(StartedOrder::ShortestRemaining),
            [(0, 500), (2_048, 1_548)]
        );
    }

    #[test]
    fn a_load_budget_follows_each_dp_rank_own_backlog() {
        // Round-robin: rank 0 queues 3000 tokens, rank 1 800.
        let store = shared_with(&[(0, 3_000, 1), (1, 800, 1)]);
        let mut worker = chunked_worker_with(
            store,
            FakeModel::with_dp_groups(1.0, 2),
            WorkerConfig {
                max_batch_tokens: Some(2_048),
                dp_placement: DpPlacement::RoundRobin,
                microbatch_budget: MicrobatchBudget {
                    load: Some(LoadBudget {
                        low_tokens: 512,
                        backlog_lo_tokens: 1_000,
                        backlog_hi_tokens: 5_000,
                    }),
                    ..MicrobatchBudget::default()
                },
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        // Rank 0's backlog is halfway from 1000 to 5000: halfway from 512 to
        // 2048. Rank 1's is below 1000: the floor. One shared backlog (3800)
        // would give both ranks 1459.
        assert_eq!(
            formed_chunk_pairs(&mut worker, Time::ZERO),
            [vec![(0, 1_280)], vec![(0, 512)]]
        );
    }

    #[test]
    fn long_prefill_threshold_lets_a_short_prompt_share_the_iteration() {
        let store = shared_with(&[(0, 16_384, 2), (1, 100, 2)]);
        let mut worker = chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(8_192),
                microbatch_budget: MicrobatchBudget {
                    long_prefill_token_threshold: Some(4_096),
                    ..MicrobatchBudget::default()
                },
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        // Uncapped, the long prompt would take all 8192 and the short one wait.
        assert_eq!(
            formed_chunk_pairs(&mut worker, Time::ZERO),
            [vec![(0, 4_096), (0, 100)]]
        );
    }

    #[test]
    fn chunked_prefill_computes_only_the_fresh_prompt_after_a_pinned_prefix() {
        let store = shared_with(&[(0, 12_000, 2), (1, 12_000, 2)]);
        store.borrow_mut()[RequestId(0)].request.definition.session = SessionInput::PinnedPrefix {
            prefix_tokens: 30_000,
        };
        // Room for the pinned request's 30_000 + 12_000 + 2 context, not for a
        // second request beside it: the prefix counts toward capacity.
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(8_192),
                attn_kv_bytes: 50_000,
                prefix_cache: PrefixCacheConfig::Disabled,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        let mut chunk_pairs = Vec::new();
        for step in 0..2 {
            assert!(worker.form_batch(Time::from_ms(step as f64)));
            let mut input = Default::default();
            worker
                .execution
                .build_input(&worker.kv_store, &worker.batch_plan, &mut input);
            chunk_pairs.extend(input.groups[0].prefill_chunk_pairs.iter().copied());
            worker.settle(&mut Vec::new(), Time::from_ms(step as f64 + 1.0));
        }
        // Attention sees the pinned prefix as context; only 12_000 tokens run.
        assert_eq!(chunk_pairs, [(30_000, 8_192), (38_192, 3_808)]);
        assert!(!store.borrow()[RequestId(1)].lifecycle.admitted);
        let requests = store.borrow();
        let record = &requests[RequestId(0)];
        assert_eq!(record.progress.prefill_tokens_processed, 12_000);
        assert_eq!(record.telemetry.prefix_cache_hit_tokens, Some(30_000));
        assert!(record.telemetry.first_output_time.is_some());
    }

    /// A chunked-prefill worker over a layout with a one-byte recurrent state
    /// on a `checkpoint_block`-token engine block, or plain per-token KV.
    fn hybrid_chunked_worker(
        store: SharedRequests,
        checkpoint_block: Option<u32>,
    ) -> ChunkedPrefillWorker<FakeModel> {
        hybrid_chunked_worker_aligned(store, checkpoint_block, None)
    }

    fn hybrid_chunked_worker_aligned(
        store: SharedRequests,
        checkpoint_block: Option<u32>,
        prefill_chunk_alignment: Option<crate::worker::config::PrefillChunkAlignment>,
    ) -> ChunkedPrefillWorker<FakeModel> {
        use contract::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart};
        let kv_layout = checkpoint_block.map(|block| {
            KvCacheLayout::new()
                .with_part(KvCachePart::per_token(
                    "kv",
                    1,
                    contract::kv_layout::KvPrecision::FP8_E4M3,
                ))
                .with_part(KvCachePart::per_request(
                    "state",
                    1,
                    contract::kv_layout::KvPrecision::FP8_E4M3,
                ))
                .with_engine(EngineOverhead {
                    block_tokens: Some(block),
                    fixed_device_bytes: 0,
                })
        });
        build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel {
                kv_layout,
                ..FakeModel::for_ms(1.0)
            }),
            store,
            WorkerConfig {
                max_batch_tokens: Some(10),
                prefill_chunk_alignment,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    fn hybrid_chunk_pairs(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        now: Time,
    ) -> Vec<(u32, u32)> {
        assert!(worker.form_batch(now));
        let mut input: contract::UnifiedArchInput = Default::default();
        worker
            .execution
            .build_input(&worker.kv_store, &worker.batch_plan, &mut input);
        worker.settle(&mut Vec::new(), now);
        input.groups[0].prefill_chunk_pairs.clone()
    }

    #[test]
    fn checkpoint_aligned_chunks_leave_budget_for_a_second_prompt() {
        let store = shared_with(&[(0, 20, 2), (1, 2, 1)]);
        let mut worker = hybrid_chunked_worker(Rc::clone(&store), Some(4));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        // 10 tokens of budget reach context 10; the chunk ends on boundary 8
        // and the short prompt runs to completion in the two left over.
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::ZERO),
            [(0, 8), (0, 2)]
        );
        assert!(store.borrow()[RequestId(1)]
            .telemetry
            .first_output_time
            .is_some());
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(1.0)),
            [(8, 8)]
        );
        // The final chunk crosses no boundary and is not clipped.
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(2.0)),
            [(16, 4)]
        );
        assert!(store.borrow()[RequestId(0)]
            .telemetry
            .first_output_time
            .is_some());
    }

    #[test]
    fn plain_alignment_ignores_the_checkpoint_interval() {
        let store = shared_with(&[(0, 20, 2), (1, 2, 1)]);
        let mut worker = hybrid_chunked_worker_aligned(
            Rc::clone(&store),
            Some(4),
            Some(crate::worker::config::PrefillChunkAlignment::Plain),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        // Same interval as the checkpoint-aligned case, but the chunk spends
        // the whole budget instead of stopping on boundary 8.
        assert_eq!(hybrid_chunk_pairs(&mut worker, Time::ZERO), [(0, 10)]);
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(1.0)),
            [(10, 10)]
        );
    }

    #[test]
    fn without_a_checkpoint_interval_a_partial_chunk_spends_the_whole_budget() {
        let store = shared_with(&[(0, 20, 2), (1, 2, 1)]);
        let mut worker = hybrid_chunked_worker(Rc::clone(&store), None);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        assert_eq!(hybrid_chunk_pairs(&mut worker, Time::ZERO), [(0, 10)]);
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(1.0)),
            [(10, 10)]
        );
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(2.0)),
            [(0, 2)]
        );
    }

    fn chunked_worker(
        store: SharedRequests,
        batch_policy: BatchPolicy,
        max_batch_tokens: u32,
    ) -> ChunkedPrefillWorker<FakeModel> {
        build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            store,
            WorkerConfig {
                max_batch_tokens: Some(max_batch_tokens),
                batch_policy,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    fn bounded_future_config(max_batch_tokens: u32, attn_kv_tokens: u64) -> WorkerConfig {
        WorkerConfig {
            attn_kv_bytes: attn_kv_tokens,
            max_batch_tokens: Some(max_batch_tokens),
            batch_policy: BatchPolicy::SeparatePrefillPriority,
            kv_admission: KvAdmissionConfig::BoundedFuture(BoundedFutureKvAdmissionConfig {
                page_size: 1,
                max_future_tokens: 4,
                initial_new_token_ratio: 0.7,
                minimum_new_token_ratio: 0.098,
                new_token_ratio_decay_steps: 600,
                retract_decode_steps: 2,
                retraction_policy: DecodeRetractionPolicy::Length,
            }),
            ..WorkerConfig::default()
        }
    }

    fn form_chunked_input(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        now: Time,
    ) -> contract::UnifiedArchInput {
        assert!(worker.form_batch(now));
        let mut input = Default::default();
        worker
            .execution
            .build_input(&worker.kv_store, &worker.batch_plan, &mut input);
        input
    }

    fn complete_chunked_iteration(worker: &mut ChunkedPrefillWorker<FakeModel>, now: Time) {
        worker.settle(&mut Vec::new(), now);
    }

    #[test]
    fn separate_prefill_priority_suspends_and_then_resumes_resident_decode() {
        let store = shared_with(&[(0, 4, 5), (1, 16, 1)]);
        let mut worker = chunked_worker(Rc::clone(&store), BatchPolicy::SeparatePrefillPriority, 8);

        // Establish request 0 as a resident decode before request 1 arrives.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        let first = form_chunked_input(&mut worker, Time::ZERO);
        assert_eq!(first.groups[0].prefill_chunk_pairs, [(0, 4)]);
        assert_eq!(first.groups[0].decode_tokens, 0);
        complete_chunked_iteration(&mut worker, Time::from_ms(1.0));
        let output_before_prefill = store.borrow()[RequestId(0)].progress.output_tokens_emitted;
        assert_eq!(output_before_prefill, 1);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        for (step, prefix) in [(2, 0), (3, 8)] {
            let input = form_chunked_input(&mut worker, Time::from_ms(step as f64));
            assert_eq!(input.groups[0].prefill_chunk_pairs, [(prefix, 8)]);
            assert_eq!(
                input.groups[0].decode_tokens, 0,
                "a SGLang-style prefill iteration excludes resident decode"
            );
            complete_chunked_iteration(&mut worker, Time::from_ms((step + 1) as f64));
            assert_eq!(
                store.borrow()[RequestId(0)].progress.output_tokens_emitted,
                output_before_prefill,
                "excluded decode emits no token while retaining its lifecycle state"
            );
        }

        let decode = form_chunked_input(&mut worker, Time::from_ms(4.0));
        assert!(decode.groups[0].prefill_chunk_pairs.is_empty());
        assert_eq!(decode.groups[0].decode_tokens, 1);
        complete_chunked_iteration(&mut worker, Time::from_ms(5.0));
        assert_eq!(
            store.borrow()[RequestId(0)].progress.output_tokens_emitted,
            output_before_prefill + 1,
            "resident decode resumes when no prefill batch can run"
        );
    }

    #[test]
    fn mix_preserves_shared_prefill_decode_budget_and_progress() {
        let store = shared_with(&[(0, 4, 5), (1, 16, 1)]);
        let mut worker = chunked_worker(Rc::clone(&store), BatchPolicy::Mix, 8);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        let _ = form_chunked_input(&mut worker, Time::ZERO);
        complete_chunked_iteration(&mut worker, Time::from_ms(1.0));
        let output_before_mix = store.borrow()[RequestId(0)].progress.output_tokens_emitted;

        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        let mixed = form_chunked_input(&mut worker, Time::from_ms(2.0));
        assert_eq!(mixed.groups[0].prefill_chunk_pairs, [(0, 7)]);
        assert_eq!(mixed.groups[0].decode_tokens, 1);
        assert_eq!(mixed.groups[0].batch_tokens, 8);
        complete_chunked_iteration(&mut worker, Time::from_ms(3.0));
        assert_eq!(
            store.borrow()[RequestId(0)].progress.output_tokens_emitted,
            output_before_mix + 1
        );
    }

    #[test]
    fn fcfs_retraction_resumes_the_most_recent_preemption_first() {
        // Three requests fit the bounded estimate, then decode growth retracts
        // request 2 and later request 1. SGLang's length policy requeues each
        // behind the waiting set, so 2 resumes first; vLLM's FCFS prepends each
        // preempted request, so 1, preempted last, resumes first.
        for (policy, first_resumed) in [
            (DecodeRetractionPolicy::Length, 2),
            (DecodeRetractionPolicy::Fcfs, 1),
        ] {
            let store = shared_with(&[(0, 4, 20), (1, 4, 20), (2, 4, 20)]);
            let mut config = bounded_future_config(64, 24);
            config.pending_order = crate::worker::admission::PendingOrderKind::Fifo;
            let KvAdmissionConfig::BoundedFuture(bounded) = &mut config.kv_admission else {
                unreachable!("bounded_future_config builds bounded-future admission")
            };
            bounded.retraction_policy = policy;
            let mut worker = build_chunked_prefill_worker(
                WorkerId(0),
                "main",
                Arc::new(FakeModel::for_ms(1.0)),
                Rc::clone(&store),
                config,
                None,
                PoolId(0),
                "test-gpu",
                test_cluster(),
            );
            for id in 0..3 {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            }
            for step in 0..200 {
                worker.tick(Time::from_ms(step as f64), &mut Vec::new());
            }

            let requests = store.borrow();
            let resumed_at = |id: u32| {
                let record = &requests[RequestId(id)];
                assert!(record.lifecycle.completed, "{policy:?}: request {id}");
                assert_eq!(
                    record.telemetry.retraction_count, 1,
                    "{policy:?}: request {id}"
                );
                // The second Prefill stage is the re-prefill after retraction.
                record
                    .lifecycle
                    .stage_log
                    .iter()
                    .filter(|event| event.code == UnifiedStage::Prefill as u16)
                    .nth(1)
                    .expect("a retracted request re-prefills")
                    .time
            };
            let other = 3 - first_resumed;
            assert!(
                resumed_at(first_resumed) < resumed_at(other),
                "{policy:?}: request {first_resumed} must resume before request {other}"
            );
        }
    }

    #[test]
    fn bounded_future_retraction_requeues_reprefills_and_preserves_ttft() {
        // Each request needs 23 KV tokens by completion and therefore fits by
        // itself in 24 tokens. The source-style bounded estimate admits both,
        // then physical decode growth forces the later equal-length request to
        // retract. This exercises the real worker FSM rather than a KV helper.
        let store = shared_with(&[(0, 4, 20), (1, 4, 20)]);
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            bounded_future_config(64, 24),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        let mut events = Vec::new();
        for step in 0..100 {
            worker.tick(Time::from_ms(step as f64), &mut events);
            if events.len() == 2 && worker.status().active_requests == 0 {
                break;
            }
        }

        assert_eq!(events.len(), 2, "both requests must drain after requeue");
        let requests = store.borrow();
        let kept = &requests[RequestId(0)];
        let retracted = &requests[RequestId(1)];
        assert!(kept.lifecycle.completed && retracted.lifecycle.completed);
        assert_eq!(kept.progress.output_tokens_emitted, 20);
        assert_eq!(retracted.progress.output_tokens_emitted, 20);
        assert_eq!(kept.telemetry.retraction_count, 0);
        assert_eq!(retracted.telemetry.retraction_count, 1);
        assert_eq!(
            retracted.telemetry.first_output_time,
            Some(Time::from_ms(1.0))
        );
        assert_eq!(retracted.telemetry.reprocessed_prefills.len(), 1);
        let episode = retracted.telemetry.reprocessed_prefills[0];
        assert_eq!(episode.output_tokens_before, 9);
        assert_eq!(episode.prefix_cache_hit_tokens, 0);
        assert_eq!(episode.prefill_tokens_processed, 13);
        assert!(episode.completed);
        assert_eq!(
            retracted
                .lifecycle
                .stage_log
                .iter()
                .map(|event| event.code)
                .collect::<Vec<_>>(),
            vec![
                UnifiedStage::Pending as u16,
                UnifiedStage::Prefill as u16,
                UnifiedStage::Decode as u16,
                UnifiedStage::Pending as u16,
                UnifiedStage::Prefill as u16,
                UnifiedStage::Decode as u16,
                UnifiedStage::Done as u16,
            ],
            "retraction must be an observable decode→queue→prefill→decode episode"
        );
    }

    #[test]
    fn bounded_future_ratio_resets_after_the_worker_becomes_fully_idle() {
        let store = shared_with(&[(0, 4, 3)]);
        let mut config = bounded_future_config(64, 24);
        config.kv_admission = KvAdmissionConfig::BoundedFuture(BoundedFutureKvAdmissionConfig {
            new_token_ratio_decay_steps: 2,
            ..match config.kv_admission {
                KvAdmissionConfig::BoundedFuture(config) => config,
                KvAdmissionConfig::FullFootprint => unreachable!(),
            }
        });
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));

        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.tick(Time::from_ms(1.0), &mut events);
        assert!(
            worker.prompts.bounded.as_ref().unwrap().new_token_ratio() < 0.7,
            "the first successful decode-capacity check must decay the ratio"
        );
        for step in 2..10 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }

        assert_eq!(events.len(), 1);
        assert_eq!(worker.status().active_requests, 0);
        assert_eq!(worker.status().queued_requests, 0);
        assert_eq!(
            worker.prompts.bounded.as_ref().unwrap().new_token_ratio(),
            0.7
        );
    }

    #[test]
    #[should_panic(
        expected = "bounded-future KV admission is validated only for one attention partition"
    )]
    fn bounded_future_rejects_unaudited_multi_partition_composition() {
        let _ = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::with_dp_groups(1.0, 2)),
            shared_with(&[]),
            bounded_future_config(64, 24),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
    }

    /// Two partitions; request 0 decodes for a long time on partition 0 while
    /// request 1 finishes on partition 1. Round-robin then sends request 2
    /// back to busy partition 0; vLLM's least-loaded balancer picks idle 1.
    fn third_request_partition(dp_placement: DpPlacement) -> (usize, usize) {
        let store = shared_with(&[(0, 4, 500), (1, 4, 1), (2, 4, 1)]);
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::with_dp_groups(1.0, 2)),
            store,
            WorkerConfig {
                max_batch_tokens: Some(64),
                dp_placement,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        let mut events = Vec::new();
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        for step in 0..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(events.len(), 1, "only request 1 has finished");
        assert_eq!(worker.kv_store.decode_members(0).count(), 1);
        assert_eq!(worker.kv_store.decode_members(1).count(), 0);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert!(worker.form_batch(Time::from_ms(20.0)));
        (
            worker.kv_store.prefill_admits(0).count(),
            worker.kv_store.prefill_admits(1).count(),
        )
    }

    /// Where a cross-stream head (session 9, sharing 80 tokens with session
    /// 7) lands while session 7's next round queues 5,000 fresh tokens on
    /// the partition retaining its context: `(partition 0, partition 1)`
    /// prefill admits of the head.
    fn cross_head_partition(slack: Option<u64>) -> (bool, bool) {
        let store = shared_with(&[(0, 100, 1), (1, 5_000, 1), (2, 20, 1)]);
        {
            let mut requests = store.borrow_mut();
            let session = |session_id, declared, prefix_source| SessionInput::Session {
                session_id,
                session_start_time: Time::ZERO,
                declared_prefix_tokens: declared,
                prefix_source,
            };
            requests[RequestId(0)].request.definition.session = session(7, 0, None);
            requests[RequestId(1)].request.definition.session = session(7, 101, None);
            requests[RequestId(2)].request.definition.session = session(
                9,
                80,
                Some(common::PrefixSource {
                    session_id: 7,
                    own_prefix_tokens: 0,
                }),
            );
        }
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::with_dp_groups(1.0, 2)),
            Rc::clone(&store),
            WorkerConfig {
                attn_kv_bytes: 1_000_000,
                max_batch_tokens: Some(8_192),
                dp_placement: DpPlacement::VllmLeastLoaded,
                cross_prefix_affinity_slack: slack,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        let mut events = Vec::new();
        for step in 0..50 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(events.len(), 1, "request 0 finished");
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert!(worker.form_batch(Time::from_ms(100.0)));
        let admitted = |partition| {
            worker
                .kv_store
                .prefill_admits(partition)
                .any(|r| r == RequestId(2))
        };
        (admitted(0), admitted(1))
    }

    /// Hard affinity follows the source onto its busy partition; soft
    /// affinity leaves when the backlog gap (5,000) exceeds the shared 80
    /// tokens plus the slack, and stays within a large slack.
    #[test]
    fn soft_cross_affinity_leaves_a_busy_source_partition() {
        assert_eq!(cross_head_partition(None), (true, false));
        assert_eq!(cross_head_partition(Some(0)), (false, true));
        assert_eq!(cross_head_partition(Some(10_000)), (true, false));
    }

    #[test]
    fn round_robin_dp_placement_ignores_partition_load() {
        assert_eq!(third_request_partition(DpPlacement::RoundRobin), (1, 0));
    }

    #[test]
    fn vllm_least_loaded_dp_placement_picks_the_idle_partition() {
        assert_eq!(
            third_request_partition(DpPlacement::VllmLeastLoaded),
            (0, 1)
        );
    }

    // ── Per-rank prefix tiers ────────────────────────────────────────────────

    fn as_session(
        store: &SharedRequests,
        id: u32,
        session_id: u32,
        declared: u32,
        arrival_ms: f64,
    ) {
        let mut store = store.borrow_mut();
        let request = &mut store[RequestId(id)].request;
        request.definition.session = SessionInput::Session {
            session_id,
            session_start_time: Time::ZERO,
            declared_prefix_tokens: declared,
            prefix_source: None,
        };
        request.core.arrival_time = Time::from_ms(arrival_ms);
    }

    /// 1 B/token, 120 tokens of HBM per rank; each rank's DRAM holds 1000
    /// tokens and reads 1e5 B/s, so 50 tokens take 0.5 ms.
    fn rank_tiers_config() -> WorkerConfig {
        WorkerConfig {
            max_batch_tokens: Some(256),
            attn_kv_bytes: 120,
            prefix_tiers: vec![crate::worker::kv::TierSpec {
                name: "dram",
                capacity_gb: 1e-6,
                read_gb_per_s: 1e-4,
                writes: crate::worker::kv::TierWrites::EveryContext,
                policy: crate::worker::PrefixCachePolicy::Lru,
            }],
            ..WorkerConfig::default()
        }
    }

    /// Tick at every wakeup, at least 0.1 ms apart, up to `until`.
    fn run_ticks(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        from: Time,
        until: Time,
        events: &mut Vec<WorkerEventCommon>,
    ) {
        let mut now = from;
        while now <= until {
            let Some(next) = worker.tick(now, events) else {
                break;
            };
            now = next.max(now + Time::from_ms(0.1));
        }
    }

    fn hit(store: &SharedRequests, id: u32) -> Option<u32> {
        store.borrow()[RequestId(id)]
            .telemetry
            .prefix_cache_hit_tokens
    }

    /// Sessions 7 (40 pre-run tokens) and 9 (20) and a standalone 8-token
    /// prompt arrive at 0 ms on one rank. Session 7's read holds the DRAM
    /// channel until 0.4 ms, past a 0.1 ms read-wait bound for session 9.
    /// Returns the standalone prompt's first-token time.
    fn first_token_behind_a_read_past_the_bound(policy: ReadWaitPolicy) -> Time {
        let store = shared_with(&[(0, 4, 1), (1, 2, 1), (2, 8, 1)]);
        as_session(&store, 0, 7, 40, 0.0);
        as_session(&store, 1, 9, 20, 0.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                prefix_tier_warm_start: true,
                prefix_tier_read_wait: Some(ReadWait {
                    max: Time::from_ms(0.1),
                    policy,
                }),
                ..rank_tiers_config()
            },
        );
        let mut events = Vec::new();
        for id in 0..3 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        run_ticks(&mut worker, Time::ZERO, Time::from_ms(20.0), &mut events);
        assert_eq!(events.len(), 3, "{policy:?}");
        for (id, tokens) in [(0, 40), (1, 20)] {
            assert_eq!(hit(&store, id), Some(tokens), "{policy:?}");
        }
        let first_token = store.borrow()[RequestId(2)]
            .telemetry
            .first_output_time
            .expect("the standalone prompt finishes");
        first_token
    }

    #[test]
    fn a_rank_passes_over_a_read_past_the_bound_for_the_request_behind() {
        // Session 9 is passed over, holding nothing; the prompt runs at 0 ms.
        assert_eq!(
            first_token_behind_a_read_past_the_bound(ReadWaitPolicy::PassOver),
            Time::from_ms(1.0)
        );
    }

    #[test]
    fn a_rank_blocks_at_a_read_past_the_bound_under_the_block_policy() {
        // Session 9 stops admission until its read would start within the
        // bound: the tick at 0.3 ms, 0.1 ms before session 7's read lands.
        assert_eq!(
            first_token_behind_a_read_past_the_bound(ReadWaitPolicy::Block),
            Time::from_ms(1.3)
        );
    }

    #[test]
    fn a_deferred_prefill_starts_its_read_before_its_compute_step() {
        // Request 1 evicts session 7. Request 2 keeps decoding while the
        // next turn of session 7 starts a read on deferred step 3.
        // Staged reads can fill the loading area even when request 2
        // occupies the only running slot. It releases the slot on step 5.
        for (capacity, loading_area, cap, outputs) in [(120, 0.0, None, 10), (200, 0.4, Some(1), 3)]
        {
            let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, outputs), (3, 4, 1)]);
            as_session(&store, 0, 7, 0, 0.0);
            as_session(&store, 3, 7, 51, 3.0);
            let mut worker = chunked_worker_with(
                Rc::clone(&store),
                FakeModel::for_ms(1.0),
                WorkerConfig {
                    prefill_schedule_interval: 5,
                    attn_kv_bytes: capacity,
                    prefix_tier_loading_area: loading_area,
                    max_num_seqs: cap,
                    ..rank_tiers_config()
                },
            );
            let mut events = Vec::new();
            for step in 0..=3 {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(step)));
                worker.tick(Time::from_ms(f64::from(step)), &mut events);
            }
            assert_eq!(worker.prompts.reads.reading(), 1);
            worker.tick(Time::from_ms(4.0), &mut events);
            assert_eq!(worker.prompts.reads.reading(), 0);
            assert_eq!(worker.status().queued_requests, 1);
            worker.tick(Time::from_ms(5.0), &mut events);
            assert_eq!(worker.status().queued_requests, 0);
            assert_eq!(hit(&store, 3), Some(50));
        }
    }

    #[test]
    fn a_rank_reads_an_evicted_session_back_from_its_dram() {
        // Session 7 round 0 (50 tokens), a 100-token prompt that evicts it from
        // HBM, then round 1 declaring 51 tokens, 50 of them with KV in DRAM.
        let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 51, 10.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            rank_tiers_config(),
        );
        let mut events = Vec::new();
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        run_ticks(&mut worker, Time::ZERO, Time::from_ms(4.0), &mut events);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        run_ticks(
            &mut worker,
            Time::from_ms(4.0),
            Time::from_ms(9.0),
            &mut events,
        );
        assert_eq!(events.len(), 2);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert_eq!(worker.status().queued_requests, 1);
        // Nothing runs until the read lands.
        assert_eq!(
            worker.tick(Time::from_ms(10.0), &mut events),
            Some(Time::from_ms(10.5))
        );
        assert_eq!(worker.status().queued_requests, 1);
        run_ticks(
            &mut worker,
            Time::from_ms(10.5),
            Time::from_ms(20.0),
            &mut events,
        );
        assert_eq!(events.len(), 3);
        assert_eq!(hit(&store, 2), Some(50));
    }

    #[test]
    fn without_tiers_the_evicted_session_is_computed() {
        let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 51, 10.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                prefix_tiers: Vec::new(),
                ..rank_tiers_config()
            },
        );
        let mut events = Vec::new();
        for (id, from) in [(0, 0.0), (1, 4.0), (2, 10.0)] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            run_ticks(
                &mut worker,
                Time::from_ms(from),
                Time::from_ms(from + 5.0),
                &mut events,
            );
        }
        assert_eq!(events.len(), 3);
        assert_eq!(hit(&store, 2), Some(0));
    }

    #[test]
    fn each_rank_reads_from_its_own_tiers() {
        // Two ranks, round robin: session 7 runs on rank 0 and session 9 on
        // rank 1; each is evicted by a 100-token prompt on its rank, and each
        // later round reads its context back from its own rank's DRAM.
        let store = shared_with(&[
            (0, 50, 1),
            (1, 50, 1),
            (2, 100, 1),
            (3, 100, 1),
            (4, 4, 1),
            (5, 4, 1),
        ]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 1, 9, 0, 0.0);
        as_session(&store, 4, 7, 51, 10.0);
        as_session(&store, 5, 9, 51, 10.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::with_dp_groups(1.0, 2),
            rank_tiers_config(),
        );
        let mut events = Vec::new();
        for (ids, from) in [([0, 1], 0.0), ([2, 3], 4.0), ([4, 5], 10.0)] {
            for id in ids {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            }
            run_ticks(
                &mut worker,
                Time::from_ms(from),
                Time::from_ms(from + 5.0),
                &mut events,
            );
        }
        assert_eq!(events.len(), 6);
        assert_eq!((hit(&store, 4), hit(&store, 5)), (Some(50), Some(50)));
        // Each read used its own rank's DRAM channel: both landed together.
        assert_eq!(
            store.borrow()[RequestId(4)].telemetry.first_output_time,
            store.borrow()[RequestId(5)].telemetry.first_output_time,
        );
    }

    #[test]
    fn decode_elsewhere_on_a_dp_rank_keeps_the_session_on_it() {
        // Round 0 of session 7 has 5 target outputs and lands on rank 0; a
        // standalone prompt takes rank 1; round 1 finds the 54 tokens with KV
        // (all but the last output) back on rank 0.
        let store = shared_with(&[(0, 50, 5), (1, 8, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 55, 10.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::with_dp_groups(1.0, 2),
            WorkerConfig {
                external_decode: true,
                ..rank_tiers_config()
            },
        );
        let mut events = Vec::new();
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        run_ticks(&mut worker, Time::ZERO, Time::from_ms(9.0), &mut events);
        assert_eq!(events.len(), 2);
        assert_eq!(
            store.borrow()[RequestId(0)].progress.output_tokens_emitted,
            1
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        run_ticks(
            &mut worker,
            Time::from_ms(10.0),
            Time::from_ms(20.0),
            &mut events,
        );
        assert_eq!(events.len(), 3);
        assert_eq!(hit(&store, 2), Some(54));
    }

    #[test]
    fn hits_first_when_at_risk_reads_a_rank_context_first_only_while_it_is_at_risk() {
        // One rank, 120 tokens of HBM, a 64-token budget. Sessions 7 (50
        // tokens) and 8 (100) run and are written through DRAM; HBM keeps
        // only session 8. At 10 ms a 100-token prompt of session 9 (arrived
        // 4 ms) is overdue and session 7's round 1 (9 ms) is not. Oldest first
        // runs the prompt; written through a 150-token DRAM it evicts session
        // 7, so round 1 recomputes: the gated split reads it first. In a
        // 500-token DRAM nothing is at risk: the gate keeps oldest first and
        // round 1 still finds its context after the prompt.
        for (dram_tokens, order, hit_tokens, round1_first) in [
            (150, HitsFirst::Off, 0, false),
            (150, HitsFirst::Always, 50, true),
            (150, HitsFirst::WhenAtRisk, 50, true),
            (500, HitsFirst::Always, 50, true),
            (500, HitsFirst::WhenAtRisk, 50, false),
        ] {
            let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 100, 1), (3, 4, 1)]);
            as_session(&store, 0, 7, 0, 0.0);
            as_session(&store, 1, 8, 0, 3.0);
            as_session(&store, 2, 9, 0, 4.0);
            as_session(&store, 3, 7, 51, 9.0);
            let mut config = rank_tiers_config();
            config.max_batch_tokens = Some(64);
            config.prefix_tiers[0].capacity_gb = f64::from(dram_tokens) * 1e-9;
            let mut worker = chunked_worker_with(
                Rc::clone(&store),
                FakeModel::for_ms(1.0),
                WorkerConfig {
                    pending_order: PendingOrderKind::ShortestPrefillFirst,
                    started_order: StartedOrder::ShortestRemaining,
                    force_schedule: Some(ForceSchedule {
                        after: Time::from_ms(5.0),
                        hits_first: order,
                    }),
                    ..config
                },
            );
            let label = format!("DRAM {dram_tokens}, {order:?}");
            let mut events = Vec::new();
            worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
            run_ticks(&mut worker, Time::ZERO, Time::from_ms(2.9), &mut events);
            worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
            run_ticks(
                &mut worker,
                Time::from_ms(3.0),
                Time::from_ms(9.0),
                &mut events,
            );
            assert_eq!(events.len(), 2, "{label}");
            let round1 = store.borrow()[RequestId(3)].request.definition.session;
            assert_eq!(
                worker.kv_store.resident_prefix_tokens(4, round1),
                0,
                "{label}"
            );
            assert_eq!(
                worker.kv_store.reusable_prefix_tokens(0, 4, round1),
                50,
                "{label}"
            );
            worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
            worker.enqueue(WorkerMsgCommon::Request(RequestId(3)));
            run_ticks(
                &mut worker,
                Time::from_ms(10.0),
                Time::from_ms(80.0),
                &mut events,
            );
            let done: Vec<RequestId> = events
                .iter()
                .map(|event| {
                    let WorkerEventCommon::RequestComplete { req, .. } = event;
                    *req
                })
                .collect();
            assert_eq!(done.len(), 4, "{label}");
            assert_eq!(hit(&store, 3), Some(hit_tokens), "{label}");
            let position = |id| done.iter().position(|&request| request == RequestId(id));
            assert_eq!(position(3) < position(2), round1_first, "{label}: {done:?}");
        }
    }

    #[test]
    fn a_hybrid_rank_stages_its_read_through_the_loading_area() {
        // A 1-token KV byte and a 10-byte recurrent state resumed at the
        // context's end. Session 7's 50-token round is evicted from HBM; its
        // next round reads the 50 tokens and the state back through HBM's
        // loading area and resumes at its end.
        let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 51, 10.0);
        let layout = contract::kv_layout::KvCacheLayout::new()
            .with_part(contract::kv_layout::KvCachePart::per_token(
                "kv",
                1,
                contract::kv_layout::KvPrecision::FP8_E4M3,
            ))
            .with_part(contract::kv_layout::KvCachePart::per_request(
                "gdn",
                10,
                contract::kv_layout::KvPrecision::FP8_E4M3,
            ));
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel {
                kv_layout: Some(layout),
                ..FakeModel::for_ms(1.0)
            },
            WorkerConfig {
                attn_kv_bytes: 200,
                prefix_resume_points: Some(crate::worker::kv::PrefixResumePoints::ContextEnd),
                prefill_chunk_alignment: Some(crate::worker::config::PrefillChunkAlignment::Plain),
                prefix_tier_loading_area: 0.4,
                ..rank_tiers_config()
            },
        );
        assert!(worker.kv_store.stages_tier_reads());
        let mut events = Vec::new();
        for (id, from) in [(0, 0.0), (1, 4.0), (2, 10.0)] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            run_ticks(
                &mut worker,
                Time::from_ms(from),
                Time::from_ms(from + 5.0),
                &mut events,
            );
        }
        assert_eq!(events.len(), 3);
        assert_eq!(hit(&store, 2), Some(50));
    }
}
