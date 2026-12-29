//! Chunked prefill with speculative decode: every running request verifies a
//! window of drafted tokens per iteration and keeps the ones accepted.
//!
//! [`SpeculativeFlow`] is one iteration from start to end: form the batch, run
//! it, settle each rank. Two workers call it, so a request decodes the same in
//! both:
//!
//! - [`SpeculativeWorker`] prefills every request here;
//! - [`PdSpeculativeDecodeWorker`] is a PD decode instance. A prefill instance
//!   hands it requests with their KV ([`Handoffs`]): each is placed on a rank
//!   as a new request is, pulls its KV into that rank and enters decode. A
//!   request sent here directly, or retracted from decode, prefills here.
//!
//! Each attention DP rank is one engine with its own queue, started prompts
//! and budget, scheduled as in `chunked_prefill_worker.rs`. What speculation
//! adds, per rank:
//!
//! - a running request takes its whole verify window out of the batch cap, and
//!   every scheduled request also takes the drafter's slots;
//! - a prompt starts only if its first verify, one iteration later, will fit
//!   the cap beside those of the requests already running;
//! - the model may cap the requests running at once;
//! - with DSA context parallelism long chunks run across the ranks
//!   (`dsa_placement.rs`).

use common::{IdMap, RequestId, SessionInput, Time, WorkerId};
use contract::{SpeculativeArchInput, SpeculativeUnifiedModel};
use crate::worker::admission::bounded_future::{footprint_if_fits, BoundedFuture};
use crate::worker::admission::dsa_placement::DsaPlacement;
use crate::worker::admission::external_decode::ExternalDecode;
use crate::worker::admission::fresh_reads::{FreshReads, FreshSource, HeadPass, PolicyQueue};
use crate::worker::admission::handoffs::{Handoff, Handoffs};
use crate::worker::admission::placement::SessionPlacement;
use crate::worker::admission::prefill_rank::Rank;
use crate::worker::admission::request_steps::{
    choose_rank, finish_prefill, make_decode_room, prefill_budgets, queue_new_request,
    record_admission, record_chunk, refresh_queue, LifecycleStages, RankPrompts,
};
use crate::worker::admission::started_order::{Admitted, FillPrefillBudget, FreshGate};
use crate::worker::admission::{
    AdmissionCandidate, BudgetTally, ChunkEndAlignment, EnqueueSequence, MicrobatchBudget,
    PendingOrderPolicy, Queued, SpeculativeDecodeCompletion, StartedOrder,
};
use crate::worker::config::BatchPolicy;
use crate::worker::execution::{IterModelExecution, SpeculativeIterExecution};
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
    /// Verify rows every running decode adds to an iteration that prefills.
    pub(super) decode_rows: u32,
    /// Cap tokens each scheduled request takes besides its own rows
    /// (`SpeculativeUnifiedModel::drafting_slots_per_request`).
    pub(super) drafting_slots: u32,
    /// DSA context-parallel placement; `None`: every chunk runs on its rank.
    pub(super) dsa_cp: Option<DsaPlacement>,
    pub(super) stages: LifecycleStages,
    /// The admitted requests still prefilling, and whether each reprocesses a
    /// retracted one.
    pub(super) prefilling: IdMap<RequestId, bool>,
}

/// What a rank may still start in the iteration being formed, beyond its
/// budget and KV.
pub(super) struct StartSlots {
    /// `false` after a retracting decode step (vLLM admits nothing then).
    admits: bool,
    /// Requests whose first verify, next iteration, still fits the batch cap.
    verifies: u32,
    /// Requests under the model's running cap (`None`: no cap).
    running: Option<u32>,
}

pub(super) struct SpeculativeFlow<M: SpeculativeUnifiedModel> {
    pub(super) context: WorkerContext,
    pub(super) kv_store: KvCacheStore,
    pub(super) execution: SpeculativeIterExecution<M>,
    pub(super) prompts: Prompts,
    pub(super) placement: SessionPlacement,
    pub(super) enqueue_sequence: EnqueueSequence,
    pub(super) batch_policy: BatchPolicy,
    pub(super) decode: SpeculativeDecodeCompletion,
    /// The most requests one rank runs at once, started prompts included
    /// (`SpeculativeUnifiedModel::max_running_requests`).
    pub(super) max_running_requests: Option<u32>,
    /// Per-minute share of full-cap budgets, kept when the budget varies.
    pub(super) tally: Option<BudgetTally>,
    pub(super) batch_plan: IterBatchPlan,
    pub(super) input: SpeculativeArchInput,
    pub(super) iterations: u64,
    /// When the batch on the GPU ends.
    pub(super) compute_end: Option<Time>,
}

impl<M: SpeculativeUnifiedModel> SpeculativeFlow<M> {
    /// Place a new request on a rank and let it wait there.
    /// `waiting_elsewhere`: a rank's requests that wait outside its queue.
    fn accept(&mut self, request: RequestId, waiting_elsewhere: impl Fn(usize) -> u32) {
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
    fn form_batch(&mut self, now: Time) -> bool {
        let ranks = self.kv_store.num_partitions() as u16;
        for (rank, prompts) in self.prompts.ranks.iter_mut().enumerate() {
            refresh_queue(&mut prompts.queue, &self.kv_store, rank as u16, now);
        }
        self.batch_plan
            .reset_decode_participation(usize::from(ranks), true);
        if let Some(dsa_cp) = &mut self.prompts.dsa_cp {
            dsa_cp.begin_formation(&mut self.batch_plan);
        }

        // vLLM schedules running decodes first, each claiming KV for its next
        // step, and admits nothing in a step that retracted. SGLang checks
        // decode room only on the decode-only steps it runs, below.
        let mixes = self.batch_policy == BatchPolicy::Mix;
        let retracted = mixes && self.has_decode() && self.make_decode_room(now);
        let mut has_decode = self.has_decode();
        let cap = self.prompts.max_batch_tokens;
        let decode_tokens = self.prompts.decode_rows + self.prompts.drafting_slots;
        let budgets = prefill_budgets(
            &self.kv_store,
            &self.prompts.ranks,
            self.prompts.budget,
            cap,
            if mixes { decode_tokens } else { 0 },
            self.tally.as_mut(),
            now,
        );
        for (rank, budget) in (0..ranks).zip(budgets) {
            let mut slots = self.start_slots(rank, !retracted);
            self.prompts.fill_prefill(
                self.prompts.started_order,
                &mut self.kv_store,
                &self.context,
                rank,
                &mut slots,
                budget,
                now,
            );
        }
        self.prompts
            .place_context_parallel(&mut self.kv_store, &mut self.batch_plan, now);

        let mut has_prefill = false;
        for rank in 0..ranks {
            if self.kv_store.has_prefill_admit(rank) {
                has_prefill = true;
                self.batch_plan.set_partition_runs_decode(rank, mixes);
            }
        }
        if !mixes && !has_prefill && has_decode {
            self.make_decode_room(now);
            has_decode = self.has_decode();
        }

        let runs = has_decode || has_prefill;
        if runs {
            self.note_planned();
        } else if self.prompts.ranks.iter().all(RankPrompts::is_empty) {
            // SGLang resets its estimate only once nothing runs or waits
            // (`Scheduler::on_idle`); a blocked waiting request holds it.
            if let Some(bounded) = &mut self.prompts.bounded {
                bounded.reset();
            }
        }
        self.iterations += u64::from(runs);
        runs
    }

    fn start_slots(&self, rank: u16, admits: bool) -> StartSlots {
        let prompts = &self.prompts;
        let started = &prompts.ranks[usize::from(rank)].started;
        let decoding = self.kv_store.live_decode_count(rank);
        // A started prompt keeps the verify it will need until it finishes.
        let will_verify = started
            .iter()
            .filter(|candidate| candidate.remaining_output_tokens > 1)
            .count() as u32;
        let verifies = prompts.max_batch_tokens
            / (self.decode.query_tokens_per_request() + prompts.drafting_slots);
        StartSlots {
            admits,
            verifies: verifies
                .saturating_sub(decoding)
                .saturating_sub(will_verify),
            running: self.max_running_requests.map(|most| {
                most.saturating_sub(decoding)
                    .saturating_sub(started.len() as u32)
            }),
        }
    }

    /// Retract decodes until the next verify of every running one fits, each
    /// going back to its rank's queue. `false`: nothing retracted.
    fn make_decode_room(&mut self, now: Time) -> bool {
        make_decode_room(
            self.prompts.bounded.as_mut(),
            &mut self.prompts.ranks,
            &mut self.enqueue_sequence,
            &mut self.kv_store,
            &self.context,
            self.decode.query_tokens_per_request(),
            self.prompts.stages,
            now,
        )
    }

    /// Note on each request what the batch just formed computes for it.
    fn note_planned(&self) {
        let query_width = self.decode.query_tokens_per_request();
        let mut store = self.context.requests.borrow_mut();
        for rank in 0..self.kv_store.num_partitions() as u16 {
            for request in self.kv_store.prefill_admits(rank) {
                let observation = store[request]
                    .telemetry
                    .speculative
                    .get_or_insert_with(Default::default);
                observation.query_width = query_width;
                observation.pending_prefill = Some(
                    self.kv_store
                        .resolved_prefill_context(request)
                        .active_chunk(),
                );
            }
            if self.batch_plan.partition_runs_decode(rank) {
                for (request, resident) in self.kv_store.decode_members(rank) {
                    let observation = store[request]
                        .telemetry
                        .speculative
                        .get_or_insert_with(Default::default);
                    observation.query_width = query_width;
                    observation.pending_decode =
                        Some((resident, self.decode.query_tokens_at(resident)));
                }
            }
        }
    }

    /// Run the batch just formed; returns when it ends.
    fn run_batch(&mut self, now: Time) -> Time {
        self.execution.build_iteration_input(
            &self.kv_store,
            &self.context.requests,
            &self.batch_plan,
            &mut self.input,
        );
        let end = now
            + self
                .execution
                .evaluate_iteration(&self.input, self.iterations, now);
        self.compute_end = Some(end);
        end
    }

    /// The batch ended: retire `rank`'s verified tokens and account its
    /// chunks. Returns the finished requests, for the worker to release.
    fn settle_rank(&mut self, rank: u16, now: Time) -> Vec<RequestId> {
        let stages = self.prompts.stages;
        let mut finished = Vec::new();
        if self.batch_plan.partition_runs_decode(rank) {
            self.decode.complete_decodes(
                &mut self.kv_store,
                rank,
                &self.context,
                &mut finished,
                stages.done,
                now,
            );
        }
        let chunks: Vec<RequestId> = self.kv_store.prefill_admits(rank).collect();
        for request in chunks {
            let reprocessed = self.prompts.prefilling[&request];
            let resolved = self.kv_store.resolved_prefill_context(request);
            let tokens = resolved.active_chunk().1;
            self.kv_store.complete_prefill_chunk(request);
            let resolved = self.kv_store.resolved_prefill_context(request);
            let prefilled = resolved.remaining_prefill_tokens() == 0;
            if let Some(dsa_cp) = &mut self.prompts.dsa_cp {
                dsa_cp.complete_chunk(&mut self.kv_store, request, prefilled);
            }
            {
                let record = &mut self.context.requests.borrow_mut()[request];
                record_chunk(record, tokens, reprocessed);
                let observation = record
                    .telemetry
                    .speculative
                    .get_or_insert_with(Default::default);
                observation.query_width = self.decode.query_tokens_per_request();
                observation.prefill_chunks += 1;
                observation.pending_prefill = None;
            }
            if !prefilled {
                continue;
            }
            self.prompts.prefilling.remove(&request);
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
        self.kv_store.clear_prefill_admits(rank);
        if let Some(bounded) = &mut self.prompts.bounded {
            for &request in &finished {
                bounded.leave(request);
            }
        }
        finished
    }

    fn has_decode(&self) -> bool {
        (0..self.kv_store.num_partitions() as u16).any(|rank| self.kv_store.has_live_decode(rank))
    }

    /// `queued_elsewhere`: requests that wait outside the ranks' queues.
    fn status(&self, queued_elsewhere: u32) -> WorkerStatus {
        let queued: usize = self.prompts.ranks.iter().map(|p| p.queue.len()).sum();
        WorkerStatus {
            queued_requests: (queued + self.prompts.reads.len()) as u32 + queued_elsewhere,
            active_requests: (0..self.kv_store.num_partitions() as u16)
                .map(|rank| self.kv_store.status_active(rank))
                .sum(),
        }
    }

    /// When to look again after nothing could run. A request whose host-tier
    /// read runs can do nothing before it lands.
    fn idle_until(&self, status: WorkerStatus, now: Time) -> Option<Time> {
        if status.active_requests > 0
            || status.queued_requests > self.prompts.reads.reading() as u32
        {
            Some(now)
        } else {
            self.kv_store.next_tier_landing()
        }
    }
}

impl Prompts {
    fn note_scheduled(&mut self, rank: u16, candidate: AdmissionCandidate) {
        if let Some(dsa_cp) = &mut self.dsa_cp {
            dsa_cp.note_scheduled(rank, candidate);
        }
    }

    /// Run the long chunks just scheduled across the ranks. The short ones
    /// this delays go back among their rank's started prompts.
    fn place_context_parallel(
        &mut self,
        kv_store: &mut KvCacheStore,
        batch_plan: &mut IterBatchPlan,
        now: Time,
    ) {
        let Some(dsa_cp) = &mut self.dsa_cp else {
            return;
        };
        for (rank, candidate) in dsa_cp.place(kv_store, batch_plan, now) {
            let started = &mut self.ranks[usize::from(rank)].started;
            if !started
                .iter()
                .any(|other| other.request_id == candidate.request_id)
            {
                started.push(candidate);
            }
        }
    }
}

/// What the started-against-queued orders (`started_order.rs`) call.
impl FillPrefillBudget for Prompts {
    type Step = StartSlots;

    fn is_overdue(&self, rank: u16, arrival: Time, now: Time) -> bool {
        self.ranks[usize::from(rank)].queue.is_overdue(arrival, now)
    }

    fn splits_by_class(&self, rank: u16) -> bool {
        self.ranks[usize::from(rank)].queue.splits_by_class()
    }

    fn rank_of(&self, rank: u16, request: RequestId, remaining: u32, now: Time) -> Option<Rank> {
        self.ranks[usize::from(rank)]
            .queue
            .rank_of(request, remaining, now)
    }

    fn pads(&self, rank: u16) -> bool {
        self.ranks[usize::from(rank)].queue.pads()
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
        slots: &mut StartSlots,
        budget: u32,
        now: Time,
        gate: FreshGate,
    ) -> Admitted {
        let mut no_context = ();
        if kv_store.stages_tier_reads() && gate.queues.takes_pending() {
            let queue = &mut self.ranks[usize::from(rank)].queue;
            self.reads
                .start_staged_reads(rank, queue, &mut no_context, kv_store, now);
        }
        let mut pass = HeadPass::new(gate.queues);
        let mut finished = 0;
        let mut left = budget;
        while slots.admits && left > self.drafting_slots && slots.running != Some(0) {
            let queue = &mut self.ranks[usize::from(rank)].queue;
            let queue = &mut PolicyQueue::new(queue, &mut no_context);
            let Some((source, candidate)) = self
                .reads
                .next_admissible(rank, queue, kv_store, &mut pass, now)
            else {
                break;
            };
            let will_verify = candidate.remaining_output_tokens > 1;
            if will_verify && slots.verifies == 0 {
                break;
            }
            let resolved = kv_store.preview_prefill_context(
                rank,
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            );
            let remaining = resolved.remaining_prefill_tokens();
            let head_rank = queue.rank_from(source);
            let pending = source == FreshSource::Queued(Queued::Pending);
            // A prompt whose first chunk cannot end on a checkpoint boundary
            // within the budget stops admission (vLLM breaks its waiting loop
            // here rather than skipping ahead).
            let chunk = gate.first_chunk(pending, remaining, head_rank, finished, || {
                self.budget.chunk_tokens(
                    resolved,
                    left - self.drafting_slots,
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
            if let Some(running) = &mut slots.running {
                *running -= 1;
            }
            slots.verifies -= u32::from(will_verify);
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
            self.note_scheduled(rank, candidate);
            left -= tokens + self.drafting_slots;
            if tokens < remaining {
                self.ranks[usize::from(rank)].started.push(candidate);
            } else {
                finished += 1;
            }
        }
        let queue = &mut self.ranks[usize::from(rank)].queue;
        pass.end(&mut PolicyQueue::new(queue, &mut no_context));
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
            budget.saturating_sub(self.drafting_slots),
            self.chunk_end_alignment,
            self.max_batch_tokens,
        );
        if tokens == 0 {
            return (0, 0);
        }
        kv_store.schedule_prefill_chunk(candidate.request_id, rank, tokens);
        self.note_scheduled(rank, candidate);
        (tokens, tokens + self.drafting_slots)
    }
}

/// A speculating engine that prefills every request it decodes.
pub struct SpeculativeWorker<M: SpeculativeUnifiedModel> {
    pub(super) flow: SpeculativeFlow<M>,
    /// The decode runs elsewhere: a request completes at its first token and
    /// its context comes back later. Not vLLM.
    pub(super) external_decode: Option<ExternalDecode>,
}

impl<M: SpeculativeUnifiedModel> SpeculativeWorker<M> {
    /// The batch ended: emit its tokens, then release what finished.
    fn settle(&mut self, events: &mut Vec<WorkerEventCommon>, now: Time) {
        for rank in 0..self.flow.kv_store.num_partitions() as u16 {
            for request in self.flow.settle_rank(rank, now) {
                let kv_store = &mut self.flow.kv_store;
                match &mut self.external_decode {
                    Some(external_decode) => external_decode.release(kv_store, request, rank, now),
                    None => kv_store.release_retaining_prefix(request, rank, now),
                }
                events.push(WorkerEventCommon::RequestComplete {
                    worker: self.flow.context.id,
                    req: request,
                });
            }
            self.flow.kv_store.sample_submit(rank, now);
            if let Some(external_decode) = &mut self.external_decode {
                external_decode.hand_back(&mut self.flow.kv_store, rank, now);
            }
        }
    }
}

impl<M: SpeculativeUnifiedModel> IterWorker for SpeculativeWorker<M> {
    type Msg = WorkerMsgCommon;
    type Event = WorkerEventCommon;

    fn id(&self) -> WorkerId {
        self.flow.context.id
    }

    fn enqueue(&mut self, WorkerMsgCommon::Request(request): WorkerMsgCommon) {
        if let Some(external_decode) = &mut self.external_decode {
            let record = &mut self.flow.context.requests.borrow_mut()[request];
            external_decode.accept(request, &mut record.request.definition);
        }
        self.flow.accept(request, |_| 0);
    }

    fn tick(&mut self, now: Time, events: &mut Vec<WorkerEventCommon>) -> Option<Time> {
        if let Some(end) = self.flow.compute_end {
            if now < end {
                return Some(end);
            }
            self.flow.compute_end = None;
            self.settle(events, now);
        }
        self.flow.prompts.reads.land(&mut self.flow.kv_store, now);
        if self.flow.form_batch(now) {
            return Some(self.flow.run_batch(now));
        }
        self.flow.idle_until(self.status(), now)
    }

    fn status(&self) -> WorkerStatus {
        self.flow.status(0)
    }

    fn retained_prefix_tokens(&self, session_input: SessionInput) -> u32 {
        self.flow.kv_store.retained_prefix_tokens(session_input)
    }
}

/// A PD decode instance of the same engine.
pub struct PdSpeculativeDecodeWorker<M: SpeculativeUnifiedModel> {
    pub(super) flow: SpeculativeFlow<M>,
    pub(super) handoffs: Handoffs,
}

impl<M: SpeculativeUnifiedModel> PdSpeculativeDecodeWorker<M> {
    /// Place a handed-off request now, as a new one would be: the rank whose
    /// GPUs receive the pull.
    fn accept_handoff(&mut self, handoff: Handoff) {
        let session = self.flow.context.requests.borrow()[handoff.request]
            .request
            .definition
            .session;
        let rank = choose_rank(
            &mut self.flow.placement,
            &self.flow.prompts.ranks,
            &self.flow.kv_store,
            session,
            |rank| self.handoffs.waiting_on(rank),
        );
        self.handoffs
            .queue(rank as u16, handoff, &self.flow.context);
    }

    /// Take the landed pulls into decode, where FCFS retraction counts them
    /// from now, and start the pulls that fit.
    fn advance_handoffs(&mut self, events: &mut Vec<PdDecodeEvent>, now: Time) {
        let mut entered_decode = Vec::new();
        self.handoffs.advance(
            &mut self.flow.kv_store,
            &self.flow.context,
            events,
            &mut entered_decode,
            now,
        );
        if let Some(bounded) = &mut self.flow.prompts.bounded {
            for request in entered_decode {
                bounded.enter(request);
            }
        }
    }

    /// The batch ended: emit its tokens, then release what finished.
    fn settle(&mut self, events: &mut Vec<PdDecodeEvent>, now: Time) {
        for rank in 0..self.flow.kv_store.num_partitions() as u16 {
            for request in self.flow.settle_rank(rank, now) {
                self.handoffs.release(
                    &mut self.flow.kv_store,
                    &self.flow.context,
                    request,
                    rank,
                    events,
                    now,
                );
                events.push(PdDecodeEvent::RequestComplete {
                    worker: self.flow.context.id,
                    req: request,
                });
            }
            self.flow.kv_store.sample_submit(rank, now);
        }
    }
}

impl<M: SpeculativeUnifiedModel> IterWorker for PdSpeculativeDecodeWorker<M> {
    type Msg = PdDecodeMsg;
    type Event = PdDecodeEvent;

    fn id(&self) -> WorkerId {
        self.flow.context.id
    }

    fn enqueue(&mut self, msg: PdDecodeMsg) {
        match msg {
            PdDecodeMsg::Request(request) => {
                let handoffs = &self.handoffs;
                self.flow.accept(request, |rank| handoffs.waiting_on(rank));
            }
            PdDecodeMsg::Handoff {
                req,
                source,
                tokens,
                prefill_worker,
            } => self.accept_handoff(Handoff {
                request: req,
                source: Some(source),
                context_tokens: tokens,
                prefill_worker,
                early: false,
                reservable: true,
            }),
            PdDecodeMsg::EarlyHandoff {
                req,
                source,
                tokens,
                prefill_worker,
                reservable,
            } => self.accept_handoff(Handoff {
                request: req,
                source,
                context_tokens: tokens,
                prefill_worker,
                early: true,
                reservable,
            }),
            // The prefill holds the context again: free the one kept for it.
            PdDecodeMsg::WritebackLanded { req, at } => self.flow.kv_store.drop_handoff(req, at),
        }
    }

    fn tick(&mut self, now: Time, events: &mut Vec<PdDecodeEvent>) -> Option<Time> {
        if let Some(end) = self.flow.compute_end {
            if now < end {
                return Some(end);
            }
            self.flow.compute_end = None;
            self.settle(events, now);
        }
        self.flow.prompts.reads.land(&mut self.flow.kv_store, now);
        self.advance_handoffs(events, now);
        if self.flow.form_batch(now) {
            return Some(self.flow.run_batch(now));
        }
        self.flow.idle_until(self.status(), now)
    }

    fn status(&self) -> WorkerStatus {
        self.flow.status(self.handoffs.waiting())
    }

    fn retained_prefix_tokens(&self, session_input: SessionInput) -> u32 {
        self.flow.kv_store.retained_prefix_tokens(session_input)
    }
}
