//! What happens to one request at each step of its prefill: queueing,
//! admission, a chunk, the first token, retraction. Plain functions; the
//! worker that calls them decides when.

use common::{AfdStage, PdStage, RequestId, RequestRecord, SessionInput, Time, UnifiedStage};
use crate::worker::config::DecodeRetractionPolicy;
use crate::worker::kv::{KvCacheStore, ResolvedPrefillContext};
use crate::worker::shared::context::WorkerContext;

use super::bounded_future::BoundedFuture;
use super::fresh_reads::FreshReads;
use super::placement::SessionPlacement;
use super::{
    AdmissionCandidate, BudgetTally, Deadline, EnqueueSequence, MicrobatchBudget, PendingOrder,
    PendingOrderPolicy,
};

/// The stage codes a worker stamps, in its deployment's vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LifecycleStages {
    pub pending: u16,
    pub prefill: u16,
    pub decode: u16,
    pub done: u16,
}

impl LifecycleStages {
    /// A worker that both prefills and decodes its requests.
    pub(crate) const UNIFIED: Self = Self {
        pending: UnifiedStage::Pending as u16,
        prefill: UnifiedStage::Prefill as u16,
        decode: UnifiedStage::Decode as u16,
        done: UnifiedStage::Done as u16,
    };
    /// Either pool of a PD deployment.
    pub(crate) const PD: Self = Self {
        pending: PdStage::PendingPrefill as u16,
        prefill: PdStage::Prefill as u16,
        decode: PdStage::Decode as u16,
        done: PdStage::Done as u16,
    };
    /// The attention pool of an AFD deployment.
    pub(crate) const AFD: Self = Self {
        pending: AfdStage::Pending as u16,
        prefill: AfdStage::Prefill as u16,
        decode: AfdStage::Decode as u16,
        done: AfdStage::Done as u16,
    };
}

/// One rank's prompts.
pub(in crate::worker) struct RankPrompts {
    pub(in crate::worker) queue: Deadline<PendingOrder>,
    /// Prompts that have started and still have prefill tokens to schedule, in
    /// start order.
    pub(in crate::worker) started: Vec<AdmissionCandidate>,
}

impl RankPrompts {
    /// Count actual chunks, including continuations, after the batch is final.
    pub(in crate::worker) fn note_prefill(&mut self, kv: &KvCacheStore, rank: u16) {
        self.queue.note_prefill(|| {
            kv.prefill_admits(rank)
                .map(|request| u64::from(kv.resolved_prefill_context(request).active_chunk().1))
                .sum()
        });
    }

    pub(in crate::worker) fn is_empty(&self) -> bool {
        self.queue.len() == 0 && self.started.is_empty()
    }
}

/// The rank a new request goes to ([`SessionPlacement::place`]).
/// `waiting_elsewhere`: a rank's requests that wait outside its queue.
pub(in crate::worker) fn choose_rank(
    placement: &mut SessionPlacement,
    ranks: &[RankPrompts],
    kv_store: &KvCacheStore,
    session: SessionInput,
    waiting_elsewhere: impl Fn(usize) -> u32,
) -> usize {
    placement.place(
        kv_store,
        session,
        |rank| prefill_backlog_tokens(kv_store, &ranks[rank].queue, &ranks[rank].started),
        |rank| {
            u32::try_from(ranks[rank].queue.len()).expect("pending queue exceeds u32")
                + waiting_elsewhere(rank)
        },
    )
}

/// A request that just arrived, as its queue orders it, and stamped pending.
pub(in crate::worker) fn new_candidate(
    enqueue_sequence: &mut EnqueueSequence,
    kv_store: &KvCacheStore,
    context: &WorkerContext,
    request: RequestId,
    pending_stage: u16,
) -> AdmissionCandidate {
    let record = &mut context.requests.borrow_mut()[request];
    let arrival_time = record.request.core.arrival_time;
    context.stamp_stage(record, arrival_time, pending_stage);
    let definition = &record.request.definition;
    let session = definition.session;
    enqueue_sequence.freeze(
        request,
        definition.prompt_tokens,
        definition
            .target_output_tokens
            .saturating_sub(record.progress.output_tokens_emitted),
        session,
        session.session_start_or(arrival_time),
        kv_store.resident_prefix_tokens(definition.prompt_tokens, session),
    )
}

/// Place a new request on a rank and queue it there; it keeps that rank.
#[allow(clippy::too_many_arguments)]
pub(in crate::worker) fn queue_new_request(
    placement: &mut SessionPlacement,
    ranks: &mut [RankPrompts],
    enqueue_sequence: &mut EnqueueSequence,
    kv_store: &KvCacheStore,
    context: &WorkerContext,
    request: RequestId,
    stages: LifecycleStages,
    waiting_elsewhere: impl Fn(usize) -> u32,
) {
    let record = &mut context.requests.borrow_mut()[request];
    let arrival_time = record.request.core.arrival_time;
    context.stamp_stage(record, arrival_time, stages.pending);
    let definition = &record.request.definition;
    let session = definition.session;
    let rank = choose_rank(placement, ranks, kv_store, session, waiting_elsewhere);
    let candidate = enqueue_sequence.freeze(
        request,
        definition.prompt_tokens,
        definition.target_output_tokens,
        session,
        session.session_start_or(arrival_time),
        kv_store.reusable_prefix_tokens(rank as u16, definition.prompt_tokens, session),
    );
    ranks[rank].queue.push_arrived(candidate, arrival_time);
}

/// A worker's running cap, checked: a cap of 0 would admit nothing, ever.
pub(in crate::worker) fn running_cap(most: Option<u32>) -> Option<u32> {
    assert!(most != Some(0), "a running-request cap must be positive");
    most
}

/// How many more requests `rank` may start under the worker's running cap.
/// Every admitted request counts until it leaves (vLLM's `len(self.running)`).
pub(in crate::worker) fn starts_left(
    max_running_requests: Option<u32>,
    kv_store: &KvCacheStore,
    rank: u16,
) -> u32 {
    max_running_requests.map_or(u32::MAX, |most| {
        most.saturating_sub(kv_store.status_active(rank))
    })
}

/// Each rank's prefill budget: what its decodes, at `decode_tokens` each,
/// leave of the batch cap, less if `rules` say so.
pub(in crate::worker) fn prefill_budgets(
    kv_store: &KvCacheStore,
    ranks: &[RankPrompts],
    rules: MicrobatchBudget,
    cap: u32,
    decode_tokens: u32,
    mut tally: Option<&mut BudgetTally>,
    now: Time,
) -> Vec<u32> {
    let mut budgets: Vec<u32> = (0..ranks.len() as u16)
        .map(|rank| {
            cap.saturating_sub(
                kv_store
                    .live_decode_count(rank)
                    .saturating_mul(decode_tokens),
            )
        })
        .collect();
    if !rules.varies() {
        return budgets;
    }
    // Each rank follows its own late requests, or any rank's.
    let any_late = rules.late.is_some_and(|rule| rule.any_rank)
        && ranks.iter().any(|prompts| prompts.queue.has_late());
    let backlogs = rules.round_backlogs(
        ranks
            .iter()
            .map(|prompts| prefill_backlog_tokens(kv_store, &prompts.queue, &prompts.started)),
    );
    for (rank, budget) in budgets.iter_mut().enumerate() {
        let backlog = backlogs.get(rank).copied().unwrap_or(0);
        let late = any_late || ranks[rank].queue.has_late();
        let allowed = rules.rule_budget(backlog, 1, late, cap);
        if let Some(tally) = &mut tally {
            tally.record(now, allowed >= cap);
        }
        *budget = allowed.min(*budget);
    }
    budgets
}

/// Retract decodes until the next decode step fits ([`BoundedFuture::make_room`]),
/// each going back to its rank's queue. `false`: nothing retracted; under whole
/// footprints (`bounded` is `None`) every step fits.
#[allow(clippy::too_many_arguments)]
pub(in crate::worker) fn make_decode_room(
    bounded: Option<&mut BoundedFuture>,
    ranks: &mut [RankPrompts],
    enqueue_sequence: &mut EnqueueSequence,
    kv_store: &mut KvCacheStore,
    context: &WorkerContext,
    step_tokens: u32,
    stages: LifecycleStages,
    now: Time,
) -> bool {
    let Some(bounded) = bounded else {
        return false;
    };
    bounded.make_room(
        kv_store,
        context,
        step_tokens,
        now,
        |kv_store, rank, request, policy| {
            requeue_retracted(
                &mut ranks[usize::from(rank)].queue,
                enqueue_sequence,
                kv_store,
                context,
                request,
                policy,
                stages,
                now,
            )
        },
    )
}

/// Bring `partition`'s queue up to `now`: requests past the force-schedule
/// bound become overdue, and hits go first while held context is at risk. A
/// hit computes only its new tokens: its context is in HBM or a tier.
pub(in crate::worker) fn refresh_queue<P: PendingOrderPolicy>(
    queue: &mut Deadline<P>,
    kv_store: &KvCacheStore,
    partition: u16,
    now: Time,
) {
    queue.promote(now, |candidate| {
        kv_store.reusable_prefix_tokens(
            partition,
            candidate.fresh_prompt_tokens,
            candidate.session_input,
        )
    });
    if let Some(horizon) = queue.at_risk_horizon() {
        let at_risk =
            horizon > 0 && FreshReads::held_context_at_risk(partition, queue, kv_store, horizon);
        queue.set_hits_first(at_risk);
    }
}

/// A partition's prefill backlog: its started prompts' unscheduled tokens plus
/// its queued prompts' tokens, before any prefix hit.
pub(in crate::worker) fn prefill_backlog_tokens<P: PendingOrderPolicy>(
    kv_store: &KvCacheStore,
    queue: &Deadline<P>,
    started: &[AdmissionCandidate],
) -> u64 {
    let started: u64 = started
        .iter()
        .map(|candidate| {
            u64::from(
                kv_store
                    .resolved_prefill_context(candidate.request_id)
                    .remaining_prefill_tokens(),
            )
        })
        .sum();
    started + queue.queued_prompt_tokens()
}

/// `candidate` starts its prefill at the end of the prefix `resolved` found.
pub(in crate::worker) fn record_admission(
    context: &WorkerContext,
    candidate: AdmissionCandidate,
    resolved: ResolvedPrefillContext,
    stages: LifecycleStages,
    now: Time,
) {
    let mut store = context.requests.borrow_mut();
    store.mark_admitted(candidate.request_id);
    let record = &mut store[candidate.request_id];
    if candidate.retracted {
        record.begin_reprocessed_prefill(resolved.resident_prefix_tokens());
    } else {
        record.record_prefix_cache_hit_tokens(resolved.resident_prefix_tokens());
    }
    context.stamp_stage(record, now, stages.prefill);
}

/// A chunk of `tokens` ran; `reprocessed`: for a retracted request.
pub(in crate::worker) fn record_chunk(record: &mut RequestRecord, tokens: u32, reprocessed: bool) {
    if reprocessed {
        record.record_reprocessed_prefill_tokens(tokens);
    } else {
        record.progress.prefill_tokens_processed = record
            .progress
            .prefill_tokens_processed
            .checked_add(tokens)
            .expect("prefill progress overflows u32");
    }
}

/// Emit a finished prompt's first token and make it a resident decode; `true`
/// when that token was its last.
pub(in crate::worker) fn finish_prefill(
    kv_store: &mut KvCacheStore,
    context: &WorkerContext,
    request: RequestId,
    partition: u16,
    reprocessed: bool,
    stages: LifecycleStages,
    now: Time,
) -> bool {
    let (remaining_output_tokens, complete) = {
        let mut store = context.requests.borrow_mut();
        let record = &mut store[request];
        if reprocessed {
            record.complete_reprocessed_prefill();
            record.record_token(now, context.log_tokens());
        } else {
            record.record_first_token(now, context.log_tokens());
        }
        let complete = record.is_complete();
        let stage = if complete { stages.done } else { stages.decode };
        context.stamp_stage(record, now, stage);
        let target = record.request.definition.target_output_tokens;
        (
            target.saturating_sub(record.progress.output_tokens_emitted),
            complete,
        )
    };
    kv_store.finish_chunked_prefill(request, partition, remaining_output_tokens);
    complete
}

/// Put a retracted request back in its partition's queue, its prompt now
/// including the outputs it emitted.
#[allow(clippy::too_many_arguments)]
fn requeue_retracted(
    queue: &mut Deadline<PendingOrder>,
    enqueue_sequence: &mut EnqueueSequence,
    kv_store: &KvCacheStore,
    context: &WorkerContext,
    request: RequestId,
    retraction_policy: DecodeRetractionPolicy,
    stages: LifecycleStages,
    now: Time,
) {
    let mut store = context.requests.borrow_mut();
    let record = &mut store[request];
    record.record_retraction();
    context.stamp_stage(record, now, stages.pending);
    let emitted = record.progress.output_tokens_emitted;
    let definition = &record.request.definition;
    let input_tokens = definition
        .prompt_tokens
        .checked_add(emitted)
        .expect("reprocessed input length overflow");
    let candidate = enqueue_sequence.freeze_retracted(
        request,
        input_tokens,
        definition.target_output_tokens.saturating_sub(emitted),
        definition.session,
        definition
            .session
            .session_start_or(record.request.core.arrival_time),
        kv_store.resident_prefix_tokens(input_tokens, definition.session),
    );
    match retraction_policy {
        DecodeRetractionPolicy::Length => queue.push(candidate),
        DecodeRetractionPolicy::Fcfs => queue.push_front(candidate),
    }
}
