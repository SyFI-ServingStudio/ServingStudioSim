//! What happens to one request at each step of a chunked prefill: queueing,
//! admission, a chunk, the first token, retraction. Plain functions; the
//! worker that calls them decides when.

use common::{RequestId, RequestRecord, Time};
use crate::worker::config::DecodeRetractionPolicy;
use crate::worker::kv::{KvCacheStore, ResolvedPrefillContext};
use crate::worker::shared::context::WorkerContext;

use super::fresh_reads::FreshReads;
use super::request_ingress::LifecycleStages;
use super::{AdmissionCandidate, Deadline, EnqueueSequence, PendingOrderPolicy};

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
pub(in crate::worker) fn requeue_retracted<P: PendingOrderPolicy>(
    queue: &mut Deadline<P>,
    queue_context: &mut P::Context,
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
        DecodeRetractionPolicy::Length => queue.push(candidate, queue_context),
        DecodeRetractionPolicy::Fcfs => queue.push_front(candidate, queue_context),
    }
}
