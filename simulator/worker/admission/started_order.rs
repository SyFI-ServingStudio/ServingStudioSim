//! Order in which a chunked-prefill lifecycle fills one partition's prefill
//! budget from its started prompts and its pending queue.
//!
//! vLLM schedules every started prompt's next chunk, in start order, before it
//! looks at the waiting queue ([`StartedOrder::StartOrder`]), so a short prompt
//! that arrives behind a long one waits for all of its chunks. Under
//! [`StartedOrder::ShortestRemaining`] (srpt, not vLLM) a queued prompt with no
//! more tokens left than a started one goes first, and the reverse. The pending
//! order must offer its shortest prompt first (`shortest-prefill-first`); srpt
//! only merges it with the started prompts, sorted by remaining tokens.
//! Requests past the force-schedule bound (`Deadline`) go before all: queued
//! ones, then started ones by arrival. While the queue splits by cost class
//! (`HitsFirst`), srpt runs that order once per class, hits (a context held in
//! HBM or a tier) before misses ([`FillPrefillBudget::fill_prefill_by_class`]).
//! Under [`StartedOrder::Ranked`] one time-varying key (`prefill_rank.rs`)
//! orders started and queued prompts alike, optionally with the pad rule on
//! chunks that do not finish their request.
//!
//! One partition at a time. The pipeline head (one partition) and the
//! whole-iteration chunked-prefill lifecycle (one per attention DP rank, each
//! rank an engine with its own scheduler) supply the primitives through
//! [`FillPrefillBudget`] and share [`FillPrefillBudget::fill_prefill`].

use crate::worker::kv::KvCacheStore;
use common::Time;
use crate::worker::shared::context::WorkerContext;

use super::policy::QueueAccess;
use super::prefill_rank::Rank;
use super::AdmissionCandidate;

/// Started-prompt order of a chunked-prefill lifecycle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StartedOrder {
    /// Started prompts in start order, before any queued prompt (vLLM).
    #[default]
    StartOrder,
    /// Shortest remaining prefill first across started and queued prompts.
    ShortestRemaining,
    /// Smallest rank key first across started and queued prompts; the pending
    /// queue must be in ranked mode (`Deadline::with_rank`).
    Ranked,
}

/// Started prompts with their sort key.
type Keyed = Vec<(u64, AdmissionCandidate)>;

/// Which queued prompts one fresh-admission pass may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::worker) struct FreshGate {
    /// The queues the pass reads (`Deadline::peek_head`); a lifecycle's landed
    /// reads come with the pending order.
    pub(in crate::worker) queues: QueueAccess,
    /// A pending prompt with more prefill tokens left stops the pass.
    pub(in crate::worker) no_longer_than: Option<u32>,
    /// Ranked mode; see [`RankedGate`].
    pub(in crate::worker) ranked: Option<RankedGate>,
}

/// Ranked mode's gate: queued prompts with a key of at most `bound`. With
/// `finished` (the pad rule), the number of requests the step already
/// finishes: a prompt whose chunk would not finish it and whose weight is at
/// most the step's finishing count stops the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::worker) struct RankedGate {
    pub(in crate::worker) bound: u64,
    pub(in crate::worker) finished: Option<u32>,
}

/// What one fresh-admission pass took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::worker) struct Admitted {
    /// Budget taken.
    pub taken: u32,
    /// Admitted prompts whose whole prefill is in this step.
    pub finished: u32,
}

impl FreshGate {
    /// Overdue requests only.
    pub(in crate::worker) const OVERDUE: Self = Self::of(QueueAccess::Overdue);
    /// Overdue requests, then the pending order.
    pub(in crate::worker) const ANY: Self = Self::of(QueueAccess::All);

    pub(in crate::worker) const fn of(queues: QueueAccess) -> Self {
        Self {
            queues,
            no_longer_than: None,
            ranked: None,
        }
    }

    /// Ranked mode: every queued request, keyed (see [`RankedGate`]).
    pub(in crate::worker) const fn ranked(bound: u64, finished: Option<u32>) -> Self {
        Self {
            ranked: Some(RankedGate { bound, finished }),
            ..Self::ANY
        }
    }

    /// `self`, stopping at a pending prompt with more than `bound` tokens left.
    pub(in crate::worker) const fn no_longer_than(self, bound: u32) -> Self {
        Self {
            no_longer_than: Some(bound),
            ..self
        }
    }

    /// Whether the pass may take a queued head with `remaining` prefill
    /// tokens; `pending`: it comes from the pending order. `head` is the
    /// queued head's rank in ranked mode.
    fn admits(self, pending: bool, remaining: u32, head: Option<Rank>) -> bool {
        if let Some(ranked) = self.ranked {
            return head.is_none_or(|rank| rank.key <= ranked.bound);
        }
        !pending || self.no_longer_than.is_none_or(|bound| remaining <= bound)
    }

    /// The first chunk of a queued head with `remaining` prefill tokens, or
    /// `None` when the pass stops at it: the gate does not admit it, no chunk
    /// fits, or the pad rule refuses the chunk. `finished_now` prompts have
    /// finished in this pass; `chunk` sizes the chunk, asked only of an
    /// admitted head. `pending` and `head` as [`Self::admits`] takes them.
    pub(in crate::worker) fn first_chunk(
        self,
        pending: bool,
        remaining: u32,
        head: Option<Rank>,
        finished_now: u32,
        chunk: impl FnOnce() -> u32,
    ) -> Option<u32> {
        if !self.admits(pending, remaining, head) {
            return None;
        }
        let tokens = chunk();
        (tokens > 0 && !self.pads_out(finished_now, tokens, remaining, head)).then_some(tokens)
    }

    /// Whether the pad rule refuses a chunk of `chunk_tokens` out of
    /// `remaining` for a head of rank `head`, `finished_now` prompts into this
    /// pass.
    fn pads_out(
        self,
        finished_now: u32,
        chunk_tokens: u32,
        remaining: u32,
        head: Option<Rank>,
    ) -> bool {
        let Some(RankedGate {
            finished: Some(before),
            ..
        }) = self.ranked
        else {
            return false;
        };
        let finishing = before + finished_now;
        chunk_tokens < remaining
            && finishing > 0
            && head.map_or(1.0, |rank| rank.weight) <= f64::from(finishing)
    }
}

/// The prefill work one partition's fill ([`FillPrefillBudget::fill_prefill`])
/// schedules ahead of a fresh request, for late binding: a request offered to
/// the partition is admitted this step exactly when the work ahead of it is
/// under the partition's budget (each admitted prompt takes the rest of the
/// budget up to its remaining tokens). Every amount is prefill tokens to
/// compute. It follows `fill_prefill`'s order and must change with it. A
/// landed read is in the shared queue under late binding, so among the
/// offers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::worker) struct WorkAhead {
    /// Started prompts past the force-schedule bound.
    pub(in crate::worker) overdue_started: u64,
    /// The other started prompts' remaining tokens.
    pub(in crate::worker) started: Vec<u32>,
    /// Requests offered so far this step, overdue and pending.
    pub(in crate::worker) offered_overdue: u64,
    pub(in crate::worker) offered_pending: u64,
}

impl WorkAhead {
    /// The work `order`'s fill schedules before a fresh request that is
    /// `overdue` (or pending with `remaining` prefill tokens) and comes after
    /// every request offered so far.
    pub(in crate::worker) fn before(
        &self,
        order: StartedOrder,
        overdue: bool,
        remaining: u32,
    ) -> u64 {
        match order {
            // Started chunks, then the queue (overdue first).
            StartedOrder::StartOrder => {
                let pending = if overdue { 0 } else { self.offered_pending };
                self.started
                    .iter()
                    .map(|&tokens| u64::from(tokens))
                    .sum::<u64>()
                    + self.overdue_started
                    + self.offered_overdue
                    + pending
            }
            // The overdue-only pass first, then overdue started prompts, then
            // each started prompt after the queued ones no longer than it.
            StartedOrder::ShortestRemaining => {
                if overdue {
                    return self.offered_overdue;
                }
                let shorter_started: u64 = self
                    .started
                    .iter()
                    .filter(|&&tokens| tokens < remaining)
                    .map(|&tokens| u64::from(tokens))
                    .sum();
                self.offered_overdue + self.overdue_started + shorter_started + self.offered_pending
            }
            StartedOrder::Ranked => {
                unreachable!("late binding does not support a ranked started order")
            }
        }
    }

    /// All the work the partition holds this step.
    pub(in crate::worker) fn total(&self) -> u64 {
        self.overdue_started
            + self
                .started
                .iter()
                .map(|&tokens| u64::from(tokens))
                .sum::<u64>()
            + self.offered_overdue
            + self.offered_pending
    }
}

/// How a chunked-prefill lifecycle fills one partition's prefill budget.
pub(in crate::worker) trait FillPrefillBudget {
    /// Per-formation admission state the lifecycle threads through its
    /// fresh-prompt pass (whatever gates admission beyond budget and KV).
    type Step;

    /// Whether a request that arrived at `arrival` is past `partition`'s
    /// force-schedule bound at `now`.
    fn is_overdue(&self, partition: u16, arrival: Time, now: Time) -> bool;

    /// Whether `partition`'s queue now takes requests in two cost classes
    /// (`Deadline::splits_by_class`).
    fn splits_by_class(&self, partition: u16) -> bool;

    /// Ranked mode: the rank of `request` with `remaining` prefill tokens at `now`.
    fn rank_of(
        &self,
        partition: u16,
        request: common::RequestId,
        remaining: u32,
        now: Time,
    ) -> Option<Rank>;

    /// Ranked mode with the pad rule on.
    fn pads(&self, partition: u16) -> bool;

    /// `partition`'s started prompts, in start order.
    fn started_prefills_mut(&mut self, partition: u16) -> &mut Vec<AdmissionCandidate>;

    /// Admit queued prompts into `budget` as `gate` allows. An admitted prompt
    /// that does not finish joins the started list.
    #[allow(clippy::too_many_arguments)]
    fn admit_fresh_prompts(
        &mut self,
        kv_store: &mut KvCacheStore,
        context: &WorkerContext,
        partition: u16,
        step: &mut Self::Step,
        budget: u32,
        now: Time,
        gate: FreshGate,
    ) -> Admitted;

    /// Schedule `candidate`'s next chunk within `budget`; returns the chunk's
    /// tokens and the budget it took (`(0, 0)`: it cannot run now).
    fn schedule_started_chunk(
        &mut self,
        kv_store: &mut KvCacheStore,
        partition: u16,
        candidate: AdmissionCandidate,
        budget: u32,
    ) -> (u32, u32);

    /// Fill `partition`'s prefill `budget` in `order`.
    #[allow(clippy::too_many_arguments)]
    fn fill_prefill(
        &mut self,
        order: StartedOrder,
        kv_store: &mut KvCacheStore,
        context: &WorkerContext,
        partition: u16,
        step: &mut Self::Step,
        mut budget: u32,
        now: Time,
    ) {
        let remaining_of = |kv_store: &KvCacheStore, candidate: &AdmissionCandidate| {
            kv_store
                .resolved_prefill_context(candidate.request_id)
                .remaining_prefill_tokens()
        };
        let started = std::mem::take(self.started_prefills_mut(partition));
        let mut still_started = Vec::with_capacity(started.len());
        match order {
            StartedOrder::StartOrder => {
                // One that cannot run keeps its place.
                for candidate in started {
                    let remaining = remaining_of(kv_store, &candidate);
                    let (chunk_tokens, charged) =
                        self.schedule_started_chunk(kv_store, partition, candidate, budget);
                    budget -= charged;
                    if chunk_tokens < remaining {
                        still_started.push(candidate);
                    }
                }
                *self.started_prefills_mut(partition) = still_started;
                self.admit_fresh_prompts(
                    kv_store,
                    context,
                    partition,
                    step,
                    budget,
                    now,
                    FreshGate::ANY,
                );
            }
            StartedOrder::ShortestRemaining if self.splits_by_class(partition) => {
                *self.started_prefills_mut(partition) = started;
                self.fill_prefill_by_class(kv_store, context, partition, step, budget, now);
            }
            StartedOrder::Ranked => {
                let pads = self.pads(partition);
                let gate = |bound, finished| FreshGate::ranked(bound, pads.then_some(finished));
                let mut keyed: Vec<(Rank, AdmissionCandidate)> = started
                    .into_iter()
                    .map(|candidate| {
                        let remaining = remaining_of(kv_store, &candidate);
                        let rank = self
                            .rank_of(partition, candidate.request_id, remaining, now)
                            .unwrap_or(Rank {
                                key: u64::from(remaining),
                                weight: 1.0,
                            });
                        (rank, candidate)
                    })
                    .collect();
                keyed.sort_by_key(|(rank, _)| rank.key);
                let mut finished = 0;
                for (rank, candidate) in keyed {
                    let remaining = remaining_of(kv_store, &candidate);
                    if budget > 0 {
                        let admitted = self.admit_fresh_prompts(
                            kv_store,
                            context,
                            partition,
                            step,
                            budget,
                            now,
                            gate(rank.key, finished),
                        );
                        budget -= admitted.taken;
                        finished += admitted.finished;
                    }
                    // The started chunk is bounded by the budget; whether it
                    // finishes is judged on the remaining tokens.
                    if gate(rank.key, finished).pads_out(
                        0,
                        remaining.min(budget),
                        remaining,
                        Some(rank),
                    ) {
                        still_started.push(candidate);
                        continue;
                    }
                    let (chunk_tokens, charged) =
                        self.schedule_started_chunk(kv_store, partition, candidate, budget);
                    budget -= charged;
                    if chunk_tokens < remaining {
                        still_started.push(candidate);
                    } else {
                        finished += 1;
                    }
                }
                if budget > 0 {
                    self.admit_fresh_prompts(
                        kv_store,
                        context,
                        partition,
                        step,
                        budget,
                        now,
                        gate(u64::MAX, finished),
                    );
                }
                let admitted_now = self.started_prefills_mut(partition);
                still_started.append(admitted_now);
                *admitted_now = still_started;
            }
            StartedOrder::ShortestRemaining => {
                let mut keyed: Vec<(bool, u64, AdmissionCandidate)> = {
                    let store = context.requests.borrow();
                    started
                        .into_iter()
                        .map(|candidate| {
                            let arrival = store[candidate.request_id].request.core.arrival_time;
                            if self.is_overdue(partition, arrival, now) {
                                (false, arrival.0, candidate)
                            } else {
                                (
                                    true,
                                    u64::from(remaining_of(kv_store, &candidate)),
                                    candidate,
                                )
                            }
                        })
                        .collect()
                };
                keyed.sort_by_key(|&(not_overdue, key, _)| (not_overdue, key));
                if budget > 0 {
                    budget -= self
                        .admit_fresh_prompts(
                            kv_store,
                            context,
                            partition,
                            step,
                            budget,
                            now,
                            FreshGate::OVERDUE,
                        )
                        .taken;
                }
                for (not_overdue, _, candidate) in keyed {
                    let remaining = remaining_of(kv_store, &candidate);
                    if not_overdue && budget > 0 {
                        budget -= self
                            .admit_fresh_prompts(
                                kv_store,
                                context,
                                partition,
                                step,
                                budget,
                                now,
                                FreshGate::ANY.no_longer_than(remaining),
                            )
                            .taken;
                    }
                    let (chunk_tokens, charged) =
                        self.schedule_started_chunk(kv_store, partition, candidate, budget);
                    budget -= charged;
                    if chunk_tokens < remaining {
                        still_started.push(candidate);
                    }
                }
                if budget > 0 {
                    self.admit_fresh_prompts(
                        kv_store,
                        context,
                        partition,
                        step,
                        budget,
                        now,
                        FreshGate::ANY,
                    );
                }
                // Prompts admitted now and not finished join after the ones
                // already started.
                let admitted_now = self.started_prefills_mut(partition);
                still_started.append(admitted_now);
                *admitted_now = still_started;
            }
        }
    }

    /// [`StartedOrder::ShortestRemaining`] in two cost classes (`HitsFirst`).
    /// A hit finds its session's context held (HBM or a tier) and computes
    /// only its new tokens; a miss computes its context (a new session, an
    /// evicted one, a prompt ending inside it). Hits go first, then misses,
    /// each class in the unsplit order: overdue queued, overdue started
    /// (oldest first), then shortest remaining first. A started prompt's class
    /// is whether it found its context held.
    fn fill_prefill_by_class(
        &mut self,
        kv_store: &mut KvCacheStore,
        context: &WorkerContext,
        partition: u16,
        step: &mut Self::Step,
        mut budget: u32,
        now: Time,
    ) {
        let remaining_of = |kv_store: &KvCacheStore, candidate: &AdmissionCandidate| {
            kv_store
                .resolved_prefill_context(candidate.request_id)
                .remaining_prefill_tokens()
        };
        // Per class (hits, misses): overdue started by arrival, the rest by
        // remaining tokens.
        let mut classes: [(Keyed, Keyed); 2] = Default::default();
        let started = std::mem::take(self.started_prefills_mut(partition));
        {
            let store = context.requests.borrow();
            for candidate in started {
                let arrival = store[candidate.request_id].request.core.arrival_time;
                let hit = kv_store
                    .resolved_prefill_context(candidate.request_id)
                    .resident_prefix_tokens()
                    > 0;
                let class = &mut classes[usize::from(!hit)];
                if self.is_overdue(partition, arrival, now) {
                    class.0.push((arrival.0, candidate));
                } else {
                    class
                        .1
                        .push((u64::from(remaining_of(kv_store, &candidate)), candidate));
                }
            }
        }
        let mut still_started = Vec::new();
        for (class_index, (mut overdue, mut started)) in classes.into_iter().enumerate() {
            let hits = class_index == 0;
            overdue.sort_by_key(|&(arrival, _)| arrival);
            started.sort_by_key(|&(remaining, _)| remaining);
            let (overdue_gate, pending_gate) = if hits {
                (
                    FreshGate::of(QueueAccess::OverdueHits),
                    FreshGate::of(QueueAccess::PendingHits),
                )
            } else {
                (FreshGate::OVERDUE, FreshGate::of(QueueAccess::Pending))
            };
            if budget > 0 {
                budget -= self
                    .admit_fresh_prompts(
                        kv_store,
                        context,
                        partition,
                        step,
                        budget,
                        now,
                        overdue_gate,
                    )
                    .taken;
            }
            for (is_overdue, (_, candidate)) in overdue
                .into_iter()
                .map(|entry| (true, entry))
                .chain(started.into_iter().map(|entry| (false, entry)))
            {
                let remaining = remaining_of(kv_store, &candidate);
                if !is_overdue && budget > 0 {
                    budget -= self
                        .admit_fresh_prompts(
                            kv_store,
                            context,
                            partition,
                            step,
                            budget,
                            now,
                            pending_gate.no_longer_than(remaining),
                        )
                        .taken;
                }
                let (chunk_tokens, charged) =
                    self.schedule_started_chunk(kv_store, partition, candidate, budget);
                budget -= charged;
                if chunk_tokens < remaining {
                    still_started.push(candidate);
                }
            }
            if budget > 0 {
                budget -= self
                    .admit_fresh_prompts(
                        kv_store,
                        context,
                        partition,
                        step,
                        budget,
                        now,
                        pending_gate,
                    )
                    .taken;
            }
        }
        let admitted_now = self.started_prefills_mut(partition);
        still_started.append(admitted_now);
        *admitted_now = still_started;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ahead() -> WorkAhead {
        WorkAhead {
            overdue_started: 100,
            started: vec![1000, 3000],
            offered_overdue: 10_000,
            offered_pending: 100_000,
        }
    }

    #[test]
    fn start_order_puts_all_held_work_before_a_fresh_request() {
        let ahead = ahead();
        // Overdue: everything but the pending offers.
        assert_eq!(ahead.before(StartedOrder::StartOrder, true, 0), 14_100);
        assert_eq!(ahead.before(StartedOrder::StartOrder, false, 0), 114_100);
        assert_eq!(ahead.total(), 114_100);
    }

    #[test]
    fn shortest_remaining_counts_only_work_its_fill_takes_first() {
        let ahead = ahead();
        // An overdue request waits only for the overdue offers.
        assert_eq!(
            ahead.before(StartedOrder::ShortestRemaining, true, 0),
            10_000
        );
        // A pending one also waits for overdue started prompts, started
        // prompts shorter than it, and the pending offers.
        assert_eq!(
            ahead.before(StartedOrder::ShortestRemaining, false, 2000),
            10_000 + 100 + 1000 + 100_000
        );
        assert_eq!(
            ahead.before(StartedOrder::ShortestRemaining, false, 500),
            10_000 + 100 + 100_000
        );
    }
}
