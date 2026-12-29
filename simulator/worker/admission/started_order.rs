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
//! HBM or a tier) before misses.
//! Under [`StartedOrder::Ranked`] one time-varying key (`prefill_rank.rs`)
//! orders started and queued prompts alike, optionally with the pad rule on
//! chunks that do not finish their request.
//!
//! [`fill_steps`] is the one place that writes an order down: the started
//! prompts and, between them, which queued prompts may go. A fill runs the
//! steps; late binding counts the work ahead of a request on the same steps
//! ([`WorkAhead`]), so the two cannot disagree on who goes first.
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

    /// The gate once `finished` prompts have finished in this step, for the pad
    /// rule.
    fn after_finishing(self, finished: u32) -> Self {
        Self {
            ranked: self.ranked.map(|ranked| RankedGate {
                finished: ranked.finished.map(|_| finished),
                ..ranked
            }),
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

/// A started prompt, as the orders see it.
#[derive(Clone, Copy, Debug)]
pub(in crate::worker) struct StartedPrompt {
    pub(in crate::worker) candidate: AdmissionCandidate,
    /// Prefill tokens left.
    pub(in crate::worker) remaining: u32,
    pub(in crate::worker) arrival: Time,
    /// Past the force-schedule bound.
    pub(in crate::worker) overdue: bool,
    /// It found its session's context held (HBM or a tier) and computes only
    /// its new tokens; a miss computes its context (a new session, an evicted
    /// one, a prompt ending inside it).
    pub(in crate::worker) hit: bool,
    /// Its rank, in ranked mode.
    pub(in crate::worker) rank: Option<Rank>,
}

/// One step of a fill.
#[derive(Clone, Copy, Debug)]
pub(in crate::worker) enum FillStep {
    /// Admit queued prompts, best first, while the gate takes the head.
    Queued(FreshGate),
    /// Run this started prompt's next chunk.
    Started(StartedPrompt),
}

/// How the queue orders requests beyond its one head.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::worker) struct QueueRules {
    /// It takes requests in two cost classes (`Deadline::splits_by_class`).
    pub(in crate::worker) splits_by_class: bool,
    /// Ranked mode with the pad rule on.
    pub(in crate::worker) pads: bool,
}

/// The order in which a fill goes through `started` (in start order) and the
/// queue.
pub(in crate::worker) fn fill_steps(
    order: StartedOrder,
    queue: QueueRules,
    mut started: Vec<StartedPrompt>,
) -> Vec<FillStep> {
    let mut steps = Vec::with_capacity(2 * started.len() + 4);
    match order {
        StartedOrder::StartOrder => {
            steps.extend(started.into_iter().map(FillStep::Started));
            steps.push(FillStep::Queued(FreshGate::ANY));
        }
        StartedOrder::ShortestRemaining if queue.splits_by_class => {
            let (hits, misses) = started.into_iter().partition(|prompt| prompt.hit);
            for (class, overdue, pending) in [
                (hits, QueueAccess::OverdueHits, QueueAccess::PendingHits),
                (misses, QueueAccess::Overdue, QueueAccess::Pending),
            ] {
                shortest_first(
                    &mut steps,
                    class,
                    FreshGate::of(overdue),
                    FreshGate::of(pending),
                );
            }
        }
        StartedOrder::ShortestRemaining => {
            shortest_first(&mut steps, started, FreshGate::OVERDUE, FreshGate::ANY);
        }
        StartedOrder::Ranked => {
            let gate = |bound| FreshGate::ranked(bound, queue.pads.then_some(0));
            for prompt in &mut started {
                prompt.rank.get_or_insert(Rank {
                    key: u64::from(prompt.remaining),
                    weight: 1.0,
                });
            }
            let key = |prompt: &StartedPrompt| prompt.rank.map_or(0, |rank| rank.key);
            started.sort_by_key(key);
            for prompt in started {
                steps.push(FillStep::Queued(gate(key(&prompt))));
                steps.push(FillStep::Started(prompt));
            }
            steps.push(FillStep::Queued(gate(u64::MAX)));
        }
    }
    steps
}

/// Overdue queued prompts, overdue started ones (oldest first), then the
/// shortest remaining first, a queued prompt before a started one as long.
fn shortest_first(
    steps: &mut Vec<FillStep>,
    started: Vec<StartedPrompt>,
    overdue: FreshGate,
    pending: FreshGate,
) {
    let (mut late, mut rest): (Vec<_>, Vec<_>) =
        started.into_iter().partition(|prompt| prompt.overdue);
    late.sort_by_key(|prompt| prompt.arrival);
    rest.sort_by_key(|prompt| prompt.remaining);
    steps.push(FillStep::Queued(overdue));
    steps.extend(late.into_iter().map(FillStep::Started));
    for prompt in rest {
        steps.push(FillStep::Queued(pending.no_longer_than(prompt.remaining)));
        steps.push(FillStep::Started(prompt));
    }
    steps.push(FillStep::Queued(pending));
}

/// The prefill work a fill schedules ahead of a queued request, for late
/// binding: a request offered to the partition should be admitted this step
/// when the work ahead of it is under the partition's budget. Who goes first
/// is the fill's own rule; the amounts are an estimate, the prefill tokens a
/// prompt computes up to the per-request cap (a chunk that ends early on a
/// checkpoint takes fewer). A landed read is in the shared queue under late
/// binding, so among the offers.
#[derive(Clone, Debug)]
pub(in crate::worker) struct WorkAhead {
    /// The partition's fill, offers aside. Not ranked, and not by class: late
    /// binding combines with neither.
    steps: Vec<FillStep>,
    /// The most tokens one prompt takes in a step.
    most_per_prompt: u32,
    /// Tokens the requests offered so far take this step,
    /// overdue and pending.
    offered_overdue: u64,
    offered_pending: u64,
}

impl WorkAhead {
    pub(in crate::worker) fn new(steps: Vec<FillStep>, most_per_prompt: u32) -> Self {
        Self {
            steps,
            most_per_prompt,
            offered_overdue: 0,
            offered_pending: 0,
        }
    }

    /// The work the fill schedules before a queued request that is `overdue`
    /// (or pending) with `remaining` prefill tokens and comes after every
    /// request offered so far: the started prompts before the first step that
    /// takes it, and the offers.
    pub(in crate::worker) fn before(&self, overdue: bool, remaining: u32) -> u64 {
        let started: u64 = self
            .steps
            .iter()
            .take_while(|step| match step {
                FillStep::Queued(gate) => {
                    !((overdue || gate.queues.takes_pending())
                        && gate.admits(!overdue, remaining, None))
                }
                FillStep::Started(_) => true,
            })
            .map(|step| self.started_tokens(step))
            .sum();
        let pending = if overdue { 0 } else { self.offered_pending };
        started + self.offered_overdue + pending
    }

    /// The partition was offered a request that computes `tokens`.
    pub(in crate::worker) fn offer(&mut self, overdue: bool, tokens: u32) {
        let takes = u64::from(tokens.min(self.most_per_prompt));
        if overdue {
            self.offered_overdue += takes;
        } else {
            self.offered_pending += takes;
        }
    }

    /// All the work the partition can take this step.
    pub(in crate::worker) fn total(&self) -> u64 {
        let started = self.steps.iter().map(|step| self.started_tokens(step));
        started.sum::<u64>() + self.offered_overdue + self.offered_pending
    }

    fn started_tokens(&self, step: &FillStep) -> u64 {
        match step {
            FillStep::Started(prompt) => u64::from(prompt.remaining.min(self.most_per_prompt)),
            FillStep::Queued(_) => 0,
        }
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

    /// The steps of `partition`'s fill in `order`, with `started` its started
    /// prompts.
    fn steps_of(
        &self,
        order: StartedOrder,
        kv_store: &KvCacheStore,
        context: &WorkerContext,
        partition: u16,
        started: &[AdmissionCandidate],
        now: Time,
    ) -> Vec<FillStep> {
        let requests = context.requests.borrow();
        let started = started
            .iter()
            .map(|&candidate| {
                let request = candidate.request_id;
                let arrival = requests[request].request.core.arrival_time;
                let resolved = kv_store.resolved_prefill_context(request);
                let remaining = resolved.remaining_prefill_tokens();
                StartedPrompt {
                    candidate,
                    remaining,
                    arrival,
                    overdue: self.is_overdue(partition, arrival, now),
                    hit: resolved.resident_prefix_tokens() > 0,
                    rank: self.rank_of(partition, request, remaining, now),
                }
            })
            .collect();
        let queue = QueueRules {
            splits_by_class: self.splits_by_class(partition),
            pads: self.pads(partition),
        };
        fill_steps(order, queue, started)
    }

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
        let started = std::mem::take(self.started_prefills_mut(partition));
        let steps = self.steps_of(order, kv_store, context, partition, &started, now);
        let mut still_started = Vec::with_capacity(started.len());
        // Requests this step finishes, for the pad rule.
        let mut finished = 0;
        for fill_step in steps {
            match fill_step {
                // vLLM's order goes through the queue even with no budget
                // left, which is when staged reads start.
                FillStep::Queued(gate) => {
                    if budget > 0 || order == StartedOrder::StartOrder {
                        let admitted = self.admit_fresh_prompts(
                            kv_store,
                            context,
                            partition,
                            step,
                            budget,
                            now,
                            gate.after_finishing(finished),
                        );
                        budget -= admitted.taken;
                        finished += admitted.finished;
                    }
                }
                FillStep::Started(StartedPrompt {
                    candidate,
                    remaining,
                    rank,
                    ..
                }) => {
                    // The chunk is bounded by the budget; whether it finishes
                    // is judged on the remaining tokens.
                    let pads_out = self.pads(partition)
                        && FreshGate::ranked(u64::MAX, Some(finished)).pads_out(
                            0,
                            remaining.min(budget),
                            remaining,
                            rank,
                        );
                    if pads_out {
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
            }
        }
        // Prompts admitted now and not finished join after the ones already
        // started.
        let admitted_now = self.started_prefills_mut(partition);
        still_started.append(admitted_now);
        *admitted_now = still_started;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::{RequestId, SessionInput};

    fn prompt(request: u32, remaining: u32, overdue: bool) -> StartedPrompt {
        StartedPrompt {
            candidate: AdmissionCandidate {
                request_id: RequestId(request),
                enqueue_sequence: u64::from(request),
                fresh_prompt_tokens: remaining,
                remaining_output_tokens: 8,
                session_input: SessionInput::Standalone,
                conversation_start_time: Time::ZERO,
                resident_prefix_tokens: 0,
                retracted: false,
            },
            remaining,
            arrival: Time::ZERO,
            overdue,
            hit: false,
            rank: None,
        }
    }

    /// Started prompts of 3000 and 1000 tokens and an overdue one of 100, and
    /// offers of 10 000 overdue and 100 000 pending tokens.
    fn ahead(order: StartedOrder) -> WorkAhead {
        let started = vec![
            prompt(0, 3000, false),
            prompt(1, 1000, false),
            prompt(2, 100, true),
        ];
        let mut ahead = WorkAhead::new(fill_steps(order, QueueRules::default(), started), u32::MAX);
        ahead.offer(true, 10_000);
        ahead.offer(false, 100_000);
        ahead
    }

    #[test]
    fn start_order_puts_all_held_work_before_a_fresh_request() {
        let ahead = ahead(StartedOrder::StartOrder);
        // Overdue: everything but the pending offers.
        assert_eq!(ahead.before(true, 0), 14_100);
        assert_eq!(ahead.before(false, 0), 114_100);
        assert_eq!(ahead.total(), 114_100);
    }

    #[test]
    fn shortest_remaining_counts_only_work_its_fill_takes_first() {
        let ahead = ahead(StartedOrder::ShortestRemaining);
        // An overdue request waits only for the overdue offers.
        assert_eq!(ahead.before(true, 5000), 10_000);
        // A pending one also waits for overdue started prompts, started
        // prompts shorter than it, and the pending offers.
        assert_eq!(ahead.before(false, 500), 110_100);
        assert_eq!(ahead.before(false, 2000), 111_100);
        assert_eq!(ahead.before(false, 5000), 114_100);
        // As long as a started prompt: before it.
        assert_eq!(ahead.before(false, 1000), 110_100);
        assert_eq!(ahead.before(false, 1001), 111_100);
    }
}
