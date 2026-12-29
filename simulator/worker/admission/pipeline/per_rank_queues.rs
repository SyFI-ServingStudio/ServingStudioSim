//! vLLM's way: every attention-DP rank schedules on its own.
//!
//! A request is placed on one rank when it arrives (a retained prefix or a
//! sticky session first, then the `LoadBalance` policy) and its KV stays
//! there. Each rank has its own queue, started prompts and decodes, and its
//! own `max_batch_tokens` budget and budget rule in every microbatch, so a
//! microbatch carries one group per rank and the stage's ranks run them side
//! by side. A rank takes its ready decodes, one query row each, then started
//! prompts, then fresh ones, under that budget.
//!
//! Fresh requests wait in the pending policy behind a force-schedule
//! `Deadline`, a pass-through unless a bound is set. Under
//! hits-first-when-at-risk the deadline's cost-class split is on while
//! serving the overdue misses oldest first would evict a queued request's
//! held tier context ([`TieredPrefixKv::tier_sessions_at_risk`]). A prompt
//! that has started and still has unscheduled prefill tokens stays in
//! `started`, in start order, and keeps priority over fresh prompts unless the
//! started order is shortest-remaining (`started_order.rs`).
//!
//! With host tiers behind HBM (`TieredPrefixKv`), a fresh request whose
//! context a tier holds beyond HBM is read back before admission, as under
//! vLLM's KV connector, or through loading areas under staged loading; the
//! reading -> landed steps are shared with the whole-iteration chunked prefill
//! (`fresh_reads.rs`).
//!
//! [`TieredPrefixKv`]: crate::worker::kv::TieredPrefixKv
//! [`TieredPrefixKv::tier_sessions_at_risk`]: crate::worker::kv::TieredPrefixKv::tier_sessions_at_risk

use std::collections::HashMap;

use crate::worker::admission::fresh_reads::{
    AtHead, FreshQueue, FreshReads, FreshSource, PolicyQueue,
};
use crate::worker::admission::placement::affine_partition;
use crate::worker::admission::policy::Queued;
use crate::worker::admission::prefill_rank::Rank;
use crate::worker::admission::started_order::{
    Admitted, FillPrefillBudget, FreshGate, StartedOrder,
};
use crate::worker::admission::{
    AdmissionCandidate, Deadline, EnqueueSequence, LoadBalance, PartitionLoad, PendingOrderPolicy,
};
use crate::worker::kv::{HandoffKv, SessionMigrationKv};
use crate::worker::shared::advance_scope::PartitionId;
use crate::worker::shared::context::WorkerContext;
use common::{RequestId, SessionInput, Time};

use super::{remaining_tokens, Arrival, MicrobatchPlanner, MicrobatchSizing, PipelineLifecycle};

/// One rank's prompts.
struct RankPrompts<P: PendingOrderPolicy> {
    queue: Deadline<P>,
    queue_context: P::Context,
    /// Prompts that have started and still have prefill tokens to schedule, in
    /// start order.
    started: Vec<AdmissionCandidate>,
}

pub(crate) struct PerRankQueues<P: PendingOrderPolicy> {
    ranks: Vec<RankPrompts<P>>,
    pub(super) sizing: MicrobatchSizing,
    /// Order of started prompts against queued ones.
    started_order: StartedOrder,
    /// Where a new request goes when no retained prefix or session pins it.
    balance: LoadBalance,
    /// The rank each session last ran on, when sessions are sticky.
    session_ranks: Option<HashMap<u32, usize>>,
    enqueue_sequence: EnqueueSequence,
}

impl<P: PendingOrderPolicy> PerRankQueues<P> {
    /// One queue per rank (`queues`); `balance` places new requests.
    pub(crate) fn new(
        queues: Vec<(Deadline<P>, P::Context)>,
        sizing: MicrobatchSizing,
        started_order: StartedOrder,
        balance: LoadBalance,
    ) -> Self {
        assert!(!queues.is_empty(), "a pipeline head needs a rank");
        Self {
            ranks: queues
                .into_iter()
                .map(|(queue, queue_context)| RankPrompts {
                    queue,
                    queue_context,
                    started: Vec::new(),
                })
                .collect(),
            sizing,
            started_order,
            balance,
            session_ranks: None,
            enqueue_sequence: EnqueueSequence::default(),
        }
    }

    /// Keep each session on the rank of its last request, as a router that
    /// knows where the session's host-tier copy lives would.
    pub(crate) fn with_sticky_sessions(mut self) -> Self {
        self.session_ranks = Some(HashMap::new());
        self
    }

    /// The rank a new request goes to: its retained prefix's or sticky
    /// session's ([`affine_partition`]), else the balance policy's.
    fn choose_rank<K: SessionMigrationKv>(
        &mut self,
        kv_store: &K,
        session_input: SessionInput,
    ) -> usize {
        let rank = match affine_partition(kv_store, self.session_ranks.as_ref(), session_input) {
            Some(rank) => rank,
            None if !self.balance.needs_load() => self.balance.choose(self.ranks.len()),
            None => {
                let loads: Vec<PartitionLoad> = self
                    .ranks
                    .iter()
                    .enumerate()
                    .map(|(rank, prompts)| PartitionLoad {
                        waiting: u32::try_from(prompts.queue.len())
                            .expect("pending queue exceeds u32"),
                        running: kv_store.status_active(rank as PartitionId),
                        kv_usage: kv_store.kv_usage(rank as PartitionId),
                    })
                    .collect();
                self.balance.choose_by_load(&loads)
            }
        };
        if let (Some(sessions), Some(session_id)) =
            (&mut self.session_ranks, session_input.session_id())
        {
            sessions.insert(session_id, rank);
        }
        rank
    }

    /// Bring every rank up to `now`: requests past the force-schedule bound
    /// become overdue, and hits whose copies landed join the started prompts.
    pub(super) fn refresh<K: SessionMigrationKv>(
        &mut self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &K,
        now: Time,
    ) {
        for (rank, prompts) in self.ranks.iter_mut().enumerate() {
            let rank = rank as PartitionId;
            let queue = &mut prompts.queue;
            // A hit computes only its new tokens: its context is in HBM or a
            // tier.
            queue.promote(now, |candidate| {
                kv_store.reusable_prefix_tokens(
                    rank,
                    candidate.fresh_prompt_tokens,
                    candidate.session_input,
                )
            });
            if let Some(horizon) = queue.at_risk_horizon() {
                let at_risk =
                    horizon > 0 && FreshReads::held_context_at_risk(rank, queue, kv_store, horizon);
                queue.set_hits_first(at_risk);
            }
        }
        for (rank, candidate) in lifecycle.land_copies(now) {
            self.ranks[usize::from(rank)].started.push(candidate);
        }
    }

    /// Schedule `rank`'s prefill out of the `left` tokens of its budget.
    pub(super) fn schedule_prefill<K: SessionMigrationKv + HandoffKv>(
        &mut self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &mut K,
        context: &WorkerContext,
        rank: PartitionId,
        left: u32,
        now: Time,
    ) {
        let RankPrompts { queue, started, .. } = &self.ranks[usize::from(rank)];
        let round = || {
            remaining_tokens(kv_store, started)
                // Balanced retention is one-partition only.
                + lifecycle.copying_tokens(kv_store)
                + queue.queued_prompt_tokens()
                + lifecycle.in_flight_prefill_tokens(rank)
        };
        let budget = self
            .sizing
            .prefill_budget(left, round, queue.has_late(), now);
        self.fill_prefill(
            self.started_order,
            kv_store,
            context,
            rank,
            lifecycle,
            budget,
            now,
        );
    }

    pub(super) fn num_ranks(&self) -> PartitionId {
        self.ranks.len() as PartitionId
    }
}

impl<P, K> MicrobatchPlanner<K> for PerRankQueues<P>
where
    P: PendingOrderPolicy,
    K: SessionMigrationKv + HandoffKv,
{
    fn accept(&mut self, kv_store: &K, arrival: Arrival) {
        debug_assert_eq!(kv_store.num_partitions(), self.ranks.len());
        // Placement is frozen when the request enters the head.
        let rank = self.choose_rank(kv_store, arrival.session_input);
        let candidate = self.enqueue_sequence.freeze(
            arrival.request,
            arrival.fresh_prompt_tokens,
            arrival.output_tokens,
            arrival.session_input,
            arrival.conversation_start_time,
            kv_store.reusable_prefix_tokens(
                rank as PartitionId,
                arrival.fresh_prompt_tokens,
                arrival.session_input,
            ),
        );
        let prompts = &mut self.ranks[rank];
        debug_assert!(!prompts.queue.contains(arrival.request));
        prompts
            .queue
            .push_arrived(candidate, arrival.arrival_time, &mut prompts.queue_context);
    }

    fn form(
        &mut self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &mut K,
        context: &WorkerContext,
        now: Time,
    ) {
        self.refresh(lifecycle, kv_store, now);
        for rank in 0..self.num_ranks() {
            // Running decodes first, as vLLM schedules its running queue
            // before waiting prompts.
            let left = self.sizing.schedule_decodes(lifecycle, kv_store, rank);
            self.schedule_prefill(lifecycle, kv_store, context, rank, left, now);
        }
    }

    fn queued(&self) -> usize {
        self.ranks.iter().map(|prompts| prompts.queue.len()).sum()
    }

    fn prefill_waiting(&self) -> bool {
        self.ranks
            .iter()
            .any(|prompts| !prompts.started.is_empty() || prompts.queue.len() > 0)
    }
}

impl<P, K> FillPrefillBudget<K> for PerRankQueues<P>
where
    P: PendingOrderPolicy,
    K: SessionMigrationKv + HandoffKv,
{
    type Step = PipelineLifecycle;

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

    fn admit_fresh_prompts(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        rank: u16,
        lifecycle: &mut PipelineLifecycle,
        budget: u32,
        now: Time,
        gate: FreshGate,
    ) -> Admitted {
        let RankPrompts {
            queue,
            queue_context,
            started,
        } = &mut self.ranks[usize::from(rank)];
        if kv_store.stages_tier_reads() && gate.queues.takes_pending() {
            lifecycle
                .reads
                .start_staged_reads(rank, queue, queue_context, kv_store, now);
        }
        let mut queue = PolicyQueue::new(queue, queue_context);
        let mut finished = 0;
        let mut remaining_budget = budget;
        let mut passed_over = Vec::new();
        // Set once an overdue-only pass goes on with the landed reads.
        let mut unblocking = false;
        while remaining_budget > 0 {
            let Some((source, candidate)) =
                lifecycle
                    .reads
                    .peek(rank, &mut queue, kv_store, gate.queues, unblocking)
            else {
                break;
            };
            match lifecycle.reads.at_head(
                rank,
                &mut queue,
                kv_store,
                source,
                candidate,
                &mut passed_over,
                now,
            ) {
                AtHead::Admit => {}
                AtHead::Moved => continue,
                AtHead::Stop
                    if lifecycle
                        .reads
                        .unblock_with_landed(rank, gate.queues, &mut unblocking) =>
                {
                    continue
                }
                AtHead::Stop => break,
            }
            let resolved = kv_store.preview_prefill_context(
                rank,
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            );
            let remaining = resolved.remaining_prefill_tokens();
            // A landed read goes first, whatever its key.
            let head_rank = match source {
                FreshSource::Landed => None,
                FreshSource::Queued(_) => queue.head_rank(),
            };
            let pending = source == FreshSource::Queued(Queued::Pending);
            if !gate.admits(pending, remaining, head_rank) {
                break;
            }
            let chunk_tokens = self.sizing.chunk_tokens(resolved, remaining_budget);
            if chunk_tokens == 0 || gate.pads_out(finished, chunk_tokens, remaining, head_rank) {
                break;
            }
            let footprint = kv_store.footprint(
                candidate.request_id,
                resolved.post_prefill_context_tokens(),
                candidate.remaining_output_tokens,
            );
            if !kv_store.fits(rank, &footprint) {
                break;
            }
            lifecycle.reads.take(rank, &mut queue, source, candidate);
            lifecycle.admit(kv_store, context, rank, candidate, resolved, footprint, now);
            if lifecycle.pull_copies(candidate, resolved, now) {
                // Its copies come back first; it takes no budget now.
                continue;
            }
            kv_store.schedule_prefill_chunk(candidate.request_id, rank, chunk_tokens);
            remaining_budget -= chunk_tokens;
            if chunk_tokens < remaining {
                started.push(candidate);
            } else {
                finished += 1;
            }
        }
        FreshReads::return_passed_over(&mut queue, passed_over);
        Admitted {
            taken: budget - remaining_budget,
            finished,
        }
    }

    fn schedule_started_chunk(
        &mut self,
        kv_store: &mut K,
        rank: u16,
        candidate: AdmissionCandidate,
        budget: u32,
    ) -> (u32, u32) {
        let resolved = kv_store.resolved_prefill_context(candidate.request_id);
        let chunk_tokens = self.sizing.chunk_tokens(resolved, budget);
        if chunk_tokens > 0 {
            kv_store.schedule_prefill_chunk(candidate.request_id, rank, chunk_tokens);
        }
        (chunk_tokens, chunk_tokens)
    }
}
