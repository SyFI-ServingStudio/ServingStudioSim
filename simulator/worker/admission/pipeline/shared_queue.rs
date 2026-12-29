//! One queue for every attention-DP rank (`dp_placement: late-binding`, not
//! vLLM): no rank is chosen when a request arrives. Each formation takes every
//! rank's decodes first, then offers the queue's requests to the ranks within
//! their prefill budgets ([`LateBinding`]), then fills each rank from its
//! started prompts and what it was offered, and last starts the host-tier
//! reads the waiting requests need. A request's session context moves to the
//! rank that reads or admits it, at no cost.

mod late_binding;

use crate::worker::admission::fresh_reads::{AtHead, FreshQueue, FreshReads, FreshSource};
use crate::worker::admission::policy::Queued;
use crate::worker::admission::prefill_rank::Rank;
use crate::worker::admission::started_order::{
    Admitted, FillPrefillBudget, FreshGate, StartedOrder, WorkAhead,
};
use crate::worker::admission::{AdmissionCandidate, Deadline, EnqueueSequence, PendingOrderPolicy};
use crate::worker::kv::SessionMigrationKv;
use crate::worker::shared::context::WorkerContext;
use common::{RequestId, Time};

use self::late_binding::{most_reusable_prefix_tokens, LateBinding};
use super::{remaining_tokens, Arrival, MicrobatchPlanner, MicrobatchSizing, PipelineLifecycle};

pub(crate) struct SharedQueue<P: PendingOrderPolicy> {
    late: LateBinding<P>,
    /// Per rank: prompts that have started and still have prefill tokens to
    /// schedule, in start order.
    started: Vec<Vec<AdmissionCandidate>>,
    pub(super) sizing: MicrobatchSizing,
    /// Order of started prompts against offered ones.
    started_order: StartedOrder,
    /// Cut every rank's prefill in a microbatch to the least work any rank
    /// with work has, but not below this many tokens.
    even_rank_split: Option<u32>,
    enqueue_sequence: EnqueueSequence,
}

impl<P: PendingOrderPolicy> SharedQueue<P> {
    pub(crate) fn new(
        queue: Deadline<P>,
        queue_context: P::Context,
        ranks: usize,
        sizing: MicrobatchSizing,
        started_order: StartedOrder,
    ) -> Self {
        assert!(ranks > 1, "a shared queue needs more than one rank");
        assert!(
            started_order != StartedOrder::Ranked,
            "a shared queue does not support a prefill rank"
        );
        Self {
            late: LateBinding::new(queue, queue_context, ranks),
            started: vec![Vec::new(); ranks],
            sizing,
            started_order,
            even_rank_split: None,
            enqueue_sequence: EnqueueSequence::default(),
        }
    }

    /// Cut every rank's prefill in a microbatch to the least work any rank
    /// with work has, floored at `min_tokens`.
    pub(crate) fn with_even_rank_split(mut self, min_tokens: u32) -> Self {
        self.even_rank_split = Some(min_tokens);
        self
    }

    /// Each rank's work its fill schedules ahead of a fresh request
    /// ([`WorkAhead`]): its started prompts, split by the force-schedule
    /// bound. Landed reads are back in the shared queue by now.
    fn work_ahead<K: SessionMigrationKv>(
        &self,
        kv_store: &K,
        context: &WorkerContext,
        now: Time,
    ) -> Vec<WorkAhead> {
        let requests = context.requests.borrow();
        self.started
            .iter()
            .map(|started| {
                let mut work = WorkAhead::default();
                for candidate in started {
                    let remaining = kv_store
                        .resolved_prefill_context(candidate.request_id)
                        .remaining_prefill_tokens();
                    let arrival = requests[candidate.request_id].request.core.arrival_time;
                    if self.late.queue.is_overdue(arrival, now) {
                        work.overdue_started += u64::from(remaining);
                    } else {
                        work.started.push(remaining);
                    }
                }
                work
            })
            .collect()
    }

    /// Offer the queue's requests to the ranks within `budgets`, then, with
    /// the even rank split, cut every rank's budget to the least work a rank
    /// with work holds.
    fn offer<K: SessionMigrationKv>(
        &mut self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &mut K,
        context: &WorkerContext,
        budgets: &mut [u32],
        now: Time,
    ) {
        self.late
            .absorb_landed(&mut lifecycle.reads, &context.requests, now);
        let mut ranks = self.work_ahead(kv_store, context, now);
        self.late
            .offer(kv_store, &mut ranks, budgets, self.started_order, now);
        let Some(min_tokens) = self.even_rank_split else {
            return;
        };
        let level = ranks
            .iter()
            .zip(budgets.iter())
            .map(|(work, &budget)| work.total().min(u64::from(budget)))
            .filter(|&work| work > 0)
            .min();
        if let Some(level) = level {
            let level = u32::try_from(level).unwrap_or(u32::MAX).max(min_tokens);
            for budget in budgets.iter_mut() {
                *budget = (*budget).min(level);
            }
        }
    }

    /// Bring the queue up to `now`: requests past the force-schedule bound
    /// become overdue.
    pub(super) fn refresh<K: SessionMigrationKv>(&mut self, kv_store: &K, now: Time) {
        self.late.queue.promote(now, |candidate| {
            most_reusable_prefix_tokens(
                kv_store,
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            )
        });
    }

    /// Schedule every rank's prefill out of the tokens its budget has `left`:
    /// offer the queue's requests to the ranks, fill each rank, take back what
    /// no rank admitted, and start the reads the waiting requests need.
    pub(super) fn schedule_prefill<K: SessionMigrationKv>(
        &mut self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &mut K,
        context: &WorkerContext,
        left: &[u32],
        now: Time,
    ) {
        let ranks = self.started.len();
        let has_late = self.late.queue.has_late();
        let mut budgets = Vec::with_capacity(ranks);
        for (rank, &left) in left.iter().enumerate() {
            // What the rank holds in the pipeline, with its share of the
            // queue, which serves every rank.
            let round = || {
                remaining_tokens(kv_store, &self.started[rank])
                    + self
                        .late
                        .queue
                        .queued_prompt_tokens()
                        .div_ceil(ranks as u64)
                    + lifecycle.in_flight_prefill_tokens(rank as u16)
            };
            budgets.push(self.sizing.prefill_budget(left, round, has_late, now));
        }
        self.offer(lifecycle, kv_store, context, &mut budgets, now);
        for (rank, &budget) in budgets.iter().enumerate() {
            self.fill_prefill(
                self.started_order,
                kv_store,
                context,
                rank as u16,
                lifecycle,
                budget,
                now,
            );
        }
        self.late.return_unadmitted();
        // Staged loading does not combine with late binding (config).
        debug_assert!(!kv_store.stages_tier_reads());
        self.late
            .prefetch_reads(kv_store, &mut lifecycle.reads, ranks, now);
    }
}

impl<P, K> MicrobatchPlanner<K> for SharedQueue<P>
where
    P: PendingOrderPolicy,
    K: SessionMigrationKv,
{
    fn accept(&mut self, kv_store: &K, arrival: Arrival) {
        debug_assert_eq!(kv_store.num_partitions(), self.started.len());
        // No rank yet; the queue ranks it by the most any rank could reuse,
        // its context moving at no cost.
        let candidate = self.enqueue_sequence.freeze(
            arrival.request,
            arrival.fresh_prompt_tokens,
            arrival.output_tokens,
            arrival.session_input,
            arrival.conversation_start_time,
            most_reusable_prefix_tokens(
                kv_store,
                arrival.fresh_prompt_tokens,
                arrival.session_input,
            ),
        );
        let late = &mut self.late;
        debug_assert!(!late.queue.contains(arrival.request));
        late.queue
            .push_arrived(candidate, arrival.arrival_time, &mut late.context);
    }

    fn form(
        &mut self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &mut K,
        context: &WorkerContext,
        now: Time,
    ) {
        self.refresh(kv_store, now);
        let left = self.sizing.schedule_decodes(lifecycle, kv_store);
        self.schedule_prefill(lifecycle, kv_store, context, &left, now);
    }

    fn queued(&self) -> usize {
        self.late.queued()
    }

    fn prefill_waiting(&self) -> bool {
        self.late.queued() > 0 || self.started.iter().any(|started| !started.is_empty())
    }
}

impl<P, K> FillPrefillBudget<K> for SharedQueue<P>
where
    P: PendingOrderPolicy,
    K: SessionMigrationKv,
{
    type Step = PipelineLifecycle;

    fn is_overdue(&self, _rank: u16, arrival: Time, now: Time) -> bool {
        self.late.queue.is_overdue(arrival, now)
    }

    fn splits_by_class(&self, _rank: u16) -> bool {
        self.late.queue.splits_by_class()
    }

    fn rank_of(&self, _: u16, _: RequestId, _: u32, _: Time) -> Option<Rank> {
        None
    }

    fn pads(&self, _rank: u16) -> bool {
        false
    }

    fn started_prefills_mut(&mut self, rank: u16) -> &mut Vec<AdmissionCandidate> {
        &mut self.started[usize::from(rank)]
    }

    /// Admit from what this formation offered the rank. A request's session
    /// context moves here once it is sure to fit, and only then does its
    /// host-tier read, if any, get planned.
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
        let mut offers = self.late.take_offers(usize::from(rank));
        let mut finished = 0;
        let mut remaining_budget = budget;
        let mut passed_over = Vec::new();
        while remaining_budget > 0 {
            let Some((candidate, from)) = offers.peek_fresh(gate.queues, &mut |_| {
                unreachable!("the walk already ranked the offers")
            }) else {
                break;
            };
            let source = FreshSource::Queued(from);
            // A landed read the walk offered its own rank: its blocks become
            // its context here, as a landed read's do at the head of a rank,
            // and it is admitted with what HBM took of it (no second read for
            // what did not fit, which could otherwise be planned with no
            // length and never land).
            let landed_on = self.late.unpin(candidate.request_id);
            if let Some(landed_on) = landed_on {
                debug_assert_eq!(landed_on, rank);
                kv_store.restore_landed_read(rank, candidate.request_id, now);
            }
            let moves_here = landed_on.is_none();
            // A request that moves here is judged where its context is now.
            let judged_on = if moves_here {
                kv_store
                    .retained_prefix_partition(candidate.session_input)
                    .unwrap_or(rank)
            } else {
                rank
            };
            let mut resolved = kv_store.preview_prefill_context(
                judged_on,
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            );
            if !gate.admits(
                from == Queued::Pending,
                resolved.remaining_prefill_tokens(),
                None,
            ) {
                break;
            }
            let mut chunk_tokens = self.sizing.chunk_tokens(resolved, remaining_budget);
            if chunk_tokens == 0 {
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
            if moves_here {
                kv_store.migrate_session(candidate.request_id, candidate.session_input, rank, now);
                // Something admitted this formation may have pushed its
                // context out of HBM into a tier: then it reads here first.
                match lifecycle.reads.at_head(
                    rank,
                    &mut offers,
                    kv_store,
                    source,
                    candidate,
                    &mut passed_over,
                    now,
                ) {
                    AtHead::Admit => {}
                    AtHead::Moved => continue,
                    AtHead::Stop => break,
                }
                resolved = kv_store.preview_prefill_context(
                    rank,
                    candidate.fresh_prompt_tokens,
                    candidate.session_input,
                );
                chunk_tokens = self.sizing.chunk_tokens(resolved, remaining_budget);
                if chunk_tokens == 0 {
                    break;
                }
            }
            offers.take_fresh(from);
            let runs_now =
                lifecycle.admit(kv_store, context, rank, candidate, resolved, footprint, now);
            assert!(runs_now, "balanced retention does not combine with late binding");
            kv_store.schedule_prefill_chunk(candidate.request_id, rank, chunk_tokens);
            remaining_budget -= chunk_tokens;
            if chunk_tokens < resolved.remaining_prefill_tokens() {
                self.started[usize::from(rank)].push(candidate);
            } else {
                finished += 1;
            }
        }
        FreshReads::return_passed_over(&mut offers, passed_over);
        self.late.put_offers(usize::from(rank), offers);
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
