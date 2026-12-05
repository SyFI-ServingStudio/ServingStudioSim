//! Late binding across a stage's attention DP ranks (not vLLM; an explicitly
//! labelled idealization): no rank is chosen when a request arrives.
//!
//! Fresh requests wait in one shared queue (a `Deadline` over the pending
//! order, the only owner of their pending membership). Each formation walks
//! that queue in its order once and, for each request:
//!
//! - **ready** (its context is in some rank's HBM, or it has none): offers it
//!   to a rank whose fill reaches it this step (the work ahead of it in that
//!   rank's fill order is under the rank's budget, [`WorkAhead::before`]) and
//!   that fits its footprint: the rank holding its context if that one
//!   qualifies, else the one with the least work ahead. A request reached
//!   but fitting on no reaching rank stops the walk, as a rank's own fill
//!   stops at a prompt that cannot allocate;
//! - **needs a read** (a host tier holds more of its context than HBM does
//!   anywhere): unstaged, starts the read on a rank whose channel would begin
//!   it within the read-wait bound and which fits its footprint: the home
//!   rank while its load is under its budget, else the least-loaded one,
//!   moving the session's context there first; staged reads start in their
//!   own loading pass ([`LateBinding::start_staged_reads`]).
//!
//! Home first keeps contexts where they are while their rank keeps up:
//! moving one only shuffles soft-tier contents between ranks, and under KV
//! pressure a move into a fuller rank's cache loses part of it. A request
//! moves only when its home cannot reach it this step.
//!
//! The walk stops at the first request no rank's fill reaches, so reads start
//! only as admission gets to their requests, as vLLM's waiting loop starts a
//! KV-connector load only while it has budget; a read never jumps the queue.
//! A request past the force-schedule bound counts only the overdue work
//! ahead of it, so landed reads and started prompts that are not overdue
//! never hold it back. Requests the walk passes over keep their places.
//!
//! Offers live only within one formation: each rank's fill
//! ([`super::started_order::FillPrefillBudget::fill_prefill`]) draws from its
//! [`RankOffers`] as it would from its own queue, a request's session context
//! moves to the rank right before it is admitted there, and whatever the fill
//! did not take returns to the shared queue, in walk order, when the
//! formation ends ([`LateBinding::return_unadmitted`]). A request reading or
//! admitted on a rank stays there for its KV lifetime; only retained session
//! context, a soft-tier fact, moves between rounds.

use std::collections::{HashMap, VecDeque};

use crate::common::{RequestId, SessionInput, Time};
use crate::worker::kv::{LoadingQueue, SessionMigrationKv, TieredPrefixKv};
use crate::worker::shared::advance_scope::PartitionId;

use super::fresh_reads::{FreshQueue, FreshReads};
use super::policy::{ForceSchedule, QueueAccess, Queued};
use super::prefill_rank::Rank;
use super::read_wait::ReadWaitPolicy;
use super::started_order::{StartedOrder, WorkAhead};
use super::{AdmissionCandidate, Deadline, PendingOrderPolicy};

/// The shared queue, this formation's offers, and the walk's bookkeeping.
pub(super) struct LateBinding<P: PendingOrderPolicy> {
    pub(super) queue: Deadline<P>,
    pub(super) context: P::Context,
    /// Per rank: the requests offered this formation and not yet admitted.
    offers: Vec<RankOffers>,
    /// Walk position of every request taken out of the queue this formation.
    walk_index: HashMap<RequestId, u64>,
    /// Requests the walk passed over this formation.
    kept: Vec<(Queued, AdmissionCandidate)>,
    /// Landed reads back in the queue: the rank holding their blocks and the
    /// prefill tokens they compute.
    pinned: HashMap<RequestId, (PartitionId, u32)>,
    tally: LateTally,
}

impl<P: PendingOrderPolicy> LateBinding<P> {
    pub(super) fn new(queue: Deadline<P>, context: P::Context, ranks: usize, worker: u16) -> Self {
        Self {
            queue,
            context,
            offers: (0..ranks).map(|_| RankOffers::default()).collect(),
            walk_index: HashMap::new(),
            kept: Vec::new(),
            pinned: HashMap::new(),
            tally: LateTally {
                worker,
                ..LateTally::default()
            },
        }
    }

    /// Serve requests past `schedule`'s bound first.
    pub(super) fn with_force_schedule(mut self, schedule: ForceSchedule) -> Self {
        self.queue = self.queue.with_force_schedule(schedule);
        self
    }

    /// Requests waiting in the shared queue.
    pub(super) fn queued(&self) -> usize {
        self.queue.len()
    }

    /// Take `rank`'s offers out for its fill ([`Self::put_offers`] returns them).
    pub(super) fn take_offers(&mut self, rank: usize) -> RankOffers {
        std::mem::take(&mut self.offers[rank])
    }

    pub(super) fn put_offers(&mut self, rank: usize, offers: RankOffers) {
        debug_assert!(self.offers[rank].entries.is_empty());
        self.offers[rank] = offers;
    }

    /// Staged loading (not vLLM): start the reads the shared queue's
    /// requests need, in queue order, each on the least-loaded rank whose
    /// loading area has room, the session's context moving there first. A
    /// read no rank has room for stops its landing queue (HBM's or DRAM's) on
    /// every rank for the rest of the pass, so no later read jumps it; ready
    /// requests keep their places.
    pub(super) fn start_staged_reads<K: SessionMigrationKv>(
        &mut self,
        kv_store: &mut K,
        reads: &mut FreshReads,
        ranks: &[WorkAhead],
        now: Time,
    ) {
        let num_ranks = ranks.len();
        let mut load: Vec<u64> = (0..num_ranks)
            .map(|rank| ranks[rank].total() + reads.reading_compute_tokens(rank as PartitionId))
            .collect();
        let (mut hbm_stopped, mut dram_stopped) = (false, false);
        let mut kept = Vec::new();
        while !(hbm_stopped && dram_stopped) {
            let store: &K = kv_store;
            let Some((candidate, from)) =
                self.queue
                    .peek_head(QueueAccess::All, &mut self.context, &mut |candidate| {
                        most_reusable_prefix_tokens(
                            store,
                            candidate.fresh_prompt_tokens,
                            candidate.session_input,
                        )
                    })
            else {
                break;
            };
            self.queue.take_head(from, &mut self.context);
            let home = kv_store.session_home(candidate.session_input);
            let Some(queue) = home
                .and_then(|home| plan_read(kv_store, home, &candidate, now))
                .map(|plan| plan.staged.expect("a staged read").queue)
            else {
                kept.push((from, candidate));
                continue;
            };
            let stopped = match queue {
                LoadingQueue::Hbm => &mut hbm_stopped,
                LoadingQueue::Dram => &mut dram_stopped,
            };
            let target = (!*stopped)
                .then(|| {
                    (0..num_ranks as PartitionId)
                        .filter(|&rank| {
                            plan_read_on(kv_store, rank, &candidate, now)
                                .is_some_and(|plan| kv_store.has_loading_room(rank, &plan))
                        })
                        .min_by_key(|&rank| (load[usize::from(rank)], Some(rank) != home, rank))
                })
                .flatten();
            let Some(rank) = target else {
                *stopped = true;
                kept.push((from, candidate));
                continue;
            };
            match self.start_read(kv_store, reads, rank, candidate, home, now, |kv, plan| {
                kv.has_loading_room(rank, plan)
            }) {
                Some(compute) => load[usize::from(rank)] += u64::from(compute),
                None => kept.push((from, candidate)),
            }
        }
        for (from, candidate) in kept.into_iter().rev() {
            self.queue.return_head(candidate, from, &mut self.context);
        }
    }

    /// Walk the shared queue in its order and offer each request to a rank
    /// (module docs). `ranks` holds each rank's work ahead in `order`'s fill
    /// and gains what is offered; `budgets` are the ranks' prefill budgets
    /// this step.
    pub(super) fn offer<K: SessionMigrationKv>(
        &mut self,
        kv_store: &mut K,
        ranks: &mut [WorkAhead],
        budgets: &[u32],
        order: StartedOrder,
        now: Time,
    ) {
        let num_ranks = budgets.len();
        let after = self.queue.bound();
        for offers in &mut self.offers {
            offers.after = after;
        }
        let mut blocked = false;
        loop {
            let store: &K = kv_store;
            let Some((candidate, from)) =
                self.queue
                    .peek_head(QueueAccess::All, &mut self.context, &mut |candidate| {
                        most_reusable_prefix_tokens(
                            store,
                            candidate.fresh_prompt_tokens,
                            candidate.session_input,
                        )
                    })
            else {
                break;
            };
            let overdue = matches!(from, Queued::Overdue { .. });
            let pinned = self.pinned.get(&candidate.request_id).copied();
            let (needs_read, compute) = match pinned {
                Some((_, compute)) => (false, compute),
                None => {
                    let home = kv_store.session_home(candidate.session_input);
                    match home.and_then(|home| plan_read(kv_store, home, &candidate, now)) {
                        Some(plan) => (true, compute_after_read(&candidate, plan.hit_tokens)),
                        None => (false, ready_compute_tokens(kv_store, &candidate)),
                    }
                }
            };
            // A request no rank's fill reaches ends the walk: nothing after it
            // in the order is reached either.
            if !(0..num_ranks)
                .any(|rank| ranks[rank].before(order, overdue, compute) < u64::from(budgets[rank]))
            {
                self.tally.stops_no_budget += 1;
                break;
            }
            self.queue.take_head(from, &mut self.context);
            self.walk_index
                .insert(candidate.request_id, self.walk_index.len() as u64);
            if let Some((rank, _)) = pinned {
                // A landed read: its blocks are on `rank`, which takes it when
                // its fill reaches it; it keeps its place otherwise.
                let rank = usize::from(rank);
                if ranks[rank].before(order, overdue, compute) < u64::from(budgets[rank]) {
                    if overdue {
                        ranks[rank].offered_overdue += u64::from(compute);
                    } else {
                        ranks[rank].offered_pending += u64::from(compute);
                    }
                    self.offers[rank].entries.push_back((from, candidate));
                    self.tally.offered += 1;
                } else {
                    self.tally.kept_landed += 1;
                    self.kept.push((from, candidate));
                }
                continue;
            }
            if blocked {
                self.kept.push((from, candidate));
                continue;
            }
            if needs_read {
                // Its read has not started (no rank had room or a channel in
                // time when the prefetch pass reached it): it keeps its place.
                self.tally.kept_unread += 1;
                self.kept.push((from, candidate));
                continue;
            }
            let resolved = kv_store.preview_prefill_context(
                kv_store
                    .retained_prefix_partition(candidate.session_input)
                    .unwrap_or(0),
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            );
            let footprint = kv_store.footprint(
                candidate.request_id,
                resolved.post_prefill_context_tokens(),
                candidate.remaining_output_tokens,
            );
            // The rank holding the retained prefix takes the request while its
            // fill reaches it; otherwise the reaching rank with the least work
            // ahead does, and the context moves there at admit.
            let holder = kv_store.retained_prefix_partition(candidate.session_input);
            let target = (0..num_ranks)
                .filter(|&rank| {
                    ranks[rank].before(order, overdue, compute) < u64::from(budgets[rank])
                        && kv_store.fits(rank as PartitionId, &footprint)
                })
                .min_by_key(|&rank| {
                    (
                        Some(rank as PartitionId) != holder,
                        ranks[rank].before(order, overdue, compute),
                        rank,
                    )
                });
            let Some(rank) = target else {
                // Reached but fits on no reaching rank: as a rank's fill stops
                // at a prompt that cannot allocate, nothing after it takes
                // space; only landed reads, whose space is theirs already,
                // still go.
                self.tally.stops_no_fit += 1;
                self.kept.push((from, candidate));
                blocked = true;
                continue;
            };
            if overdue {
                ranks[rank].offered_overdue += u64::from(compute);
            } else {
                ranks[rank].offered_pending += u64::from(compute);
            }
            self.offers[rank].entries.push_back((from, candidate));
            self.tally.offered += 1;
        }
    }

    /// Move `candidate`'s session to `rank` and start its read there if the
    /// read the store now plans still passes `may_start`; returns the
    /// prefill tokens the request computes once admitted.
    #[allow(clippy::too_many_arguments)]
    fn start_read<K: SessionMigrationKv>(
        &mut self,
        kv_store: &mut K,
        reads: &mut FreshReads,
        rank: PartitionId,
        candidate: AdmissionCandidate,
        home: Option<PartitionId>,
        now: Time,
        may_start: impl Fn(&K, &crate::worker::kv::TierReadPlan<K::Footprint>) -> bool,
    ) -> Option<u32> {
        if home != Some(rank) {
            kv_store.migrate_session(candidate.request_id, candidate.session_input, rank, now);
            self.tally.migrations += 1;
        }
        let plan = plan_read(kv_store, rank, &candidate, now)?;
        if !may_start(kv_store, &plan) {
            return None;
        }
        let compute = compute_after_read(&candidate, plan.hit_tokens);
        kv_store.start_tier_read(
            rank,
            candidate.request_id,
            candidate.session_input,
            plan,
            now,
        );
        reads.start_reading(rank, candidate, compute);
        self.tally.reads += 1;
        Some(compute)
    }

    /// Landed reads rejoin the shared queue at their place in the order,
    /// pinned to the rank holding their blocks (restored into its HBM when
    /// that rank admits them).
    pub(super) fn absorb_landed(
        &mut self,
        reads: &mut FreshReads,
        requests: &crate::common::SharedRequests,
        now: Time,
    ) {
        for (rank, candidate, compute) in reads.drain_landed() {
            let arrival = requests.borrow()[candidate.request_id]
                .request
                .core
                .arrival_time;
            self.pinned.insert(candidate.request_id, (rank, compute));
            self.queue
                .reinsert(candidate, arrival, now, &mut self.context);
        }
    }

    /// A pinned request's rank admitted it: its blocks become its context
    /// there. Returns the rank it was pinned to.
    pub(super) fn unpin(&mut self, request: RequestId) -> Option<PartitionId> {
        self.pinned.remove(&request).map(|(rank, _)| rank)
    }

    /// Prefetch (after the formation's fill): walk the shared queue in its
    /// order and start the read of every request that needs one, bounded only
    /// by real resources. A read starts on a rank whose channel begins it
    /// within the read-wait bound and which fits the request's footprint, the
    /// one with the least read work bound to it (reading or landed), the
    /// session's home on a tie; the context moves there first. A request
    /// whose read fits on no rank stops the pass: a later read never takes
    /// the space an earlier one waits for. One past the read-wait bound on
    /// every rank keeps its place (or stops the pass under
    /// [`ReadWaitPolicy::Block`]).
    pub(super) fn prefetch_reads<K: SessionMigrationKv>(
        &mut self,
        kv_store: &mut K,
        reads: &mut FreshReads,
        num_ranks: usize,
        now: Time,
    ) {
        let read_wait = reads.read_wait();
        let mut load: Vec<u64> = (0..num_ranks)
            .map(|rank| reads.reading_compute_tokens(rank as PartitionId))
            .collect();
        for &(rank, compute) in self.pinned.values() {
            load[usize::from(rank)] += u64::from(compute);
        }
        let mut kept = Vec::new();
        loop {
            let store: &K = kv_store;
            let Some((candidate, from)) =
                self.queue
                    .peek_head(QueueAccess::All, &mut self.context, &mut |candidate| {
                        most_reusable_prefix_tokens(
                            store,
                            candidate.fresh_prompt_tokens,
                            candidate.session_input,
                        )
                    })
            else {
                break;
            };
            self.queue.take_head(from, &mut self.context);
            if self.pinned.contains_key(&candidate.request_id) {
                kept.push((from, candidate));
                continue;
            }
            let home = kv_store.session_home(candidate.session_input);
            if home
                .and_then(|home| plan_read(kv_store, home, &candidate, now))
                .is_none()
            {
                // Ready: a read past it may not take the space it waits for.
                let resolved = kv_store.preview_prefill_context(
                    kv_store
                        .retained_prefix_partition(candidate.session_input)
                        .unwrap_or(0),
                    candidate.fresh_prompt_tokens,
                    candidate.session_input,
                );
                let footprint = kv_store.footprint(
                    candidate.request_id,
                    resolved.post_prefill_context_tokens(),
                    candidate.remaining_output_tokens,
                );
                kept.push((from, candidate));
                if !(0..num_ranks as PartitionId).any(|rank| kv_store.fits(rank, &footprint)) {
                    break;
                }
                continue;
            }
            let mut past_wait = false;
            let target = (0..num_ranks as PartitionId)
                .filter(|&rank| {
                    let Some(plan) = plan_read_on(kv_store, rank, &candidate, now) else {
                        return false;
                    };
                    if read_wait.is_some_and(|read_wait| read_wait.exceeded(plan.queue_wait)) {
                        past_wait = true;
                        return false;
                    }
                    kv_store.fits(rank, &plan.hold)
                })
                .min_by_key(|&rank| (load[usize::from(rank)], Some(rank) != home, rank));
            match target {
                Some(rank) => {
                    let started =
                        self.start_read(kv_store, reads, rank, candidate, home, now, |kv, plan| {
                            !read_wait.is_some_and(|read_wait| read_wait.exceeded(plan.queue_wait))
                                && kv.fits(rank, &plan.hold)
                        });
                    match started {
                        Some(compute) => load[usize::from(rank)] += u64::from(compute),
                        None => kept.push((from, candidate)),
                    }
                }
                None if past_wait => {
                    self.tally.kept_read_wait += 1;
                    kept.push((from, candidate));
                    if read_wait.is_some_and(|read_wait| read_wait.policy == ReadWaitPolicy::Block)
                    {
                        break;
                    }
                }
                None => {
                    self.tally.stops_no_fit += 1;
                    kept.push((from, candidate));
                    break;
                }
            }
        }
        for (from, candidate) in kept.into_iter().rev() {
            self.queue.return_head(candidate, from, &mut self.context);
        }
    }

    /// End the formation: every request the walk passed over and every offer
    /// no fill took go back to the shared queue, in walk order; requests a
    /// fill put back without a walk position (a landed read evicted again)
    /// go to the front. `scheduled` is each rank's prefill this step and
    /// `budgets` its budget, for the tally.
    pub(super) fn return_unadmitted(&mut self, scheduled: &[u64], budgets: &[u32], now: Time) {
        let mut unadmitted = std::mem::take(&mut self.kept);
        for offers in &mut self.offers {
            self.tally.returned += offers.entries.len() as u64;
            unadmitted.extend(offers.entries.drain(..));
            offers.peeked = None;
        }
        unadmitted
            .sort_by_key(|(_, candidate)| self.walk_index.get(&candidate.request_id).copied());
        for (from, candidate) in unadmitted.into_iter().rev() {
            self.queue.return_head(candidate, from, &mut self.context);
        }
        self.walk_index.clear();
        let stopped_for_budget = self.tally.walk_stopped_for_budget();
        let idle = scheduled
            .iter()
            .zip(budgets)
            .any(|(&scheduled, &budget)| scheduled < u64::from(budget));
        self.tally.formation(now, stopped_for_budget && idle);
    }
}

/// The requests one formation offered one rank, in walk order. A rank's fill
/// draws from it as from its own queue.
#[derive(Debug, Default)]
pub(super) struct RankOffers {
    entries: VecDeque<(Queued, AdmissionCandidate)>,
    /// Where the last [`FreshQueue::peek_fresh`] found its candidate.
    peeked: Option<usize>,
    /// The shared queue's force-schedule bound.
    after: Option<Time>,
}

impl FreshQueue for RankOffers {
    fn is_overdue(&self, arrival: Time, now: Time) -> bool {
        self.after
            .is_some_and(|after| now.0.saturating_sub(arrival.0) >= after.0)
    }

    fn has_bound(&self) -> bool {
        self.after.is_some()
    }

    fn peek_fresh(
        &mut self,
        access: QueueAccess,
        _held: &mut dyn FnMut(AdmissionCandidate) -> u32,
    ) -> Option<(AdmissionCandidate, Queued)> {
        let index = match access {
            QueueAccess::All => (!self.entries.is_empty()).then_some(0),
            QueueAccess::Overdue => self
                .entries
                .front()
                .filter(|(from, _)| matches!(from, Queued::Overdue { .. }))
                .map(|_| 0),
            QueueAccess::Pending => self
                .entries
                .iter()
                .position(|(from, _)| *from == Queued::Pending),
            QueueAccess::OverdueHits | QueueAccess::PendingHits => {
                unreachable!("late binding does not split by cost class")
            }
        };
        self.peeked = index;
        index.map(|index| {
            let (from, candidate) = self.entries[index];
            (candidate, from)
        })
    }

    fn take_fresh(&mut self, from: Queued) -> AdmissionCandidate {
        let index = self.peeked.take().expect("a peeked offer");
        let (offered_from, candidate) = self.entries.remove(index).expect("a peeked offer");
        debug_assert_eq!(offered_from, from);
        candidate
    }

    fn return_fresh(&mut self, candidate: AdmissionCandidate, from: Queued) {
        self.entries.push_front((from, candidate));
    }

    fn restore_set_aside(&mut self) {}

    fn head_rank(&self) -> Option<Rank> {
        None
    }
}

/// The most of `session_input`'s prefix any partition can reuse: how the
/// shared queue ranks a request, its context moving at no cost.
pub(super) fn most_reusable_prefix_tokens<K: TieredPrefixKv + ?Sized>(
    kv_store: &K,
    fresh_prompt_tokens: u32,
    session_input: SessionInput,
) -> u32 {
    (0..kv_store.num_partitions() as PartitionId)
        .map(|partition| {
            kv_store.reusable_prefix_tokens(partition, fresh_prompt_tokens, session_input)
        })
        .max()
        .unwrap_or(0)
}

/// The prefill tokens a ready request computes wherever it is admitted: its
/// context moves along, so what HBM holds anywhere is resident.
fn ready_compute_tokens<K: TieredPrefixKv>(kv_store: &K, candidate: &AdmissionCandidate) -> u32 {
    kv_store
        .preview_prefill_context(
            kv_store
                .retained_prefix_partition(candidate.session_input)
                .unwrap_or(0),
            candidate.fresh_prompt_tokens,
            candidate.session_input,
        )
        .remaining_prefill_tokens()
}

/// The prefill tokens a request computes once a read of `hit_tokens` landed.
fn compute_after_read(candidate: &AdmissionCandidate, hit_tokens: u64) -> u32 {
    let context = u64::from(candidate.fresh_prompt_tokens)
        + u64::from(candidate.session_input.declared_prefix_tokens());
    context.saturating_sub(hit_tokens).max(1) as u32
}

fn plan_read<K: TieredPrefixKv>(
    kv_store: &K,
    partition: PartitionId,
    candidate: &AdmissionCandidate,
    now: Time,
) -> Option<crate::worker::kv::TierReadPlan<K::Footprint>> {
    kv_store.plan_tier_read(
        partition,
        candidate.request_id,
        candidate.fresh_prompt_tokens,
        candidate.remaining_output_tokens,
        candidate.session_input,
        now,
    )
}

fn plan_read_on<K: SessionMigrationKv>(
    kv_store: &K,
    target: PartitionId,
    candidate: &AdmissionCandidate,
    now: Time,
) -> Option<crate::worker::kv::TierReadPlan<K::Footprint>> {
    kv_store.plan_tier_read_on(
        target,
        candidate.request_id,
        candidate.fresh_prompt_tokens,
        candidate.remaining_output_tokens,
        candidate.session_input,
        now,
    )
}

/// Per-minute log of the walk ("late binding tally"), so a run's offers,
/// reads, moves and pass-overs can be read per window.
#[derive(Debug, Default)]
struct LateTally {
    worker: u16,
    minute: u64,
    formations: u64,
    offered: u64,
    reads: u64,
    migrations: u64,
    kept_read_wait: u64,
    kept_landed: u64,
    kept_unread: u64,
    stops_no_budget: u64,
    stops_no_fit: u64,
    returned: u64,
    /// Formations whose walk stopped for lack of budget while some rank's
    /// fill scheduled less than its budget (KV, chunk alignment or a read
    /// found at admission cut it short).
    idle_with_queue: u64,
    /// `stops_no_budget` when the current formation began.
    stops_at_formation_start: u64,
}

impl LateTally {
    fn walk_stopped_for_budget(&self) -> bool {
        self.stops_no_budget > self.stops_at_formation_start
    }

    fn formation(&mut self, now: Time, idle_with_queue: bool) {
        let minute = (now.as_ms() / 60_000.0) as u64;
        if minute != self.minute {
            self.flush();
            self.minute = minute;
        }
        self.formations += 1;
        self.idle_with_queue += u64::from(idle_with_queue);
        self.stops_at_formation_start = self.stops_no_budget;
    }

    fn flush(&mut self) {
        if self.formations > 0 {
            tracing::info!(
                worker = self.worker,
                minute = self.minute,
                formations = self.formations,
                offered = self.offered,
                reads = self.reads,
                migrations = self.migrations,
                kept_read_wait = self.kept_read_wait,
                kept_landed = self.kept_landed,
                kept_unread = self.kept_unread,
                stops_no_budget = self.stops_no_budget,
                stops_no_fit = self.stops_no_fit,
                returned = self.returned,
                idle_with_queue = self.idle_with_queue,
                "late binding tally"
            );
        }
        // Field by field: assigning a fresh tally would drop (and flush) this one.
        self.formations = 0;
        self.offered = 0;
        self.reads = 0;
        self.migrations = 0;
        self.kept_read_wait = 0;
        self.kept_landed = 0;
        self.kept_unread = 0;
        self.stops_no_budget = 0;
        self.stops_no_fit = 0;
        self.returned = 0;
        self.idle_with_queue = 0;
        self.stops_at_formation_start = 0;
    }
}

impl Drop for LateTally {
    fn drop(&mut self) {
        self.flush();
    }
}
