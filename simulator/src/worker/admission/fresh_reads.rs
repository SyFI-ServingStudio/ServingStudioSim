//! Host-tier reads of fresh requests, shared by the chunked lifecycles: the
//! pipeline head (one partition) and the whole-iteration chunked prefill (one
//! per attention DP rank).
//!
//! With host tiers behind HBM (`TieredPrefixKv`), a fresh request goes pending
//! -> reading -> landed -> started, as under vLLM's KV connector: when
//! admission reaches a request whose context its partition's tiers hold beyond
//! HBM, its read starts if the whole request fits in HBM, holding that
//! footprint, and the request leaves its queue (`WAITING_FOR_REMOTE_KVS`)
//! while other requests go ahead; one that does not fit stops admission. Once
//! the read lands the request is offered before every queue of its partition,
//! in landing order, and its context goes back into HBM just before admission
//! resolves its prefix; one evicted again before admission is read again. A
//! `ReadWait` bound passes over or stops at a request whose tier would begin
//! its read too late (`read_wait.rs`).
//!
//! Under staged loading (a loading area, not vLLM) reads start in a loading
//! pass before each fresh-admission pass instead: it walks the overdue
//! requests, then the pending order, and starts each read the KV store's
//! loading area has room for. A read that does not fit stops its landing
//! queue (HBM's, or DRAM's for an SSD read that hops on) for the rest of the
//! pass, so no later read jumps it; requests that start no read keep their
//! places. Admission passes over a request still needing a read, holding
//! nothing, and a landed one whose context HBM evicted again goes back to the
//! pending order to be read again.
//!
//! The lifecycle owns its partitions' queues (`Deadline`) and hands each call
//! the one partition it works on; this module owns only the requests out of
//! those queues and when their reads start. Every request ranks by
//! [`TieredPrefixKv::reusable_prefix_tokens`], which is HBM's resident prefix
//! without tiers.

use std::collections::{HashMap, VecDeque};

use crate::common::{RequestId, Time};
use crate::worker::kv::{LoadingQueue, TieredPrefixKv};
use crate::worker::shared::advance_scope::PartitionId;

use super::policy::{QueueAccess, Queued};
use super::read_wait::{ReadWait, ReadWaitPolicy};
use super::{AdmissionCandidate, Deadline, PendingOrderPolicy};

/// Where a fresh-admission pass found its candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FreshSource {
    Landed,
    Queued(Queued),
}

/// What admission does with the candidate at the head of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AtHead {
    /// Its context is in HBM: admit it as any request.
    Admit,
    /// It left the head: its read started, or the pass went past it.
    Moved,
    /// Admission stops here this pass.
    Stop,
}

/// A request whose read has landed.
#[derive(Clone, Copy, Debug)]
struct Landed {
    candidate: AdmissionCandidate,
    /// Its context is back in HBM.
    restored: bool,
}

#[derive(Debug)]
pub(super) struct FreshReads {
    /// Fresh requests out of their queue while their host-tier read runs.
    reading: HashMap<RequestId, (PartitionId, AdmissionCandidate)>,
    /// Per partition: requests whose read has landed, in landing order,
    /// offered before every queue.
    landed: Vec<VecDeque<Landed>>,
    /// When a read may start; `None`: whenever it fits (vLLM).
    read_wait: Option<ReadWait>,
}

impl FreshReads {
    pub(super) fn new(partitions: usize) -> Self {
        Self {
            reading: HashMap::new(),
            landed: (0..partitions).map(|_| VecDeque::new()).collect(),
            read_wait: None,
        }
    }

    /// Start a read only within `read_wait` of its tier's channel.
    pub(super) fn set_read_wait(&mut self, read_wait: ReadWait) {
        assert!(
            read_wait.max > Time::ZERO,
            "a read-wait bound must be positive"
        );
        self.read_wait = Some(read_wait);
    }

    /// Requests out of their queue while their read runs.
    pub(super) fn reading(&self) -> usize {
        self.reading.len()
    }

    /// Requests reading or landed and not yet admitted.
    pub(super) fn len(&self) -> usize {
        self.reading.len() + self.landed.iter().map(VecDeque::len).sum::<usize>()
    }

    /// The next fresh candidate of `partition`: a landed read, then what
    /// `queues` offers of the overdue requests and the pending order, whose
    /// head is re-ranked by what HBM or a tier now holds. Landed reads come
    /// only with the pending order.
    pub(super) fn peek<P: PendingOrderPolicy, K: TieredPrefixKv>(
        &self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        kv_store: &K,
        queues: QueueAccess,
    ) -> Option<(FreshSource, AdmissionCandidate)> {
        if queues.takes_pending() {
            if let Some(landed) = self.landed[usize::from(partition)].front() {
                return Some((FreshSource::Landed, landed.candidate));
            }
        }
        policy
            .peek_head(queues, policy_context, &mut |candidate| {
                kv_store.reusable_prefix_tokens(
                    partition,
                    candidate.fresh_prompt_tokens,
                    candidate.session_input,
                )
            })
            .map(|(candidate, queued)| (FreshSource::Queued(queued), candidate))
    }

    /// Take the candidate [`Self::peek`] returned out of its source.
    pub(super) fn take<P: PendingOrderPolicy>(
        &mut self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        source: FreshSource,
        candidate: AdmissionCandidate,
    ) {
        match source {
            FreshSource::Landed => {
                let landed = self.landed[usize::from(partition)].pop_front();
                debug_assert_eq!(landed.map(|landed| landed.candidate), Some(candidate));
            }
            FreshSource::Queued(queued) => {
                let taken = policy.take_head(queued, policy_context);
                debug_assert_eq!(taken, candidate);
            }
        }
    }

    /// Put the candidates passed over this pass back at the front of the
    /// queues they came from, in their order, after the pending requests a
    /// hits-only pass went past. A landed one, whose context HBM evicted
    /// again, goes back to the pending order.
    pub(super) fn return_passed_over<P: PendingOrderPolicy>(
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        passed_over: Vec<(FreshSource, AdmissionCandidate)>,
    ) {
        policy.restore_set_aside(policy_context);
        for (source, candidate) in passed_over.into_iter().rev() {
            let queued = match source {
                FreshSource::Landed => Queued::Pending,
                FreshSource::Queued(queued) => queued,
            };
            policy.return_head(candidate, queued, policy_context);
        }
    }

    /// Staged loading: start `partition`'s reads of the overdue requests,
    /// then of the pending order, in order, while the loading area each lands
    /// in has room (module docs). The pass ends once both landing queues have
    /// stopped.
    pub(super) fn start_staged_reads<P: PendingOrderPolicy, K: TieredPrefixKv>(
        &mut self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        kv_store: &mut K,
        now: Time,
    ) {
        let (mut hbm_stopped, mut dram_stopped) = (false, false);
        let mut kept = Vec::new();
        let mut walked_in_place = false;
        while !(hbm_stopped && dram_stopped) {
            if hbm_stopped && !walked_in_place {
                walked_in_place = true;
                if self.start_dram_reads_in_place(partition, policy, kv_store, now) {
                    break;
                }
            }
            let Some((candidate, queued)) =
                policy.peek_head(QueueAccess::All, policy_context, &mut |candidate| {
                    kv_store.reusable_prefix_tokens(
                        partition,
                        candidate.fresh_prompt_tokens,
                        candidate.session_input,
                    )
                })
            else {
                break;
            };
            policy.take_head(queued, policy_context);
            let source = FreshSource::Queued(queued);
            let Some(read) = kv_store.plan_tier_read(
                partition,
                candidate.request_id,
                candidate.fresh_prompt_tokens,
                candidate.remaining_output_tokens,
                candidate.session_input,
                now,
            ) else {
                kept.push((source, candidate));
                continue;
            };
            let stopped = match read.staged.expect("a staged read").queue {
                LoadingQueue::Hbm => &mut hbm_stopped,
                LoadingQueue::Dram => &mut dram_stopped,
            };
            if *stopped || !kv_store.has_loading_room(partition, &read) {
                *stopped = true;
                kept.push((source, candidate));
                continue;
            }
            kv_store.start_tier_read(
                partition,
                candidate.request_id,
                candidate.session_input,
                read,
                now,
            );
            self.reading
                .insert(candidate.request_id, (partition, candidate));
        }
        Self::return_passed_over(policy, policy_context, kept);
    }

    /// The rest of a loading pass whose HBM queue has stopped: only a read
    /// landing in DRAM (an SSD read) can still start, so walk the queues in
    /// place, skipping by [`TieredPrefixKv::may_plan_dram_read`] every request
    /// that cannot plan one, instead of taking each out and putting it back.
    /// Starts and stops exactly where the taking walk would; requests that
    /// start no read keep their places. Returns `false`, starting nothing,
    /// under a queue order that cannot be walked in place.
    fn start_dram_reads_in_place<P: PendingOrderPolicy, K: TieredPrefixKv>(
        &mut self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        kv_store: &mut K,
        now: Time,
    ) -> bool {
        let mut started = Vec::new();
        let walked = policy.visit_all_in_order(&mut |candidate, _queued| {
            if !kv_store.may_plan_dram_read(partition, candidate.session_input) {
                return true;
            }
            let Some(read) = kv_store.plan_tier_read(
                partition,
                candidate.request_id,
                candidate.fresh_prompt_tokens,
                candidate.remaining_output_tokens,
                candidate.session_input,
                now,
            ) else {
                return true;
            };
            match read.staged.expect("a staged read").queue {
                // HBM's queue has stopped: the request keeps its place.
                LoadingQueue::Hbm => true,
                // No room stops DRAM's queue, which ends the pass.
                LoadingQueue::Dram if !kv_store.has_loading_room(partition, &read) => false,
                LoadingQueue::Dram => {
                    kv_store.start_tier_read(
                        partition,
                        candidate.request_id,
                        candidate.session_input,
                        read,
                        now,
                    );
                    started.push(candidate);
                    true
                }
            }
        });
        for candidate in started {
            let taken = PendingOrderPolicy::remove(policy, candidate.request_id);
            debug_assert_eq!(taken, Some(candidate));
            self.reading
                .insert(candidate.request_id, (partition, candidate));
        }
        walked
    }

    /// Move the reads landed by `now` from reading to their partition's
    /// landed queue; returns the latest landing.
    pub(super) fn land<K: TieredPrefixKv>(&mut self, kv_store: &mut K, now: Time) -> Option<Time> {
        let mut latest = None;
        for (request, ready) in kv_store.take_landed_reads(now) {
            let (partition, candidate) = self
                .reading
                .remove(&request)
                .expect("a landed read belongs to a reading request");
            self.landed[usize::from(partition)].push_back(Landed {
                candidate,
                restored: false,
            });
            latest = Some(ready);
        }
        latest
    }

    /// Decide what admission does with the candidate [`Self::peek`] returned
    /// (module docs). A landed candidate's context goes back into HBM; one
    /// whose partition's tiers hold more than HBM starts its read or is
    /// passed over (`passed_over` takes it), or stops admission.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn at_head<P: PendingOrderPolicy, K: TieredPrefixKv>(
        &mut self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        kv_store: &mut K,
        source: FreshSource,
        candidate: AdmissionCandidate,
        passed_over: &mut Vec<(FreshSource, AdmissionCandidate)>,
        now: Time,
    ) -> AtHead {
        let landed = &mut self.landed[usize::from(partition)];
        if source == FreshSource::Landed && !landed[0].restored {
            // Its blocks were held since the read started: the context
            // fills them and the admission that follows takes them over.
            kv_store.restore_landed_read(partition, candidate.request_id, now);
            landed[0].restored = true;
            return AtHead::Admit;
        }
        let Some(read) = kv_store.plan_tier_read(
            partition,
            candidate.request_id,
            candidate.fresh_prompt_tokens,
            candidate.remaining_output_tokens,
            candidate.session_input,
            now,
        ) else {
            return AtHead::Admit;
        };
        if kv_store.stages_tier_reads() {
            // Not landed: a loading pass starts its read.
            self.take(partition, policy, policy_context, source, candidate);
            passed_over.push((source, candidate));
            return AtHead::Moved;
        }
        if let Some(read_wait) = self
            .read_wait
            .filter(|read_wait| read_wait.exceeded(read.queue_wait))
        {
            match read_wait.policy {
                ReadWaitPolicy::PassOver => {
                    self.take(partition, policy, policy_context, source, candidate);
                    passed_over.push((source, candidate));
                    return AtHead::Moved;
                }
                ReadWaitPolicy::Block => return AtHead::Stop,
            }
        }
        // The whole request must fit before its read starts (vLLM's waiting
        // loop stops at an async load that cannot allocate).
        if !kv_store.fits(partition, &read.hold) {
            return AtHead::Stop;
        }
        kv_store.start_tier_read(
            partition,
            candidate.request_id,
            candidate.session_input,
            read,
            now,
        );
        self.take(partition, policy, policy_context, source, candidate);
        self.reading
            .insert(candidate.request_id, (partition, candidate));
        AtHead::Moved
    }

    /// Whether serving `partition`'s overdue misses oldest first would evict
    /// a queued request's held context. Those requests compute `horizon`
    /// prefill tokens ahead of everything else, and each computed context is
    /// written to the tiers (write-through as it finishes, or into the victim
    /// tier as HBM makes room for it), so `horizon` written tokens is the
    /// horizon. A context is at risk if it evicts it from every tier holding
    /// it, its session's queued request resumes from it, and HBM does not
    /// hold it for a victim tier to take.
    pub(super) fn held_context_at_risk<P: PendingOrderPolicy, K: TieredPrefixKv>(
        partition: PartitionId,
        policy: &Deadline<P>,
        kv_store: &K,
        horizon: u64,
    ) -> bool {
        let victim_tier = kv_store.tiers_take_hbm_evictions(partition);
        kv_store
            .tier_sessions_at_risk(partition, horizon)
            .into_iter()
            .any(|session_id| {
                let Some(candidate) = policy.queued_in_session(session_id) else {
                    return false;
                };
                let (fresh, session_input) =
                    (candidate.fresh_prompt_tokens, candidate.session_input);
                let hbm = kv_store.resident_prefix_tokens(fresh, session_input);
                !(hbm > 0 && victim_tier)
                    && kv_store.reusable_prefix_tokens(partition, fresh, session_input) > hbm
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::SessionInput;
    use crate::worker::admission::policy::{
        EnqueueSequence, HitsFirst, PendingOrder, PendingOrderKind,
    };
    use crate::worker::kv::KvCacheStore;

    /// `P` with its in-place visit hidden: a loading pass over it takes every
    /// request out and puts it back, the walk the in-place one replaces.
    struct TakingWalk<P>(P);

    impl<P: PendingOrderPolicy<Context = ()>> PendingOrderPolicy for TakingWalk<P> {
        type Context = ();

        fn push(&mut self, candidate: AdmissionCandidate, context: &mut ()) {
            self.0.push(candidate, context);
        }
        fn push_front(&mut self, candidate: AdmissionCandidate, context: &mut ()) {
            self.0.push_front(candidate, context);
        }
        fn peek(&self) -> Option<AdmissionCandidate> {
            self.0.peek()
        }
        fn pop(&mut self, context: &mut ()) -> Option<AdmissionCandidate> {
            self.0.pop(context)
        }
        fn remove(&mut self, request: RequestId) -> Option<AdmissionCandidate> {
            self.0.remove(request)
        }
        fn contains(&self, request: RequestId) -> bool {
            self.0.contains(request)
        }
        fn len(&self) -> usize {
            self.0.len()
        }
        fn queued_kv_tokens(&self) -> u64 {
            self.0.queued_kv_tokens()
        }
        fn queued_prompt_tokens(&self) -> u64 {
            self.0.queued_prompt_tokens()
        }
    }

    /// One loading pass over `requests` (session, declared prefix; session 0
    /// is a standalone request), half of them overdue and split by class, on
    /// the staged store with an SSD: sessions in `in_dram` read from DRAM onto
    /// HBM's queue, the others from SSD onto DRAM's. Returns what a pass
    /// leaves behind: every read's landing, in order, and the queue's order.
    fn loading_pass<P: PendingOrderPolicy<Context = ()>>(
        inner: P,
        contexts: &[u32],
        in_dram: &[u32],
        requests: &[(u32, u32)],
    ) -> (Vec<(RequestId, Time)>, Vec<RequestId>, usize) {
        let mut kv_store = KvCacheStore::staged_for_test(contexts, true);
        for &session in in_dram {
            kv_store
                .evict_to_victim_tier_for_test(session, u64::from(contexts[session as usize - 1]));
        }
        let mut policy = Deadline::new(inner)
            .with_bound(Time::from_ms(10.0))
            .with_hits_first(HitsFirst::Always);
        let mut sequence = EnqueueSequence::default();
        for (i, &(session_id, declared)) in requests.iter().enumerate() {
            let session_input = if session_id == 0 {
                SessionInput::Standalone
            } else {
                SessionInput::Session {
                    session_id,
                    session_start_time: Time::ZERO,
                    declared_prefix_tokens: declared,
                }
            };
            let candidate = sequence.freeze(
                RequestId(i as u32),
                10 + (i as u32 * 37) % 500,
                1,
                session_input,
                Time::ZERO,
                0,
            );
            policy.push_arrived(candidate, Time::from_ms(i as f64), &mut ());
        }
        let now = Time::from_ms(requests.len() as f64 / 2.0 + 10.0);
        policy.promote(now, |candidate| candidate.request_id.0 % 3);
        let mut fresh = FreshReads::new(1);
        fresh.start_staged_reads(0, &mut policy, &mut (), &mut kv_store, now);
        let started = fresh.reading();
        let landings = kv_store.take_landed_reads(Time::from_ms(1e9));
        let order = std::iter::from_fn(|| policy.pop(&mut ()))
            .map(|candidate| candidate.request_id)
            .collect();
        (landings, order, started)
    }

    /// Once HBM's queue stops, the loading pass walks the queues in place;
    /// it starts the same reads, in the same order, and leaves the queues as
    /// the walk that takes each request out and puts it back does, for FIFO
    /// and SJF orders over overdue hits, overdue misses and pending requests.
    #[test]
    fn the_in_place_walk_matches_taking_and_returning() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut reads_started = 0;
        for _ in 0..60 {
            let sessions = 40u32;
            let contexts: Vec<u32> = (0..sessions).map(|_| 1_000 + next(8_000) as u32).collect();
            let in_dram: Vec<u32> = (1..=sessions).filter(|_| next(3) == 0).collect();
            let requests: Vec<(u32, u32)> = (0..60)
                .map(|_| {
                    let session = next(u64::from(sessions) + 4) as u32;
                    if session > sessions {
                        (0, 0)
                    } else {
                        (session.max(1), contexts[session.max(1) as usize - 1])
                    }
                })
                .collect();
            for kind in [
                PendingOrderKind::Fifo,
                PendingOrderKind::ShortestPrefillFirst,
            ] {
                let in_place =
                    loading_pass(PendingOrder::new(kind), &contexts, &in_dram, &requests);
                let taking = loading_pass(
                    TakingWalk(PendingOrder::new(kind)),
                    &contexts,
                    &in_dram,
                    &requests,
                );
                assert_eq!(in_place, taking, "{kind:?}");
                reads_started += in_place.2;
            }
        }
        assert!(reads_started > 0);
    }
}
