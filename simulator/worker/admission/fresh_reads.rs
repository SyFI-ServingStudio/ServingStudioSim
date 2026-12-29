//! Host-tier reads of fresh requests, shared by the chunked lifecycles: the
//! pipeline head and the whole-iteration chunked prefill (one partition
//! per attention DP rank).
//!
//! With host tiers behind HBM (`KvCacheStore`), a fresh request goes pending
//! -> reading -> landed -> started, as under vLLM's KV connector: when
//! admission reaches a request whose context its partition's tiers hold beyond
//! HBM, its read starts if the whole request fits in HBM, holding that
//! footprint, and the request leaves its queue (`WAITING_FOR_REMOTE_KVS`)
//! while other requests go ahead; one that does not fit stops admission. Once
//! the read lands the request is offered before every queue of its partition,
//! in landing order, and its context goes back into HBM just before admission
//! resolves its prefix; one evicted again before admission is read again, or,
//! when that read does not fit, goes back to its queue so the landed reads
//! behind it (which may hold the KV it needs) can go. An overdue-only pass
//! that stops at its head goes on with the landed reads. A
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
//! nothing, and a landed one whose context HBM evicted again goes back to be
//! read again: to the pending order, or under a force-schedule bound to the
//! front of the overdue requests.
//!
//! The lifecycle owns its partitions' queues (`Deadline`) and hands each call
//! the one partition it works on; this module owns only the requests out of
//! those queues and when their reads start. Every request ranks by
//! [`KvCacheStore::reusable_prefix_tokens`], which is HBM's resident prefix
//! without tiers.

use std::collections::VecDeque;

use common::{IdMap, RequestId, Time};
use crate::worker::kv::{KvCacheStore, LoadingQueue, TierReadPlan};
use crate::worker::shared::advance_scope::PartitionId;

use super::policy::{QueueAccess, Queued};
use super::prefill_rank::Rank;
use super::read_wait::{ReadWait, ReadWaitPolicy};
use super::{AdmissionCandidate, Deadline, PendingOrderPolicy};

/// Where a fresh-admission pass found its candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::worker) enum FreshSource {
    Landed,
    Queued(Queued),
}

/// What admission does with the candidate at the head of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::worker) enum AtHead {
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

/// The fresh-request queue an admission pass draws from: a partition's own
/// `Deadline` policy ([`PolicyQueue`]), or, under late binding, the requests a
/// formation offered the partition out of the shared queue
/// (`pipeline::shared_queue`).
pub(in crate::worker) trait FreshQueue {
    /// Whether the queue has a force-schedule bound.
    fn has_bound(&self) -> bool;
    /// The next candidate `access` offers; `held` re-ranks a policy's head.
    fn peek_fresh(
        &mut self,
        access: QueueAccess,
        held: &mut dyn FnMut(AdmissionCandidate) -> u32,
    ) -> Option<(AdmissionCandidate, Queued)>;
    /// Take the candidate [`Self::peek_fresh`] offered out of `from`.
    fn take_fresh(&mut self, from: Queued) -> AdmissionCandidate;
    /// Put a candidate taken this pass back at the front of `from`.
    fn return_fresh(&mut self, candidate: AdmissionCandidate, from: Queued);
    /// Put back what a hits-only pass went past.
    fn restore_set_aside(&mut self);
}

/// A partition's own pending policy as a [`FreshQueue`].
pub(in crate::worker) struct PolicyQueue<'a, P: PendingOrderPolicy> {
    policy: &'a mut Deadline<P>,
    context: &'a mut P::Context,
}

impl<'a, P: PendingOrderPolicy> PolicyQueue<'a, P> {
    pub(in crate::worker) fn new(policy: &'a mut Deadline<P>, context: &'a mut P::Context) -> Self {
        Self { policy, context }
    }
}

impl<P: PendingOrderPolicy> PolicyQueue<'_, P> {
    /// The rank, in ranked mode, of a candidate from `source`: a landed read
    /// goes first, whatever its key.
    pub(in crate::worker) fn rank_from(&self, source: FreshSource) -> Option<Rank> {
        match source {
            FreshSource::Landed => None,
            FreshSource::Queued(_) => self.policy.head_rank(),
        }
    }
}

/// One walk of a partition's fresh requests, best first
/// ([`FreshReads::next_admissible`]).
pub(in crate::worker) struct HeadPass {
    queues: QueueAccess,
    passed_over: Vec<(FreshSource, AdmissionCandidate)>,
    /// Set once an overdue-only pass goes on with the landed reads.
    unblocking: bool,
}

impl HeadPass {
    pub(in crate::worker) fn new(queues: QueueAccess) -> Self {
        Self {
            queues,
            passed_over: Vec::new(),
            unblocking: false,
        }
    }

    /// Put what the walk went past back where it came from.
    pub(in crate::worker) fn end<Q: FreshQueue>(self, queue: &mut Q) {
        FreshReads::return_passed_over(queue, self.passed_over);
    }
}

impl<P: PendingOrderPolicy> FreshQueue for PolicyQueue<'_, P> {
    fn has_bound(&self) -> bool {
        self.policy.has_bound()
    }

    fn peek_fresh(
        &mut self,
        access: QueueAccess,
        held: &mut dyn FnMut(AdmissionCandidate) -> u32,
    ) -> Option<(AdmissionCandidate, Queued)> {
        self.policy.peek_head(access, self.context, held)
    }

    fn take_fresh(&mut self, from: Queued) -> AdmissionCandidate {
        self.policy.take_head(from, self.context)
    }

    fn return_fresh(&mut self, candidate: AdmissionCandidate, from: Queued) {
        self.policy.return_head(candidate, from, self.context);
    }

    fn restore_set_aside(&mut self) {
        self.policy.restore_set_aside(self.context);
    }
}

#[derive(Debug)]
pub(in crate::worker) struct FreshReads {
    /// Fresh requests out of their queue while their host-tier read runs.
    reading: IdMap<RequestId, (PartitionId, AdmissionCandidate)>,
    /// Late binding: the prefill tokens each reading request computes once
    /// admitted (its prompt past the read's hit), frozen when its read
    /// started from the shared queue.
    compute_tokens: IdMap<RequestId, u32>,
    /// Per partition: requests whose read has landed, in landing order,
    /// offered before every queue.
    landed: Vec<VecDeque<Landed>>,
    /// When a read may start; `None`: whenever it fits (vLLM).
    read_wait: Option<ReadWait>,
}

impl FreshReads {
    pub(in crate::worker) fn new(partitions: usize) -> Self {
        Self {
            reading: IdMap::default(),
            compute_tokens: IdMap::default(),
            landed: (0..partitions).map(|_| VecDeque::new()).collect(),
            read_wait: None,
        }
    }

    /// Start a read only within `read_wait` of its tier's channel.
    pub(in crate::worker) fn set_read_wait(&mut self, read_wait: ReadWait) {
        assert!(
            read_wait.max > Time::ZERO,
            "a read-wait bound must be positive"
        );
        self.read_wait = Some(read_wait);
    }

    /// Requests out of their queue while their read runs.
    pub(in crate::worker) fn reading(&self) -> usize {
        self.reading.len()
    }

    /// Requests reading or landed and not yet admitted.
    pub(in crate::worker) fn len(&self) -> usize {
        self.reading.len() + self.landed.iter().map(VecDeque::len).sum::<usize>()
    }

    /// The read-wait bound, if any.
    pub(in crate::worker) fn read_wait(&self) -> Option<ReadWait> {
        self.read_wait
    }

    /// Start `read` for `candidate` on `partition` and hold the request, which
    /// its caller takes out of its queue, until the read lands.
    fn start_read(
        &mut self,
        partition: PartitionId,
        candidate: AdmissionCandidate,
        read: TierReadPlan,
        kv_store: &mut KvCacheStore,
        now: Time,
    ) {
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

    /// Late binding: [`Self::start_read`] from the shared queue, for a request
    /// that computes `compute_tokens` once admitted on `partition`.
    pub(in crate::worker) fn start_shared_read(
        &mut self,
        partition: PartitionId,
        candidate: AdmissionCandidate,
        compute_tokens: u32,
        read: TierReadPlan,
        kv_store: &mut KvCacheStore,
        now: Time,
    ) {
        self.start_read(partition, candidate, read, kv_store, now);
        self.compute_tokens
            .insert(candidate.request_id, compute_tokens);
    }

    /// Late binding: the prefill tokens of the reads running to each of
    /// `partitions` partitions.
    pub(in crate::worker) fn reading_compute_tokens(&self, partitions: usize) -> Vec<u64> {
        let mut tokens = vec![0; partitions];
        for (request, &(partition, _)) in &self.reading {
            tokens[usize::from(partition)] +=
                u64::from(self.compute_tokens.get(request).copied().unwrap_or(0));
        }
        tokens
    }

    /// Late binding: every landed read, out of the landed queues, with its
    /// partition and the prefill tokens it computes once admitted; it rejoins
    /// the shared queue at its place in the order.
    pub(in crate::worker) fn drain_landed(
        &mut self,
    ) -> Vec<(PartitionId, AdmissionCandidate, u32)> {
        let mut drained = Vec::new();
        for (partition, landed) in self.landed.iter_mut().enumerate() {
            for Landed {
                candidate,
                restored,
            } in landed.drain(..)
            {
                debug_assert!(!restored, "late binding restores at admission");
                let compute = self
                    .compute_tokens
                    .remove(&candidate.request_id)
                    .unwrap_or(0);
                drained.push((partition as PartitionId, candidate, compute));
            }
        }
        drained
    }

    /// The next fresh candidate of `partition`: a landed read, then what
    /// `queues` offers of the overdue requests and the pending order, whose
    /// head is re-ranked by what HBM or a tier now holds. Landed reads come
    /// only with the pending order, or once an overdue-only pass is
    /// `unblocking` ([`Self::unblock_with_landed`]).
    pub(in crate::worker) fn peek<Q: FreshQueue>(
        &self,
        partition: PartitionId,
        queue: &mut Q,
        kv_store: &KvCacheStore,
        queues: QueueAccess,
        unblocking: bool,
    ) -> Option<(FreshSource, AdmissionCandidate)> {
        if queues.takes_pending() || unblocking {
            if let Some(landed) = self.landed[usize::from(partition)].front() {
                return Some((FreshSource::Landed, landed.candidate));
            }
        }
        queue
            .peek_fresh(queues, &mut |candidate| {
                kv_store.reusable_prefix_tokens(
                    partition,
                    candidate.fresh_prompt_tokens,
                    candidate.session_input,
                )
            })
            .map(|(candidate, queued)| (FreshSource::Queued(queued), candidate))
    }

    /// Whether a pass with `queues` that stopped at its head goes on with
    /// `partition`'s landed reads, setting `unblocking` for the rest of the
    /// pass. Only an overdue-only pass does, once: its head cannot start its
    /// read because landed reads hold the KV it needs, and landed reads come
    /// only with the pending order, so without this the rank would never
    /// admit again.
    pub(in crate::worker) fn unblock_with_landed(
        &self,
        partition: PartitionId,
        queues: QueueAccess,
        unblocking: &mut bool,
    ) -> bool {
        if queues.takes_pending() || *unblocking || self.landed[usize::from(partition)].is_empty() {
            return false;
        }
        *unblocking = true;
        true
    }

    /// The next request of `pass` whose context is all in HBM, still at the
    /// head of its source: starts the reads of those before it that need one,
    /// or goes past them. `None`: the pass ends here.
    pub(in crate::worker) fn next_admissible<Q: FreshQueue>(
        &mut self,
        partition: PartitionId,
        queue: &mut Q,
        kv_store: &mut KvCacheStore,
        pass: &mut HeadPass,
        now: Time,
    ) -> Option<(FreshSource, AdmissionCandidate)> {
        loop {
            let (source, candidate) =
                self.peek(partition, queue, kv_store, pass.queues, pass.unblocking)?;
            let passed_over = &mut pass.passed_over;
            match self.at_head(
                partition,
                queue,
                kv_store,
                source,
                candidate,
                passed_over,
                now,
            ) {
                AtHead::Admit => return Some((source, candidate)),
                AtHead::Moved => {}
                AtHead::Stop => {
                    if !self.unblock_with_landed(partition, pass.queues, &mut pass.unblocking) {
                        return None;
                    }
                }
            }
        }
    }

    /// Take the candidate [`Self::peek`] returned out of its source.
    pub(in crate::worker) fn take<Q: FreshQueue>(
        &mut self,
        partition: PartitionId,
        queue: &mut Q,
        source: FreshSource,
        candidate: AdmissionCandidate,
    ) {
        match source {
            FreshSource::Landed => {
                let landed = self.landed[usize::from(partition)].pop_front();
                debug_assert_eq!(landed.map(|landed| landed.candidate), Some(candidate));
            }
            FreshSource::Queued(queued) => {
                let taken = queue.take_fresh(queued);
                debug_assert_eq!(taken, candidate);
            }
        }
    }

    /// Put the candidates passed over this pass back at the front of the
    /// queues they came from, in their order, after the pending requests a
    /// hits-only pass went past. A landed one, whose context HBM evicted
    /// again, goes back to the pending order, or under a force-schedule bound
    /// to the front of the overdue queue: its arrival left the bound's
    /// tracking when its read took it out of the queue, so back in the pending
    /// order nothing would make it overdue and a shortest-first order could
    /// pass it over for good (each pass re-reading it).
    pub(in crate::worker) fn return_passed_over<Q: FreshQueue>(
        queue: &mut Q,
        passed_over: Vec<(FreshSource, AdmissionCandidate)>,
    ) {
        queue.restore_set_aside();
        let landed_to = if queue.has_bound() {
            Queued::Overdue { hit: false }
        } else {
            Queued::Pending
        };
        for (source, candidate) in passed_over.into_iter().rev() {
            let queued = match source {
                FreshSource::Landed => landed_to,
                FreshSource::Queued(queued) => queued,
            };
            queue.return_fresh(candidate, queued);
        }
    }

    /// Staged loading: start `partition`'s reads of the overdue requests,
    /// then of the pending order, in order, while the loading area each lands
    /// in has room (module docs). The pass ends once both landing queues have
    /// stopped.
    pub(in crate::worker) fn start_staged_reads<P: PendingOrderPolicy>(
        &mut self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        kv_store: &mut KvCacheStore,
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
            self.start_read(partition, candidate, read, kv_store, now);
        }
        Self::return_passed_over(&mut PolicyQueue::new(policy, policy_context), kept);
    }

    /// The rest of a loading pass whose HBM queue has stopped: only a read
    /// landing in DRAM (an SSD read) can still start, so walk the queues in
    /// place, skipping by [`KvCacheStore::may_plan_dram_read`] every request
    /// that cannot plan one, instead of taking each out and putting it back.
    /// Starts and stops exactly where the taking walk would; requests that
    /// start no read keep their places. Returns `false`, starting nothing,
    /// under a queue order that cannot be walked in place.
    fn start_dram_reads_in_place<P: PendingOrderPolicy>(
        &mut self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        kv_store: &mut KvCacheStore,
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
                    self.start_read(partition, candidate, read, kv_store, now);
                    started.push(candidate);
                    true
                }
            }
        });
        for candidate in started {
            let taken = PendingOrderPolicy::remove(policy, candidate.request_id);
            debug_assert_eq!(taken, Some(candidate));
        }
        walked
    }

    /// Move the reads landed by `now` from reading to their partition's
    /// landed queue; returns the latest landing.
    pub(in crate::worker) fn land(
        &mut self,
        kv_store: &mut KvCacheStore,
        now: Time,
    ) -> Option<Time> {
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
    pub(in crate::worker) fn at_head<Q: FreshQueue>(
        &mut self,
        partition: PartitionId,
        queue: &mut Q,
        kv_store: &mut KvCacheStore,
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
            self.take(partition, queue, source, candidate);
            passed_over.push((source, candidate));
            return AtHead::Moved;
        }
        if let Some(read_wait) = self
            .read_wait
            .filter(|read_wait| read_wait.exceeded(read.queue_wait))
        {
            match read_wait.policy {
                ReadWaitPolicy::PassOver => {
                    self.take(partition, queue, source, candidate);
                    passed_over.push((source, candidate));
                    return AtHead::Moved;
                }
                ReadWaitPolicy::Block => return AtHead::Stop,
            }
        }
        // The whole request must fit before its read starts (vLLM's waiting
        // loop stops at an async load that cannot allocate).
        if !kv_store.fits(partition, &read.hold) {
            if source == FreshSource::Landed {
                // A landed read whose context HBM evicted again and whose
                // re-read does not fit: back to its queue
                // (`return_passed_over`), so the landed reads behind it, which
                // may hold the KV it needs, can go.
                self.take(partition, queue, source, candidate);
                passed_over.push((source, candidate));
                return AtHead::Moved;
            }
            return AtHead::Stop;
        }
        self.start_read(partition, candidate, read, kv_store, now);
        self.take(partition, queue, source, candidate);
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
    pub(in crate::worker) fn held_context_at_risk<P: PendingOrderPolicy>(
        partition: PartitionId,
        policy: &Deadline<P>,
        kv_store: &KvCacheStore,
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
    use common::SessionInput;
    use crate::worker::admission::policy::{
        EnqueueSequence, HitsFirst, JobSize, PendingOrder, PendingOrderKind, ShortestJobFirst,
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
                    prefix_source: None,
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

    /// A landed request whose context HBM evicted again must not go back to
    /// a shortest-first order untracked: no bound could then make it overdue,
    /// and shorter requests would pass it for good.
    #[test]
    fn a_re_read_request_returns_overdue_under_a_bound_and_pending_without() {
        for bound in [true, false] {
            let mut sequence = EnqueueSequence::default();
            let mut freeze = |id: u32, tokens: u32| {
                sequence.freeze(
                    RequestId(id),
                    tokens,
                    1,
                    SessionInput::Standalone,
                    Time::ZERO,
                    0,
                )
            };
            let long = freeze(0, 9_000);
            let short = freeze(1, 20);
            let inner = ShortestJobFirst::by(JobSize::PrefillTokens);
            let mut deadline = if bound {
                Deadline::new(inner).with_bound(Time::from_ms(60_000.0))
            } else {
                Deadline::new(inner)
            };
            deadline.push_arrived(short, Time::from_ms(10.0), &mut ());
            FreshReads::return_passed_over(
                &mut PolicyQueue::new(&mut deadline, &mut ()),
                vec![(FreshSource::Landed, long)],
            );
            let head = deadline.peek().map(|candidate| candidate.request_id);
            assert_eq!(head, Some(RequestId(if bound { 0 } else { 1 })));
            assert_eq!(deadline.head_is_overdue(), bound);
        }
    }

    fn candidate(id: u32, fresh: u32, session_input: SessionInput) -> AdmissionCandidate {
        AdmissionCandidate {
            request_id: RequestId(id),
            enqueue_sequence: u64::from(id),
            fresh_prompt_tokens: fresh,
            remaining_output_tokens: 1,
            session_input,
            conversation_start_time: Time::ZERO,
            resident_prefix_tokens: 0,
            retracted: false,
        }
    }

    fn session(session_id: u32, declared_prefix_tokens: u32) -> SessionInput {
        SessionInput::Session {
            session_id,
            session_start_time: Time::ZERO,
            declared_prefix_tokens,
            prefix_source: None,
        }
    }

    /// An overdue-only pass whose head stops while landed reads wait goes on
    /// with the landed reads (once); otherwise landed reads come only with
    /// the pending order.
    #[test]
    fn an_overdue_only_pass_stopped_at_its_head_goes_on_with_the_landed_reads() {
        use crate::worker::kv::{KvAccounting, KvCacheStore};
        let kv_store =
            KvCacheStore::without_prefix_cache(1, KvAccounting::tokens_for_test(100_000), None);
        let mut deadline = Deadline::new(ShortestJobFirst::by(JobSize::PrefillTokens))
            .with_bound(Time::from_ms(60_000.0));
        deadline.push_front_overdue(candidate(0, 1_000, SessionInput::Standalone), false);
        let mut reads = FreshReads::new(1);
        reads.landed[0].push_back(Landed {
            candidate: candidate(1, 1_000, SessionInput::Standalone),
            restored: false,
        });
        let mut peek = |reads: &FreshReads, queues, unblocking| {
            reads
                .peek(
                    0,
                    &mut PolicyQueue::new(&mut deadline, &mut ()),
                    &kv_store,
                    queues,
                    unblocking,
                )
                .map(|(source, candidate)| (source, candidate.request_id))
        };
        assert!(matches!(
            peek(&reads, QueueAccess::Overdue, false),
            Some((FreshSource::Queued(_), RequestId(0)))
        ));
        assert_eq!(
            peek(&reads, QueueAccess::All, false),
            Some((FreshSource::Landed, RequestId(1)))
        );
        let mut unblocking = false;
        assert!(!reads.unblock_with_landed(0, QueueAccess::All, &mut unblocking));
        assert!(reads.unblock_with_landed(0, QueueAccess::Overdue, &mut unblocking));
        assert!(!reads.unblock_with_landed(0, QueueAccess::Overdue, &mut unblocking));
        assert_eq!(
            peek(&reads, QueueAccess::Overdue, unblocking),
            Some((FreshSource::Landed, RequestId(1)))
        );
    }

    /// A landed read whose context HBM evicted again, and whose re-read does
    /// not fit because the landed read behind it holds the KV, goes back to
    /// its queue instead of stopping admission, so the one behind it can go.
    #[test]
    fn a_landed_re_read_that_does_not_fit_lets_the_landed_reads_behind_it_go() {
        use crate::worker::kv::{
            KvAccounting, KvCacheStore, PrefixCacheConfig, PrefixCachePolicy, TierBytes, TierSpec,
            TierStateOptions, TierWrites,
        };
        let accounting = KvAccounting::tokens_for_test(9_100);
        // HBM retains nothing, so every context lives in DRAM only.
        let retention = PrefixCacheConfig::Opportunistic {
            policy: PrefixCachePolicy::Lru,
            max_retained_bytes: Some(0),
        }
        .resolve_units(&accounting, 1);
        let mut kv_store = KvCacheStore::new(1, accounting, retention, None, None)
            .with_prefix_tiers(
                &[TierSpec {
                    name: "dram",
                    capacity_gb: 1.0,
                    read_gb_per_s: 1.0,
                    writes: TierWrites::EveryContext,
                    policy: crate::worker::PrefixCachePolicy::Lru,
                }],
                TierBytes {
                    per_token: 1_000,
                    state: 0,
                },
                TierStateOptions::default(),
            );
        // Sessions 1 (3,000 tokens) and 2 (6,000) leave their contexts.
        for (id, session_id, tokens) in [(1, 1, 3_000), (2, 2, 6_000)] {
            let resolved = kv_store.preview_prefill_context(0, tokens, session(session_id, 0));
            let footprint =
                kv_store.footprint(RequestId(id), resolved.post_prefill_context_tokens(), 1);
            kv_store.reserve_prefill_context(RequestId(id), 0, resolved, footprint, Time::ZERO);
            kv_store.release_retaining_prefix(RequestId(id), 0, Time::ZERO);
        }
        let mut deadline = Deadline::new(ShortestJobFirst::by(JobSize::PrefillTokens));
        let mut reads = FreshReads::new(1);
        let mut passed_over = Vec::new();
        // Both next rounds start their reads (holds 3,011 + 6,011 of 9,100)
        // and land, the shorter first.
        for request in [
            candidate(10, 10, session(1, 3_000)),
            candidate(20, 10, session(2, 6_000)),
        ] {
            deadline.push(request, &mut ());
            let (source, head) = reads
                .peek(
                    0,
                    &mut PolicyQueue::new(&mut deadline, &mut ()),
                    &kv_store,
                    QueueAccess::All,
                    false,
                )
                .unwrap();
            assert_eq!(head, request);
            let at = reads.at_head(
                0,
                &mut PolicyQueue::new(&mut deadline, &mut ()),
                &mut kv_store,
                source,
                head,
                &mut passed_over,
                Time::ZERO,
            );
            assert_eq!(at, AtHead::Moved, "its read started");
        }
        reads.land(&mut kv_store, Time::from_ms(10.0));
        let first = candidate(10, 10, session(1, 3_000));
        let now = Time::from_ms(10.0);
        // Its context goes back into HBM, which keeps none of it ...
        assert_eq!(
            reads.at_head(
                0,
                &mut PolicyQueue::new(&mut deadline, &mut ()),
                &mut kv_store,
                FreshSource::Landed,
                first,
                &mut passed_over,
                now,
            ),
            AtHead::Admit
        );
        // ... and before admission takes it, another request takes KV: its
        // re-read (3,011) no longer fits beside the landed read's 6,011.
        let other = kv_store.footprint(RequestId(30), 100, 1);
        kv_store.reserve(RequestId(30), 0, other, now);
        assert_eq!(
            reads.at_head(
                0,
                &mut PolicyQueue::new(&mut deadline, &mut ()),
                &mut kv_store,
                FreshSource::Landed,
                first,
                &mut passed_over,
                now,
            ),
            AtHead::Moved
        );
        assert_eq!(passed_over, vec![(FreshSource::Landed, first)]);
        let next = reads
            .peek(
                0,
                &mut PolicyQueue::new(&mut deadline, &mut ()),
                &kv_store,
                QueueAccess::All,
                false,
            )
            .map(|(source, candidate)| (source, candidate.request_id));
        assert_eq!(next, Some((FreshSource::Landed, RequestId(20))));
    }
}
