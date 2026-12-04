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
//! On a phase-switched server a finished round's context enters the group
//! prefix cache only when its scatter lands (`kv_cache_store/tp_prefill.rs`).
//! Admission passes over a request of that session until then, holding
//! nothing, so the request hits the context its owner still holds instead of
//! recomputing it; the pass that forms nothing idles until the copy engine's
//! next landing.
//!
//! A PD prefill head bounds its pending KV (`pd_handoff.rs`): each call that
//! may start a read takes a `start_gate`, which commits the request's whole
//! footprint under that bound or refuses the read. A refusal stops the
//! loading pass (no later read jumps it) or, unstaged, admission. The other
//! lifecycle passes a gate that always admits.
//!
//! The lifecycle owns its partitions' queues (`Deadline`) and hands each call
//! the one partition it works on; this module owns only the requests out of
//! those queues and when their reads start. Every request ranks by
//! [`TieredPrefixKv::reusable_prefix_tokens`], which is HBM's resident prefix
//! without tiers.

use std::collections::VecDeque;

use crate::common::{IdMap, RequestId, Time};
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
    reading: IdMap<RequestId, (PartitionId, AdmissionCandidate)>,
    /// Per partition: requests whose read has landed, in landing order,
    /// offered before every queue.
    landed: Vec<VecDeque<Landed>>,
    /// When a read may start; `None`: whenever it fits (vLLM).
    read_wait: Option<ReadWait>,
}

impl FreshReads {
    pub(super) fn new(partitions: usize) -> Self {
        Self {
            reading: IdMap::default(),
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

    /// `partition`'s requests whose read has landed, not yet admitted.
    pub(super) fn landed_len(&self, partition: PartitionId) -> usize {
        self.landed[usize::from(partition)].len()
    }

    /// Whether `partition`'s first landed read has been put back into HBM
    /// (`false` when none has landed).
    pub(super) fn landed_head_restored(&self, partition: PartitionId) -> bool {
        self.landed[usize::from(partition)]
            .front()
            .is_some_and(|landed| landed.restored)
    }

    /// `partition`'s requests reading or landed and not yet admitted.
    pub(super) fn candidates(
        &self,
        partition: PartitionId,
    ) -> impl Iterator<Item = &AdmissionCandidate> + '_ {
        self.reading
            .values()
            .filter(move |(on, _)| *on == partition)
            .map(|(_, candidate)| candidate)
            .chain(
                self.landed[usize::from(partition)]
                    .iter()
                    .map(|landed| &landed.candidate),
            )
    }

    /// Requests reading or landed and not yet admitted.
    pub(super) fn len(&self) -> usize {
        self.reading.len() + self.landed.iter().map(VecDeque::len).sum::<usize>()
    }

    /// The next fresh candidate of `partition`: a landed read, then what
    /// `queues` offers of the overdue requests and the pending order, whose
    /// head is re-ranked by what HBM or a tier now holds. Landed reads come
    /// only with the pending order (see [`Self::peek_landed_if`] for the one
    /// exception).
    pub(super) fn peek<P: PendingOrderPolicy, K: TieredPrefixKv>(
        &self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        kv_store: &K,
        queues: QueueAccess,
    ) -> Option<(FreshSource, AdmissionCandidate)> {
        self.peek_landed_if(partition, policy, policy_context, kv_store, queues, false)
    }

    /// Whether `partition` has a landed read waiting for admission.
    pub(super) fn has_landed(&self, partition: PartitionId) -> bool {
        !self.landed[usize::from(partition)].is_empty()
    }

    /// [`Self::peek`]; `landed_ok` also offers a landed read under an
    /// overdue-only access (an overdue head that cannot start its read while
    /// landed reads hold the KV it needs would otherwise wait forever).
    pub(super) fn peek_landed_if<P: PendingOrderPolicy, K: TieredPrefixKv>(
        &self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        kv_store: &K,
        queues: QueueAccess,
        landed_ok: bool,
    ) -> Option<(FreshSource, AdmissionCandidate)> {
        if queues.takes_pending() || landed_ok {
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
    /// again, goes back to the pending order -- or, under a force-schedule
    /// bound, to the front of the overdue queue: its arrival left the bound's
    /// tracking when its read took it out of the queue, so back in the
    /// pending order a shortest-first order could pass it over for good
    /// (each pass re-reading it) and nothing would ever make it overdue.
    pub(super) fn return_passed_over<P: PendingOrderPolicy>(
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        passed_over: Vec<(FreshSource, AdmissionCandidate)>,
    ) {
        policy.restore_set_aside(policy_context);
        let landed_to = if policy.has_bound() {
            Queued::Overdue { hit: false }
        } else {
            Queued::Pending
        };
        for (source, candidate) in passed_over.into_iter().rev() {
            let queued = match source {
                FreshSource::Landed => landed_to,
                FreshSource::Queued(queued) => queued,
            };
            policy.return_head(candidate, queued, policy_context);
        }
    }

    /// Staged loading: start `partition`'s reads of the overdue requests,
    /// then of the pending order, in order, while the loading area each lands
    /// in has room and `start_gate` admits each (module docs). The pass ends
    /// once both landing queues have stopped.
    pub(super) fn start_staged_reads<P: PendingOrderPolicy, K: TieredPrefixKv>(
        &mut self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        policy_context: &mut P::Context,
        kv_store: &mut K,
        start_gate: &mut dyn FnMut(&K, &AdmissionCandidate) -> bool,
        now: Time,
    ) {
        let (mut hbm_stopped, mut dram_stopped) = (false, false);
        let mut kept = Vec::new();
        let mut in_place_tried = false;
        while !(hbm_stopped && dram_stopped) {
            if hbm_stopped && !in_place_tried {
                in_place_tried = true;
                if self.start_dram_reads_in_place(partition, policy, kv_store, start_gate, now) {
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
            if !start_gate(kv_store, &candidate) {
                (hbm_stopped, dram_stopped) = (true, true);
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
    /// Starts and stops exactly where the taking walk would; the queues keep
    /// every request that starts no read in its place. Under a queue order
    /// that cannot be walked in place, it takes and returns as before.
    fn start_dram_reads_in_place<P: PendingOrderPolicy, K: TieredPrefixKv>(
        &mut self,
        partition: PartitionId,
        policy: &mut Deadline<P>,
        kv_store: &mut K,
        start_gate: &mut dyn FnMut(&K, &AdmissionCandidate) -> bool,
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
                // HBM's queue has stopped: kept.
                LoadingQueue::Hbm => true,
                LoadingQueue::Dram => {
                    // Either way the DRAM queue is done: no room stops it,
                    // a refused gate stops the pass.
                    if !kv_store.has_loading_room(partition, &read)
                        || !start_gate(kv_store, &candidate)
                    {
                        return false;
                    }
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
    /// whose session's context is still scattering is passed over; one
    /// whose partition's tiers hold more than HBM starts its read (if
    /// `start_gate` admits it) or is passed over (`passed_over` takes it), or
    /// stops admission.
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
        start_gate: &mut dyn FnMut(&K, &AdmissionCandidate) -> bool,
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
        if kv_store.session_context_scattering(candidate.session_input) {
            // Its session's last context is still scattering into the group
            // cache: pass over it until the copy engine lands it.
            self.take(partition, policy, policy_context, source, candidate);
            passed_over.push((source, candidate));
            return AtHead::Moved;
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
        if source == FreshSource::Landed && !kv_store.fits(partition, &read.hold) {
            // A landed read whose context HBM evicted again and whose re-read
            // does not fit: back to its queue (`return_passed_over`), so the
            // landed reads behind it, which hold the KV it needs, can go.
            self.take(partition, policy, policy_context, source, candidate);
            passed_over.push((source, candidate));
            return AtHead::Moved;
        }
        if !kv_store.fits(partition, &read.hold) || !start_gate(kv_store, &candidate) {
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
    use crate::worker::admission::policy::{EnqueueSequence, JobSize, ShortestJobFirst};

    /// Catches a landed request whose context HBM evicted again going back
    /// to a shortest-first order untracked: no bound could then make it
    /// overdue, and shorter requests would pass it for good.
    #[test]
    fn a_re_read_request_returns_overdue_under_a_bound_and_pending_without() {
        let freeze = |sequence: &mut EnqueueSequence, id: u32, tokens: u32| {
            sequence.freeze(
                RequestId(id),
                tokens,
                1,
                SessionInput::Standalone,
                Time::ZERO,
                0,
            )
        };
        for bound in [true, false] {
            let mut sequence = EnqueueSequence::default();
            let inner = ShortestJobFirst::by(JobSize::PrefillTokens);
            let mut deadline = if bound {
                Deadline::new(inner).with_bound(Time::from_ms(60_000.0))
            } else {
                Deadline::new(inner)
            };
            let long = freeze(&mut sequence, 0, 9_000);
            let short = freeze(&mut sequence, 1, 20);
            deadline.push_arrived(short, Time::from_ms(10.0), &mut ());
            FreshReads::return_passed_over(
                &mut deadline,
                &mut (),
                vec![(FreshSource::Landed, long)],
            );
            let head = deadline.peek().map(|candidate| candidate.request_id);
            assert_eq!(head, Some(RequestId(if bound { 0 } else { 1 })));
            assert_eq!(deadline.head_is_overdue(), bound);
        }
    }

    /// Catches the deadlock where a force-schedule bound limits a pass to the
    /// overdue queue, its head's read cannot start because landed reads hold
    /// the KV it needs, and landed reads come only with the pending order:
    /// the rank then never admits again. Under `landed_ok` the landed read
    /// comes first even under an overdue-only access.
    #[test]
    fn a_landed_read_comes_under_an_overdue_only_access_only_when_unblocking() {
        use crate::worker::kv::{KvAccounting, KvCacheStore};
        let candidate = |id: u32| AdmissionCandidate {
            request_id: RequestId(id),
            enqueue_sequence: u64::from(id),
            fresh_prompt_tokens: 1_000,
            remaining_output_tokens: 1,
            session_input: SessionInput::Standalone,
            conversation_start_time: Time::ZERO,
            resident_prefix_tokens: 0,
            retracted: false,
        };
        let kv_store =
            KvCacheStore::without_prefix_cache(1, KvAccounting::tokens_for_test(100_000), None);
        let mut deadline = Deadline::new(ShortestJobFirst::by(JobSize::PrefillTokens))
            .with_bound(Time::from_ms(60_000.0));
        deadline.push_front_overdue(candidate(0), false);
        let mut reads = FreshReads::new(1);
        reads.landed[0].push_back(Landed {
            candidate: candidate(1),
            restored: false,
        });
        assert!(reads.has_landed(0));
        let overdue_only = reads
            .peek(0, &mut deadline, &mut (), &kv_store, QueueAccess::Overdue)
            .map(|(source, candidate)| (source, candidate.request_id));
        assert!(matches!(
            overdue_only,
            Some((FreshSource::Queued(_), RequestId(0)))
        ));
        let unblocking = reads
            .peek_landed_if(
                0,
                &mut deadline,
                &mut (),
                &kv_store,
                QueueAccess::Overdue,
                true,
            )
            .map(|(source, candidate)| (source, candidate.request_id));
        assert_eq!(unblocking, Some((FreshSource::Landed, RequestId(1))));
        let all = reads
            .peek(0, &mut deadline, &mut (), &kv_store, QueueAccess::All)
            .map(|(source, candidate)| (source, candidate.request_id));
        assert_eq!(all, Some((FreshSource::Landed, RequestId(1))));
    }
}
