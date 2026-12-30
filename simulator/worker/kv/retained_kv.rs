//! What finished sessions leave for reuse: HBM's prefix caches, the host
//! DRAM/SSD tiers behind them, the reads and write-backs between them, and the
//! journal of all of it.
//!
//! [`RetainedKv`] knows nothing of what requests hold. An operation that puts
//! something into HBM, or follows a request taking KV, is told the room
//! retained context has left on that partition (`room`, in KV units), and
//! keeps HBM's entries within it; what leaves HBM goes to a victim tier behind
//! it. It never refuses an admission.

use std::collections::HashMap;

use common::{RequestId, SessionInput, Time};
use crate::log::{
    PrefixCacheActivation, PrefixCacheEvent, PrefixCacheEventKind, PrefixCacheEvictionReason,
    PrefixCacheLogger, PrefixCacheRetentionReason, HBM_TIER,
};
use crate::worker::kv::shared::kv_accounting::{ResumePositions, SharedKvAccounting};
use crate::worker::kv::shared::loading_area::StagedCharge;
use crate::worker::kv::shared::prefix_cache::{
    PrefixCache, PrefixCacheBudget, PrefixCacheInsertResult, PrefixCacheMutation,
    PrefixCacheMutationKind, PrefixCacheReturnMetadata,
};
use crate::worker::kv::shared::prefix_cache_journal::PrefixCacheJournal;
use crate::worker::kv::shared::prefix_tiers::{NewRead, PrefixTiers, ReadyHop, TierFind};
use crate::worker::kv::shared::state_retention::{Carried, RoundState, StateTag};
use crate::worker::kv::shared::tier_chain::{LeavingContext, RoundContext};
use crate::worker::kv::shared::tier_reads::ReadPhase;
use crate::worker::kv::shared::tier_spec::{TierBytes, TierSpec, TierStateOptions};
use crate::worker::kv::{HandBack, ResolvedPrefillContext, TierReadPlan};
use crate::worker::shared::advance_scope::PartitionId;

mod writeback;

use writeback::InboundWriteback;

pub(super) struct RetainedKv {
    accounting: SharedKvAccounting,
    /// HBM's entries, local to each attention partition.
    prefix_caches: Vec<PrefixCache>,
    /// Host DRAM/SSD tiers behind the prefix caches, if any.
    tiers: Option<PrefixTiers>,
    /// A PD prefill's inbound decode write-backs in flight.
    writebacks: HashMap<RequestId, InboundWriteback>,
    journal: PrefixCacheJournal,
}

/// A tier read a request needs, before what it holds in HBM is known.
pub(super) struct PlannedRead {
    pub(super) tier: usize,
    pub(super) queue_wait: Time,
    pub(super) hit_tokens: u64,
    /// Of the hit, what HBM already has.
    pub(super) resident_tokens: u64,
    /// Round-end states before the hit the read brings along.
    pub(super) earlier_states: u64,
    pub(super) staged: Option<StagedCharge>,
}

/// A session request's round as it left HBM: where its prompt ended, the
/// context it left, and what it shared with the session's previous context.
#[derive(Clone, Copy, Debug)]
pub(super) struct FinishedRound {
    pub(super) session_id: u32,
    pub(super) prompt_end: u64,
    pub(super) tokens: u64,
    pub(super) shared: u64,
}

/// What a released session request leaves: its round, and what its admission
/// took from the session's entry, which goes back with its context.
pub(super) struct ReleasedRound {
    pub(super) round: FinishedRound,
    pub(super) carried: Carried,
    pub(super) return_metadata: Option<PrefixCacheReturnMetadata>,
}

impl RetainedKv {
    pub(super) fn new(
        num_partitions: usize,
        accounting: SharedKvAccounting,
        prefix_cache: PrefixCacheBudget,
        logger: Option<PrefixCacheLogger>,
    ) -> Self {
        Self {
            prefix_caches: (0..num_partitions)
                .map(|_| PrefixCache::new(accounting.clone(), prefix_cache))
                .collect(),
            tiers: None,
            writebacks: HashMap::new(),
            journal: PrefixCacheJournal::new(logger),
            accounting,
        }
    }

    /// See [`super::KvCacheStore::with_external_decode`].
    pub(super) fn set_external_decode(&mut self, external_decode: bool) {
        assert!(
            self.tiers.is_none(),
            "set external decode before the host tiers, which take its state count"
        );
        for cache in &mut self.prefix_caches {
            cache.set_states_added_per_round(1 + u32::from(external_decode));
        }
    }

    /// See [`super::KvCacheStore::with_prefix_tiers`].
    pub(super) fn set_tiers(
        &mut self,
        specs: &[TierSpec],
        bytes: TierBytes,
        options: TierStateOptions,
    ) {
        if !specs.is_empty() {
            let added_per_round = self
                .prefix_caches
                .first()
                .map_or(1, PrefixCache::states_added_per_round);
            self.tiers = Some(PrefixTiers::new(
                self.prefix_caches.len(),
                specs,
                bytes,
                self.accounting.state_retention(),
                added_per_round,
                options,
                self.journal.is_logging(),
            ));
        }
    }

    /// Stage tier reads through loading areas of `fraction`
    /// (`TierChain::set_loading_area`), HBM's of `hbm_bytes` a partition.
    pub(super) fn set_loading_areas(&mut self, fraction: f64, hbm_bytes: &[u64]) {
        let tiers = self.tiers.as_mut().expect("a loading area needs a tier");
        for (partition, &bytes) in (0..).zip(hbm_bytes) {
            tiers.chain_mut(partition).set_loading_area(fraction, bytes);
        }
    }

    pub(super) fn tiers_mut(&mut self) -> Option<&mut PrefixTiers> {
        self.tiers.as_mut()
    }

    /// Units HBM's entries take on `partition`.
    pub(super) fn used_units(&self, partition: PartitionId) -> u64 {
        self.prefix_caches[partition as usize].used_units()
    }
}

/// What the store's tests look into.
#[cfg(test)]
impl RetainedKv {
    pub(super) fn accounting(&self) -> &SharedKvAccounting {
        &self.accounting
    }

    pub(super) fn hbm(&self, partition: usize) -> &PrefixCache {
        &self.prefix_caches[partition]
    }

    pub(super) fn hbm_mut(&mut self, partition: usize) -> &mut PrefixCache {
        &mut self.prefix_caches[partition]
    }

    pub(super) fn tiers(&self) -> Option<&PrefixTiers> {
        self.tiers.as_ref()
    }

    pub(super) fn no_writebacks(&self) -> bool {
        self.writebacks.is_empty()
    }
}

/// What `cache` resumes of a session's `declared` prefix: its own entry's
/// hit within the `own` tokens the round shares with it, or a cross-stream
/// prefix's source entry's when that is longer (read without taking it).
fn cache_hit(
    cache: &PrefixCache,
    session_id: u32,
    own: u32,
    declared: u32,
    source: Option<u32>,
) -> u32 {
    let own = cache.peek(session_id, own);
    source.map_or(own, |source| own.max(cache.peek(source, declared)))
}

/// Where a session's context is.
impl RetainedKv {
    /// See [`super::KvCacheStore::retained_prefix`].
    pub(super) fn retained_prefix(
        &self,
        session_input: SessionInput,
    ) -> Option<(PartitionId, u32)> {
        let (session_id, declared_prefix_tokens) = match session_input {
            // A pinned prefix is resident on every partition, so it creates no
            // placement affinity.
            SessionInput::Standalone | SessionInput::PinnedPrefix { .. } => return None,
            SessionInput::Session {
                session_id,
                declared_prefix_tokens,
                ..
            } => (session_id, declared_prefix_tokens),
        };
        let own_prefix_tokens = session_input.own_prefix_tokens();
        let prefix_source = session_input.prefix_source();

        let mut best_partition = None;
        let mut best_resident_tokens = 0;
        for (partition_index, prefix_cache) in self.prefix_caches.iter().enumerate() {
            // A cross-stream prefix goes where its source's context is.
            let resident_tokens = cache_hit(
                prefix_cache,
                session_id,
                own_prefix_tokens,
                declared_prefix_tokens,
                prefix_source,
            );
            if resident_tokens > best_resident_tokens {
                best_resident_tokens = resident_tokens;
                best_partition = Some(
                    PartitionId::try_from(partition_index)
                        .expect("KvCacheStore partition count must fit PartitionId"),
                );
            }
        }
        best_partition.map(|partition| (partition, best_resident_tokens))
    }

    /// See [`super::KvCacheStore::retained_prefix_partition`].
    pub(super) fn retained_prefix_partition(
        &self,
        session_input: SessionInput,
    ) -> Option<PartitionId> {
        self.retained_prefix(session_input)
            .map(|(partition, _)| partition)
    }

    /// See [`super::KvCacheStore::session_home`].
    pub(super) fn session_home(&self, session_input: SessionInput) -> Option<PartitionId> {
        let SessionInput::Session {
            session_id,
            declared_prefix_tokens,
            prefix_source,
            ..
        } = session_input
        else {
            return None;
        };
        let source = prefix_source.map(|source| source.session_id);
        let mut best: Option<(PartitionId, u64)> = None;
        for partition in 0..self.prefix_caches.len() as PartitionId {
            let hbm = u64::from(cache_hit(
                &self.prefix_caches[usize::from(partition)],
                session_id,
                session_input.own_prefix_tokens(),
                declared_prefix_tokens,
                source,
            ));
            let tier = self
                .find_in_tiers(partition, session_input)
                .map_or(0, |find| find.hit.tokens);
            let held = hbm.max(tier);
            if held > best.map_or(0, |(_, tokens)| tokens) {
                best = Some((partition, held));
            }
        }
        best.map(|(partition, _)| partition)
    }

    /// See [`super::KvCacheStore::preview_prefill_context`].
    pub(super) fn preview_prefill_context(
        &self,
        partition: PartitionId,
        fresh_prompt_tokens: u32,
        session_input: SessionInput,
    ) -> ResolvedPrefillContext {
        let resident_prefix_tokens = match session_input {
            SessionInput::Standalone => 0,
            // Declared resident on arrival: a hit regardless of this
            // partition's cache. Admission reserves it with the request.
            SessionInput::PinnedPrefix { prefix_tokens } => prefix_tokens,
            SessionInput::Session {
                session_id,
                declared_prefix_tokens,
                ..
            } => cache_hit(
                &self.prefix_caches[partition as usize],
                session_id,
                session_input.own_prefix_tokens(),
                declared_prefix_tokens,
                session_input.prefix_source(),
            ),
        };
        ResolvedPrefillContext::new(session_input, resident_prefix_tokens, fresh_prompt_tokens)
    }

    /// See [`super::KvCacheStore::resident_prefix_tokens`].
    pub(super) fn resident_prefix_tokens(
        &self,
        fresh_prompt_tokens: u32,
        session_input: SessionInput,
    ) -> u32 {
        let partition = match session_input {
            SessionInput::Standalone => return 0,
            SessionInput::PinnedPrefix { .. } => 0,
            SessionInput::Session { .. } => {
                let Some(partition) = self.retained_prefix_partition(session_input) else {
                    return 0;
                };
                partition
            }
        };
        self.preview_prefill_context(partition, fresh_prompt_tokens, session_input)
            .resident_prefix_tokens()
    }

    /// See [`super::KvCacheStore::reusable_prefix_tokens`].
    pub(super) fn reusable_prefix_tokens(
        &self,
        partition: PartitionId,
        fresh_prompt_tokens: u32,
        session_input: SessionInput,
    ) -> u32 {
        let resident = self.resident_prefix_tokens(fresh_prompt_tokens, session_input);
        self.find_in_tiers(partition, session_input)
            .map_or(resident, |find| resident.max(find.hit.tokens as u32))
    }

    /// Where `session_input`'s prefix is in `partition`'s host tiers.
    fn find_in_tiers(
        &self,
        partition: PartitionId,
        session_input: SessionInput,
    ) -> Option<TierFind> {
        self.tiers
            .as_ref()?
            .find(partition, session_input, &self.accounting)
    }
}

/// Reads from the host tiers.
impl RetainedKv {
    /// The read `request` needs before admission, whose HBM prefix on
    /// `partition` is `resolved`'s: a tier holds more of its declared prefix.
    /// `load_once`: HBM keeps only a retained context's indexer keys, and the
    /// round reads its whole prefix from the host. `None`: admit it from HBM.
    pub(super) fn plan_read(
        &self,
        partition: PartitionId,
        request: RequestId,
        resolved: ResolvedPrefillContext,
        session_input: SessionInput,
        load_once: bool,
        now: Time,
    ) -> Option<PlannedRead> {
        if session_input.session_id().is_none() {
            return None;
        }
        let resident = u64::from(resolved.resident_prefix_tokens());
        let tiers = self.tiers.as_ref()?;
        if let Some(record) = tiers
            .reads()
            .record(request)
            .filter(|record| record.phase == ReadPhase::Restored)
        {
            if resident >= record.hit.tokens {
                return None;
            }
        }
        let resident = if load_once { 0 } else { resident };
        let TierFind {
            hit,
            pre_run,
            session_id,
        } = self
            .find_in_tiers(partition, session_input)
            .filter(|find| find.hit.tokens > resident)?;
        let chain = tiers.chain(partition);
        // With anchors in place a round resuming from an anchor a tier holds
        // moves only that state: the KV of HBM's entry up to the hit counts
        // as resident.
        let resident = if chain.anchors_in_place() && !pre_run {
            let retained = self.prefix_caches[partition as usize].entry_tokens(session_id);
            resident.max(retained.min(hit.tokens))
        } else {
            resident
        };
        let earlier = if pre_run {
            0
        } else {
            chain.read_states(session_id, hit).len() as u64
        };
        let staged = chain.staged_charge(hit.tier, hit.tokens - resident, 1 + earlier);
        Some(PlannedRead {
            tier: hit.tier,
            queue_wait: chain.queue_wait(hit.tier, now),
            hit_tokens: hit.tokens,
            resident_tokens: resident,
            earlier_states: earlier,
            staged,
        })
    }

    /// The requests whose reads landed in HBM by `now`, in landing order,
    /// each with its landing time.
    pub(super) fn land_reads(&mut self, now: Time) -> Vec<(RequestId, Time)> {
        self.tiers
            .as_mut()
            .map_or_else(Vec::new, |tiers| tiers.land(now))
    }

    /// The next read waiting in `partition`'s DRAM loading area, once HBM's
    /// has room for it.
    pub(super) fn ready_hop(&self, partition: PartitionId) -> Option<ReadyHop> {
        self.tiers.as_ref()?.ready_hop(partition)
    }

    /// Move `hop` on to HBM, which may retain `room` now that the hop holds
    /// its part of it.
    pub(super) fn start_hop(
        &mut self,
        partition: PartitionId,
        hop: &ReadyHop,
        room: u64,
        now: Time,
    ) {
        let evicted = self.shrink_holding_back(hop.request, partition, room, now);
        let tiers = self.tiers.as_mut().expect("a hop implies tiers");
        tiers.start_hop(partition, hop, now);
        for context in evicted {
            tiers.chain_mut(partition).take_hbm_eviction(context);
        }
        self.settle_tiers(partition, hop.request, now);
    }

    /// How long a read of `tier` started now waits for `partition`'s channel.
    pub(super) fn read_queue_wait(&self, partition: PartitionId, tier: usize, now: Time) -> Time {
        let tiers = self.tiers.as_ref().expect("a read implies tiers");
        tiers.chain(partition).queue_wait(tier, now)
    }

    /// See [`super::KvCacheStore::tier_sessions_at_risk`].
    pub(super) fn tier_sessions_at_risk(&self, partition: PartitionId, horizon: u64) -> Vec<u32> {
        self.tiers.as_ref().map_or_else(Vec::new, |tiers| {
            tiers.chain(partition).sessions_at_risk(horizon)
        })
    }

    /// See [`super::KvCacheStore::tiers_take_hbm_evictions`].
    pub(super) fn tiers_take_hbm_evictions(&self, partition: PartitionId) -> bool {
        self.tiers
            .as_ref()
            .is_some_and(|tiers| tiers.chain(partition).takes_hbm_evictions())
    }

    /// See [`super::KvCacheStore::stages_tier_reads`].
    pub(super) fn stages_tier_reads(&self) -> bool {
        self.tiers
            .as_ref()
            .is_some_and(|tiers| tiers.chain(0).loading.is_some())
    }

    /// See [`super::KvCacheStore::may_plan_dram_read`].
    pub(super) fn may_plan_dram_read(
        &self,
        partition: PartitionId,
        session_input: SessionInput,
    ) -> bool {
        let SessionInput::Session {
            session_id,
            declared_prefix_tokens,
            ..
        } = session_input
        else {
            return false;
        };
        // `plan_tier_read` stages a read on DRAM's queue only for a hit in
        // tier 1 while DRAM's area is in use (`TierChain::staged_charge`).
        self.tiers.as_ref().is_some_and(|tiers| {
            let areas = tiers.chain(partition).loading.as_ref();
            let declared = u64::from(declared_prefix_tokens);
            areas.is_some_and(|areas| areas.has_dram())
                && tiers
                    .find_own(partition, session_id, declared, &self.accounting)
                    .is_some_and(|find| find.hit.tier == 1)
        })
    }

    /// See [`super::KvCacheStore::has_loading_room`].
    pub(super) fn has_loading_room(&self, partition: PartitionId, plan: &TierReadPlan) -> bool {
        let staged = plan.staged.expect("a staged read");
        self.tiers
            .as_ref()
            .and_then(|tiers| tiers.chain(partition).loading.as_ref())
            .expect("staged loading")
            .fits(staged.queue, staged)
    }

    /// Start the planned read. `room` is what HBM may retain now that the
    /// read holds its part of it; `None` for one landing in DRAM first, which
    /// holds nothing in HBM yet.
    pub(super) fn start_read(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        session_input: SessionInput,
        plan: TierReadPlan,
        room: Option<u64>,
        now: Time,
    ) {
        let reader = session_input
            .session_id()
            .expect("only a session request reads from a tier");
        let find = self
            .find_in_tiers(partition, session_input)
            .expect("a planned read has a hit");
        debug_assert_eq!(
            (find.hit.tier, find.hit.tokens),
            (plan.tier, plan.hit_tokens)
        );
        let tiers = self.tiers.as_mut().expect("a read implies tiers");
        if let Some(staged) = plan.staged {
            let areas = tiers.chain_mut(partition).areas_mut();
            areas.take(staged.queue, staged);
        }
        // A victim tier takes what the hold pushes out of HBM after the read
        // touched its entry.
        let evicted = room.map_or_else(Vec::new, |room| {
            self.shrink_holding_back(request, partition, room, now)
        });
        let tiers = self.tiers.as_mut().expect("a read implies tiers");
        let read = NewRead {
            partition,
            reader,
            find,
            resident_tokens: plan.resident_tokens,
            hold_units: plan.hold.reserved_units(),
            staged: plan.staged,
        };
        tiers.start_read(request, read, &self.accounting, now);
        for context in evicted {
            tiers.chain_mut(partition).take_hbm_eviction(context);
        }
        self.settle_tiers(partition, request, now);
    }

    /// See [`super::KvCacheStore::next_tier_landing`].
    pub(super) fn next_tier_landing(&self) -> Option<Time> {
        self.tiers.as_ref()?.reads().next_landing()
    }

    /// Put `request`'s landed context back into HBM and end its read. The
    /// context stays whole even past `room`, which decode KV can drive to
    /// zero: bounced back to the tiers, the request would recompute it.
    pub(super) fn restore_landed(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        room: u64,
        now: Time,
    ) {
        let tiers = self.tiers.as_mut().expect("a landed read implies tiers");
        let record = tiers.finish_read(request);
        let insert_result = self.prefix_caches[partition as usize].restore_landed(
            record.session_id,
            record.read.positions,
            record.read.end,
            record.read.earlier,
            room,
        );
        self.record_retention(
            request,
            partition,
            record.session_id,
            record.hit.tokens,
            insert_result,
            now,
            PrefixCacheRetentionReason::TierRead,
        );
    }
}

/// A session's context moving between partitions.
impl RetainedKv {
    /// Move the context other partitions hold for `session_input`'s session
    /// (the retained HBM entry and its host-tier copies) to `to`, at no cost,
    /// for `request`, which reads or is admitted there next; a cross-stream
    /// prefix's source is copied, its entries staying in place. What the
    /// move pushes out of `to` goes where any of `to`'s evictions would;
    /// `to` may retain `room`.
    pub(super) fn migrate_session(
        &mut self,
        request: RequestId,
        session_input: SessionInput,
        to: PartitionId,
        room: u64,
        now: Time,
    ) {
        let SessionInput::Session {
            session_id,
            prefix_source,
            ..
        } = session_input
        else {
            return;
        };
        // A cross-stream prefix's source stays where it is (other sessions
        // read it in place too): copy the longest one the other partitions
        // hold to `to`, when `to` holds less.
        if let Some(source) = prefix_source.map(|source| source.session_id) {
            self.copy_source_session(request, source, to, room, now);
        }
        for from in 0..self.prefix_caches.len() as PartitionId {
            if from == to {
                continue;
            }
            if let Some((positions, end, earlier)) =
                self.prefix_caches[usize::from(from)].extract(session_id)
            {
                self.restore_moved(request, to, session_id, positions, end, earlier, room, now);
            }
            if let Some(tiers) = self.tiers.as_mut() {
                if tiers.move_session(session_id, from, to, false) {
                    self.settle_tiers(to, request, now);
                }
            }
        }
    }

    /// Copy cross-stream source `source`'s context to partition `to` for a
    /// request bound there late: the longest HBM entry another partition
    /// holds, when `to` holds less, and every tier copy `to`'s chain lacks.
    /// The source partitions keep theirs.
    fn copy_source_session(
        &mut self,
        request: RequestId,
        source: u32,
        to: PartitionId,
        room: u64,
        now: Time,
    ) {
        let held = self.prefix_caches[usize::from(to)].entry_tokens(source);
        let best = (0..self.prefix_caches.len())
            .filter(|&from| from != usize::from(to))
            .filter_map(|from| self.prefix_caches[from].snapshot(source))
            .max_by_key(|(positions, _, _)| positions.end());
        if let Some((positions, end, earlier)) =
            best.filter(|(positions, _, _)| positions.end() > held)
        {
            self.restore_moved(request, to, source, positions, end, earlier, room, now);
        }
        for from in (0..self.prefix_caches.len() as PartitionId).filter(|&from| from != to) {
            if let Some(tiers) = self.tiers.as_mut() {
                if tiers.move_session(source, from, to, true) {
                    self.settle_tiers(to, request, now);
                }
            }
        }
    }

    /// Put a session's HBM context moved from another partition into `to`'s
    /// prefix cache, journaled as a migration.
    #[allow(clippy::too_many_arguments)]
    fn restore_moved(
        &mut self,
        request: RequestId,
        to: PartitionId,
        session_id: u32,
        positions: ResumePositions,
        end: StateTag,
        earlier: Vec<RoundState>,
        room: u64,
        now: Time,
    ) {
        let tokens = positions.end();
        let insert_result =
            self.prefix_caches[usize::from(to)].restore(session_id, positions, end, earlier, room);
        self.record_retention(
            request,
            to,
            session_id,
            tokens,
            insert_result,
            now,
            PrefixCacheRetentionReason::Migrated,
        );
    }
}

/// A round's context leaving HBM's entry at admission and coming back.
impl RetainedKv {
    /// Take what `request` resumes from HBM's entry of its session, as
    /// `resolved_prefill` planned; returns the plan with what the entry
    /// carried and what the request's own tier read brought back.
    pub(super) fn take_prefix(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        mut resolved_prefill: ResolvedPrefillContext,
        now: Time,
    ) -> ResolvedPrefillContext {
        if let Some(session_id) = resolved_prefill.session_id() {
            let cache = &mut self.prefix_caches[partition as usize];
            let mut take_result = cache.take(session_id, resolved_prefill.own_prefix_tokens());
            // A cross-stream prefix resumes from its source's entry when that
            // holds more, read in place: the source keeps its entry.
            if let Some(source) = resolved_prefill.prefix_source() {
                let shared = cache.peek(source, resolved_prefill.declared_prefix_tokens());
                take_result.hit_tokens = take_result.hit_tokens.max(shared);
                take_result.full_hit_tokens = take_result.full_hit_tokens.max(shared);
            }
            // `ResolvedPrefillContext::new` borrows one token back from a fully
            // resident prefix so that a zero-length prefill never reaches the
            // model. The entry's position still sits at the boundary, so the
            // resume point is off by that one borrowed token.
            debug_assert!(
                take_result
                    .hit_tokens
                    .abs_diff(resolved_prefill.resident_prefix_tokens())
                    <= 1,
                "prefill context changed between preview and reservation"
            );
            self.journal.record(PrefixCacheEvent {
                tier: HBM_TIER,
                partition_id: partition,
                time: now,
                request_id: request,
                session_id,
                kind: PrefixCacheEventKind::Activate(if take_result.hit_tokens > 0 {
                    PrefixCacheActivation::Hit
                } else {
                    PrefixCacheActivation::Miss
                }),
                entry_tokens_before: take_result.entry_tokens,
                entry_tokens_after: 0,
                cache_used_before: take_result.cache_used_before,
                cache_used_after: take_result.cache_used_after,
                requested_tokens: u64::from(resolved_prefill.declared_prefix_tokens()),
                hit_tokens: u64::from(take_result.hit_tokens),
                full_hit_tokens: u64::from(take_result.full_hit_tokens),
                cache_used_units: None,
                ready: None,
            });
            resolved_prefill =
                resolved_prefill.with_cache_return_metadata(take_result.return_metadata);
        }
        if let Some(tiers) = self.tiers.as_ref() {
            let resident = u64::from(resolved_prefill.resident_prefix_tokens());
            let read = tiers.reads().tokens_read(request, resident);
            resolved_prefill = resolved_prefill.with_tier_read_tokens(read as u32);
        }
        resolved_prefill
    }

    /// `request` is admitted with `resolved_prefill`: settle its read, and
    /// cut the session's tier copies to what the round shares with them.
    pub(super) fn settle_admission(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        resolved_prefill: ResolvedPrefillContext,
        now: Time,
    ) {
        if let (Some(session_id), Some(tiers)) =
            (resolved_prefill.session_id(), self.tiers.as_mut())
        {
            let declared = u64::from(resolved_prefill.declared_prefix_tokens());
            tiers.reads_mut().admit(
                partition,
                request,
                declared,
                u64::from(resolved_prefill.resident_prefix_tokens()),
            );
            // The session's own copies keep what the round shares with them.
            let own = u64::from(resolved_prefill.own_prefix_tokens());
            tiers.chain_mut(partition).cut(session_id, own);
            self.settle_tiers(partition, request, now);
        }
    }

    /// Drop the states a request admitted with `context` carried from its
    /// session's entry: released without retention, they have nowhere to
    /// return to.
    pub(super) fn drop_carried(
        &mut self,
        partition: PartitionId,
        context: Option<ResolvedPrefillContext>,
    ) {
        if let Some(session_id) = context.and_then(ResolvedPrefillContext::session_id) {
            self.prefix_caches[partition as usize].take_carried(session_id);
        }
    }

    /// The round of a request admitted with `context` that leaves `tokens` of
    /// context (`None`: its prompt's), with the states it carried; `None` for
    /// a standalone request.
    pub(super) fn take_round(
        &mut self,
        partition: PartitionId,
        context: Option<ResolvedPrefillContext>,
        tokens: Option<u64>,
    ) -> Option<ReleasedRound> {
        let context = context?;
        let session_id = context.session_id()?;
        let prompt_end = u64::from(context.post_prefill_context_tokens());
        Some(ReleasedRound {
            round: FinishedRound {
                session_id,
                prompt_end,
                tokens: tokens.unwrap_or(prompt_end),
                shared: u64::from(context.own_prefix_tokens()),
            },
            carried: self.prefix_caches[partition as usize].take_carried(session_id),
            return_metadata: context.cache_return_metadata(),
        })
    }

    /// Retain what a released request left in HBM, within `room`; returns the
    /// round, for the host tiers.
    pub(super) fn retain_round(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        released: ReleasedRound,
        room: u64,
        now: Time,
        reason: PrefixCacheRetentionReason,
    ) -> FinishedRound {
        let round = released.round;
        let insert_result = self.prefix_caches[partition as usize].insert_sharing(
            round.session_id,
            round.prompt_end,
            round.tokens,
            round.shared,
            released.carried,
            room,
            released.return_metadata,
        );
        self.record_retention(
            request,
            partition,
            round.session_id,
            round.tokens,
            insert_result,
            now,
            reason,
        );
        round
    }

    /// Write `request`'s finished round through to the host tiers.
    pub(super) fn store_round(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: FinishedRound,
        now: Time,
    ) {
        if let Some(tiers) = self.tiers.as_mut() {
            let positions = self
                .accounting
                .resume_positions(round.prompt_end, round.tokens);
            tiers.store_round(
                partition,
                round.session_id,
                round.tokens,
                RoundContext {
                    positions,
                    prompt_end: round.prompt_end,
                    shared: round.shared,
                },
            );
            self.settle_tiers(partition, request, now);
        }
    }

    /// See [`super::KvCacheStore::hand_back_context`]; HBM may retain `room`.
    pub(super) fn hand_back(
        &mut self,
        partition: PartitionId,
        hand_back: HandBack,
        output_tokens: u32,
        room: u64,
        now: Time,
    ) {
        let HandBack {
            request,
            session_id,
            prompt_end,
            shared,
        } = hand_back;
        let tokens = prompt_end + u64::from(output_tokens.saturating_sub(1));
        if tokens > prompt_end {
            let insert_result = self.prefix_caches[partition as usize].hand_back(
                session_id,
                self.accounting.resume_positions(prompt_end, tokens),
                prompt_end,
                room,
            );
            self.record_retention(
                request,
                partition,
                session_id,
                tokens,
                insert_result,
                now,
                PrefixCacheRetentionReason::HandBack,
            );
        }
        self.store_round(
            partition,
            request,
            FinishedRound {
                session_id,
                prompt_end,
                tokens,
                shared,
            },
            now,
        );
    }
}

/// What leaves HBM, and the journal.
impl RetainedKv {
    /// Keep `partition`'s HBM entries within `room`, the active KV `request`
    /// just took having pushed the rest out.
    pub(super) fn shrink(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        room: u64,
        now: Time,
    ) {
        for eviction in self.prefix_caches[partition as usize].shrink_to(room) {
            self.record_mutation(
                request,
                partition,
                now,
                eviction,
                PrefixCacheEventKind::Evict(PrefixCacheEvictionReason::ActiveKvPressure),
                0,
            );
        }
    }

    /// [`Self::shrink`], giving back what left HBM for a victim tier to take
    /// later.
    fn shrink_holding_back(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        room: u64,
        now: Time,
    ) -> Vec<LeavingContext> {
        let mut evicted = Vec::new();
        for eviction in self.prefix_caches[partition as usize].shrink_to(room) {
            evicted.extend(self.journal_mutation(
                request,
                partition,
                now,
                eviction,
                PrefixCacheEventKind::Evict(PrefixCacheEvictionReason::ActiveKvPressure),
                0,
            ));
        }
        evicted
    }

    /// Journal what a retention did, hand what HBM let go of to a victim
    /// tier, and record a retention that kept nothing.
    #[allow(clippy::too_many_arguments)]
    fn record_retention(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        session_id: u32,
        tokens: u64,
        insert_result: PrefixCacheInsertResult,
        now: Time,
        retain_reason: PrefixCacheRetentionReason,
    ) {
        for mutation in insert_result.mutations {
            let event_kind = PrefixCacheJournal::retain_event_kind(mutation.kind, retain_reason);
            self.record_mutation(request, partition, now, mutation, event_kind, tokens);
        }
        if let Some(unkept) = insert_result.unkept {
            self.evict_to_tiers(partition, request, unkept, now);
        }
        if insert_result.retained_tokens == 0 {
            let cache_used = self.prefix_caches[partition as usize].used_tokens();
            self.journal.record(PrefixCacheEvent {
                tier: HBM_TIER,
                partition_id: partition,
                time: now,
                request_id: request,
                session_id,
                kind: PrefixCacheEventKind::Retain(PrefixCacheRetentionReason::NoCacheCapacity),
                entry_tokens_before: 0,
                entry_tokens_after: 0,
                cache_used_before: cache_used,
                cache_used_after: cache_used,
                requested_tokens: tokens,
                hit_tokens: 0,
                full_hit_tokens: 0,
                cache_used_units: None,
                ready: None,
            });
        }
    }

    /// Journal one mutation receipt, and hand an entry the cache evicted to
    /// a victim tier behind it.
    fn record_mutation(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        now: Time,
        mutation: PrefixCacheMutation,
        event_kind: PrefixCacheEventKind,
        retain_requested_tokens: u64,
    ) {
        let evicted = self.journal_mutation(
            request,
            partition,
            now,
            mutation,
            event_kind,
            retain_requested_tokens,
        );
        if let Some(evicted) = evicted {
            self.evict_to_tiers(partition, request, evicted, now);
        }
    }

    /// Journal one mutation receipt; returns the entry it evicted, if any.
    fn journal_mutation(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        now: Time,
        mut mutation: PrefixCacheMutation,
        event_kind: PrefixCacheEventKind,
        retain_requested_tokens: u64,
    ) -> Option<LeavingContext> {
        let evicted = matches!(
            mutation.kind,
            PrefixCacheMutationKind::CapacityEviction
                | PrefixCacheMutationKind::ReplacementPolicyEviction
        );
        let removed = mutation.removed.take();
        self.journal.record_mutation(
            request,
            partition,
            now,
            mutation,
            event_kind,
            retain_requested_tokens,
        );
        removed.filter(|_| evicted)
    }

    /// HBM let go of `context`: a victim tier behind it takes it.
    fn evict_to_tiers(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        context: LeavingContext,
        now: Time,
    ) {
        if let Some(tiers) = &mut self.tiers {
            tiers.chain_mut(partition).take_hbm_eviction(context);
            self.settle_tiers(partition, request, now);
        }
    }

    /// [`PrefixTiers::settle`] after a change to `partition`'s tiers.
    fn settle_tiers(&mut self, partition: PartitionId, request: RequestId, now: Time) {
        if let Some(tiers) = &mut self.tiers {
            tiers.settle(partition, request, now, &mut self.journal);
        }
    }
}
