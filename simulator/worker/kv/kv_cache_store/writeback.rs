//! A PD prefill's side of a decode write-back (`writeback_target:
//! sticky-prefill`): the session's whole round coming back from the decode
//! rank into this store's DRAM tier.
//!
//! The write-back is the RDMA write into the head's host memory a real system
//! issues: it starts when it arrives and holds nothing here meanwhile (no HBM,
//! no loading area), so the decode never waits on the head. It lands when the
//! scatter from the decode rank to the stages is done. If it is still the
//! session's latest round, it then becomes the DRAM tier's entry for the
//! session (`TierChain::land_round`: DRAM evicts down the chain as it does
//! for HBM's evictions; a round larger than DRAM goes behind it, to a victim
//! SSD), keeping the earlier round-end states the session's other copies
//! hold within what it shares, and supersedes every shorter copy
//! ([`KvCacheStore::invalidate_older_copies`]: HBM's retained prefix, such as
//! the prompt the hand-off retained, and each tier's entry). If no tier can
//! hold it, the older copies stay: they are still prefixes of the session's
//! context. A stale round (a later round of the session has already been
//! handed off) writes nothing.
//!
//! It lands on the partition that held the round, or, when late binding may
//! have moved the session since (`KvCacheStore`), on the one that has
//! the session now ([`KvCacheStore::session_rank`]), and then supersedes the
//! shorter copies on every partition. That takes no transfer: the write-back
//! is scattered to the stage's GPUs as a whole, whose ranks share the host's
//! DRAM (`kv/shared/stage_tier_space.rs`), and a landing never writes HBM. The session's next
//! round reads it into its rank's HBM on that rank's tier channel, as any tier
//! read.
//!
//! Its context is the prompt plus every output but the last, whose KV the
//! next round computes, as an external decode's hand-back
//! (`KvCacheStore::hand_back_context`).

use std::cmp::Reverse;
use std::collections::HashMap;

use common::{RequestId, Time};
use crate::log::{PrefixCacheEventKind, PrefixCacheEvictionReason};
use crate::worker::kv::shared::prefix_tiers::PrefixTiers;
use crate::worker::kv::shared::state_retention::{normalize, RoundState};
use crate::worker::kv::shared::tier_chain::RoundContext;
use crate::worker::kv::HandBack;
use crate::worker::shared::advance_scope::PartitionId;

use super::KvCacheStore;

/// One PD decode write-back on its way into this store's DRAM tier.
#[derive(Clone, Debug)]
pub(crate) struct InboundWriteback {
    pub(crate) partition: PartitionId,
    /// The round it returns: the session, where its prompt ended, and what it
    /// shared with the session's previous context.
    pub(crate) round: HandBack,
    /// Context tokens it carries: the prompt and every output but the last.
    pub(crate) tokens: u64,
}

/// Write-backs from a PD decode in flight.
#[derive(Default)]
pub(crate) struct InboundWritebacks {
    records: HashMap<RequestId, InboundWriteback>,
}

impl InboundWritebacks {
    pub(crate) fn start(&mut self, request: RequestId, writeback: InboundWriteback) {
        let previous = self.records.insert(request, writeback);
        debug_assert!(previous.is_none(), "one write-back per round");
    }

    pub(crate) fn take(&mut self, request: RequestId) -> InboundWriteback {
        self.records
            .remove(&request)
            .expect("a landed write-back has a record")
    }
}

impl KvCacheStore {
    /// The round a held session request's decode will write back: where its
    /// prompt ended and what it shared with the session's previous context.
    /// Read at the hand-off, while the store still knows its prefill; `None`
    /// for a standalone request.
    pub(crate) fn writeback_round(&self, request: RequestId) -> Option<HandBack> {
        let resolved = self.active.prefill_context(request)?;
        Some(HandBack {
            request,
            session_id: resolved.session_id()?,
            prompt_end: u64::from(resolved.post_prefill_context_tokens()),
            shared: u64::from(resolved.declared_prefix_tokens()),
        })
    }

    /// The partition that has `session_id`, whose round `held_by` handed off:
    /// `held_by` itself, unless late binding moves sessions between the
    /// partitions; then the one reading for, admitting or running the
    /// session's next request, else the one with its longest copy (the lower
    /// on a tie), else, with no copy left, `held_by`.
    fn session_rank(&self, session_id: u32, held_by: PartitionId) -> PartitionId {
        let Some(tiers) = self.tiers.as_ref().filter(|tiers| tiers.shares_space()) else {
            return held_by;
        };
        let reading = tiers.reads().latest_for(session_id);
        let admitted = self.active.latest_of_session(session_id);
        if let Some((_, partition)) = reading.max(admitted) {
            return partition;
        }
        (0..self.prefix_caches.len() as PartitionId)
            .map(|rank| (self.resident_tokens_on(rank, session_id, u64::MAX), rank))
            .filter(|&(tokens, _)| tokens > 0)
            .max_by_key(|&(tokens, rank)| (tokens, Reverse(rank)))
            .map_or(held_by, |(_, rank)| rank)
    }

    /// The partitions a session of `partition` may have copies on.
    fn session_ranks(&self, partition: PartitionId) -> std::ops::Range<PartitionId> {
        if self.tiers.as_ref().is_some_and(PrefixTiers::shares_space) {
            0..self.prefix_caches.len() as PartitionId
        } else {
            partition..partition + 1
        }
    }

    /// Context tokens of `session_id`'s longest copy resident on
    /// `partition`, or where late binding has moved the session since (HBM's
    /// retained prefix or a host tier's entry), at most `limit`: what a delta
    /// write-back need not send.
    pub(crate) fn session_resident_tokens(
        &self,
        partition: PartitionId,
        session_id: u32,
        limit: u64,
    ) -> u64 {
        self.resident_tokens_on(self.session_rank(session_id, partition), session_id, limit)
    }

    fn resident_tokens_on(&self, partition: PartitionId, session_id: u32, limit: u64) -> u64 {
        let hbm = self.prefix_caches[partition as usize].entry_tokens(session_id);
        let tier = self
            .tiers
            .as_ref()
            .and_then(|tiers| tiers.chain(partition).lookup(session_id, limit))
            .map_or(0, |hit| hit.tokens);
        hbm.max(tier).min(limit)
    }

    /// Start `request`'s write-back of `round`, `tokens` context tokens on
    /// their way to the DRAM tier. It holds nothing meanwhile (no HBM, no
    /// loading area), so it never waits; once its transfer has landed,
    /// [`Self::restore_writeback`] puts it in place.
    pub(crate) fn start_writeback(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: HandBack,
        tokens: u64,
    ) {
        self.writebacks.start(
            request,
            InboundWriteback {
                partition,
                round,
                tokens,
            },
        );
    }

    /// Put a landed write-back in place, on the partition that held it or
    /// where late binding has moved the session since. If it is the session's
    /// `current` round, it becomes the DRAM tier's entry for the session (DRAM making
    /// room by evicting down the tier chain) and, once a tier keeps it,
    /// supersedes every shorter copy of the session (HBM's retained prefix
    /// and each tier's entry); otherwise (a later round has already left) it
    /// is dropped.
    pub(crate) fn restore_writeback(&mut self, request: RequestId, current: bool, now: Time) {
        let writeback = self.writebacks.take(request);
        if !current {
            return;
        }
        let HandBack {
            session_id,
            prompt_end,
            shared,
            ..
        } = writeback.round;
        let partition = self.session_rank(session_id, writeback.partition);
        // The states the session's older copies keep up to what the round
        // shares (the prompt the pull retained, or an earlier round's prefix
        // of it, in HBM or moved to a tier while the decode ran) are this
        // context's lineage, as a hand-back keeps them.
        let lineage = self.lineage_within(partition, session_id, shared);
        let context = RoundContext {
            positions: self
                .accounting
                .resume_positions(prompt_end, writeback.tokens),
            prompt_end,
            shared,
        };
        let Some(tiers) = self.tiers.as_mut() else {
            return;
        };
        // The entry keeps the round's resume positions: a cache without a
        // resumable state stops at the last whole block, so the landed entry
        // can be shorter than the context. Supersede by what it holds, or the
        // landing would invalidate itself.
        let stored = context.positions.end();
        tiers
            .chain_mut(partition)
            .land_round(session_id, context, &lineage);
        // Settling also moves what the stage's shared space spills to a
        // sibling rank, the round itself if this rank's tiers cannot hold it.
        self.settle_tiers(partition, request, now);
        let ranks = self.session_ranks(partition);
        let kept = self.tiers.as_ref().is_some_and(|tiers| {
            let mut ranks = ranks.clone();
            ranks.any(|rank| tiers.chain(rank).holds(session_id, stored))
        });
        if kept {
            for rank in ranks {
                self.invalidate_older_copies(rank, request, session_id, stored, now);
            }
        }
    }

    /// Drop the session's copies `partition` keeps that hold fewer than
    /// `tokens`: HBM's retained prefix and each tier's entry, nothing passed
    /// down. Each removal is an `evict`/`invalidated` row on behalf of
    /// `request`.
    pub(crate) fn invalidate_older_copies(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        session_id: u32,
        tokens: u64,
        now: Time,
    ) {
        if self.prefix_caches[partition as usize].entry_tokens(session_id) < tokens {
            if let Some(mutation) = self.prefix_caches[partition as usize].invalidate(session_id) {
                self.journal_mutation(
                    request,
                    partition,
                    now,
                    mutation,
                    PrefixCacheEventKind::Evict(PrefixCacheEvictionReason::Invalidated),
                    0,
                );
            }
        }
        if let Some(tiers) = self.tiers.as_mut() {
            tiers
                .chain_mut(partition)
                .invalidate_older(session_id, tokens);
            self.settle_tiers(partition, request, now);
        }
    }

    /// The session's round-end states at positions in `1..=limit` that HBM's
    /// retained copy and the host tiers' copies keep on the partitions it may
    /// have copies on, ascending, one per position.
    fn lineage_within(
        &self,
        partition: PartitionId,
        session_id: u32,
        limit: u64,
    ) -> Vec<RoundState> {
        let mut lineage = Vec::new();
        for rank in self.session_ranks(partition) {
            lineage.extend(self.prefix_caches[rank as usize].states_within(session_id, limit));
            if let Some(tiers) = self.tiers.as_ref() {
                lineage.extend(tiers.chain(rank).states_within(session_id, limit));
            }
        }
        normalize(&mut lineage);
        lineage
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::SessionInput;
    use crate::worker::kv::shared::balanced_retention::RetainedScale;
    use crate::worker::kv::shared::kv_accounting::KvAccounting;
    use crate::worker::kv::shared::prefix_cache::PrefixCacheBudget;
    use crate::worker::kv::shared::tier_spec::{TierStateOptions, TierWrites};
    use crate::worker::kv::{PrefixCachePolicy, TierBytes, TierSpec};

    fn t(ms: f64) -> Time {
        Time::from_ms(ms)
    }

    /// A plain-token store of `capacity` tokens with write-through DRAM and
    /// SSD behind it (1000 B per token).
    fn store(capacity: u64) -> KvCacheStore {
        store_with(
            capacity,
            [
                (1_000_000, TierWrites::EveryContext),
                (1_000_000, TierWrites::EveryContext),
            ],
            None,
        )
    }

    /// The victim chain a write-back usually lands in: `hbm-evictions-exclusive`
    /// DRAM of `dram` tokens, `dram-evictions` SSD of `ssd`.
    fn victim_store(capacity: u64, dram: u64, ssd: u64) -> KvCacheStore {
        store_with(
            capacity,
            [
                (dram, TierWrites::EvictionsExclusive),
                (ssd, TierWrites::Evictions),
            ],
            None,
        )
    }

    /// A store of `capacity` tokens, allocating and resuming in blocks of
    /// `block` tokens when given (a full-attention cache: no resumable state,
    /// entries end on a block), with DRAM and SSD of the given tokens and
    /// writes behind it (1000 B per token).
    fn store_with(
        capacity: u64,
        tiers: [(u64, TierWrites); 2],
        block: Option<u32>,
    ) -> KvCacheStore {
        ranks_with_tiers(1, capacity, tiers, block)
    }

    /// [`store_with`] over `ranks` partitions.
    fn ranks_with_tiers(
        ranks: usize,
        capacity: u64,
        tiers: [(u64, TierWrites); 2],
        block: Option<u32>,
    ) -> KvCacheStore {
        use contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision};
        use crate::worker::kv::shared::kv_accounting::KvAccountingOptions;
        let [dram, ssd] = tiers;
        let tier = |name, (tokens, writes): (u64, TierWrites)| TierSpec {
            name,
            capacity_gb: tokens as f64 * 1000.0 / 1e9,
            read_gb_per_s: 1.0,
            writes,
        };
        let accounting = match block {
            None => KvAccounting::tokens_for_test(capacity),
            Some(block) => {
                let layout = KvCacheLayout::new().with_part(KvCachePart::per_token(
                    "kv",
                    1,
                    KvPrecision::FP8_E4M3,
                ));
                let options = KvAccountingOptions {
                    block_tokens: Some(block),
                    ..Default::default()
                };
                std::sync::Arc::new(KvAccounting::resolve(&layout, options, capacity).unwrap())
            }
        };
        KvCacheStore::new(
            ranks,
            accounting,
            PrefixCacheBudget {
                max_retained_units: capacity,
                policy: PrefixCachePolicy::Lru,
                retained_scale: RetainedScale::ONE,
            },
            None,
            None,
        )
        .with_prefix_tiers(
            &[tier("dram", dram), tier("ssd", ssd)],
            TierBytes {
                per_token: 1000,
                state: 0,
            },
            TierStateOptions::default(),
        )
    }

    fn session(session_id: u32, declared_prefix_tokens: u32) -> SessionInput {
        SessionInput::Session {
            session_id,
            session_start_time: Time::ZERO,
            declared_prefix_tokens,
            prefix_source: None,
        }
    }

    /// Admit request `id` of session `session_id` (`declared` tokens shared,
    /// `fresh` new) and run its prefill, as a PD prefill head does.
    fn prefill(kv_store: &mut KvCacheStore, id: u32, session_id: u32, declared: u32, fresh: u32) {
        prefill_on(kv_store, 0, id, session_id, declared, fresh);
    }

    fn prefill_on(
        kv_store: &mut KvCacheStore,
        rank: PartitionId,
        id: u32,
        session_id: u32,
        declared: u32,
        fresh: u32,
    ) {
        let request = RequestId(id);
        let resolved = kv_store.preview_prefill_context(rank, fresh, session(session_id, declared));
        let tokens = resolved.post_prefill_context_tokens();
        let footprint = kv_store.footprint(request, tokens, 1);
        kv_store.reserve_chunked_prefill_context(request, rank, resolved, footprint, Time::ZERO);
        kv_store.schedule_prefill_chunk(request, rank, resolved.prefill_tokens_to_compute());
        kv_store.complete_prefill_chunk(request);
        kv_store.clear_prefill_admits(rank);
    }

    /// Prefill request `id` of session `session_id` and hand it off; returns
    /// its round.
    fn hand_off_in(
        kv_store: &mut KvCacheStore,
        id: u32,
        session_id: u32,
        declared: u32,
        fresh: u32,
    ) -> HandBack {
        prefill(kv_store, id, session_id, declared, fresh);
        let request = RequestId(id);
        let round = kv_store.writeback_round(request).expect("a session round");
        let tokens = kv_store
            .active
            .prefill_context(request)
            .unwrap()
            .post_prefill_context_tokens();
        kv_store.hold(0, request, u64::from(tokens));
        round
    }

    /// [`hand_off_in`] for session 7.
    fn hand_off(kv_store: &mut KvCacheStore, id: u32, declared: u32, fresh: u32) -> HandBack {
        hand_off_in(kv_store, id, 7, declared, fresh)
    }

    /// Land request `id`'s round (`tokens`), started at 2 ms, at 3 ms, as the
    /// session's current round or not.
    fn land(kv_store: &mut KvCacheStore, id: u32, round: HandBack, tokens: u64, current: bool) {
        kv_store.start_writeback(0, RequestId(id), round, tokens);
        kv_store.restore_writeback(RequestId(id), current, t(3.0));
        assert!(kv_store.writebacks.records.is_empty());
    }

    /// Tokens session 7's next round, declaring `declared`, finds in HBM and
    /// in the fastest tier copy, and the copies each tier keeps.
    fn copies(kv_store: &KvCacheStore, declared: u64) -> (u32, Option<u64>, [u64; 2]) {
        let chain = &kv_store.tiers.as_ref().unwrap().chain(0);
        (
            kv_store.prefix_caches[0].peek(7, declared as u32),
            chain.lookup(7, declared).map(|hit| hit.tokens),
            [chain.used_units(0), chain.used_units(1)],
        )
    }

    #[test]
    fn a_writeback_holds_no_hbm_and_lands_in_dram() {
        let mut kv_store = victim_store(100, 1000, 1000);
        // The pull retains the 40-token prompt in HBM.
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        assert_eq!(copies(&kv_store, 45), (40, None, [0, 0]));
        let held = kv_store.active.ledger().partition_held(0);
        kv_store.start_writeback(0, RequestId(0), round, 44);
        assert_eq!(kv_store.active.ledger().partition_held(0), held);
        kv_store.restore_writeback(RequestId(0), true, t(3.0));
        // The prompt and 4 of its 5 outputs are DRAM's entry; the retained
        // prompt is superseded.
        assert_eq!(copies(&kv_store, 45), (0, Some(44), [44, 0]));
        assert_eq!(
            kv_store
                .tiers
                .as_ref()
                .unwrap()
                .chain(0)
                .lookup(7, 45)
                .map(|hit| hit.tier),
            Some(0)
        );
    }

    #[test]
    fn a_retained_prompt_and_its_writeback_write_each_tier_once() {
        // Write-through tiers take the 40-token prompt at the pull; the
        // write-back adds only the 4 output tokens to each.
        let mut kv_store = store(100);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        assert_eq!(copies(&kv_store, 45), (40, Some(40), [40, 40]));
        land(&mut kv_store, 0, round, 44, true);
        assert_eq!(copies(&kv_store, 45), (0, Some(44), [44, 44]));
        let chain = &kv_store.tiers.as_ref().unwrap().chain(0);
        for tier in 0..2 {
            assert_eq!(chain.counters(tier).written_tokens, 44, "tier {tier}");
        }
    }

    #[test]
    fn a_stale_writeback_writes_nothing() {
        let mut kv_store = victim_store(100, 1000, 1000);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        land(&mut kv_store, 0, round, 44, false);
        assert_eq!(copies(&kv_store, 45), (40, None, [0, 0]));
    }

    #[test]
    fn a_block_floored_landing_does_not_supersede_itself() {
        // 16-token blocks: the 44-token round is kept to 32 tokens (the last
        // whole block). It must stay DRAM's entry for the next round to read.
        let mut kv_store = store_with(
            1_024,
            [
                (1_000, TierWrites::EvictionsExclusive),
                (1_000, TierWrites::Evictions),
            ],
            Some(16),
        );
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        land(&mut kv_store, 0, round, 44, true);
        assert_eq!(
            kv_store
                .tiers
                .as_ref()
                .unwrap()
                .chain(0)
                .lookup(7, 45)
                .map(|hit| (hit.tier, hit.tokens)),
            Some((0, 32))
        );
    }

    #[test]
    fn the_resident_tokens_are_the_longest_copy_in_hbm_or_a_tier() {
        let mut kv_store = victim_store(200, 100, 1000);
        assert_eq!(kv_store.session_resident_tokens(0, 7, 1_000), 0);
        // The pull retains the 40-token prompt in HBM.
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        assert_eq!(kv_store.session_resident_tokens(0, 7, 1_000), 40);
        assert_eq!(kv_store.session_resident_tokens(0, 7, 30), 30);
        // A 44-token round landed in DRAM supersedes it.
        land(&mut kv_store, 0, round, 44, true);
        assert_eq!(kv_store.session_resident_tokens(0, 7, 1_000), 44);
        assert_eq!(kv_store.session_resident_tokens(0, 8, 1_000), 0);
    }

    #[test]
    fn a_landing_evicts_least_recent_entries_to_ssd() {
        // 100 DRAM tokens: session 8's 60-token round lands first; session
        // 7's 50 then push it to SSD whole.
        let mut kv_store = victim_store(200, 100, 1000);
        let first = hand_off_in(&mut kv_store, 1, 8, 0, 55);
        kv_store.drop_handoff(RequestId(1), t(1.0));
        let second = hand_off(&mut kv_store, 0, 0, 45);
        kv_store.drop_handoff(RequestId(0), t(1.0));
        land(&mut kv_store, 1, first, 60, true);
        let chain = &kv_store.tiers.as_ref().unwrap().chain(0);
        assert_eq!([chain.used_units(0), chain.used_units(1)], [60, 0]);
        land(&mut kv_store, 0, second, 50, true);
        let chain = &kv_store.tiers.as_ref().unwrap().chain(0);
        assert_eq!([chain.used_units(0), chain.used_units(1)], [50, 60]);
        assert_eq!(
            chain.lookup(7, 51).map(|hit| (hit.tier, hit.tokens)),
            Some((0, 50))
        );
        assert_eq!(
            chain.lookup(8, 61).map(|hit| (hit.tier, hit.tokens)),
            Some((1, 60))
        );
        assert_eq!(chain.counters(0).evicted_entries, 1);
        assert_eq!(chain.counters(0).evicted_tokens, 60);
    }

    #[test]
    fn a_round_larger_than_dram_lands_in_ssd_or_nowhere() {
        // 30 DRAM tokens: the 44-token round goes behind DRAM to SSD and
        // supersedes the retained prompt.
        let mut kv_store = victim_store(100, 30, 1000);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        land(&mut kv_store, 0, round, 44, true);
        assert_eq!(copies(&kv_store, 45), (0, Some(44), [0, 44]));
        // With SSD too small as well nothing keeps it: the retained prompt
        // stays, still a prefix of the session's context.
        let mut kv_store = victim_store(100, 30, 30);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        land(&mut kv_store, 0, round, 44, true);
        assert_eq!(copies(&kv_store, 45), (40, None, [0, 0]));
    }

    #[test]
    fn a_landing_while_the_next_round_runs_is_superseded_by_that_round() {
        // Round 1 (request 1, declaring round 0's 45 tokens) is admitted on
        // the retained 40-token prompt before round 0's write-back lands;
        // round 0 is still the latest handed-off round, so its 44 tokens land
        // in DRAM. Round 1's own context (51 tokens) then supersedes it: the
        // landing neither replaces round 1's context nor outlives it.
        let mut kv_store = store(200);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        prefill(&mut kv_store, 1, 7, 45, 6);
        assert_eq!(copies(&kv_store, 100).0, 0, "round 1 took the prompt");
        land(&mut kv_store, 0, round, 44, true);
        assert_eq!(copies(&kv_store, 100), (0, Some(44), [44, 44]));
        kv_store.hold(0, RequestId(1), 51);
        kv_store.complete_handoff(RequestId(1), t(4.0));
        assert_eq!(copies(&kv_store, 100), (51, Some(51), [51, 51]));
    }

    #[test]
    fn a_read_in_flight_at_the_landing_does_not_overwrite_the_landed_round() {
        // Round 1 starts reading the 40-token prompt from SSD (HBM and DRAM
        // dropped it); round 0's write-back lands while the read is in
        // flight. The read only lands in HBM for round 1, which takes it:
        // DRAM keeps the landed 44 tokens for the session's later rounds.
        let mut kv_store = store_with(
            100,
            [
                (1_000, TierWrites::EvictionsExclusive),
                (1_000, TierWrites::EveryContext),
            ],
            None,
        );
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        kv_store.prefix_caches[0].shrink_to(0);
        kv_store
            .tiers
            .as_mut()
            .unwrap()
            .chain_mut(0)
            .invalidate_older(7, 1_000);
        keep_the_prompt_in_ssd_only(&mut kv_store);
        let read = kv_store
            .plan_tier_read(0, RequestId(1), 6, 1, session(7, 45), t(2.99))
            .expect("SSD holds the prompt");
        assert_eq!((read.tier, read.hit_tokens), (1, 40));
        // 40 tokens at 1000 per ms: it lands at 3.03 ms.
        kv_store.start_tier_read(0, RequestId(1), session(7, 45), read, t(2.99));
        land(&mut kv_store, 0, round, 44, true);
        let landed = kv_store.next_tier_landing().expect("the read is in flight");
        assert!(landed > t(3.0), "{landed:?}");
        kv_store.take_landed_reads(landed);
        kv_store.restore_landed_read(0, RequestId(1), landed);
        // HBM holds the read prompt for round 1; DRAM still the landed round.
        assert_eq!(kv_store.prefix_caches[0].peek(7, 45), 40);
        assert_eq!(
            kv_store
                .tiers
                .as_ref()
                .unwrap()
                .chain(0)
                .lookup(7, 45)
                .map(|hit| (hit.tier, hit.tokens)),
            Some((0, 44))
        );
    }

    /// Put session 7's 40-token prompt back in SSD alone, as a write-through
    /// of a finished round.
    fn keep_the_prompt_in_ssd_only(kv_store: &mut KvCacheStore) {
        kv_store.tiers.as_mut().unwrap().chain_mut(0).store_round(
            7,
            RoundContext {
                positions: kv_store.accounting.resume_positions(40, 40),
                prompt_end: 40,
                shared: 0,
            },
        );
    }

    /// A late-binding stage of three ranks: 100 HBM tokens, exclusive victim
    /// DRAM of `dram` and victim SSD of `ssd` tokens each, one tier space.
    fn stage(dram: u64, ssd: u64) -> KvCacheStore {
        let tiers = [
            (dram, TierWrites::EvictionsExclusive),
            (ssd, TierWrites::Evictions),
        ];
        let mut kv_store = ranks_with_tiers(3, 100, tiers, None);
        kv_store.share_tier_space();
        kv_store
    }

    /// Hand off session 7's 40-token round 0 on rank 0, its prompt retained
    /// there by the pull, and start its 44-token write-back, landing at 3 ms.
    fn round_0_in_flight(kv_store: &mut KvCacheStore) {
        let round = hand_off(kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        kv_store.start_writeback(0, RequestId(0), round, 44);
    }

    fn land_round_0(kv_store: &mut KvCacheStore) {
        kv_store.restore_writeback(RequestId(0), true, t(3.0));
    }

    /// Session 7's tokens on each rank: `[HBM, DRAM, SSD]`.
    fn session_7(kv_store: &KvCacheStore) -> Vec<[u64; 3]> {
        (0..3)
            .map(|rank| {
                let mut held = [kv_store.prefix_caches[rank].entry_tokens(7), 0, 0];
                for (tier, context) in kv_store
                    .tiers
                    .as_ref()
                    .unwrap()
                    .chain(rank as PartitionId)
                    .copy_session(7)
                {
                    held[tier + 1] = context.positions.end();
                }
                held
            })
            .collect()
    }

    const NOWHERE: [u64; 3] = [0; 3];

    #[test]
    fn a_writeback_lands_on_the_rank_running_the_sessions_next_round() {
        let mut kv_store = stage(1_000, 1_000);
        round_0_in_flight(&mut kv_store);
        // Round 1 is bound to rank 1 and takes the prompt there.
        kv_store.migrate_session(RequestId(1), session(7, 45), 1, t(2.0));
        prefill_on(&mut kv_store, 1, 1, 7, 45, 6);
        assert_eq!(session_7(&kv_store), [NOWHERE; 3]);
        land_round_0(&mut kv_store);
        assert_eq!(session_7(&kv_store), [NOWHERE, [0, 44, 0], NOWHERE]);
        // Round 1's own context then supersedes it on that rank.
        kv_store.hold(1, RequestId(1), 51);
        kv_store.complete_handoff(RequestId(1), t(4.0));
        let held = session_7(&kv_store);
        assert_eq!([held[0], held[2]], [NOWHERE; 2]);
        assert_eq!(held[1][0], 51);
    }

    #[test]
    fn a_writeback_lands_on_the_rank_reading_for_the_sessions_next_round() {
        let mut kv_store = stage(1_000, 1_000);
        round_0_in_flight(&mut kv_store);
        // The prompt left rank 0's HBM for its DRAM; round 1 reads it on 2.
        let evicted = kv_store.prefix_caches[0].shrink_to(0);
        assert_eq!(evicted.len(), 1);
        for context in evicted {
            kv_store
                .tiers
                .as_mut()
                .unwrap()
                .chain_mut(0)
                .take_hbm_eviction(context.removed.unwrap());
        }
        let round_1 = session(7, 45);
        kv_store.migrate_session(RequestId(1), round_1, 2, t(2.99));
        let read = kv_store
            .plan_tier_read(2, RequestId(1), 6, 1, round_1, t(2.99))
            .expect("DRAM holds the prompt");
        kv_store.start_tier_read(2, RequestId(1), round_1, read, t(2.99));
        // The exclusive read took DRAM's entry: no copy says where it is.
        assert_eq!(session_7(&kv_store), [NOWHERE; 3]);
        land_round_0(&mut kv_store);
        assert_eq!(session_7(&kv_store), [NOWHERE, NOWHERE, [0, 44, 0]]);
    }

    #[test]
    fn a_writeback_follows_a_moved_session_that_was_evicted() {
        // Moved to rank 1, then evicted from its HBM to its DRAM: still there.
        let mut kv_store = stage(1_000, 1_000);
        round_0_in_flight(&mut kv_store);
        kv_store.migrate_session(RequestId(1), session(7, 45), 1, t(2.0));
        let evicted = kv_store.prefix_caches[1].shrink_to(0);
        for context in evicted {
            kv_store
                .tiers
                .as_mut()
                .unwrap()
                .chain_mut(1)
                .take_hbm_eviction(context.removed.unwrap());
        }
        assert_eq!(session_7(&kv_store), [NOWHERE, [0, 40, 0], NOWHERE]);
        land_round_0(&mut kv_store);
        assert_eq!(session_7(&kv_store), [NOWHERE, [0, 44, 0], NOWHERE]);
        // Evicted from every tier: no rank has it, so it lands where the
        // round was handed off.
        let mut kv_store = stage(1_000, 1_000);
        round_0_in_flight(&mut kv_store);
        kv_store.migrate_session(RequestId(1), session(7, 45), 1, t(2.0));
        kv_store.prefix_caches[1].shrink_to(0);
        assert_eq!(session_7(&kv_store), [NOWHERE; 3]);
        land_round_0(&mut kv_store);
        assert_eq!(session_7(&kv_store), [[0, 44, 0], NOWHERE, NOWHERE]);
    }

    #[test]
    fn a_landing_leaves_no_copy_on_a_second_rank() {
        let copy = |kv_store: &mut KvCacheStore, rank: usize, tokens: u64| {
            let positions = kv_store.accounting.resume_positions(tokens, tokens);
            let round = RoundContext {
                positions,
                prompt_end: tokens,
                shared: 0,
            };
            kv_store
                .tiers
                .as_mut()
                .unwrap()
                .chain_mut(rank as PartitionId)
                .land_round(7, round, &[]);
        };
        // Older copies a sibling's tiers took from the shared space, whichever
        // rank has the session.
        for live in [false, true] {
            let mut kv_store = stage(1_000, 1_000);
            round_0_in_flight(&mut kv_store);
            copy(&mut kv_store, 2, 30);
            if live {
                prefill_on(&mut kv_store, 1, 1, 7, 45, 6);
            }
            land_round_0(&mut kv_store);
            let mut expected = [NOWHERE; 3];
            expected[usize::from(live)] = [0, 44, 0];
            assert_eq!(session_7(&kv_store), expected, "live {live}");
        }
        // No tier can hold the round: the older copy stays, on one rank.
        let mut kv_store = stage(30, 30);
        round_0_in_flight(&mut kv_store);
        land_round_0(&mut kv_store);
        assert_eq!(session_7(&kv_store), [[40, 0, 0], NOWHERE, NOWHERE]);
    }

    #[test]
    fn without_late_binding_a_writeback_lands_where_its_round_was_held() {
        let tiers = [
            (1_000, TierWrites::EvictionsExclusive),
            (1_000, TierWrites::Evictions),
        ];
        let mut kv_store = ranks_with_tiers(3, 100, tiers, None);
        round_0_in_flight(&mut kv_store);
        prefill_on(&mut kv_store, 1, 1, 7, 45, 6);
        land_round_0(&mut kv_store);
        assert_eq!(session_7(&kv_store), [[0, 44, 0], NOWHERE, NOWHERE]);
    }
}
