//! A PD prefill's side of a decode write-back (`writeback_target:
//! sticky-prefill`): the session's whole round coming back from the decode
//! rank into this store's HBM or, with `writeback_landing: dram`, its DRAM
//! tier.
//!
//! The write-back is the inbound sibling of a host-tier read
//! (`shared/tier_reads.rs`, [`InboundWritebacks`]). It starts when HBM's
//! loading area has room for it, or is empty (staged, as a staged read), or
//! when its hold fits (unstaged); it then takes its share of the area and
//! holds its footprint in HBM, evicting retained prefixes through the victim
//! chain as a read's hold does. When it lands, its hold ends and, if it is
//! still the session's latest round, its context supersedes every older copy
//! of the session ([`KvCacheStore::invalidate`]: HBM's retained prefix, such
//! as the prompt the hand-off retained, and each host tier's entry) and
//! becomes the session's retained prefix, with the decode's end state as a
//! hand-back state, written through to the tiers as the finished round. So
//! one current copy of the session's context exists.
//!
//! Landing in DRAM (`writeback_landing: dram`,
//! [`KvCacheStore::start_dram_writeback`]) it holds nothing in HBM: at the
//! landing a current round becomes the DRAM tier's entry for the session
//! (`TierChain::land_round`, DRAM evicting down the chain; a round larger
//! than DRAM goes behind it, to a victim SSD), keeping the earlier round-end
//! states HBM's copy holds within what it shares, and then supersedes every
//! shorter copy ([`KvCacheStore::invalidate_older_copies`]). If no tier can
//! hold it, the older copies stay.
//!
//! Its context is the prompt plus every output but the last, whose KV the
//! next round computes, as an external decode's hand-back
//! (`PrefixKv::hand_back_context`).

use crate::common::{RequestId, Time};
use crate::log::{PrefixCacheEventKind, PrefixCacheEvictionReason, PrefixCacheRetentionReason};
use crate::worker::kv::shared::state_retention::{normalize, RoundState, StateTag};
use crate::worker::kv::shared::tier_chain::{LoadingQueue, RoundContext, StagedCharge};
use crate::worker::kv::shared::tier_reads::{InboundWriteback, WritebackInto};
use crate::worker::kv::{HandBack, WritebackRoom};
use crate::worker::shared::advance_scope::PartitionId;

use super::{slot_of, FinishedRound, KvCacheStore, KvFootprint, ReservationBasis};

impl KvCacheStore {
    pub(crate) fn writeback_round(&self, request: RequestId) -> Option<HandBack> {
        let resolved = self.ledger.prefill_context(request)?;
        Some(HandBack {
            request,
            session_id: resolved.session_id()?,
            prompt_end: u64::from(resolved.post_prefill_context_tokens()),
            shared: u64::from(resolved.own_prefix_tokens()),
        })
    }

    /// See `HandoffKv::committed_kv_units`: residents, reservations and
    /// every hold but a write-back's.
    pub(crate) fn committed_kv_units(&self, partition: PartitionId) -> u64 {
        let held = self
            .ledger
            .partition_held_where(partition, |request| !self.writebacks.contains(request));
        self.partitions[partition as usize].resident_units()
            + self.ledger.partition_promised(partition)
            + held
    }

    /// A PD prefill's bound on its pending KV (`pd_max_pending_kv_fraction`):
    /// `fraction` of the partition's capacity or, by default, the capacity
    /// less HBM's loading area, which then stays free for write-backs and
    /// staged reads (`admission/pd_handoff.rs`).
    pub(crate) fn pending_kv_limit(&self, partition: PartitionId, fraction: Option<f64>) -> u64 {
        let capacity = self.partitions[partition as usize].capacity_units();
        match fraction {
            Some(fraction) => (capacity as f64 * fraction) as u64,
            None => capacity - self.ledger.loading_area(partition),
        }
    }

    pub(crate) fn has_writeback_room(&self, partition: PartitionId, tokens: u64) -> WritebackRoom {
        let room = match self.writeback_staged_charge(partition, tokens) {
            Some(staged) => self.tier_chains[slot_of(self.group_cache, partition)]
                .area_fits(LoadingQueue::Hbm, staged),
            None => {
                let hold = self.writeback_hold(tokens);
                if hold.reserved_units() > self.partitions[partition as usize].capacity_units() {
                    return WritebackRoom::Never;
                }
                self.fits(partition, &hold)
            }
        };
        if room {
            WritebackRoom::Start
        } else {
            WritebackRoom::Wait
        }
    }

    /// See `HandoffKv::session_resident_tokens`.
    pub(crate) fn session_resident_tokens(
        &self,
        partition: PartitionId,
        session_id: u32,
        limit: u64,
    ) -> u64 {
        let slot = slot_of(self.group_cache, partition);
        let hbm = self.prefix_caches[slot].entry_tokens(session_id);
        let tier = self
            .tier_chains
            .get(slot)
            .and_then(|chain| chain.lookup(session_id, limit))
            .map_or(0, |hit| hit.tokens);
        hbm.max(tier).min(limit)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_writeback(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: HandBack,
        tokens: u64,
        ready: Time,
        now: Time,
    ) {
        let hold_units = self.writeback_hold(tokens).reserved_units();
        let staged = self.writeback_staged_charge(partition, tokens);
        if let Some(staged) = staged {
            self.tier_chains[slot_of(self.group_cache, partition)]
                .take_area(LoadingQueue::Hbm, staged);
        }
        let evicted = self.hold_for_read(request, partition, hold_units, tokens, now);
        if let Some(chain) = self
            .tier_chains
            .get_mut(slot_of(self.group_cache, partition))
        {
            for context in evicted {
                chain.take_hbm_eviction(context, now);
            }
        }
        self.log_tier_events(partition, request, now);
        self.writebacks.start(
            request,
            ready,
            InboundWriteback {
                partition,
                round,
                tokens,
                into: WritebackInto::Hbm { staged },
            },
        );
    }

    /// See `HandoffKv::start_dram_writeback`.
    pub(crate) fn start_dram_writeback(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: HandBack,
        tokens: u64,
        ready: Time,
    ) {
        self.writebacks.start(
            request,
            ready,
            InboundWriteback {
                partition,
                round,
                tokens,
                into: WritebackInto::Dram,
            },
        );
    }

    /// See `HandoffKv::start_pool_writeback`. The round's context, its
    /// prompt plus every output but the last, resumes where a hand-back's
    /// does; the pool computes its round-end states from the session's entry
    /// there.
    pub(crate) fn start_pool_writeback(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: HandBack,
        tokens: u64,
        writer_gid: u16,
        now: Time,
    ) -> Option<Time> {
        let HandBack {
            session_id,
            prompt_end,
            shared,
            ..
        } = round;
        let context = RoundContext {
            positions: self.accounting.resume_positions(prompt_end, tokens),
            prompt_end,
            shared,
        };
        let ready = self.tier_chains[slot_of(self.group_cache, partition)]
            .put_round(session_id, context, writer_gid, now);
        self.log_tier_events(partition, request, now);
        let ready = ready?;
        if let Some(reads) = self.tier_reads.as_mut() {
            reads.note_stored(
                slot_of(self.group_cache, partition) as PartitionId,
                session_id,
                tokens,
            );
        }
        self.writebacks.start(
            request,
            ready,
            InboundWriteback {
                partition,
                round,
                tokens,
                into: WritebackInto::Pool,
            },
        );
        Some(ready)
    }

    /// See `HandoffKv::invalidate_older_copies`.
    pub(crate) fn invalidate_older_copies(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        session_id: u32,
        tokens: u64,
        now: Time,
    ) {
        if self.prefix_caches[slot_of(self.group_cache, partition)].entry_tokens(session_id)
            < tokens
        {
            if let Some(mutation) =
                self.prefix_caches[slot_of(self.group_cache, partition)].invalidate(session_id)
            {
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
        if let Some(chain) = self
            .tier_chains
            .get_mut(slot_of(self.group_cache, partition))
        {
            chain.invalidate_older(session_id, tokens);
            self.log_tier_events(partition, request, now);
        }
    }

    /// The session's round-end states at positions in `1..=limit` that HBM's
    /// retained copy and the host tiers' copies keep, ascending, one per
    /// position.
    fn lineage_within(
        &self,
        partition: PartitionId,
        session_id: u32,
        limit: u64,
    ) -> Vec<RoundState> {
        let slot = slot_of(self.group_cache, partition);
        let mut lineage = self.prefix_caches[slot].states_within(session_id, limit);
        if let Some(chain) = self.tier_chains.get(slot) {
            lineage.extend(chain.states_within(session_id, limit));
        }
        normalize(&mut lineage);
        lineage
    }

    pub(crate) fn restore_writeback(&mut self, request: RequestId, current: bool, now: Time) {
        let writeback = self.writebacks.take(request);
        let partition = writeback.partition;
        match writeback.into {
            WritebackInto::Pool => {
                // The round is in the pool already; it supersedes the shorter
                // copies of its session, unless a later round has left since.
                if current {
                    // What the pool entry holds (block-floored without a
                    // resumable state), as `land_in_dram` supersedes.
                    let session_id = writeback.round.session_id;
                    let stored = self
                        .accounting
                        .resume_positions(writeback.round.prompt_end, writeback.tokens)
                        .end();
                    self.invalidate_older_copies(partition, request, session_id, stored, now);
                }
                return;
            }
            WritebackInto::Dram => {
                if current {
                    self.land_in_dram(partition, request, writeback.round, writeback.tokens, now);
                }
                return;
            }
            WritebackInto::Hbm { staged } => {
                self.ledger.take_held(request);
                if let Some(staged) = staged {
                    self.tier_chains[slot_of(self.group_cache, partition)]
                        .release_area(LoadingQueue::Hbm, staged);
                }
            }
        }
        if !current {
            return;
        }
        let HandBack {
            session_id,
            prompt_end,
            shared,
            ..
        } = writeback.round;
        let tokens = writeback.tokens;
        // The states of the session's older copies up to the prompt's end (the
        // prompt the pull retained, or an earlier round's prefix of it) are
        // this context's lineage, as a hand-back keeps them. The pull's copy
        // may have left HBM for a host tier while the decode ran: its states
        // still belong to the lineage (the write-back reuses that prefix, as
        // the engine keeps a tier entry the round resumed from).
        let limit = prompt_end.min(tokens.saturating_sub(1));
        let lineage = self.lineage_within(partition, session_id, limit);
        let end = StateTag::handed_back(lineage.iter().copied().max());
        self.invalidate(partition, request, session_id, now);
        let positions = self.accounting.resume_positions(prompt_end, tokens);
        let physical_limit = self.prefix_cache_physical_limit(partition);
        let insert_result = self.prefix_caches[slot_of(self.group_cache, partition)].restore(
            session_id,
            positions,
            end,
            lineage,
            physical_limit,
        );
        self.record_retention(
            request,
            partition,
            session_id,
            tokens,
            insert_result,
            now,
            PrefixCacheRetentionReason::Writeback,
        );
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

    /// A current DRAM write-back landed: write the round into the DRAM tier
    /// (`TierChain::land_round`: DRAM evicts down the chain, a round larger
    /// than DRAM goes behind it), keeping the earlier round-end states the
    /// session's HBM copy holds within what the round shares; then, if a
    /// tier kept the whole round, it supersedes every shorter copy of the
    /// session (HBM's retained prefix, each tier's). If none could, the
    /// older copies stay: they are still prefixes of the session's context.
    fn land_in_dram(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: HandBack,
        tokens: u64,
        now: Time,
    ) {
        let HandBack {
            session_id,
            prompt_end,
            shared,
            ..
        } = round;
        let slot = slot_of(self.group_cache, partition);
        let lineage = self.lineage_within(partition, session_id, shared);
        let context = RoundContext {
            positions: self.accounting.resume_positions(prompt_end, tokens),
            prompt_end,
            shared,
        };
        let Some(chain) = self.tier_chains.get_mut(slot) else {
            return;
        };
        // The entry keeps the round's resume positions: a cache without a
        // resumable state stops at the last whole block, so the landed entry
        // can be shorter than `tokens`. Supersede by what it holds, or the
        // landing would invalidate itself.
        let stored = context.positions.end();
        let kept = chain.land_round(session_id, context, &lineage, now);
        self.log_tier_events(partition, request, now);
        if !kept {
            return;
        }
        if let Some(reads) = self.tier_reads.as_mut() {
            reads.note_stored(slot as PartitionId, session_id, stored);
        }
        self.invalidate_older_copies(partition, request, session_id, stored, now);
    }

    /// Drop every copy of the session's context `partition` keeps: HBM's
    /// retained prefix and each host tier's entry, nothing passed down. Each
    /// removal is an `evict`/`invalidated` row on behalf of `request`.
    pub(crate) fn invalidate(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        session_id: u32,
        now: Time,
    ) {
        if let Some(mutation) =
            self.prefix_caches[slot_of(self.group_cache, partition)].invalidate(session_id)
        {
            self.journal_mutation(
                request,
                partition,
                now,
                mutation,
                PrefixCacheEventKind::Evict(PrefixCacheEvictionReason::Invalidated),
                0,
            );
        }
        if let Some(chain) = self
            .tier_chains
            .get_mut(slot_of(self.group_cache, partition))
        {
            chain.invalidate(session_id);
            self.log_tier_events(partition, request, now);
        }
    }

    /// What a write-back of `tokens` context tokens holds in HBM until it is
    /// put back: the context and its end state, no outputs.
    fn writeback_hold(&self, tokens: u64) -> KvFootprint {
        KvFootprint {
            reserved_units: self.accounting.footprint(tokens, 0),
            context_tokens: 0,
            basis: ReservationBasis::FullFootprint,
        }
    }

    /// Staged loading: a write-back's share of HBM's loading area, the
    /// context and its end state as they land; `None` unstaged.
    fn writeback_staged_charge(&self, partition: PartitionId, tokens: u64) -> Option<StagedCharge> {
        self.tier_chains
            .get(partition as usize)?
            .staged_charge(0, tokens, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::SessionInput;
    use crate::worker::kv::shared::balanced_retention::RetainedScale;
    use crate::worker::kv::shared::kv_accounting::KvAccounting;
    use crate::worker::kv::shared::prefix_cache::PrefixCacheBudget;
    use crate::worker::kv::shared::tier_chain::{TierStateOptions, TierWrites};
    use crate::worker::kv::{
        ChunkedPrefillKv, HandoffKv, PrefixCachePolicy, PrefixKv, TierBytes, TierSpec,
    };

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
        )
    }

    /// The victim chain a DRAM-landing write-back runs with:
    /// `hbm-evictions-exclusive` DRAM of `dram` tokens, `dram-evictions` SSD
    /// of `ssd`.
    fn victim_store(capacity: u64, dram: u64, ssd: u64) -> KvCacheStore {
        store_with(
            capacity,
            [
                (dram, TierWrites::EvictionsExclusive),
                (ssd, TierWrites::Evictions),
            ],
        )
    }

    /// A plain-token store of `capacity` tokens with DRAM and SSD of the
    /// given tokens and writes behind it (1000 B per token).
    fn store_with(capacity: u64, tiers: [(u64, TierWrites); 2]) -> KvCacheStore {
        let [dram, ssd] = tiers;
        let tier = |name, (tokens, writes): (u64, TierWrites)| TierSpec {
            name,
            capacity_gb: tokens as f64 * 1000.0 / 1e9,
            read_gb_per_s: 1.0,
            writes,
        };
        KvCacheStore::new(
            1,
            KvAccounting::tokens_for_test(capacity),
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

    /// [`victim_store`] allocating and resuming in blocks of `block` tokens
    /// (a full-attention cache: no resumable state, entries end on a block).
    fn blocked_victim_store(capacity: u64, dram: u64, ssd: u64, block: u32) -> KvCacheStore {
        let tier = |name, tokens: u64, writes| TierSpec {
            name,
            capacity_gb: tokens as f64 * 1000.0 / 1e9,
            read_gb_per_s: 1.0,
            writes,
        };
        let layout = crate::arch::kv_layout::KvCacheLayout::new()
            .with_part(crate::arch::kv_layout::KvCachePart::per_token("kv", 1, crate::arch::kv_layout::KvPrecision::FP8_E4M3));
        let options = crate::worker::kv::shared::kv_accounting::KvAccountingOptions {
            block_tokens: Some(block),
            ..Default::default()
        };
        let accounting =
            std::sync::Arc::new(KvAccounting::resolve(&layout, options, capacity).unwrap());
        KvCacheStore::new(
            1,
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
            &[
                tier("dram", dram, TierWrites::EvictionsExclusive),
                tier("ssd", ssd, TierWrites::Evictions),
            ],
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

    /// Prefill request `id` of session 7 (`declared` tokens shared, `fresh`
    /// new) and hand it off, as a PD prefill head does; returns its round.
    fn hand_off(kv_store: &mut KvCacheStore, id: u32, declared: u32, fresh: u32) -> HandBack {
        hand_off_in(kv_store, id, 7, declared, fresh)
    }

    /// [`hand_off`] for session `session_id`.
    fn hand_off_in(
        kv_store: &mut KvCacheStore,
        id: u32,
        session_id: u32,
        declared: u32,
        fresh: u32,
    ) -> HandBack {
        let request = RequestId(id);
        let resolved = kv_store.preview_prefill_context(0, fresh, session(session_id, declared));
        let tokens = resolved.post_prefill_context_tokens();
        let footprint = kv_store.footprint(request, tokens, 1);
        kv_store.reserve_chunked_prefill_context(request, 0, resolved, footprint, Time::ZERO);
        kv_store.schedule_prefill_chunk(request, 0, fresh);
        kv_store.complete_prefill_chunk(request);
        kv_store.clear_prefill_admits(0);
        let round = kv_store.writeback_round(request).expect("a session round");
        kv_store.hold(0, request, u64::from(tokens));
        round
    }

    /// Tokens the session's next round, declaring `declared`, finds in HBM
    /// and in the fastest tier copy, and the copies each tier keeps.
    fn copies(kv_store: &KvCacheStore, declared: u64) -> (u32, Option<u64>, [u64; 2]) {
        let chain = &kv_store.tier_chains[0];
        (
            kv_store.prefix_caches[0].peek(7, declared as u32),
            chain.lookup(7, declared).map(|hit| hit.tokens),
            [chain.used_units(0), chain.used_units(1)],
        )
    }

    #[test]
    fn a_landed_writeback_supersedes_the_retained_prompt_everywhere() {
        let mut kv_store = store(100);
        // A 40-token prompt, retained at the pull in HBM, DRAM and SSD.
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        assert_eq!(copies(&kv_store, 45), (40, Some(40), [40, 40]));
        // The decode writes back the prompt and 4 of its 5 outputs.
        assert_eq!(kv_store.has_writeback_room(0, 44), WritebackRoom::Start);
        kv_store.start_writeback(0, RequestId(0), round, 44, t(3.0), t(2.0));
        assert_eq!(kv_store.next_writeback_landing(), Some(t(3.0)));
        assert!(kv_store.take_landed_writebacks(t(2.5)).is_empty());
        assert_eq!(
            kv_store.take_landed_writebacks(t(3.0)),
            vec![(RequestId(0), t(3.0))]
        );
        kv_store.restore_writeback(RequestId(0), true, t(3.0));
        // One copy of the 44 tokens in each place; the hold is gone.
        assert_eq!(copies(&kv_store, 45), (44, Some(44), [44, 44]));
        assert_eq!(kv_store.ledger.take_held(RequestId(0)), None);
        assert_eq!(kv_store.next_writeback_landing(), None);
    }

    #[test]
    fn a_stale_writeback_frees_its_hold_and_keeps_nothing() {
        let mut kv_store = store(100);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        kv_store.start_writeback(0, RequestId(0), round, 44, t(3.0), t(2.0));
        kv_store.take_landed_writebacks(t(3.0));
        kv_store.restore_writeback(RequestId(0), false, t(3.0));
        assert_eq!(copies(&kv_store, 45), (40, Some(40), [40, 40]));
        assert_eq!(kv_store.ledger.take_held(RequestId(0)), None);
    }

    #[test]
    fn invalidate_drops_the_session_from_hbm_and_every_tier() {
        let mut kv_store = store(100);
        hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        kv_store.invalidate(0, RequestId(0), 7, t(2.0));
        assert_eq!(copies(&kv_store, 45), (0, None, [0, 0]));
    }

    #[test]
    fn an_unstaged_writeback_waits_for_its_hold_to_fit_and_never_exceeds_hbm() {
        let mut kv_store = store(100);
        // A held 80-token hand-off leaves 20 tokens: a 44-token write-back
        // waits; one larger than HBM never starts.
        hand_off(&mut kv_store, 0, 0, 80);
        assert_eq!(kv_store.has_writeback_room(0, 44), WritebackRoom::Wait);
        assert_eq!(kv_store.has_writeback_room(0, 101), WritebackRoom::Never);
        kv_store.drop_handoff(RequestId(0), t(1.0));
        assert_eq!(kv_store.has_writeback_room(0, 44), WritebackRoom::Start);
    }

    // ── Landing in DRAM (`writeback_landing: dram`) ─────────────────────────

    /// Land request `id`'s round (`tokens`) in DRAM, started at 2 ms, landed
    /// at 3 ms, as the session's current round or not.
    fn land_in_dram(
        kv_store: &mut KvCacheStore,
        id: u32,
        round: HandBack,
        tokens: u64,
        current: bool,
    ) {
        kv_store.start_dram_writeback(0, RequestId(id), round, tokens, t(3.0));
        assert_eq!(
            kv_store.take_landed_writebacks(t(3.0)),
            vec![(RequestId(id), t(3.0))]
        );
        kv_store.restore_writeback(RequestId(id), current, t(3.0));
    }

    #[test]
    fn a_dram_writeback_starts_with_the_loading_area_full_and_holds_no_hbm() {
        // A 20-token loading area: an HBM write-back of session 8 takes 15 of
        // it, so a 44-token one would wait; the DRAM landing starts anyway.
        let mut kv_store = victim_store(100, 1000, 1000).with_loading_area(0.2);
        let other = hand_off_in(&mut kv_store, 1, 8, 0, 15);
        kv_store.complete_handoff(RequestId(1), t(1.0));
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        kv_store.start_writeback(0, RequestId(1), other, 15, t(9.0), t(2.0));
        assert_eq!(kv_store.has_writeback_room(0, 44), WritebackRoom::Wait);
        let committed = kv_store.committed_kv_units(0);
        kv_store.start_dram_writeback(0, RequestId(0), round, 44, t(3.0));
        assert_eq!(kv_store.held_units(RequestId(0)), 0);
        assert_eq!(kv_store.committed_kv_units(0), committed);
        assert_eq!(kv_store.next_writeback_landing(), Some(t(3.0)));
        assert_eq!(
            kv_store.take_landed_writebacks(t(3.0)),
            vec![(RequestId(0), t(3.0))]
        );
        kv_store.restore_writeback(RequestId(0), true, t(3.0));
        // The round is DRAM's entry; the retained 40-token prompt is gone.
        assert_eq!(copies(&kv_store, 45), (0, Some(44), [44, 0]));
        assert_eq!(
            kv_store.tier_chains[0].lookup(7, 45).map(|hit| hit.tier),
            Some(0)
        );
    }

    #[test]
    fn a_block_floored_dram_landing_does_not_supersede_itself() {
        // 16-token blocks: the 44-token round is kept to 32 tokens (the last
        // whole block). It must stay DRAM's entry for the next round to read.
        let mut kv_store = blocked_victim_store(1_024, 1_000, 1_000, 16);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        land_in_dram(&mut kv_store, 0, round, 44, true);
        assert_eq!(
            kv_store.tier_chains[0]
                .lookup(7, 45)
                .map(|hit| (hit.tier, hit.tokens)),
            Some((0, 32))
        );
    }

    #[test]
    fn the_resident_tokens_are_the_longest_copy_in_hbm_or_a_tier() {
        let mut kv_store = victim_store(200, 100, 1000);
        // Nothing of session 7 yet.
        assert_eq!(kv_store.session_resident_tokens(0, 7, 1_000), 0);
        // The pull retains the 40-token prompt in HBM.
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        assert_eq!(kv_store.session_resident_tokens(0, 7, 1_000), 40);
        assert_eq!(kv_store.session_resident_tokens(0, 7, 30), 30);
        // A 44-token round landed in DRAM supersedes it.
        land_in_dram(&mut kv_store, 0, round, 44, true);
        assert_eq!(kv_store.session_resident_tokens(0, 7, 1_000), 44);
        assert_eq!(kv_store.session_resident_tokens(0, 8, 1_000), 0);
    }

    #[test]
    fn a_dram_landing_evicts_least_recent_entries_to_ssd_exactly() {
        // 100 DRAM tokens: session 8's 60-token round lands first; session
        // 7's 50 then push it to SSD whole.
        let mut kv_store = victim_store(200, 100, 1000);
        let first = hand_off_in(&mut kv_store, 1, 8, 0, 55);
        kv_store.drop_handoff(RequestId(1), t(1.0));
        let second = hand_off(&mut kv_store, 0, 0, 45);
        kv_store.drop_handoff(RequestId(0), t(1.0));
        land_in_dram(&mut kv_store, 1, first, 60, true);
        let chain = &kv_store.tier_chains[0];
        assert_eq!([chain.used_units(0), chain.used_units(1)], [60, 0]);
        land_in_dram(&mut kv_store, 0, second, 50, true);
        let chain = &kv_store.tier_chains[0];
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
    fn a_stale_dram_writeback_writes_nothing() {
        let mut kv_store = victim_store(100, 1000, 1000);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        land_in_dram(&mut kv_store, 0, round, 44, false);
        assert_eq!(copies(&kv_store, 45), (40, None, [0, 0]));
        assert_eq!(kv_store.next_writeback_landing(), None);
    }

    #[test]
    fn a_round_larger_than_dram_lands_in_ssd_or_nowhere() {
        // 30 DRAM tokens: the 44-token round goes behind DRAM to SSD and
        // supersedes the retained prompt.
        let mut kv_store = victim_store(100, 30, 1000);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        land_in_dram(&mut kv_store, 0, round, 44, true);
        assert_eq!(copies(&kv_store, 45), (0, Some(44), [0, 44]));
        // With SSD too small as well nothing keeps it: the retained prompt
        // stays, still a prefix of the session's context.
        let mut kv_store = victim_store(100, 30, 30);
        let round = hand_off(&mut kv_store, 0, 0, 40);
        kv_store.complete_handoff(RequestId(0), t(1.0));
        land_in_dram(&mut kv_store, 0, round, 44, true);
        assert_eq!(copies(&kv_store, 45), (40, None, [0, 0]));
    }
}
