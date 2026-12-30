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
//! ([`RetainedKv::invalidate_older_copies`]: HBM's retained prefix, such as
//! the prompt the hand-off retained, and each tier's entry). If no tier can
//! hold it, the older copies stay: they are still prefixes of the session's
//! context. A stale round (a later round of the session has already been
//! handed off) writes nothing.
//!
//! It lands on the partition that held the round, or, when late binding may
//! have moved the session since (`KvCacheStore`), on the one that has
//! the session now ([`RetainedKv::session_rank`]), and then supersedes the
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

use common::{RequestId, Time};
use crate::log::{PrefixCacheEventKind, PrefixCacheEvictionReason};
use crate::worker::kv::shared::prefix_tiers::PrefixTiers;
use crate::worker::kv::shared::state_retention::{normalize, RoundState};
use crate::worker::kv::shared::tier_chain::RoundContext;
use crate::worker::kv::HandBack;
use crate::worker::shared::advance_scope::PartitionId;

use super::RetainedKv;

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

impl RetainedKv {
    /// The partition that has `session_id`, whose round `held_by` handed off:
    /// `held_by` itself, unless late binding moves sessions between the
    /// partitions; then the one reading for, admitting or running the
    /// session's next request (`admitted`: its latest admitted request and
    /// where it is), else the one with its longest copy (the lower on a tie), else, with no copy left, `held_by`.
    fn session_rank(
        &self,
        session_id: u32,
        held_by: PartitionId,
        admitted: Option<(RequestId, PartitionId)>,
    ) -> PartitionId {
        let Some(tiers) = self.tiers.as_ref().filter(|tiers| tiers.shares_space()) else {
            return held_by;
        };
        let reading = tiers.reads().latest_for(session_id);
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
    pub(in crate::worker::kv) fn session_resident_tokens(
        &self,
        partition: PartitionId,
        session_id: u32,
        limit: u64,
        admitted: Option<(RequestId, PartitionId)>,
    ) -> u64 {
        let rank = self.session_rank(session_id, partition, admitted);
        self.resident_tokens_on(rank, session_id, limit)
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
    pub(in crate::worker::kv) fn start_writeback(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: HandBack,
        tokens: u64,
    ) {
        let writeback = InboundWriteback {
            partition,
            round,
            tokens,
        };
        let previous = self.writebacks.insert(request, writeback);
        debug_assert!(previous.is_none(), "one write-back per round");
    }

    /// The landed write-back of `request`.
    pub(in crate::worker::kv) fn take_writeback(&mut self, request: RequestId) -> InboundWriteback {
        self.writebacks
            .remove(&request)
            .expect("a landed write-back has a record")
    }

    /// Put a landed write-back in place, on the partition that held it or
    /// where late binding has moved the session since. It becomes the DRAM tier's entry for the session (DRAM making
    /// room by evicting down the tier chain) and, once a tier keeps it,
    /// supersedes every shorter copy of the session (HBM's retained prefix
    /// and each tier's entry).
    pub(in crate::worker::kv) fn restore_writeback(
        &mut self,
        request: RequestId,
        writeback: InboundWriteback,
        admitted: Option<(RequestId, PartitionId)>,
        now: Time,
    ) {
        let HandBack {
            session_id,
            prompt_end,
            shared,
            ..
        } = writeback.round;
        let partition = self.session_rank(session_id, writeback.partition, admitted);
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
    fn invalidate_older_copies(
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
