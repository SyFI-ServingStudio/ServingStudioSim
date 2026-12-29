//! The host DRAM/SSD tiers behind every partition's HBM prefix cache.
//!
//! Each partition has its own [`TierChain`]; the reads in flight and what
//! admissions found are tracked over all of them ([`TierReads`]). Under late
//! binding the partitions share the tiers' space ([`StageTierSpace`]).
//!
//! This type knows nothing of HBM. The store asks where a context is
//! ([`Self::find`]), holds HBM room for a read and starts it
//! ([`Self::start_read`]), and takes it back once landed
//! ([`Self::finish_read`]).

use common::{RequestId, SessionInput, Time};
use crate::worker::shared::advance_scope::PartitionId;

use super::kv_accounting::KvAccounting;
use super::loading_area::{LoadingQueue, StagedCharge};
use super::prefix_cache_journal::PrefixCacheJournal;
use super::state_retention::StateRetention;
use super::tier_chain::{
    RoundContext, StageTierSpace, TierBytes, TierChain, TierHit, TierSpec, TierStateOptions,
};
use super::tier_reads::{ReadPhase, ReadRecord, SharedTiersReports, TierReads, TiersReport};

/// Where a session request's prefix is in a partition's tiers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TierFind {
    pub(crate) hit: TierHit,
    /// A context from before the run, not yet in the tier
    /// ([`PrefixTiers::set_warm_start`]).
    pub(crate) pre_run: bool,
    /// The session whose entry it is: the request's own, or a cross-stream
    /// prefix's source.
    pub(crate) session_id: u32,
}

/// A read about to start.
pub(crate) struct NewRead {
    pub(crate) partition: PartitionId,
    /// The session of the request that reads.
    pub(crate) reader: u32,
    pub(crate) find: TierFind,
    /// Context tokens HBM already holds of the hit.
    pub(crate) resident_tokens: u64,
    pub(crate) hold_units: u64,
    pub(crate) staged: Option<StagedCharge>,
}

/// A read waiting in DRAM's loading area whose hop on to HBM fits.
pub(crate) struct ReadyHop {
    pub(crate) request: RequestId,
    pub(crate) hit_tokens: u64,
    pub(crate) hold_units: u64,
    session_id: u32,
    staged: StagedCharge,
}

pub(crate) struct PrefixTiers {
    chains: Vec<TierChain>,
    /// Late binding: the chains' space as one ([`Self::share_space`]).
    stage: Option<StageTierSpace>,
    reads: TierReads,
    warm_start: bool,
    /// Where the end-of-run report goes when the store is dropped.
    reports: Option<SharedTiersReports>,
}

impl PrefixTiers {
    /// `specs`'s tiers, fastest first, for each of `num_partitions`
    /// partitions; `added_per_round` as [`TierChain::new`] takes it.
    pub(crate) fn new(
        num_partitions: usize,
        specs: &[TierSpec],
        bytes: TierBytes,
        retention: StateRetention,
        added_per_round: u32,
        options: TierStateOptions,
        record_events: bool,
    ) -> Self {
        let chain = || {
            let mut chain = TierChain::new(specs, bytes, retention, added_per_round, options);
            if record_events {
                chain.record_events();
            }
            chain
        };
        Self {
            chains: (0..num_partitions).map(|_| chain()).collect(),
            stage: None,
            reads: TierReads::new(num_partitions, specs.len()),
            warm_start: false,
            reports: None,
        }
    }

    /// Treat a declared prefix longer than anything the run stored for the
    /// session, by more than one token, as a conversation that began before
    /// the run: its context is in the slowest tier, as a long-lived session's
    /// would be in steady state. (A stored context lacks its last output
    /// token, whose KV the next request computes, so that request may declare
    /// one token more.)
    pub(crate) fn set_warm_start(&mut self) {
        self.warm_start = true;
    }

    pub(crate) fn set_reports(&mut self, reports: SharedTiersReports) {
        self.reports = Some(reports);
    }

    /// Late binding: the partitions (a pipeline stage's attention-DP ranks)
    /// share their tiers' space. Call before anything is stored.
    pub(crate) fn share_space(&mut self) {
        self.stage = Some(StageTierSpace::share(&mut self.chains));
    }

    /// Whether a session may have copies on any partition, not only its own.
    pub(crate) fn shares_space(&self) -> bool {
        self.stage.is_some()
    }

    pub(crate) fn chain(&self, partition: PartitionId) -> &TierChain {
        &self.chains[usize::from(partition)]
    }

    pub(crate) fn chain_mut(&mut self, partition: PartitionId) -> &mut TierChain {
        &mut self.chains[usize::from(partition)]
    }

    pub(crate) fn reads(&self) -> &TierReads {
        &self.reads
    }

    pub(crate) fn reads_mut(&mut self) -> &mut TierReads {
        &mut self.reads
    }

    /// Where a read of `session_input`'s declared prefix on `partition` would
    /// come from: its own session's context, or a cross-stream prefix's
    /// source's (never a pre-run context there) when that resumes more.
    pub(crate) fn find(
        &self,
        partition: PartitionId,
        session_input: SessionInput,
        accounting: &KvAccounting,
    ) -> Option<TierFind> {
        let session_id = session_input.session_id()?;
        let own = self.find_own(
            partition,
            session_id,
            u64::from(session_input.own_prefix_tokens()),
            accounting,
        );
        let shared = session_input.prefix_source().and_then(|source| {
            let declared = u64::from(session_input.declared_prefix_tokens());
            Some(TierFind {
                hit: self.chain(partition).lookup(source, declared)?,
                pre_run: false,
                session_id: source,
            })
        });
        match (own, shared) {
            (Some(own), Some(shared)) if shared.hit.tokens > own.hit.tokens => Some(shared),
            (own, shared) => own.or(shared),
        }
    }

    /// [`Self::find`] of `declared` tokens in the session's own context.
    pub(crate) fn find_own(
        &self,
        partition: PartitionId,
        session_id: u32,
        declared: u64,
        accounting: &KvAccounting,
    ) -> Option<TierFind> {
        let chain = self.chain(partition);
        let pre_run = self.warm_start && declared > self.reads.stored(partition, session_id) + 1;
        let hit = if pre_run {
            let tokens = accounting.resume_positions(declared, declared).end();
            (tokens > 0).then_some(TierHit {
                tier: chain.len() - 1,
                tokens,
            })
        } else {
            chain.lookup(session_id, declared)
        }?;
        Some(TierFind {
            hit,
            pre_run,
            session_id,
        })
    }

    /// Start `read` for `request`. The caller has taken its loading-area
    /// share ([`TierChain::loading`]) and its hold on HBM.
    pub(crate) fn start_read(
        &mut self,
        request: RequestId,
        read: NewRead,
        accounting: &KvAccounting,
        now: Time,
    ) {
        let NewRead {
            partition,
            reader,
            find,
            resident_tokens,
            hold_units,
            staged,
        } = read;
        let hit = find.hit;
        let chain = &mut self.chains[usize::from(partition)];
        if find.pre_run {
            chain.seed(reader, accounting.resume_positions(hit.tokens, hit.tokens));
            self.reads.note_stored(partition, reader, hit.tokens);
            self.reads.note_warm_start(partition, hit.tokens);
        }
        // A cross-stream prefix copies its source's context (the source's
        // tier entry stays whole), which lands in HBM as the source session's
        // entry, for the request's admission to read in place.
        let started = if find.session_id == reader {
            chain.read(reader, hit, resident_tokens, now)
        } else {
            chain.read_shared(find.session_id, hit, resident_tokens, now)
        };
        let into_dram = staged.is_some_and(|staged| staged.queue == LoadingQueue::Dram);
        self.reads.start(
            request,
            ReadRecord {
                partition,
                reader,
                session_id: find.session_id,
                hit,
                resident_tokens,
                read: started,
                phase: if into_dram {
                    ReadPhase::IntoDram
                } else {
                    ReadPhase::Reading
                },
                hold_units,
                staged,
            },
        );
    }

    /// The requests whose reads landed in HBM by `now`, in landing order. A
    /// read that hopped through DRAM's loading area leaves it.
    pub(crate) fn land(&mut self, now: Time) -> Vec<(RequestId, Time)> {
        let landed = self.reads.land(now);
        for (request, _) in &landed {
            let record = self.reads.record(*request).expect("a landed read");
            if let Some(staged) = record
                .staged
                .filter(|staged| staged.queue == LoadingQueue::Dram)
            {
                self.chains[usize::from(record.partition)]
                    .areas_mut()
                    .release(LoadingQueue::Dram, staged);
            }
        }
        landed
    }

    /// The read longest in `partition`'s DRAM loading area, if HBM's area has
    /// room for it.
    pub(crate) fn ready_hop(&self, partition: PartitionId) -> Option<ReadyHop> {
        let (request, record) = self.reads.next_hop(partition)?;
        let staged = record.staged.expect("a hop is staged");
        let areas = self.chain(partition).loading.as_ref()?;
        areas.fits(LoadingQueue::Hbm, staged).then_some(ReadyHop {
            request,
            hit_tokens: record.hit.tokens,
            hold_units: record.hold_units,
            session_id: record.session_id,
            staged,
        })
    }

    /// Move `hop` ([`Self::ready_hop`]) on to HBM's loading area.
    pub(crate) fn start_hop(&mut self, partition: PartitionId, hop: &ReadyHop, now: Time) {
        let chain = self.chain_mut(partition);
        chain.areas_mut().take(LoadingQueue::Hbm, hop.staged);
        let ready = chain.hop(hop.session_id, hop.hit_tokens, hop.staged, now);
        self.reads.start_hop(partition, ready);
    }

    /// `request`'s landed read, now going back into HBM; it leaves HBM's
    /// loading area.
    pub(crate) fn finish_read(&mut self, request: RequestId) -> ReadRecord {
        let record = self.reads.restore(request).clone();
        if let Some(staged) = record.staged {
            self.chain_mut(record.partition)
                .areas_mut()
                .release(LoadingQueue::Hbm, staged);
        }
        record
    }

    /// Write a finished round of `tokens` context tokens through.
    pub(crate) fn store_round(
        &mut self,
        partition: PartitionId,
        session_id: u32,
        tokens: u64,
        round: RoundContext,
    ) {
        self.reads.note_stored(partition, session_id, tokens);
        self.chain_mut(partition).store_round(session_id, round);
    }

    /// Move `session_id`'s entries from `from` to `to`, or with `copy` leave
    /// them on `from` too; whether there were any.
    pub(crate) fn move_session(
        &mut self,
        session_id: u32,
        from: PartitionId,
        to: PartitionId,
        copy: bool,
    ) -> bool {
        let moved = if copy {
            self.chain(from).copy_session(session_id)
        } else {
            self.chain_mut(from).extract_session(session_id)
        };
        let any = !moved.is_empty();
        self.chain_mut(to).implant_session(moved);
        any
    }

    /// Settle what `partition`'s tiers just changed on behalf of `request`:
    /// under shared space, move what its last tier let go of to a sibling
    /// with room; then journal every entry change.
    pub(crate) fn settle(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        now: Time,
        journal: &mut PrefixCacheJournal,
    ) {
        let took = self.stage.as_ref().map_or_else(Vec::new, |space| {
            space.spill(&mut self.chains, usize::from(partition))
        });
        for rank in std::iter::once(usize::from(partition)).chain(took) {
            let chain = &mut self.chains[rank];
            for event in chain.take_events() {
                let tier = chain.tier_name(event.tier);
                journal.record_tier_event(request, rank as PartitionId, now, tier, event);
            }
        }
    }

    /// Each partition's tiers now.
    pub(crate) fn report(&self) -> Vec<TiersReport> {
        self.chains
            .iter()
            .enumerate()
            .map(|(partition, chain)| {
                let stats = self.reads.stats(partition as PartitionId);
                TiersReport {
                    bytes: chain.bytes(),
                    session_requests: stats.session_requests,
                    declared_tokens: stats.declared_tokens,
                    hbm_hit_tokens: stats.hbm_hit_tokens,
                    resident_tokens_at_admission: stats.resident_tokens,
                    warm_start_reads: stats.warm_start_reads,
                    warm_start_tokens: stats.warm_start_tokens,
                    rereads: stats.rereads,
                    loading: chain.loading.as_ref().map(|areas| areas.report()),
                    tiers: (0..chain.len())
                        .map(|tier| {
                            chain.report(
                                tier,
                                stats.tier_hit_requests[tier],
                                stats.tier_hit_tokens[tier],
                            )
                        })
                        .collect(),
                }
            })
            .collect()
    }
}

impl Drop for PrefixTiers {
    fn drop(&mut self) {
        if let Some(reports) = &self.reports {
            *reports.borrow_mut() = self.report();
        }
    }
}
