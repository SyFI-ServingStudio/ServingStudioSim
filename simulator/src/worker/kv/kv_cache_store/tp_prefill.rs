//! The store side of a phase-switched server (`shared/phase_switch_kv.rs`):
//! TP-prefill replicas and owner binding as cross-partition charges, one
//! group-level prefix cache whose entries are balanced `1/N` over the ranks,
//! and the worker's one copy engine, a FIFO of the KDA gathers, prefix-hit
//! all-gathers and decode-end scatters it runs.
//!
//! A gather holds its request out of decode until it lands (the store then
//! commits it resident). A hit's all-gather lands before the prompt's first
//! chunk, which admission waits for. A scatter keeps the finished context
//! whole on its owner (and its KDA peers' and kept prompt slices where they
//! are) until it lands; only then does the context enter the group cache,
//! balanced. The session's next request waits for that landing in admission
//! ([`KvCacheStore::session_context_scattering`]) rather than missing a
//! context its owner still holds.
//!
//! Every rank's capacity counts the group cache, so it is trimmed to the
//! tightest rank's slack ([`KvCacheStore::prefix_cache_physical_limit`]).

use std::collections::VecDeque;

use crate::common::{RequestId, SessionInput, Time};
use crate::log::{PrefixCacheRetentionReason, TpCopyEntry, TpCopyLogger};
use crate::worker::kv::shared::phase_switch_kv::{
    CopyCost, PhaseSwitchKv, PhaseSwitchKvConfig, RetainRebalance,
};
use crate::worker::kv::shared::prefix_cache::PrefixCacheReturnMetadata;
use crate::worker::kv::shared::request_ledger::CrossCharge;
use crate::worker::kv::shared::state_retention::Carried;
use crate::worker::kv::ChunkedPrefillKv;
use crate::worker::shared::advance_scope::PartitionId;

use super::{KvCacheStore, KvFootprint};

/// The prefix cache (and host-tier chain) a partition uses: its own, or the
/// one group cache of a phase-switched server.
#[inline]
pub(super) fn slot_of(group_cache: bool, partition: PartitionId) -> usize {
    if group_cache {
        0
    } else {
        partition as usize
    }
}

/// The worker's copy engine: moves run one after another.
#[derive(Default)]
pub(super) struct TpCopies {
    free_at: Time,
    jobs: VecDeque<TpCopyJob>,
}

struct TpCopyJob {
    lands: Time,
    kind: TpCopyKind,
}

enum TpCopyKind {
    /// Prefill ended; the request decodes once its KDA state is gathered.
    Gather {
        request: RequestId,
        owner: PartitionId,
        remaining_output_tokens: u32,
    },
    /// A prefix hit's all-gather; admission waits on its landing time.
    Pull,
    /// A finished context's scatter; it is retained, balanced, on landing.
    Scatter(PendingRetain),
}

/// What retaining a finished context needs once its scatter lands.
struct PendingRetain {
    request: RequestId,
    owner: PartitionId,
    session_id: u32,
    prompt_tokens: u64,
    tokens: u64,
    shared_tokens: u64,
    carried: Carried,
    cache_return_metadata: Option<PrefixCacheReturnMetadata>,
}

impl KvCacheStore {
    /// Prefill every prompt under TP over all partitions
    /// ([`PhaseSwitchKv`]): replicas, owner binding and the copy engine's
    /// moves become cross-partition charges beside each owner's, and the
    /// partitions share one prefix cache of balanced entries. Before the
    /// host tiers, which then sit behind that one cache.
    pub(crate) fn with_phase_switch_kv(mut self, config: &PhaseSwitchKvConfig) -> Self {
        assert!(
            self.tier_chains.is_empty(),
            "set phase-switched KV before the host tiers, which follow its group cache"
        );
        let resolved = PhaseSwitchKv::resolve(
            config,
            self.accounting.options(),
            self.accounting.bytes_per_unit(),
            u16::try_from(self.partitions.len()).expect("partition count fits u16"),
        )
        .unwrap_or_else(|error| panic!("phase-switched KV: {error:#}"));
        let group = self
            .prefix_caches
            .drain(..)
            .next()
            .expect("a store has a prefix cache per partition");
        self.prefix_caches =
            vec![group.rebalanced(resolved.retained_accounting(), resolved.retained_scale())];
        self.group_cache = true;
        self.phase_switch = Some(resolved);
        self
    }

    /// Log the copy engine's moves to `logger`.
    pub(crate) fn with_tp_copy_logger(mut self, logger: Option<TpCopyLogger>) -> Self {
        self.tp_copy_logger = logger;
        self
    }

    pub(super) fn phase_switch(&self) -> &PhaseSwitchKv {
        self.phase_switch
            .as_ref()
            .expect("TP prefill needs a phase-switched store")
    }

    /// Queue `cost` on the copy engine behind its backlog; its landing time.
    fn queue_copy(
        &mut self,
        kind: TpCopyKind,
        label: &'static str,
        request: RequestId,
        partition: PartitionId,
        cost: CopyCost,
        now: Time,
    ) -> Time {
        let start = self.tp_copies.free_at.max(now);
        let lands = start + cost.time;
        self.tp_copies.free_at = lands;
        self.tp_copies.jobs.push_back(TpCopyJob { lands, kind });
        if let Some(logger) = self.tp_copy_logger.as_mut() {
            logger.record(TpCopyEntry {
                worker_id: 0,
                kind: label,
                request_id: request.0,
                partition_id: partition,
                bytes: cost.bytes,
                queued_ms: now.as_ms(),
                start_ms: start.as_ms(),
                land_ms: lands.as_ms(),
            });
        }
        lands
    }

    /// Trim the group cache to the tightest rank after a charge grew.
    pub(super) fn trim_group_cache(&mut self, request: RequestId, now: Time) {
        if !self.group_cache {
            return;
        }
        let evictions = self.trim_prefix_cache_to_physical_slack(0);
        self.record_pressure_evictions(request, 0, now, evictions);
    }

    pub(super) fn tp_admit_fits(
        &self,
        post_prefill_context_tokens: u32,
        footprint: &KvFootprint,
    ) -> bool {
        let replica = self
            .phase_switch()
            .replica_units(u64::from(post_prefill_context_tokens));
        let partitions = self.num_partitions() as PartitionId;
        (0..partitions).all(|partition| self.fits_units(partition, replica, 0))
            && (0..partitions).any(|partition| self.fits(partition, footprint))
    }

    /// Turn a just-reserved prompt's lane charge into a replica on every rank;
    /// a prefix hit's all-gather goes on the copy engine, and its landing
    /// time is returned.
    pub(super) fn begin_tp(&mut self, request: RequestId, now: Time) -> Option<Time> {
        let resolved = self
            .ledger
            .prefill_context(request)
            .expect("a TP prefill starts from a reserved context");
        let phase_switch = self.phase_switch();
        let (mask, units) = (
            phase_switch.all_mask(),
            phase_switch.replica_units(u64::from(resolved.post_prefill_context_tokens())),
        );
        let pull = phase_switch.hit_pull(u64::from(resolved.resident_prefix_tokens()));
        let lane = self
            .ledger
            .placement(request)
            .expect("a reserved prompt has a placement");
        self.ledger.rebind_chunked_prefill(request, lane, 0);
        self.ledger
            .set_cross(request, CrossCharge::Replica, mask, units);
        self.trim_group_cache(request, now);
        pull.map(|cost| self.queue_copy(TpCopyKind::Pull, "hit_pull", request, lane, cost, now))
    }

    pub(super) fn tp_owner_fits(
        &self,
        request: RequestId,
        owner: PartitionId,
        footprint: &KvFootprint,
    ) -> bool {
        let credit = self
            .ledger
            .cross_charge(request, CrossCharge::Replica)
            .filter(|&(mask, _)| mask >> owner & 1 == 1)
            .map_or(0, |(_, units)| units);
        self.fits_units(owner, footprint.reserved_units(), credit)
    }

    pub(super) fn bind_tp(
        &mut self,
        request: RequestId,
        owner: PartitionId,
        footprint: KvFootprint,
        now: Time,
    ) {
        let mask = self.phase_switch().all_mask() & !(1u64 << owner);
        let (_, units) = self
            .ledger
            .cross_charge(request, CrossCharge::Replica)
            .expect("binding needs a TP prefill replica");
        self.ledger
            .rebind_chunked_prefill(request, owner, footprint.reserved_units());
        self.ledger
            .set_cross(request, CrossCharge::Replica, mask, units);
        self.trim_group_cache(request, now);
    }

    /// Prefill ended on `owner`: the replicas go, but the prompt slices kept
    /// for retention, the KDA slices the owner's group gathers (when it
    /// `decodes`) and the group peers' decode slices. Whether the request
    /// waits for the gather; the store then commits it on landing.
    pub(super) fn finish_tp(
        &mut self,
        request: RequestId,
        owner: PartitionId,
        remaining_output_tokens: u32,
        decodes: bool,
        now: Time,
    ) -> bool {
        let prompt_tokens = self
            .ledger
            .prefill_context(request)
            .expect("a finished prefill has a context")
            .post_prefill_context_tokens();
        let phase_switch = self.phase_switch();
        let all = phase_switch.all_mask();
        let others = all & !(1u64 << owner);
        let holders = phase_switch.holder_mask(owner);
        let gather = phase_switch.gather().filter(|_| decodes);
        let (source_units, peer_units) = (
            phase_switch.source_slice_units(),
            phase_switch.peer_slice_units(),
        );
        let prompt_slices = match phase_switch.retain_rebalance() {
            RetainRebalance::ScatterAtDecodeEnd => 0,
            RetainRebalance::KeepPrefillSlices => {
                phase_switch.prompt_slice_units(u64::from(prompt_tokens))
            }
        };
        self.ledger.clear_cross(request, CrossCharge::Replica);
        self.ledger
            .set_cross(request, CrossCharge::PromptSlices, others, prompt_slices);
        self.ledger.set_cross(
            request,
            CrossCharge::KdaPeers,
            holders & !(1u64 << owner),
            peer_units,
        );
        let Some(cost) = gather else {
            self.trim_group_cache(request, now);
            return false;
        };
        self.ledger.set_cross(
            request,
            CrossCharge::GatherSource,
            all & !holders,
            source_units,
        );
        self.trim_group_cache(request, now);
        self.queue_copy(
            TpCopyKind::Gather {
                request,
                owner,
                remaining_output_tokens,
            },
            "gather",
            request,
            owner,
            cost,
            now,
        );
        true
    }

    /// Run every copy landed by `now`: gathered requests join decode,
    /// scattered contexts enter the group cache.
    pub(super) fn land_tp(&mut self, now: Time) {
        while let Some(job) = self.tp_copies.jobs.front() {
            if job.lands > now {
                break;
            }
            let job = self.tp_copies.jobs.pop_front().expect("a front job");
            match job.kind {
                TpCopyKind::Gather {
                    request,
                    owner,
                    remaining_output_tokens,
                } => {
                    // A request released while gathering left nothing.
                    if self.ledger.has_chunked_prefill(request) {
                        self.ledger.clear_cross(request, CrossCharge::GatherSource);
                        self.finish_chunked_prefill(request, owner, remaining_output_tokens);
                    }
                }
                TpCopyKind::Pull => {}
                TpCopyKind::Scatter(retain) => {
                    for kind in [
                        CrossCharge::ScatterHold,
                        CrossCharge::KdaPeers,
                        CrossCharge::PromptSlices,
                    ] {
                        self.ledger.clear_cross(retain.request, kind);
                    }
                    self.retain_prefix(
                        retain.request,
                        retain.owner,
                        retain.session_id,
                        retain.prompt_tokens,
                        retain.tokens,
                        retain.shared_tokens,
                        retain.carried,
                        retain.cache_return_metadata,
                        job.lands,
                        PrefixCacheRetentionReason::RequestComplete,
                    );
                }
            }
        }
    }

    pub(super) fn next_tp_landing(&self) -> Option<Time> {
        self.tp_copies.jobs.front().map(|job| job.lands)
    }

    /// Whether a scatter of `session_input`'s finished context is still on
    /// the copy engine: the context enters the group cache only when it lands.
    pub(super) fn session_context_scattering(&self, session_input: SessionInput) -> bool {
        let SessionInput::Session { session_id, .. } = session_input else {
            return false;
        };
        self.tp_copies.jobs.iter().any(|job| {
            matches!(&job.kind, TpCopyKind::Scatter(retain) if retain.session_id == session_id)
        })
    }

    /// Retain a finished context balanced: release `request` from its owner
    /// but keep its whole context charged there (and its peers' KDA and kept
    /// prompt slices) until the owner's scatter lands. Retains at once when
    /// nothing moves.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn retain_scattered(
        &mut self,
        request: RequestId,
        owner: PartitionId,
        session_id: u32,
        prompt_tokens: u64,
        tokens: u64,
        shared_tokens: u64,
        carried: Carried,
        cache_return_metadata: Option<PrefixCacheReturnMetadata>,
        now: Time,
    ) {
        let kept: Vec<(CrossCharge, (u64, u64))> =
            [CrossCharge::KdaPeers, CrossCharge::PromptSlices]
                .into_iter()
                .filter_map(|kind| Some((kind, self.ledger.cross_charge(request, kind)?)))
                .collect();
        let held = self.accounting.held_while_running(tokens, 1);
        self.release(request, owner);
        let Some(cost) = self.phase_switch().scatter(prompt_tokens, tokens) else {
            self.retain_prefix(
                request,
                owner,
                session_id,
                prompt_tokens,
                tokens,
                shared_tokens,
                carried,
                cache_return_metadata,
                now,
                PrefixCacheRetentionReason::RequestComplete,
            );
            return;
        };
        for (kind, (mask, units)) in kept {
            self.ledger.set_cross(request, kind, mask, units);
        }
        self.ledger
            .set_cross(request, CrossCharge::ScatterHold, 1u64 << owner, held);
        self.queue_copy(
            TpCopyKind::Scatter(PendingRetain {
                request,
                owner,
                session_id,
                prompt_tokens,
                tokens,
                shared_tokens,
                carried,
                cache_return_metadata,
            }),
            "scatter",
            request,
            owner,
            cost,
            now,
        );
    }
}
