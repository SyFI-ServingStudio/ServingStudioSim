//! The KV owner's request-keyed side tables.
//!
//! Everything a store knows about a request that is *not* resident partition
//! state lives here, in one place, because these four maps share a lifecycle:
//! a request is placed, promises a footprint, may hold prefilled KV awaiting a
//! pull, carries a resolved prefill context, and drops all of it on release.
//! Splitting them across the store is how the "second admission ledger" the KV
//! owner is supposed to be the sole authority for gets introduced by accident.
//!
//! Three invariants the store relies on and this module preserves:
//!
//! - A request is in `promised` **or** resident, never both — `drain_ready` and
//!   `commit_resident` are the two exits, and both remove the promise.
//! - `held` is a separate ledger from `promised` with its own per-partition
//!   running total, because held KV is physically resident while its owner has
//!   left the local decode set.
//! - `reserved_by_partition` is the per-partition charge and count over
//!   `promised` and `chunked_prefill` together, updated by every insert and
//!   remove of either map, so the capacity checks that read it on every
//!   admission are O(1) rather than a scan of both maps.
//! - [`Self::drain_promised`] reports promises in the order they were made: it
//!   feeds prefill-admit order, which feeds model input and event order. A
//!   `HashMap`'s iteration order is not that order, and std seeds it afresh in
//!   every native process, so it must not leak into the drain.

use std::collections::HashMap;

use crate::common::{IdMap, RequestId};
use crate::worker::kv::ResolvedPrefillContext;
use crate::worker::shared::advance_scope::PartitionId;

pub(crate) struct RequestLedger {
    /// Reserved-but-not-yet-resident footprints, as `(partition, charge)`,
    /// with the sequence number each was promised at.
    promised: IdMap<RequestId, (PartitionId, u64, u64)>,
    /// The sequence number the next promise gets.
    next_promise: u64,
    /// Full-footprint reservations held across partial-prefill iterations.
    chunked_prefill: IdMap<RequestId, (PartitionId, u64)>,
    /// Charge and count of `promised` plus `chunked_prefill`, per partition.
    reserved_by_partition: Vec<(u64, u32)>,
    /// Context tokens a host tier holds for a request of `promised` or
    /// `chunked_prefill` (only footprints that declare one), and their sum per
    /// partition.
    reserved_context: HashMap<RequestId, (PartitionId, u64)>,
    reserved_context_by_partition: Vec<u64>,
    /// Prefilled KV awaiting a decode-side pull acknowledgement, as
    /// `(partition, units, context tokens)`.
    held: IdMap<RequestId, (PartitionId, u64, u64)>,
    held_by_partition: Vec<u64>,
    /// Units kept free per partition for staged tier reads: the partition's
    /// held amount is at least this, so holds inside it add nothing.
    loading_area_by_partition: Vec<u64>,
    /// Sticky placement. Outlives `promised`; cleared on release.
    placement: IdMap<RequestId, PartitionId>,
    /// Runtime prefill facts stay beside placement; the shared request record
    /// carries only the immutable declaration.
    resolved_prefill_contexts: IdMap<RequestId, ResolvedPrefillContext>,
    /// Charges a request holds on partitions other than (or beside) its own,
    /// as `(partition mask, units per partition)`: a phase-switched server's
    /// TP-prefill replica, the KDA slices awaiting a gather, a decode's KDA
    /// slices on its KDA-TP peers. Empty for every other worker.
    cross: HashMap<(RequestId, CrossCharge), (u64, u64)>,
    /// Units of `cross` on each partition.
    cross_by_partition: Vec<u64>,
    /// Units of [`CrossCharge::CpPrefixCopy`] on each partition (part of
    /// `cross_by_partition`): what the DSA copy reserve has handed out.
    cp_copy_by_partition: Vec<u64>,
}

/// What a cross-partition charge holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CrossCharge {
    /// A TP-prefilling request's per-rank copy (MLA, indexer, kpool tail
    /// whole; KDA one slice).
    Replica,
    /// The KDA slices left on ranks outside the owner's KDA-TP group until the
    /// gather to the group lands.
    GatherSource,
    /// The KDA head slices the owner's KDA-TP peers hold for it.
    KdaPeers,
    /// The prompt slices non-owner ranks keep through decode
    /// (`retain_rebalance: keep-prefill-slices`).
    PromptSlices,
    /// A finished context the owner still holds whole until its scatter to
    /// the peers lands.
    ScatterHold,
    /// A tier read's balanced landing, `1/N` on every rank.
    ReadHold,
    /// A DSA context-parallel prefill's copy of the request's DSA KV (MLA
    /// latent, indexer, kpool tail) on every rank but its owner.
    CpPrefixCopy,
}

impl CrossCharge {
    const ALL: [Self; 7] = [
        Self::Replica,
        Self::GatherSource,
        Self::KdaPeers,
        Self::PromptSlices,
        Self::ScatterHold,
        Self::ReadHold,
        Self::CpPrefixCopy,
    ];
}

impl RequestLedger {
    pub(crate) fn new(num_partitions: usize) -> Self {
        Self {
            promised: IdMap::default(),
            next_promise: 0,
            chunked_prefill: IdMap::default(),
            reserved_by_partition: vec![(0, 0); num_partitions],
            reserved_context: HashMap::new(),
            reserved_context_by_partition: vec![0; num_partitions],
            held: IdMap::default(),
            held_by_partition: vec![0; num_partitions],
            loading_area_by_partition: vec![0; num_partitions],
            placement: IdMap::default(),
            resolved_prefill_contexts: IdMap::default(),
            cross: HashMap::new(),
            cross_by_partition: vec![0; num_partitions],
            cp_copy_by_partition: vec![0; num_partitions],
        }
    }

    // ── cross-partition charges ──────────────────────────────────────────────

    /// Charge `units` on every partition in `mask` for `request`'s `kind`,
    /// replacing what that kind held.
    pub(crate) fn set_cross(
        &mut self,
        request: RequestId,
        kind: CrossCharge,
        mask: u64,
        units: u64,
    ) {
        self.clear_cross(request, kind);
        if mask == 0 || units == 0 {
            return;
        }
        self.apply_cross(kind, mask, units, true);
        self.cross.insert((request, kind), (mask, units));
    }

    pub(crate) fn clear_cross(&mut self, request: RequestId, kind: CrossCharge) {
        if let Some((mask, units)) = self.cross.remove(&(request, kind)) {
            self.apply_cross(kind, mask, units, false);
        }
    }

    pub(crate) fn clear_all_cross(&mut self, request: RequestId) {
        if self.cross.is_empty() {
            return;
        }
        for kind in CrossCharge::ALL {
            self.clear_cross(request, kind);
        }
    }

    /// `request`'s `kind` charge as `(mask, units)`.
    pub(crate) fn cross_charge(&self, request: RequestId, kind: CrossCharge) -> Option<(u64, u64)> {
        self.cross.get(&(request, kind)).copied()
    }

    fn apply_cross(&mut self, kind: CrossCharge, mask: u64, units: u64, add: bool) {
        let apply = |totals: &mut [u64]| {
            for (partition, total) in totals.iter_mut().enumerate() {
                if mask >> partition & 1 == 1 {
                    if add {
                        *total += units;
                    } else {
                        *total -= units;
                    }
                }
            }
        };
        apply(&mut self.cross_by_partition);
        if kind == CrossCharge::CpPrefixCopy {
            apply(&mut self.cp_copy_by_partition);
        }
    }

    /// DSA context-parallel copy units on `partition`.
    #[inline]
    pub(crate) fn partition_cp_copy(&self, partition: PartitionId) -> u64 {
        self.cp_copy_by_partition[partition as usize]
    }

    #[inline]
    pub(crate) fn partition_cross(&self, partition: PartitionId) -> u64 {
        self.cross_by_partition[partition as usize]
    }

    /// Held units plus cross-partition charges: everything on `partition`
    /// beside its own residents and promises.
    #[inline]
    pub(crate) fn partition_held_and_cross(&self, partition: PartitionId) -> u64 {
        self.partition_held(partition) + self.partition_cross(partition)
    }

    /// Move a chunked prefill's reservation and placement to `to`, charging
    /// `charge` there.
    pub(crate) fn rebind_chunked_prefill(
        &mut self,
        request: RequestId,
        to: PartitionId,
        charge: u64,
    ) {
        let (from, previous) = self
            .chunked_prefill
            .remove(&request)
            .expect("rebinding needs a chunked prefill");
        self.remove_reserved(from, previous);
        self.chunked_prefill.insert(request, (to, charge));
        self.add_reserved(to, charge);
        self.placement.insert(request, to);
        if let Some(context) = self.forget_context(request) {
            self.set_context(request, to, context);
        }
    }

    // ── placement ────────────────────────────────────────────────────────────

    pub(crate) fn placement(&self, request: RequestId) -> Option<PartitionId> {
        self.placement.get(&request).copied()
    }

    pub(crate) fn forget_placement(&mut self, request: RequestId) -> Option<PartitionId> {
        self.placement.remove(&request)
    }

    pub(crate) fn all_placed_on(&self, partition: PartitionId, requests: &[RequestId]) -> bool {
        requests
            .iter()
            .all(|request| self.placement.get(request).copied() == Some(partition))
    }

    // ── promised ─────────────────────────────────────────────────────────────

    pub(crate) fn promise(&mut self, request: RequestId, partition: PartitionId, charge: u64) {
        if let Some((previous_partition, previous_charge, _)) = self
            .promised
            .insert(request, (partition, charge, self.next_promise))
        {
            self.remove_reserved(previous_partition, previous_charge);
        }
        self.add_reserved(partition, charge);
        self.next_promise += 1;
        self.placement.insert(request, partition);
    }

    pub(crate) fn forget_promise(&mut self, request: RequestId) {
        if let Some((partition, charge, _)) = self.promised.remove(&request) {
            self.remove_reserved(partition, charge);
            self.forget_context(request);
        }
    }

    /// Record the context tokens `request`'s reservation on `partition`
    /// covers, for a host tier; replaces any earlier record.
    pub(crate) fn set_context(&mut self, request: RequestId, partition: PartitionId, tokens: u64) {
        self.forget_context(request);
        self.reserved_context.insert(request, (partition, tokens));
        self.reserved_context_by_partition[partition as usize] += tokens;
    }

    fn forget_context(&mut self, request: RequestId) -> Option<u64> {
        let (partition, tokens) = self.reserved_context.remove(&request)?;
        self.reserved_context_by_partition[partition as usize] -= tokens;
        Some(tokens)
    }

    /// Context tokens of `partition`'s reservations (see [`Self::set_context`]).
    #[inline]
    pub(crate) fn partition_promised_context(&self, partition: PartitionId) -> u64 {
        self.reserved_context_by_partition[partition as usize]
    }

    pub(crate) fn has_promise(&self, request: RequestId) -> bool {
        self.promised.contains_key(&request) || self.chunked_prefill.contains_key(&request)
    }

    pub(crate) fn promised_charge(&self, request: RequestId) -> Option<u64> {
        self.promised
            .get(&request)
            .map(|&(_, charge, _)| charge)
            .or_else(|| {
                self.chunked_prefill
                    .get(&request)
                    .map(|&(_, charge)| charge)
            })
    }

    #[inline]
    pub(crate) fn partition_promised(&self, partition: PartitionId) -> u64 {
        self.reserved_by_partition[partition as usize].0
    }

    #[inline]
    pub(crate) fn partition_promised_count(&self, partition: PartitionId) -> u32 {
        self.reserved_by_partition[partition as usize].1
    }

    fn add_reserved(&mut self, partition: PartitionId, charge: u64) {
        let (total, count) = &mut self.reserved_by_partition[partition as usize];
        *total += charge;
        *count = count
            .checked_add(1)
            .expect("partition reservation count exceeds u32");
    }

    fn remove_reserved(&mut self, partition: PartitionId, charge: u64) {
        let (total, count) = &mut self.reserved_by_partition[partition as usize];
        *total -= charge;
        *count -= 1;
    }

    pub(crate) fn promote_promise_to_chunked_prefill(&mut self, request: RequestId) {
        let (partition, charge, _) = self
            .promised
            .remove(&request)
            .expect("chunked prefill must promote an existing promise");
        // The reservation only changes maps, so the partition total keeps it.
        if let Some((previous_partition, previous_charge)) =
            self.chunked_prefill.insert(request, (partition, charge))
        {
            self.remove_reserved(previous_partition, previous_charge);
        }
    }

    pub(crate) fn forget_chunked_prefill(&mut self, request: RequestId) {
        if let Some((partition, charge)) = self.chunked_prefill.remove(&request) {
            self.remove_reserved(partition, charge);
            self.forget_context(request);
        }
    }

    pub(crate) fn has_chunked_prefill(&self, request: RequestId) -> bool {
        self.chunked_prefill.contains_key(&request)
    }

    /// Empty `promised` and report `(partition, request)` in the order the
    /// promises were made.
    pub(crate) fn drain_promised(&mut self) -> Vec<(PartitionId, RequestId)> {
        let mut drained: Vec<(u64, PartitionId, RequestId, u64)> = self
            .promised
            .drain()
            .map(|(request, (partition, charge, seq))| (seq, partition, request, charge))
            .collect();
        for &(_, partition, request, charge) in &drained {
            self.remove_reserved(partition, charge);
            self.forget_context(request);
        }
        drained.sort_unstable_by_key(|&(seq, _, _, _)| seq);
        drained
            .into_iter()
            .map(|(_, partition, request, _)| (partition, request))
            .collect()
    }

    // ── held ─────────────────────────────────────────────────────────────────

    /// Move a prefilled request's KV, `units` charged for `kv_tokens` of
    /// context, into the held ledger. Held KV is no longer placed: its owner
    /// has handed the request off.
    pub(crate) fn hold(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        units: u64,
        kv_tokens: u64,
    ) {
        self.placement.remove(&request);
        if let Some((previous_partition, previous_units, _)) =
            self.held.insert(request, (partition, units, kv_tokens))
        {
            let total = &mut self.held_by_partition[previous_partition as usize];
            *total = total.saturating_sub(previous_units);
        }
        self.held_by_partition[partition as usize] += units;
    }

    /// Drop a held reservation and report its partition and context tokens,
    /// if anything was held.
    pub(crate) fn take_held(&mut self, request: RequestId) -> Option<(PartitionId, u64)> {
        let (partition, units, kv_tokens) = self.held.remove(&request)?;
        let total = &mut self.held_by_partition[partition as usize];
        *total = total.saturating_sub(units);
        Some((partition, kv_tokens))
    }

    /// The units `request` holds; 0 when it holds nothing.
    pub(crate) fn held_units(&self, request: RequestId) -> u64 {
        self.held.get(&request).map_or(0, |&(_, units, _)| units)
    }

    /// Units held on `partition` by the requests `counts` accepts, without
    /// the loading-area floor.
    pub(crate) fn partition_held_where(
        &self,
        partition: PartitionId,
        mut counts: impl FnMut(RequestId) -> bool,
    ) -> u64 {
        self.held
            .iter()
            .filter(|&(&request, &(held_on, _, _))| held_on == partition && counts(request))
            .map(|(_, &(_, units, _))| units)
            .sum()
    }

    /// Held units, at least the partition's loading area.
    #[inline]
    pub(crate) fn partition_held(&self, partition: PartitionId) -> u64 {
        self.held_by_partition[partition as usize]
            .max(self.loading_area_by_partition[partition as usize])
    }

    /// Keep `units` of `partition` free for staged reads: admission and the
    /// retained-prefix tier never use them.
    pub(crate) fn set_loading_area(&mut self, partition: PartitionId, units: u64) {
        self.loading_area_by_partition[partition as usize] = units;
    }

    pub(crate) fn loading_area(&self, partition: PartitionId) -> u64 {
        self.loading_area_by_partition[partition as usize]
    }

    // ── resolved prefill context ─────────────────────────────────────────────

    pub(crate) fn set_prefill_context(
        &mut self,
        request: RequestId,
        resolved_prefill: ResolvedPrefillContext,
    ) {
        self.resolved_prefill_contexts
            .insert(request, resolved_prefill);
    }

    pub(crate) fn schedule_prefill_chunk(&mut self, request: RequestId, chunk_tokens: u32) {
        self.resolved_prefill_contexts
            .get_mut(&request)
            .expect("chunked prefill context must exist")
            .schedule_chunk(chunk_tokens);
    }

    pub(crate) fn unschedule_prefill_chunk(&mut self, request: RequestId) {
        self.resolved_prefill_contexts
            .get_mut(&request)
            .expect("chunked prefill context must exist")
            .schedule_chunk(0);
    }

    pub(crate) fn complete_prefill_chunk(&mut self, request: RequestId) {
        self.resolved_prefill_contexts
            .get_mut(&request)
            .expect("chunked prefill context must exist")
            .complete_chunk();
    }

    pub(crate) fn prefill_context(&self, request: RequestId) -> Option<ResolvedPrefillContext> {
        self.resolved_prefill_contexts.get(&request).copied()
    }

    pub(crate) fn take_prefill_context(
        &mut self,
        request: RequestId,
    ) -> Option<ResolvedPrefillContext> {
        self.resolved_prefill_contexts.remove(&request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promises_drain_in_the_order_they_were_made() {
        // Not id order, and enough of them that a hash map's order would differ
        // from one process to the next.
        let order: Vec<u32> = (0..64).map(|i| (i * 37) % 64).collect();
        let mut ledger = RequestLedger::new(1);
        for &id in &order {
            ledger.promise(RequestId(id), 0, 1);
        }
        ledger.forget_promise(RequestId(order[5]));
        let drained: Vec<u32> = ledger
            .drain_promised()
            .into_iter()
            .map(|(_, r)| r.0)
            .collect();
        let expected: Vec<u32> = order.iter().copied().filter(|&id| id != order[5]).collect();
        assert_eq!(drained, expected);
    }

    #[test]
    fn promise_places_and_drain_clears_both_the_promise_and_nothing_else() {
        let mut ledger = RequestLedger::new(2);
        ledger.promise(RequestId(0), 1, 30);
        ledger.promise(RequestId(1), 1, 40);
        ledger.promise(RequestId(2), 0, 50);
        assert_eq!(ledger.partition_promised(1), 70);
        assert_eq!(ledger.partition_promised_count(1), 2);
        assert_eq!(ledger.partition_promised(0), 50);

        assert_eq!(
            ledger.drain_promised(),
            [(1, RequestId(0)), (1, RequestId(1)), (0, RequestId(2))]
        );
        assert_eq!(ledger.partition_promised(1), 0);
        assert_eq!(
            ledger.placement(RequestId(0)),
            Some(1),
            "draining a promise must not forget where the request went",
        );
    }

    #[test]
    fn reserved_totals_follow_a_promise_through_chunked_prefill_and_re_promises() {
        let mut ledger = RequestLedger::new(2);
        ledger.promise(RequestId(0), 0, 30);
        ledger.promise(RequestId(1), 0, 40);
        ledger.promote_promise_to_chunked_prefill(RequestId(0));
        assert_eq!(ledger.partition_promised(0), 70);
        assert_eq!(ledger.partition_promised_count(0), 2);

        // A chunked request may promise again; the re-promise replaces only
        // its earlier promise, and both maps count until each is forgotten.
        ledger.promise(RequestId(0), 1, 5);
        ledger.promise(RequestId(0), 1, 8);
        assert_eq!(
            (ledger.partition_promised(0), ledger.partition_promised(1)),
            (70, 8)
        );
        ledger.forget_chunked_prefill(RequestId(0));
        ledger.forget_promise(RequestId(1));
        assert_eq!(
            (ledger.partition_promised(0), ledger.partition_promised(1)),
            (0, 8)
        );
        assert_eq!(ledger.partition_promised_count(1), 1);
        ledger.drain_promised();
        assert_eq!(ledger.partition_promised_count(1), 0);
    }

    #[test]
    fn holding_moves_a_request_out_of_placement_and_totals_per_partition() {
        let mut ledger = RequestLedger::new(2);
        ledger.promise(RequestId(0), 0, 10);
        ledger.hold(RequestId(0), 0, 96, 64);
        assert_eq!(ledger.placement(RequestId(0)), None);
        assert_eq!(ledger.partition_held(0), 96);

        // Re-holding on another partition moves the whole total, never doubles it.
        ledger.hold(RequestId(0), 1, 96, 64);
        assert_eq!(
            (ledger.partition_held(0), ledger.partition_held(1)),
            (0, 96)
        );

        assert_eq!(ledger.take_held(RequestId(0)), Some((1, 64)));
        assert_eq!(ledger.partition_held(1), 0);
        assert_eq!(ledger.take_held(RequestId(0)), None);
    }

    #[test]
    fn a_loading_area_counts_as_held_until_reads_hold_more() {
        let mut ledger = RequestLedger::new(1);
        ledger.set_loading_area(0, 100);
        assert_eq!(ledger.partition_held(0), 100);
        ledger.hold(RequestId(0), 0, 60, 60);
        assert_eq!(ledger.partition_held(0), 100);
        ledger.hold(RequestId(1), 0, 60, 60);
        assert_eq!(ledger.partition_held(0), 120);
        ledger.take_held(RequestId(0));
        ledger.take_held(RequestId(1));
        assert_eq!(ledger.partition_held(0), 100);
    }
}
