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
//!   hash map's iteration order is not that order, so it must not leak into
//!   the drain.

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
    reserved_context: IdMap<RequestId, (PartitionId, u64)>,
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
    /// DSA context-parallel copies of a request's DSA KV on the ranks other
    /// than its owner, as `(partition mask, units per partition)`
    /// (`kv_cache_store/dsa_cp.rs`). Empty for every other worker.
    cp_copies: IdMap<RequestId, (u64, u64)>,
    /// Units of `cp_copies` on each partition.
    cp_copy_by_partition: Vec<u64>,
}

impl RequestLedger {
    pub(crate) fn new(num_partitions: usize) -> Self {
        Self {
            promised: IdMap::default(),
            next_promise: 0,
            chunked_prefill: IdMap::default(),
            reserved_by_partition: vec![(0, 0); num_partitions],
            reserved_context: IdMap::default(),
            reserved_context_by_partition: vec![0; num_partitions],
            held: IdMap::default(),
            held_by_partition: vec![0; num_partitions],
            loading_area_by_partition: vec![0; num_partitions],
            placement: IdMap::default(),
            resolved_prefill_contexts: IdMap::default(),
            cp_copies: IdMap::default(),
            cp_copy_by_partition: vec![0; num_partitions],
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

    /// Held units, at least the partition's loading area.
    #[inline]
    pub(crate) fn partition_held(&self, partition: PartitionId) -> u64 {
        self.held_by_partition[partition as usize]
            .max(self.loading_area_by_partition[partition as usize])
    }

    /// Held units plus DSA context-parallel copies: everything on `partition`
    /// beside its residents and promises.
    #[inline]
    pub(crate) fn partition_held_and_copies(&self, partition: PartitionId) -> u64 {
        self.partition_held(partition) + self.cp_copy_by_partition[partition as usize]
    }

    // ── DSA context-parallel copies ──────────────────────────────────────────

    /// Charge `request` a copy of `units` on every partition in `mask`,
    /// replacing its earlier copy.
    pub(crate) fn set_cp_copy(&mut self, request: RequestId, mask: u64, units: u64) {
        self.clear_cp_copy(request);
        self.apply_cp_copy(mask, units, true);
        self.cp_copies.insert(request, (mask, units));
    }

    pub(crate) fn clear_cp_copy(&mut self, request: RequestId) {
        if let Some((mask, units)) = self.cp_copies.remove(&request) {
            self.apply_cp_copy(mask, units, false);
        }
    }

    /// `request`'s copy as `(mask, units per partition)`.
    pub(crate) fn cp_copy(&self, request: RequestId) -> Option<(u64, u64)> {
        self.cp_copies.get(&request).copied()
    }

    /// Units of DSA copies on `partition`.
    pub(crate) fn partition_cp_copy(&self, partition: PartitionId) -> u64 {
        self.cp_copy_by_partition[partition as usize]
    }

    fn apply_cp_copy(&mut self, mask: u64, units: u64, add: bool) {
        for (partition, total) in self.cp_copy_by_partition.iter_mut().enumerate() {
            if mask >> partition & 1 == 1 {
                *total = if add {
                    *total + units
                } else {
                    total.saturating_sub(units)
                };
            }
        }
    }

    /// Keep `units` of `partition` free for staged reads: admission and the
    /// retained-prefix tier never use them.
    pub(crate) fn set_loading_area(&mut self, partition: PartitionId, units: u64) {
        self.loading_area_by_partition[partition as usize] = units;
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

    /// Take back `request`'s scheduled chunk (nothing scheduled).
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

    /// The latest request of `session_id` whose prefill context is here, with
    /// the partition it is placed or held on.
    pub(crate) fn latest_of_session(&self, session_id: u32) -> Option<(RequestId, PartitionId)> {
        self.resolved_prefill_contexts
            .iter()
            .filter(|(_, context)| context.session_id() == Some(session_id))
            .filter_map(|(&request, _)| {
                let held = || self.held.get(&request).map(|&(partition, ..)| partition);
                Some((request, self.placement(request).or_else(held)?))
            })
            .max()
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
