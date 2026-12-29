//! The store side of DSA context-parallel prefill: a chunk that runs
//! context-parallel over every attention DP rank leaves a copy of the
//! request's DSA KV (MLA latent, indexer, kpool tail: the model's
//! [`DsaCpFacts::copy_layout`](contract::DsaCpFacts)) on every
//! rank but the owner. The copy counts in every rank's `fits` and pushes that
//! rank's prefix cache out like any other hard charge, and it goes when
//! admission clears it or the request is released.
//!
//! The copy's charge is the copy layout's bytes rounded up to the store's
//! units, resolved once with the store's accounting options (a padding entry
//! for a part the copy does not have is dropped).
//!
//! **Reserve.** A share of every rank's capacity can be set aside for copies
//! (`dsa_cp_copy_reserve`): every other charge fits only below capacity minus
//! the part of the reserve the rank's copies do not use, a copy fits up to
//! the full capacity. Without it a full store (projected decode horizons at
//! capacity) refuses every copy and the chunk stays on its owner.

use common::{RequestId, Time};
use contract::kv_layout::KvCacheLayout;
use crate::worker::kv::shared::kv_accounting::KvAccounting;
use crate::worker::shared::advance_scope::PartitionId;

use super::KvCacheStore;

/// A side layout is resolved only for its per-entry charges, never its
/// capacity.
const SIDE_LAYOUT_BUDGET_BYTES: u64 = 1 << 50;

/// What one rank's DSA copy of a context charges.
pub(super) struct DsaCpCopyCharge {
    copy: KvAccounting,
    store_bytes_per_unit: u64,
    /// Units per rank only copies may take.
    reserve_units: u64,
}

impl DsaCpCopyCharge {
    /// One rank's copy of a `context_tokens` context, in store units.
    fn units(&self, context_tokens: u32) -> u64 {
        (self.copy.footprint(u64::from(context_tokens), 0) * self.copy.bytes_per_unit())
            .div_ceil(self.store_bytes_per_unit)
    }
}

impl KvCacheStore {
    /// Charge DSA context-parallel copies of `copy_layout` on the ranks a
    /// context-parallel chunk does not belong to, keeping `reserve` (a share
    /// of each rank's capacity) for them.
    pub(crate) fn with_dsa_cp_copy(mut self, copy_layout: &KvCacheLayout, reserve: f64) -> Self {
        assert!(
            (0.0..1.0).contains(&reserve),
            "DSA copy reserve {reserve} must be in [0, 1)"
        );
        let mut options = self.accounting.options().clone();
        options.part_padding.retain(|padding| {
            copy_layout
                .parts
                .iter()
                .any(|part| part.name == padding.part)
        });
        let copy = KvAccounting::resolve(copy_layout, options, SIDE_LAYOUT_BUDGET_BYTES)
            .unwrap_or_else(|error| panic!("DSA context-parallel copy layout: {error:#}"));
        let reserve_units = (self.accounting.capacity_units() as f64 * reserve).floor() as u64;
        self.dsa_cp_copy = Some(DsaCpCopyCharge {
            copy,
            store_bytes_per_unit: self.accounting.bytes_per_unit(),
            reserve_units,
        });
        self
    }

    /// The part of `partition`'s copy reserve its copies do not hold.
    pub(super) fn dsa_cp_copy_reserve_left(&self, partition: PartitionId) -> u64 {
        self.dsa_cp_copy.as_ref().map_or(0, |charge| {
            charge
                .reserve_units
                .saturating_sub(self.ledger.partition_cp_copy(partition))
        })
    }

    fn dsa_cp_copy_charge(&self) -> &DsaCpCopyCharge {
        self.dsa_cp_copy
            .as_ref()
            .expect("DSA context-parallel copies need with_dsa_cp_copy")
    }

    /// Every rank but `owner`.
    fn dsa_cp_peer_mask(&self, owner: PartitionId) -> u64 {
        let all = (1u64 << self.num_partitions()) - 1;
        all & !(1u64 << owner)
    }

    /// Whether every rank but `owner` takes a DSA copy of `context_tokens`
    /// for `request`, counting the copy it already holds.
    pub(crate) fn dsa_cp_copy_fits(
        &self,
        request: RequestId,
        owner: PartitionId,
        context_tokens: u32,
    ) -> bool {
        let units = self.dsa_cp_copy_charge().units(context_tokens);
        let held = self.ledger.cp_copy(request);
        let mask = self.dsa_cp_peer_mask(owner);
        (0..self.num_partitions() as PartitionId)
            .filter(|&partition| mask >> partition & 1 == 1)
            .all(|partition| {
                let credit = held
                    .filter(|&(held_mask, _)| held_mask >> partition & 1 == 1)
                    .map_or(0, |(_, units)| units);
                self.fits_units_leaving(partition, units, credit, 0)
            })
    }

    /// Charge every rank but `owner` a DSA copy of `context_tokens` for
    /// `request` (replacing its earlier copy), trimming what the copy pushes
    /// out of each rank's prefix cache.
    pub(crate) fn set_dsa_cp_copy(
        &mut self,
        request: RequestId,
        owner: PartitionId,
        context_tokens: u32,
        now: Time,
    ) {
        let units = self.dsa_cp_copy_charge().units(context_tokens);
        let mask = self.dsa_cp_peer_mask(owner);
        self.ledger.set_cp_copy(request, mask, units);
        for partition in 0..self.num_partitions() as PartitionId {
            if mask >> partition & 1 == 1 {
                let evictions = self.trim_prefix_cache_to_physical_slack(partition);
                self.record_pressure_evictions(request, partition, now, evictions);
            }
        }
    }

    /// `request`'s DSA copy as `(mask, units per rank)`.
    #[cfg(test)]
    pub(crate) fn dsa_cp_copy_of(&self, request: RequestId) -> Option<(u64, u64)> {
        self.ledger.cp_copy(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use contract::kv_layout::{KvCachePart, KvPrecision};

    fn kv_part(name: &'static str, bytes: u64) -> KvCachePart {
        KvCachePart::per_token(name, bytes, KvPrecision::FP8_E4M3)
    }

    /// 4 ranks of 1000 one-token units; a copy charges one unit per token.
    fn store(reserve: f64) -> KvCacheStore {
        KvCacheStore::without_prefix_cache(4, KvAccounting::tokens_for_test(1000), None)
            .with_dsa_cp_copy(&KvCacheLayout::new().with_part(kv_part("kv", 1)), reserve)
    }

    /// Catches a copy charged on its owner, left behind after it is cleared
    /// or the request released, or a grown copy charged twice.
    #[test]
    fn a_copy_charges_every_rank_but_the_owner_and_goes_on_release() {
        let mut kv_store = store(0.0);
        let request = RequestId(7);
        assert!(kv_store.dsa_cp_copy_fits(request, 1, 300));
        KvCacheStore::set_dsa_cp_copy(&mut kv_store, request, 1, 300, Time::ZERO);
        // 300 copy units of 1000 held on ranks 0, 2, 3: 701 more do not fit
        // there, they do on the owner; the request's own copy is credited back.
        assert_eq!(kv_store.dsa_cp_copy_of(request), Some((0b1101, 300)));
        assert!(!kv_store.fits_units(0, 701, 0));
        assert!(kv_store.fits_units(1, 1000, 0));
        assert!(kv_store.dsa_cp_copy_fits(request, 1, 1000));
        assert!(!kv_store.dsa_cp_copy_fits(RequestId(8), 1, 701));
        KvCacheStore::set_dsa_cp_copy(&mut kv_store, request, 1, 500, Time::ZERO);
        assert_eq!(kv_store.dsa_cp_copy_of(request), Some((0b1101, 500)));
        assert!(!kv_store.fits_units(0, 501, 0));
        KvCacheStore::clear_dsa_cp_copy(&mut kv_store, request);
        assert!(kv_store.fits_units(0, 1000, 0));
        KvCacheStore::set_dsa_cp_copy(&mut kv_store, request, 1, 200, Time::ZERO);
        kv_store.release(request, 1);
        assert_eq!(kv_store.dsa_cp_copy_of(request), None);
        assert!(kv_store.fits_units(0, 1000, 0));
    }

    /// Catches the reserve being taken by ordinary charges, or not handed to
    /// copies first.
    #[test]
    fn the_reserve_keeps_room_only_copies_may_take() {
        // 1000 units a rank, 200 kept for copies.
        let mut kv_store = store(0.2);
        assert!(kv_store.fits_units(0, 800, 0));
        assert!(!kv_store.fits_units(0, 801, 0));
        assert!(kv_store.dsa_cp_copy_fits(RequestId(1), 1, 1000));
        // A 150-unit copy uses 150 of the reserve: others still stop at 800.
        KvCacheStore::set_dsa_cp_copy(&mut kv_store, RequestId(1), 1, 150, Time::ZERO);
        assert!(kv_store.fits_units(0, 800, 0));
        assert!(!kv_store.fits_units(0, 801, 0));
        // A copy past the reserve eats into the shared part.
        KvCacheStore::set_dsa_cp_copy(&mut kv_store, RequestId(1), 1, 300, Time::ZERO);
        assert!(kv_store.fits_units(0, 700, 0));
        assert!(!kv_store.fits_units(0, 701, 0));
        // The owner holds no copy: its reserve stays whole.
        assert!(!kv_store.fits_units(1, 801, 0));
    }
}
