//! The KV a phase-switched server (TP-N prefill, attention-DP decode) holds
//! for a request beyond its owner partition's charge.
//!
//! While a prompt prefills under TP-N, every rank holds a replica: the MLA
//! latent, the indexer keys and the kpool tail whole, and one head slice of
//! the KDA state. The replica is a cross-partition charge on every partition
//! ([`CrossCharge::Replica`](super::request_ledger::CrossCharge)). At the
//! final chunk the request binds to an owner rank, which is charged the
//! decode footprint; when prefill ends the other ranks drop their replicas,
//! except the KDA head slices the owner's KDA-TP group still has to gather.
//! That gather runs on the copy engine, overlapped with compute, and the
//! request enters decode only once it lands.
//!
//! Decode keeps the KDA state either all on the owner (`owner`) or sliced
//! over the owner's KDA-TP group of `b` consecutive ranks (`kda_tp_sliced`),
//! the group's other ranks charged their slice for the whole decode. Each
//! group member then pulls its decode slice minus the `1/N` it already holds:
//! `(1/b - 1/N)` of the state (`b = 1` for `owner`), nothing when `b == N`.
//!
//! Every copy is priced through [`BalancedRetentionSpec::copy_time`], the one
//! copy-engine seam. Bytes are the KDA part's charged bytes (padding
//! included), as a KV transfer moves them.

use crate::arch::PhaseSwitchKvLayout;
use crate::common::Time;
use crate::worker::kv::shared::balanced_retention::BalancedRetentionSpec;
use crate::worker::kv::shared::kv_accounting::{KvAccounting, KvAccountingOptions};

/// A budget the side layouts resolve against; only their per-request charges
/// are read, never their capacity.
const SIDE_LAYOUT_BUDGET_BYTES: u64 = 1 << 50;

/// A phase-switched server's KV facts beyond the owner layout, from the arch,
/// and the copy engine that moves the KDA state.
#[derive(Clone, Debug)]
pub struct PhaseSwitchKvConfig {
    pub layout: PhaseSwitchKvLayout,
    pub copy: BalancedRetentionSpec,
}

/// [`PhaseSwitchKvConfig`] resolved against one store's units.
#[derive(Clone, Debug)]
pub(crate) struct PhaseSwitchKv {
    replica: KvAccounting,
    store_bytes_per_unit: u64,
    /// Charged bytes of one request's whole KDA state.
    kda_bytes: u64,
    kda_pieces: u64,
    partitions: u16,
    /// Ranks the KDA state lives on in decode: the KDA-TP group when sliced,
    /// else the owner alone.
    holders: u16,
    group: u16,
    copy: BalancedRetentionSpec,
}

impl PhaseSwitchKv {
    pub(crate) fn resolve(
        config: &PhaseSwitchKvConfig,
        options: &KvAccountingOptions,
        store_bytes_per_unit: u64,
        partitions: u16,
    ) -> anyhow::Result<Self> {
        let layout = &config.layout;
        anyhow::ensure!(
            (1..=64).contains(&partitions),
            "phase-switched KV needs 1..=64 attention DP partitions, got {partitions}"
        );
        let group = layout.kda_group_gpus.max(1);
        anyhow::ensure!(
            partitions % group == 0,
            "KDA-TP group of {group} ranks does not divide {partitions} partitions"
        );
        let replica =
            KvAccounting::resolve(&layout.replica, options.clone(), SIDE_LAYOUT_BUDGET_BYTES)?;
        let kda =
            KvAccounting::resolve(&layout.kda_state, options.clone(), SIDE_LAYOUT_BUDGET_BYTES)?;
        Ok(Self {
            replica,
            store_bytes_per_unit,
            kda_bytes: kda.transfer_bytes(1),
            kda_pieces: layout.kda_state_pieces,
            partitions,
            holders: if layout.kda_sliced { group } else { 1 },
            group,
            copy: config.copy.clone(),
        })
    }

    fn units(&self, bytes: u64) -> u64 {
        bytes.div_ceil(self.store_bytes_per_unit)
    }

    /// One rank's replica of a prompt reaching `context_tokens`, in store units.
    pub(crate) fn replica_units(&self, context_tokens: u64) -> u64 {
        self.units(self.replica.footprint(context_tokens, 0) * self.replica.bytes_per_unit())
    }

    /// One rank's KDA head slice under TP-N prefill, in store units.
    pub(crate) fn source_slice_units(&self) -> u64 {
        self.units(self.kda_bytes.div_ceil(u64::from(self.partitions)))
    }

    /// A KDA-TP group member's decode slice, in store units; zero when the
    /// owner holds the whole state.
    pub(crate) fn peer_slice_units(&self) -> u64 {
        if self.holders > 1 {
            self.units(self.kda_bytes.div_ceil(u64::from(self.holders)))
        } else {
            0
        }
    }

    pub(crate) fn all_mask(&self) -> u64 {
        if self.partitions == 64 {
            u64::MAX
        } else {
            (1u64 << self.partitions) - 1
        }
    }

    /// The ranks that keep `owner`'s KDA state in decode.
    pub(crate) fn holder_mask(&self, owner: u16) -> u64 {
        if self.holders == 1 {
            return 1u64 << owner;
        }
        let first = owner / self.group * self.group;
        ((1u64 << self.group) - 1) << first
    }

    /// The copy-engine time of the KDA gather after prefill: every holder
    /// pulls `(1/b - 1/N)` of the state from the ranks outside its group at
    /// once, so one holder's pull sets the time; `None` when nothing moves.
    pub(crate) fn gather_time(&self) -> Option<Time> {
        let n = u64::from(self.partitions);
        let b = u64::from(self.holders);
        if b >= n {
            return None;
        }
        let bytes = (self.kda_bytes * (n - b)).div_ceil(n * b);
        let pieces = self.kda_pieces * (n / b - 1);
        Some(self.copy.copy_time(pieces, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::kv_layout::{KvCacheLayout, KvCachePart};

    fn resolved(partitions: u16, group: u16, sliced: bool) -> PhaseSwitchKv {
        let layout = PhaseSwitchKvLayout {
            replica: KvCacheLayout::new().with_part(KvCachePart::per_token("mla", 1)),
            kda_state: KvCacheLayout::new().with_part(KvCachePart::per_request("kda", 800)),
            kda_state_pieces: 4,
            kda_group_gpus: group,
            kda_sliced: sliced,
        };
        PhaseSwitchKv::resolve(
            &PhaseSwitchKvConfig {
                layout,
                copy: BalancedRetentionSpec {
                    copy: crate::worker::shared::copy_engine::CopyEngine::linear(
                        Time::from_us(1),
                        1.0,
                        1.0,
                    ),
                    pieces_per_block: 1,
                },
            },
            &KvAccountingOptions::default(),
            1,
            partitions,
        )
        .unwrap()
    }

    #[test]
    fn an_owner_held_state_gathers_all_but_its_own_slice() {
        let kv = resolved(8, 8, false);
        assert_eq!(kv.holder_mask(5), 1 << 5);
        assert_eq!(kv.peer_slice_units(), 0);
        // 800 * 7/8 = 700 B from 7 sources of 4 pieces each.
        assert_eq!(kv.gather_time(), Some(Time::from_us(1 + 28 + 700)));
    }

    #[test]
    fn a_state_sliced_over_every_rank_moves_nothing() {
        let kv = resolved(8, 8, true);
        assert_eq!(kv.gather_time(), None);
        assert_eq!(kv.holder_mask(3), 0xff);
        assert_eq!(kv.peer_slice_units(), 100);
    }

    #[test]
    fn a_smaller_group_pulls_its_slice_minus_its_own() {
        let kv = resolved(8, 2, true);
        assert_eq!(kv.holder_mask(5), 0b0011_0000);
        assert_eq!(kv.source_slice_units(), 100);
        assert_eq!(kv.peer_slice_units(), 400);
        // 800 * (1/2 - 1/8) = 300 B in 4 * (8/2 - 1) pieces.
        assert_eq!(kv.gather_time(), Some(Time::from_us(1 + 12 + 300)));
    }
}
