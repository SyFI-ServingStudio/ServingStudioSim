//! The KV a phase-switched server (TP-N prefill, attention-DP decode) holds
//! for a request beyond its owner partition's charge, and the copy-engine
//! moves between its ranks.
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
//! Retained contexts are balanced over the `N` ranks: each keeps `1/N` of
//! the whole decode layout (MLA, indexer, kpool tail, KDA, draft window), so
//! one group-level prefix cache charges every partition `1/N` of an entry
//! ([`Self::retained_scale`]) and any rank's request can hit it. A hit
//! all-gathers the hit's per-token KV, `(N - 1)/N` of it into every rank,
//! before the prompt's first chunk ([`Self::hit_pull`]); the KDA state needs
//! no move (each rank already holds its TP-N head slice). A finished context
//! becomes balanced when the owner scatters it at decode end
//! ([`Self::scatter`], [`RetainRebalance`]).
//!
//! Every copy is priced through [`BalancedRetentionSpec::copy_time`], the one
//! copy-engine seam. Bytes are charged bytes (padding included), as a KV
//! transfer moves them; a copy's time is the busiest sender's or receiver's.

use std::sync::Arc;

use crate::arch::kv_layout::KvGrowth;
use crate::arch::PhaseSwitchKvLayout;
use crate::common::Time;
use crate::worker::kv::shared::balanced_retention::{BalancedRetentionSpec, RetainedScale};
use crate::worker::kv::shared::kv_accounting::{
    KvAccounting, KvAccountingOptions, SharedKvAccounting,
};

/// A budget the side layouts resolve against; only their per-request charges
/// are read, never their capacity.
const SIDE_LAYOUT_BUDGET_BYTES: u64 = 1 << 50;
/// Allocation block when the layout models none (vLLM's default block size).
const DEFAULT_BLOCK_TOKENS: u64 = 16;

/// How a finished context becomes balanced over the ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RetainRebalance {
    /// The non-owner ranks free their whole replica at prefill end; at decode
    /// end the owner scatters `(N - 1)/N` of the context (prompt and
    /// outputs) to its peers.
    #[default]
    ScatterAtDecodeEnd,
    /// The non-owner ranks keep their `1/N` slice of the prompt from TP
    /// prefill, charged through decode; at decode end the owner scatters
    /// only `(N - 1)/N` of the output tokens.
    KeepPrefillSlices,
}

pub const RETAIN_REBALANCE_CHOICES: [&str; 2] = ["scatter-at-decode-end", "keep-prefill-slices"];

/// A phase-switched server's KV facts beyond the owner layout, from the arch,
/// and the copy engine that moves KV between its ranks.
#[derive(Clone, Debug)]
pub struct PhaseSwitchKvConfig {
    pub layout: PhaseSwitchKvLayout,
    pub copy: BalancedRetentionSpec,
    pub retain_rebalance: RetainRebalance,
}

/// One copy-engine move: bytes the busiest rank moves and its time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CopyCost {
    pub(crate) bytes: u64,
    pub(crate) time: Time,
}

/// [`PhaseSwitchKvConfig`] resolved against one store's units.
#[derive(Clone, Debug)]
pub(crate) struct PhaseSwitchKv {
    replica: KvAccounting,
    retained: SharedKvAccounting,
    store_bytes_per_unit: u64,
    /// Charged bytes of one request's whole KDA state.
    kda_bytes: u64,
    kda_pieces: u64,
    partitions: u16,
    /// Ranks the KDA state lives on in decode: the KDA-TP group when sliced,
    /// else the owner alone.
    holders: u16,
    group: u16,
    /// Per-token parts of the replica (one contiguous piece per block each).
    per_token_parts: u64,
    block_tokens: u64,
    copy: BalancedRetentionSpec,
    retain_rebalance: RetainRebalance,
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
        let side =
            |layout| KvAccounting::resolve(layout, options.clone(), SIDE_LAYOUT_BUDGET_BYTES);
        let replica = side(&layout.replica)?;
        let kda = side(&layout.kda_state)?;
        let retained = side(&layout.retained)?;
        anyhow::ensure!(
            retained.bytes_per_unit() == store_bytes_per_unit,
            "the balanced retained layout charges {} B units, the store {} B: a group prefix \
             cache needs the same unit",
            retained.bytes_per_unit(),
            store_bytes_per_unit
        );
        let per_token_parts = layout
            .replica
            .parts
            .iter()
            .filter(|part| matches!(part.growth, KvGrowth::PerToken { .. }))
            .count() as u64;
        let block_tokens = options
            .block_tokens
            .or(layout.replica.engine.block_tokens)
            .map_or(DEFAULT_BLOCK_TOKENS, u64::from);
        Ok(Self {
            replica,
            retained: Arc::new(retained),
            store_bytes_per_unit,
            kda_bytes: kda.transfer_bytes(1),
            kda_pieces: layout.kda_state_pieces,
            partitions,
            holders: if layout.kda_sliced { group } else { 1 },
            group,
            per_token_parts,
            block_tokens,
            copy: config.copy.clone(),
            retain_rebalance: config.retain_rebalance,
        })
    }

    fn units(&self, bytes: u64) -> u64 {
        bytes.div_ceil(self.store_bytes_per_unit)
    }

    fn n(&self) -> u64 {
        u64::from(self.partitions)
    }

    pub(crate) fn retain_rebalance(&self) -> RetainRebalance {
        self.retain_rebalance
    }

    /// The group prefix cache's charges: the whole decode layout, of which
    /// each rank keeps `1/N` ([`Self::retained_scale`]).
    pub(crate) fn retained_accounting(&self) -> SharedKvAccounting {
        Arc::clone(&self.retained)
    }

    pub(crate) fn retained_scale(&self) -> RetainedScale {
        RetainedScale {
            num: 1,
            den: self.n(),
        }
    }

    /// One rank's share of a balanced context of `tokens`, in store units: a
    /// tier read's landing hold on every rank.
    pub(crate) fn balanced_units(&self, tokens: u64) -> u64 {
        self.retained_scale()
            .charge(self.retained.footprint(tokens, 0))
    }

    /// One rank's replica of a prompt reaching `context_tokens`, in store units.
    pub(crate) fn replica_units(&self, context_tokens: u64) -> u64 {
        self.units(self.replica.footprint(context_tokens, 0) * self.replica.bytes_per_unit())
    }

    /// One rank's KDA head slice under TP-N prefill, in store units.
    pub(crate) fn source_slice_units(&self) -> u64 {
        self.units(self.kda_slice_bytes())
    }

    fn kda_slice_bytes(&self) -> u64 {
        self.kda_bytes.div_ceil(self.n())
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

    /// The MLA latent, indexer keys and kpool tail of a context of `tokens`
    /// (the replica without its KDA slice).
    fn context_bytes(&self, tokens: u64) -> u64 {
        self.replica
            .transfer_bytes(tokens)
            .saturating_sub(self.kda_slice_bytes())
    }

    /// One non-owner rank's slice of a prompt it keeps through decode under
    /// [`RetainRebalance::KeepPrefillSlices`], in store units.
    pub(crate) fn prompt_slice_units(&self, prompt_tokens: u64) -> u64 {
        self.units(self.context_bytes(prompt_tokens).div_ceil(self.n()))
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

    fn cost(&self, pieces: u64, bytes: u64) -> Option<CopyCost> {
        (bytes > 0).then(|| CopyCost {
            bytes,
            time: self.copy.copy_time(pieces, bytes),
        })
    }

    /// Bytes and pieces one holder exchanges to bring the KDA state between
    /// `1/N` per rank and its decode placement, either way: `(1/b - 1/N)` of
    /// the state from (or to) the ranks outside its group.
    fn kda_rebalance(&self) -> (u64, u64) {
        let (n, b) = (self.n(), u64::from(self.holders));
        if b >= n {
            return (0, 0);
        }
        (
            (self.kda_bytes * (n - b)).div_ceil(n * b),
            self.kda_pieces * (n / b - 1),
        )
    }

    /// The KDA gather after prefill: every holder pulls its decode slice
    /// minus its own `1/N` at once, so one holder's pull sets the time;
    /// `None` when nothing moves.
    pub(crate) fn gather(&self) -> Option<CopyCost> {
        let (bytes, pieces) = self.kda_rebalance();
        self.cost(pieces, bytes)
    }

    /// Per-token pieces of a span of `tokens` exchanged with `peers` ranks.
    fn per_token_pieces(&self, tokens: u64, peers: u64) -> u64 {
        tokens.div_ceil(self.block_tokens) * self.per_token_parts * peers
    }

    /// The all-gather a prefix hit of `hit_tokens` makes before its first
    /// chunk: every rank receives the `(N - 1)/N` of the hit's per-token KV
    /// its peers keep, from each of them; the KDA state stays where it is.
    pub(crate) fn hit_pull(&self, hit_tokens: u64) -> Option<CopyCost> {
        let n = self.n();
        if hit_tokens == 0 || n == 1 {
            return None;
        }
        let per_token = self
            .replica
            .transfer_bytes(hit_tokens)
            .saturating_sub(self.replica.transfer_bytes(0));
        self.cost(
            self.per_token_pieces(hit_tokens, n - 1),
            (per_token * (n - 1)).div_ceil(n),
        )
    }

    /// The owner's scatter at decode end that leaves a context of `tokens`
    /// (`prompt_tokens` of them prefilled) balanced: `(N - 1)/N` of its MLA,
    /// indexer and kpool tail to the peers (only the outputs' under
    /// [`RetainRebalance::KeepPrefillSlices`]) and the KDA heads above `1/N`
    /// back out of the group.
    pub(crate) fn scatter(&self, prompt_tokens: u64, tokens: u64) -> Option<CopyCost> {
        let n = self.n();
        if n == 1 {
            return None;
        }
        let (context, span) = match self.retain_rebalance {
            RetainRebalance::ScatterAtDecodeEnd => (self.context_bytes(tokens), tokens),
            RetainRebalance::KeepPrefillSlices => (
                self.context_bytes(tokens)
                    .saturating_sub(self.context_bytes(prompt_tokens)),
                tokens.saturating_sub(prompt_tokens),
            ),
        };
        let (kda_bytes, kda_pieces) = self.kda_rebalance();
        self.cost(
            self.per_token_pieces(span, n - 1) + kda_pieces,
            (context * (n - 1)).div_ceil(n) + kda_bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::kv_layout::{KvCacheLayout, KvCachePart};

    fn resolved_with(
        partitions: u16,
        group: u16,
        sliced: bool,
        retain_rebalance: RetainRebalance,
    ) -> PhaseSwitchKv {
        let layout = PhaseSwitchKvLayout {
            replica: KvCacheLayout::new()
                .with_part(KvCachePart::per_token("mla", 1, crate::arch::kv_layout::KvPrecision::FP8_E4M3))
                .with_part(KvCachePart::per_request("kda", 100, crate::arch::kv_layout::KvPrecision::FP8_E4M3)),
            kda_state: KvCacheLayout::new().with_part(KvCachePart::per_request("kda", 800, crate::arch::kv_layout::KvPrecision::FP8_E4M3)),
            retained: KvCacheLayout::new()
                .with_part(KvCachePart::per_token("mla", 1, crate::arch::kv_layout::KvPrecision::FP8_E4M3))
                .with_part(KvCachePart::per_request("kda", 800, crate::arch::kv_layout::KvPrecision::FP8_E4M3)),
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
                retain_rebalance,
            },
            &KvAccountingOptions::default(),
            1,
            partitions,
        )
        .unwrap()
    }

    fn resolved(partitions: u16, group: u16, sliced: bool) -> PhaseSwitchKv {
        resolved_with(partitions, group, sliced, RetainRebalance::default())
    }

    fn time(pieces: u64, bytes: u64) -> Time {
        Time::from_us(1 + pieces + bytes)
    }

    #[test]
    fn an_owner_held_state_gathers_all_but_its_own_slice() {
        let kv = resolved(8, 8, false);
        assert_eq!(kv.holder_mask(5), 1 << 5);
        assert_eq!(kv.peer_slice_units(), 0);
        // 800 * 7/8 = 700 B from 7 sources of 4 pieces each.
        assert_eq!(kv.gather().unwrap().time, time(28, 700));
    }

    #[test]
    fn a_state_sliced_over_every_rank_moves_nothing() {
        let kv = resolved(8, 8, true);
        assert_eq!(kv.gather(), None);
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
        assert_eq!(kv.gather().unwrap().time, time(12, 300));
    }

    #[test]
    fn a_hit_all_gathers_seven_eighths_of_its_per_token_kv() {
        let kv = resolved(8, 8, true);
        // 32 one-byte tokens: 28 B into each rank, two blocks from 7 peers.
        assert_eq!(
            kv.hit_pull(32),
            Some(CopyCost {
                bytes: 28,
                time: time(14, 28)
            })
        );
        assert_eq!(kv.hit_pull(0), None);
        // Each rank keeps an eighth of the 32 B + 800 B context.
        assert_eq!(kv.balanced_units(32), 104);
    }

    #[test]
    fn the_decode_end_scatter_moves_what_balancing_needs() {
        // Sliced over all eight: only the per-token KV and kpool tail move.
        let kv = resolved(8, 8, true);
        assert_eq!(kv.scatter(16, 48).unwrap().bytes, 42);
        // Owner-held KDA also sends 7/8 of the state.
        let kv = resolved(8, 8, false);
        assert_eq!(kv.scatter(16, 48).unwrap().bytes, 42 + 700);
        // Prompt slices kept: only the 32 output tokens move.
        let kv = resolved_with(8, 8, true, RetainRebalance::KeepPrefillSlices);
        assert_eq!(kv.scatter(16, 48).unwrap().bytes, 28);
        assert_eq!(kv.prompt_slice_units(16), 2);
    }
}
