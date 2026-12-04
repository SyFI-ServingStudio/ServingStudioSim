//! Host DRAM and SSD tiers behind one partition's HBM prefix cache.
//!
//! A tier is an LRU of session contexts, sized and read per GPU: every GPU of
//! the partition keeps its own slice of each token (a pipeline stage its
//! layers' KV), so capacity and read time are one GPU's bytes over one GPU's
//! capacity and link, and all GPUs read their slices in parallel. Tiers are
//! ordered fastest first.
//!
//! A write-through tier ([`TierWrites::EveryContext`]) receives every finished
//! context, as LMCache and vLLM's offloading connector store a request's KV
//! when it finishes, and evicts on its own. A victim tier
//! ([`TierWrites::Evictions`]) receives a session's context only when the tier
//! above it (above the fastest tier: HBM's prefix cache) evicts it or cannot
//! hold it, merged into its own entry for the session: both are prefixes of
//! the session's latest context, so the merge is the longer context with the
//! states the retention keeps among both. An entry that already holds all of
//! it is only refreshed. A read back into HBM leaves the read tier's entry in
//! place, refreshed, unless the tier is exclusive
//! ([`TierWrites::EvictionsExclusive`]), whose read releases it. A read passes
//! through every faster write-through tier, which keeps a copy; a faster victim
//! tier receives the context only when the tier above it evicts it. A session
//! request's admission cuts each victim entry to what that request shares with
//! it ([`TierChain::cut`]), so it stays a prefix of the session's latest
//! context.
//!
//! Units are tier tokens: one GPU's context bytes per token
//! ([`TierBytes::per_token`]). An entry also charges one state for its end and
//! one for each earlier round-end state it keeps, each
//! [`TierBytes::state_tokens`]. An entry is one unit: a tier evicts whole least
//! recently used entries, and whatever moves an entry moves all its states.
//! Where an entry can be resumed follows its [`ResumePositions`], as in HBM,
//! else its latest kept state at or before the prompt's end.
//!
//! A tier may store states compressed ([`TierStateOptions::compression_ratio`]),
//! encoded and decoded by the host CPU (its time not modeled) while HBM keeps
//! them whole: a state then costs its stored size in each tier's capacity,
//! writes and the SSD channel, and its decoded size on DRAM's channel (the
//! host-to-GPU copy) and in HBM's loading area.
//!
//! Reads queue FIFO on one channel per tier (its read bandwidth). A read moves
//! the KV HBM lacks and, of the entry's states at or before the hit, only those
//! that survive the round it serves ([`StateRetention::survivors`]): the state
//! it resumes from and the latest earlier ones still kept once the round adds
//! its own (`added_per_round`, the HBM prefix cache's value, passed in by the
//! store: its pass's end, and with a decode run elsewhere the handed-back
//! decode's end). Writes are free: only counted.
//!
//! With anchors kept in place ([`TierStateOptions::anchors_in_place`]), an
//! anchor ([`StateRetention::anchors`]: a kept state that is neither the
//! latest handed-back decode's end nor the latest pass's end) is immutable,
//! written once, to the tier its entry first lands in below HBM, and stays
//! there. A read moves only the state it resumes from (an anchor only when an
//! inside round resumes from it), so the anchors that survive the round stay
//! in the read tier: an exclusive tier then keeps the entry cut to its latest
//! surviving anchor, with that anchor's KV prefix, instead of releasing it,
//! and an inclusive tier drops the states below the hit that no longer
//! survive. A demotion does not rewrite an anchor: a tier evicting an entry
//! passes it down without its anchors (an entry of anchors alone, nothing),
//! and a victim tier is not written an anchor another tier already holds for
//! the session.
//!
//! A finished round whose context goes past its prompt (outputs decoded, here
//! or elsewhere) is written with a state at the prompt's end beside the one at
//! the context's end, a handed-back decode's ([`TierChain::store_round`]).
//!
//! Staged loading ([`TierChain::set_loading_area`]) puts reads through loading
//! areas, each a fraction of its tier: HBM's, in tier tokens, which every read
//! lands in, and with an SSD behind DRAM, DRAM's, carved out of DRAM's
//! capacity, where an SSD read lands before it hops on to HBM on DRAM's
//! channel. A read may start in an area it fits in, or in an empty one (a read
//! larger than the whole area); it holds its share until the store gives it
//! back.

use std::cell::{Ref, RefMut};
use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;

use serde::Serialize;

use crate::arch::kv_layout::{KvCacheLayout, KvGrowth};
use crate::common::{IdMap, Time};

use super::kv_accounting::ResumePositions;
use super::shared_pool::SharedDramPool;
use super::state_retention::{normalize, RoundState, StateRetention, StateTag};

/// What a tier is written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TierWrites {
    /// Every finished context, as it finishes (write-through).
    #[default]
    EveryContext,
    /// Only what the tier above evicts or cannot hold (a victim tier).
    Evictions,
    /// A victim tier whose read moves the entry into HBM and releases it, so
    /// it holds only what HBM lacks.
    EvictionsExclusive,
}

impl TierWrites {
    /// Whether the tier is the victim tier of the one above it.
    pub fn is_victim(self) -> bool {
        self != Self::EveryContext
    }
}

/// One tier's size and read bandwidth per GPU, and what it is written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierSpec {
    pub name: &'static str,
    pub capacity_gb: f64,
    pub read_gb_per_s: f64,
    pub writes: TierWrites,
}

/// How long one GPU's tier channel takes to move `bytes` at `gb_per_s`: the
/// host-to-GPU copy (DRAM over PCIe, SSD over NVMe), and a shared DRAM
/// pool's host-link copy on the segment's node. The one place a measured
/// copy-engine cost would replace the bandwidth.
pub(super) fn tier_channel_time(bytes: f64, gb_per_s: f64) -> Time {
    Time::from_s(bytes / (gb_per_s * 1e9))
}

/// The host DRAM tier's name: its channel is the host-to-GPU copy, which
/// moves a state decoded.
pub const DRAM_TIER: &str = "dram";

/// How tiers move recurrent states, beside the retention that picks them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierStateOptions {
    /// Tiers store a state over this ratio, rounded up; `1`: as HBM holds it.
    pub compression_ratio: f64,
    /// Each anchor stays in the tier it first lands in; needs
    /// [`StateRetention::Anchors`].
    pub anchors_in_place: bool,
}

impl Default for TierStateOptions {
    fn default() -> Self {
        Self {
            compression_ratio: 1.0,
            anchors_in_place: false,
        }
    }
}

impl TierStateOptions {
    /// A state of `bytes` as the tiers store it.
    pub fn stored_state_bytes(self, bytes: u64) -> u64 {
        if self.compression_ratio == 1.0 {
            bytes
        } else {
            (bytes as f64 / self.compression_ratio).ceil() as u64
        }
    }
}

/// One GPU's bytes a tier stores per context token and per recurrent state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TierBytes {
    pub per_token: u64,
    pub state: u64,
}

impl TierBytes {
    /// One state in tier tokens, rounded up.
    pub fn state_tokens(self) -> u64 {
        self.tokens_of(self.state)
    }

    /// `bytes` in tier tokens, rounded up.
    fn tokens_of(self, bytes: u64) -> u64 {
        bytes.div_ceil(self.per_token.max(1))
    }

    /// A one-GPU layout's bytes: its shared-pool per-token parts, and the
    /// model's own bytes (no padding) of its prefix-reusable per-request pool
    /// parts. A part outside the shared pool is never tiered.
    pub fn of_layout(layout: &KvCacheLayout) -> Self {
        Self {
            per_token: layout.per_token_bytes(),
            state: layout
                .pool_parts()
                .filter(|part| part.prefix_reusable && part.growth == KvGrowth::PerRequest)
                .map(|part| part.bytes_per_entry)
                .sum(),
        }
    }

    /// What one of the `ranks` GPUs a partition's bytes are spread over
    /// stores, each rounded up: an attention DP rank's TP group.
    pub fn per_gpu(self, ranks: u16) -> Self {
        let ranks = u64::from(ranks.max(1));
        Self {
            per_token: self.per_token.div_ceil(ranks),
            state: self.state.div_ceil(ranks),
        }
    }

    /// What one GPU of a pipeline stores and reads, from each stage's layout
    /// in order ([`Self::of_layout`] folded by [`Self::of_stages`]).
    pub fn of_pipeline<'a>(
        stages: impl IntoIterator<Item = &'a KvCacheLayout>,
        balanced: bool,
    ) -> Self {
        let stages: Vec<TierBytes> = stages.into_iter().map(Self::of_layout).collect();
        Self::of_stages(&stages, balanced)
    }

    /// What one GPU of a pipeline reads, given each stage's bytes: the first
    /// stage with the most bytes per token, or with `balanced` the stages'
    /// means, each rounded up.
    pub fn of_stages(stages: &[TierBytes], balanced: bool) -> Self {
        if balanced {
            let depth = stages.len().max(1) as u64;
            return Self {
                per_token: stages
                    .iter()
                    .map(|s| s.per_token)
                    .sum::<u64>()
                    .div_ceil(depth),
                state: stages.iter().map(|s| s.state).sum::<u64>().div_ceil(depth),
            };
        }
        stages
            .iter()
            .fold(None::<TierBytes>, |best, &stage| match best {
                Some(best) if best.per_token >= stage.per_token => Some(best),
                _ => Some(stage),
            })
            .unwrap_or_default()
    }
}

/// The loading area a staged read lands in first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadingQueue {
    /// HBM's: a read from the fastest tier, or from SSD without a DRAM area.
    Hbm,
    /// DRAM's: an SSD read, which then hops on to HBM's.
    Dram,
}

/// What a staged read holds in the loading areas, in tier tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedCharge {
    pub queue: LoadingQueue,
    /// In HBM's area: what lands in HBM.
    pub(crate) landed: u64,
    /// In DRAM's area (an SSD read): what the tier reads.
    pub(crate) read: u64,
}

impl StagedCharge {
    /// Its share of `queue`'s area.
    fn in_area(self, queue: LoadingQueue) -> u64 {
        match queue {
            LoadingQueue::Hbm => self.landed,
            LoadingQueue::Dram => self.read,
        }
    }
}

/// Room staged reads land in, in tier tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LoadingArea {
    size: u64,
    used: u64,
}

impl LoadingArea {
    /// Whether a read of `charge` may start: it fits, or the area is empty.
    fn fits(self, charge: u64) -> bool {
        self.used == 0 || self.used + charge <= self.size
    }
}

#[derive(Clone, Copy, Debug)]
struct LoadingAreas {
    fraction: f64,
    hbm: LoadingArea,
    /// Size 0 without an SSD behind DRAM.
    dram: LoadingArea,
}

/// A chain's loading areas, for `kv_cache.json`; in tier tokens.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct LoadingReport {
    pub fraction: f64,
    pub hbm_area: u64,
    pub dram_area: u64,
}

/// A finished request's context, as a write-through tier stores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoundContext {
    /// Where the context can be resumed; its end is the context.
    pub(crate) positions: ResumePositions,
    /// Where its prompt ended: the context's end, or before it when outputs
    /// were decoded past it.
    pub(crate) prompt_end: u64,
    /// Tokens it shares with the session's previous context.
    pub(crate) shared: u64,
}

/// A context leaving HBM or a tier for the tier behind it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LeavingContext {
    pub(crate) session_id: u32,
    pub(crate) positions: ResumePositions,
    /// The state at `positions.end()`.
    pub(crate) end: StateTag,
    /// Round-end states below the end, ascending.
    pub(crate) earlier: Vec<RoundState>,
}

/// Where a lookup found a session's context, and how much of it resumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TierHit {
    pub(crate) tier: usize,
    pub(crate) tokens: u64,
}

/// A read started on a tier's channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TierRead {
    pub(crate) started: Time,
    pub(crate) ready: Time,
    /// Where the read context can be resumed; its end is the hit.
    pub(crate) positions: ResumePositions,
    /// The state at the hit.
    pub(crate) end: StateTag,
    /// The earlier states it moves below the hit, ascending.
    pub(crate) earlier: Vec<RoundState>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TierCounters {
    pub(crate) stored_entries: u64,
    /// Tokens newly written: each store writes only what the session's
    /// previous entry in the tier did not hold.
    pub(crate) written_tokens: u64,
    /// States newly written (an end or earlier state the entry did not hold).
    pub(crate) written_states: u64,
    pub(crate) evicted_entries: u64,
    pub(crate) evicted_tokens: u64,
    pub(crate) loads: u64,
    /// Context tokens reads moved (what HBM lacked).
    pub(crate) loaded_tokens: u64,
    pub(crate) loaded_states: u64,
    /// Entries an exclusive tier's reads released.
    pub(crate) released_entries: u64,
}

/// One tier at the end of a run, for `kv_cache.json`. Units are tier tokens
/// (one GPU's per-token bytes).
#[derive(Clone, Debug, Serialize)]
pub struct TierReport {
    pub tier: &'static str,
    pub writes: TierWrites,
    pub capacity_gb: f64,
    pub read_gb_per_s: f64,
    pub capacity_units: u64,
    pub used_units: u64,
    /// Context tokens of the entries it holds.
    pub used_tokens: u64,
    /// Earlier round-end states its entries hold.
    pub earlier_states: u64,
    /// Session requests admitted after reading from it, and their hits.
    pub hit_requests: u64,
    pub hit_tokens: u64,
    #[serde(flatten)]
    pub counters: TierCounters,
    /// A shared DRAM pool's segment: the units and counters above are this
    /// member's segment's (summing the members counts the pool once);
    /// absent for a private tier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_pool: Option<SharedPoolSegment>,
}

/// Which shared-pool segment a [`TierReport`] is.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct SharedPoolSegment {
    /// The member (prefill instance, in replica order) contributing it.
    pub member: usize,
    /// Members in the pool.
    pub members: usize,
    /// Its node (NVLink domain).
    pub node: Option<u16>,
}

/// What happened to a tier's entry for a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TierEventKind {
    /// Write-through of a finished context.
    WriteThrough,
    /// What the tier above evicted or could not hold.
    Victim,
    /// A copy of a read from a slower tier passing through.
    ReadCopy,
    /// A pre-run context put into the slowest tier.
    WarmStart,
    /// Least recently used eviction.
    Evict,
    /// A context larger than the tier: the previous entry is dropped and
    /// nothing is written.
    TooLarge,
    /// The session's next request shares less than the entry holds.
    Cut,
    /// A stale copy dropped for a newer context of the session (a PD decode's
    /// write-back, [`TierChain::invalidate`]).
    Invalidate,
    /// A PD decode's finished round put into a shared pool
    /// ([`TierChain::put_round`]).
    Writeback,
    /// A read of the entry's first `hit_tokens`.
    Read,
    /// A staged SSD read of `hit_tokens` moving on from DRAM's loading area
    /// to HBM's, on DRAM's channel; the entry is unchanged.
    Hop,
}

/// One entry change, for the prefix-cache event log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TierEvent {
    pub(crate) tier: usize,
    pub(crate) kind: TierEventKind,
    pub(crate) session_id: u32,
    pub(crate) entry_tokens_before: u64,
    pub(crate) entry_tokens_after: u64,
    /// Context tokens and tier tokens the tier holds, before and after.
    pub(crate) used_tokens_before: u64,
    pub(crate) used_tokens_after: u64,
    pub(crate) used_units_before: u64,
    pub(crate) used_units_after: u64,
    /// Reads: the hit and when it lands.
    pub(crate) hit_tokens: u64,
    pub(crate) ready: Option<Time>,
}

#[derive(Clone, Debug)]
pub(super) struct TierEntry {
    positions: ResumePositions,
    /// The state at `positions.end()`.
    end: StateTag,
    /// Earlier round-end states, ascending, each below the end.
    earlier: Vec<RoundState>,
    /// LRU stamp.
    stamp: u64,
    /// Anchors in place: what an exclusive tier keeps of an entry a read
    /// moved into HBM, every state an anchor.
    anchors_only: bool,
    /// The segment holding it: a shared pool's (`shared_pool.rs`); 0 in a
    /// private tier.
    pub(super) segment: usize,
    /// When its bytes are in place: a write over the fabric, or a decode's
    /// write-back still on its way, lands then; a read cannot start before.
    /// `ZERO` for a write that is free.
    available: Time,
}

impl TierEntry {
    pub(super) fn tokens(&self) -> u64 {
        self.positions.end()
    }

    /// Its states, the end's last.
    fn states(&self) -> impl Iterator<Item = RoundState> + '_ {
        self.earlier
            .iter()
            .copied()
            .chain(std::iter::once(RoundState {
                at: self.tokens(),
                tag: self.end,
            }))
    }

    /// The state a prompt sharing `declared` tokens resumes from: the largest
    /// position at or below it, else the latest earlier state there.
    pub(super) fn resume_state(&self, declared: u64) -> Option<RoundState> {
        let at = self.positions.floor(declared);
        if at > 0 {
            return Some(RoundState { at, tag: self.end });
        }
        self.earlier
            .iter()
            .rev()
            .copied()
            .find(|state| state.at <= declared)
    }

    /// Its positions cut at `last`, an earlier state or one of its positions.
    fn positions_cut_at(&self, last: u64) -> ResumePositions {
        if self.positions.floor(last) == last {
            self.positions.truncated(last)
        } else {
            ResumePositions::at_state(last)
        }
    }
}

/// One shared-pool segment: the DRAM one pool member (a prefill instance)
/// contributes, in tier tokens.
#[derive(Clone, Copy, Debug)]
pub(super) struct Segment {
    pub(super) capacity: u64,
    pub(super) used: u64,
    /// The node (NVLink domain) whose host holds it; `None` until known.
    pub(super) node: Option<u16>,
    /// Context tokens and earlier states of the entries it holds.
    pub(super) used_tokens: u64,
    pub(super) earlier_states: u64,
    /// What happened to its entries, whoever did it; the segments' counters
    /// sum to the pool's.
    pub(super) counters: TierCounters,
}

impl Segment {
    fn free(self) -> u64 {
        self.capacity.saturating_sub(self.used)
    }
}

/// Where a write into a shared pool comes from, for its placement: the
/// writer's own segment, if it contributes one, and its node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WriterSite {
    pub(super) own: Option<usize>,
    pub(super) node: Option<u16>,
}

pub(super) struct Tier {
    spec: TierSpec,
    /// Tier tokens.
    pub(super) capacity: u64,
    pub(super) used: u64,
    used_tokens: u64,
    pub(super) entries: IdMap<u32, TierEntry>,
    lru: BTreeMap<u64, u32>,
    earlier_states: u64,
    next_stamp: u64,
    /// When the read channel is next free. A shared pool's channels are its
    /// readers' own (`shared_pool.rs`), not this one.
    channel_free: Time,
    counters: TierCounters,
    /// A shared pool's segments, whose capacities sum to `capacity`; empty
    /// for a private tier.
    pub(super) segments: Vec<Segment>,
}

impl Tier {
    fn new(spec: TierSpec, per_token: f64) -> Self {
        assert!(
            spec.capacity_gb > 0.0 && spec.read_gb_per_s > 0.0,
            "prefix tier {} needs a positive size and bandwidth",
            spec.name
        );
        Tier {
            spec,
            capacity: (spec.capacity_gb * 1e9 / per_token) as u64,
            used: 0,
            used_tokens: 0,
            entries: IdMap::default(),
            lru: BTreeMap::new(),
            earlier_states: 0,
            next_stamp: 0,
            channel_free: Time::ZERO,
            counters: TierCounters::default(),
            segments: Vec::new(),
        }
    }

    pub(super) fn spec(&self) -> TierSpec {
        self.spec
    }

    fn charge(&self, tokens: u64, states: usize, state_tokens: u64) -> u64 {
        tokens + states as u64 * state_tokens
    }

    /// The largest entry it can hold: its capacity, or its largest segment's.
    fn largest(&self) -> u64 {
        self.segments
            .iter()
            .map(|segment| segment.capacity)
            .max()
            .unwrap_or(self.capacity)
    }

    /// Where an entry of `charge` tier tokens written from `site` goes, if it
    /// fits now. A private tier: itself, when it has room. A shared pool: the
    /// writer's own segment when it has room; else, for a writer without one
    /// (a PD decode), the least full segment on its node with room; else the
    /// least full segment with room. Least full is the lowest used fraction,
    /// ties to the lower segment.
    fn place(&self, site: WriterSite, charge: u64) -> Option<usize> {
        if self.segments.is_empty() {
            return (self.used + charge <= self.capacity).then_some(0);
        }
        if let Some(own) = site.own {
            if self.segments[own].free() >= charge {
                return Some(own);
            }
        }
        let least_full = |on_node: bool| {
            self.segments
                .iter()
                .enumerate()
                .filter(|(_, segment)| segment.free() >= charge && segment.capacity > 0)
                .filter(|(_, segment)| {
                    !on_node || (site.node.is_some() && segment.node == site.node)
                })
                .min_by(|(a, x), (b, y)| {
                    (u128::from(x.used) * u128::from(y.capacity))
                        .cmp(&(u128::from(y.used) * u128::from(x.capacity)))
                        .then(a.cmp(b))
                })
                .map(|(index, _)| index)
        };
        if site.own.is_none() {
            if let Some(segment) = least_full(true) {
                return Some(segment);
            }
        }
        least_full(false)
    }

    /// Update the counters of the tier and, in a shared pool, of `segment`.
    fn count(&mut self, segment: usize, update: impl Fn(&mut TierCounters)) {
        update(&mut self.counters);
        if let Some(segment) = self.segments.get_mut(segment) {
            update(&mut segment.counters);
        }
    }

    fn touch(&mut self, session_id: u32) {
        if let Some(entry) = self.entries.get_mut(&session_id) {
            self.lru.remove(&entry.stamp);
            entry.stamp = self.next_stamp;
            self.lru.insert(self.next_stamp, session_id);
            self.next_stamp += 1;
        }
    }

    fn insert(&mut self, session_id: u32, entry: TierEntry, state_tokens: u64) {
        let charge = self.charge(entry.tokens(), 1 + entry.earlier.len(), state_tokens);
        self.used += charge;
        if let Some(segment) = self.segments.get_mut(entry.segment) {
            segment.used += charge;
            segment.used_tokens += entry.tokens();
            segment.earlier_states += entry.earlier.len() as u64;
        }
        self.used_tokens += entry.tokens();
        self.earlier_states += entry.earlier.len() as u64;
        self.lru.insert(entry.stamp, session_id);
        self.entries.insert(session_id, entry);
    }

    fn remove(&mut self, session_id: u32, state_tokens: u64) -> Option<TierEntry> {
        let entry = self.entries.remove(&session_id)?;
        self.lru.remove(&entry.stamp);
        self.earlier_states -= entry.earlier.len() as u64;
        let charge = self.charge(entry.tokens(), 1 + entry.earlier.len(), state_tokens);
        self.used -= charge;
        if let Some(segment) = self.segments.get_mut(entry.segment) {
            segment.used -= charge;
            segment.used_tokens -= entry.tokens();
            segment.earlier_states -= entry.earlier.len() as u64;
        }
        self.used_tokens -= entry.tokens();
        Some(entry)
    }

    /// Keep the session's entry, `entry` as it was, as `states` (ascending,
    /// the last its end): its context cut there, with only these states (all
    /// anchors when `anchors_only`). Writes nothing; the entry becomes the
    /// most recently used, in its segment.
    fn keep_only(
        &mut self,
        session_id: u32,
        entry: &TierEntry,
        mut states: Vec<RoundState>,
        anchors_only: bool,
        state_tokens: u64,
    ) {
        self.remove(session_id, state_tokens);
        let Some(end) = states.pop() else {
            return;
        };
        let stamp = self.take_stamp();
        self.insert(
            session_id,
            TierEntry {
                positions: entry.positions_cut_at(end.at),
                end: end.tag,
                earlier: states,
                stamp,
                anchors_only,
                segment: entry.segment,
                available: entry.available,
            },
            state_tokens,
        );
    }

    fn take_stamp(&mut self) -> u64 {
        let stamp = self.next_stamp;
        self.next_stamp += 1;
        stamp
    }
}

/// Where one of a chain's tiers lives.
enum TierSlot {
    /// The chain's own.
    Own(Tier),
    /// In the shared pool the chain is a member of: the pool's DRAM, or a
    /// member's SSD.
    Pool(PoolTier),
}

/// A tier a shared pool holds ([`SharedTierPool`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolTier {
    Dram,
    Ssd,
}

/// A tier one of the chain's operations acts on: `tier` in the chain's order
/// as pool member `member` sees it. Every member's chain lists the same tiers
/// (the pool's DRAM, then its own SSD), so `member` picks whose SSD; a
/// private chain is member 0 of no pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Loc {
    tier: usize,
    member: usize,
}

/// A tier, borrowed from the chain or from its shared pool.
enum TierRef<'a> {
    Own(&'a Tier),
    Pool(Ref<'a, Tier>),
}

impl std::ops::Deref for TierRef<'_> {
    type Target = Tier;
    fn deref(&self) -> &Tier {
        match self {
            TierRef::Own(tier) => tier,
            TierRef::Pool(tier) => tier,
        }
    }
}

enum TierMut<'a> {
    Own(&'a mut Tier),
    Pool(RefMut<'a, Tier>),
}

impl std::ops::Deref for TierMut<'_> {
    type Target = Tier;
    fn deref(&self) -> &Tier {
        match self {
            TierMut::Own(tier) => tier,
            TierMut::Pool(tier) => tier,
        }
    }
}

impl std::ops::DerefMut for TierMut<'_> {
    fn deref_mut(&mut self) -> &mut Tier {
        match self {
            TierMut::Own(tier) => tier,
            TierMut::Pool(tier) => tier,
        }
    }
}

/// One partition's DRAM/SSD tiers, fastest first.
pub(crate) struct TierChain {
    tiers: Vec<TierSlot>,
    /// Each tier's spec, in order (a pooled tier's too, so reading one needs
    /// no borrow of the pool).
    specs: Vec<TierSpec>,
    bytes: TierBytes,
    /// One state in tier tokens, as the tiers store it.
    state_tokens: u64,
    /// One state in tier tokens, decoded as HBM holds it.
    decoded_state_tokens: u64,
    retention: StateRetention,
    /// Round-end states a round adds to its context: its pass's end, and with
    /// a decode run elsewhere the handed-back decode's end. A read moves only
    /// the states that survive that many more, as an HBM take keeps
    /// ([`super::prefix_cache::PrefixCache::states_added_per_round`]).
    added_per_round: u32,
    options: TierStateOptions,
    /// Staged loading; `None`: reads land straight in HBM.
    loading: Option<LoadingAreas>,
    /// Entry changes since the last [`Self::take_events`], when recorded. A
    /// pool member's are kept by the pool instead, since another member may
    /// change its SSD.
    events: Option<Vec<TierEvent>>,
    /// The shared DRAM pool this chain's DRAM tier is, and its member index
    /// there; `None` with private tiers (member 0 of nothing).
    pool: Option<SharedDramPool>,
    member: usize,
}

impl TierChain {
    pub(crate) fn new(
        specs: &[TierSpec],
        bytes: TierBytes,
        retention: StateRetention,
        added_per_round: u32,
        options: TierStateOptions,
    ) -> Self {
        assert!(
            added_per_round >= 1,
            "a round leaves at least its pass's end state"
        );
        assert!(
            options.compression_ratio.is_finite() && options.compression_ratio >= 1.0,
            "a tier state compression ratio is finite and >= 1"
        );
        assert!(
            !options.anchors_in_place || matches!(retention, StateRetention::Anchors { .. }),
            "anchors in place need anchor retention"
        );
        let per_token = bytes.per_token.max(1) as f64;
        let tiers = specs
            .iter()
            .map(|&spec| TierSlot::Own(Tier::new(spec, per_token)))
            .collect();
        Self {
            tiers,
            specs: specs.to_vec(),
            bytes,
            state_tokens: bytes.tokens_of(options.stored_state_bytes(bytes.state)),
            decoded_state_tokens: bytes.state_tokens(),
            retention,
            added_per_round,
            options,
            loading: None,
            events: None,
            pool: None,
            member: 0,
        }
    }

    /// [`Self::new`] as a member of the shared DRAM `pool`: the first spec,
    /// DRAM's, is this member's segment of the pool (its size per GPU, the
    /// pool's bandwidth and write mode), and the SSD behind it, if any, is
    /// kept by the pool, so another member's DRAM evictions can demote to it.
    /// Every member stores the same bytes per token and state.
    pub(crate) fn pooled(
        specs: &[TierSpec],
        bytes: TierBytes,
        retention: StateRetention,
        added_per_round: u32,
        options: TierStateOptions,
        pool: &SharedDramPool,
    ) -> Self {
        assert!(
            specs.first().is_some_and(|spec| spec.name == DRAM_TIER) && specs.len() <= 2,
            "a shared pool member's tiers are the pool's DRAM, then its own SSD"
        );
        let mut chain = Self::new(specs, bytes, retention, added_per_round, options);
        let mut owned = std::mem::take(&mut chain.tiers)
            .into_iter()
            .map(|slot| match slot {
                TierSlot::Own(tier) => tier,
                TierSlot::Pool(_) => unreachable!("a new chain owns its tiers"),
            });
        let dram = owned.next().expect("checked above");
        let ssd = owned.next();
        chain.tiers = std::iter::once(TierSlot::Pool(PoolTier::Dram))
            .chain(ssd.is_some().then_some(TierSlot::Pool(PoolTier::Ssd)))
            .collect();
        chain.member = pool.borrow_mut().join(dram, ssd, bytes, chain.state_tokens);
        chain.pool = Some(Rc::clone(pool));
        chain
    }

    /// The shared pool, for a pooled tier.
    fn pool(&self) -> &SharedDramPool {
        self.pool.as_ref().expect("a pooled tier has a pool")
    }

    /// `tier` as this chain's own member sees it.
    fn at(&self, tier: usize) -> Loc {
        Loc {
            tier,
            member: self.member,
        }
    }

    fn tier(&self, loc: Loc) -> TierRef<'_> {
        match &self.tiers[loc.tier] {
            TierSlot::Own(tier) => TierRef::Own(tier),
            TierSlot::Pool(which) => {
                let which = *which;
                TierRef::Pool(Ref::map(self.pool().borrow(), |pool| {
                    pool.tier(which, loc.member)
                }))
            }
        }
    }

    fn tier_mut(&mut self, loc: Loc) -> TierMut<'_> {
        if let TierSlot::Pool(which) = self.tiers[loc.tier] {
            return TierMut::Pool(RefMut::map(self.pool().borrow_mut(), |pool| {
                pool.tier_mut(which, loc.member)
            }));
        }
        match &mut self.tiers[loc.tier] {
            TierSlot::Own(tier) => TierMut::Own(tier),
            TierSlot::Pool(_) => unreachable!("matched above"),
        }
    }

    /// Whether `tier` is the shared pool's DRAM.
    fn is_pool_dram(&self, tier: usize) -> bool {
        matches!(self.tiers.get(tier), Some(TierSlot::Pool(PoolTier::Dram)))
    }

    /// When `tier`'s read channel for this chain is next free: a shared
    /// pool's is this member's host link.
    fn channel_free(&self, tier: usize) -> Time {
        if self.is_pool_dram(tier) {
            self.pool().borrow().channel_free(self.member)
        } else {
            self.tier(self.at(tier)).channel_free
        }
    }

    fn set_channel_free(&mut self, tier: usize, free: Time) {
        if self.is_pool_dram(tier) {
            let member = self.member;
            self.pool().borrow_mut().set_channel_free(member, free);
        } else {
            let loc = self.at(tier);
            self.tier_mut(loc).channel_free = free;
        }
    }

    /// Where a write from this chain's own member lands in a shared pool.
    fn own_site(&self) -> WriterSite {
        match &self.pool {
            Some(pool) => pool.borrow().member_site(self.member),
            None => WriterSite::default(),
        }
    }

    /// Stage reads through loading areas: HBM's, `hbm_area_bytes` per GPU,
    /// and with an SSD behind DRAM, DRAM's, `fraction` of DRAM taken out of
    /// its capacity (a shared pool's: out of this member's segment).
    pub(crate) fn set_loading_area(&mut self, fraction: f64, hbm_area_bytes: u64) {
        assert!(
            fraction > 0.0 && fraction < 0.5,
            "a loading area is a fraction in (0, 0.5)"
        );
        let dram = if self.tiers.len() == 2 {
            if self.is_pool_dram(0) {
                let member = self.member;
                self.pool().borrow_mut().carve(member, fraction)
            } else {
                let loc = self.at(0);
                let mut tier = self.tier_mut(loc);
                let size = (tier.capacity as f64 * fraction) as u64;
                tier.capacity -= size;
                size
            }
        } else {
            0
        };
        self.loading = Some(LoadingAreas {
            fraction,
            hbm: LoadingArea {
                size: hbm_area_bytes / self.bytes.per_token.max(1),
                used: 0,
            },
            dram: LoadingArea {
                size: dram,
                used: 0,
            },
        });
    }

    /// Whether reads stage through loading areas.
    pub(crate) fn is_staged(&self) -> bool {
        self.loading.is_some()
    }

    /// What a staged read from `tier` of `kv` context tokens and `states`
    /// states holds in the loading areas: an SSD read lands in DRAM's area
    /// when there is one, every other read in HBM's. `None` without staged
    /// loading.
    pub(crate) fn staged_charge(&self, tier: usize, kv: u64, states: u64) -> Option<StagedCharge> {
        let loading = self.loading?;
        let queue = if tier == 1 && loading.dram.size > 0 {
            LoadingQueue::Dram
        } else {
            LoadingQueue::Hbm
        };
        Some(StagedCharge {
            queue,
            landed: self.landed_units_of(kv, states),
            read: self.read_units_of(tier, kv, states),
        })
    }

    fn area(&self, queue: LoadingQueue) -> LoadingArea {
        let loading = self.loading.expect("staged loading");
        match queue {
            LoadingQueue::Hbm => loading.hbm,
            LoadingQueue::Dram => loading.dram,
        }
    }

    fn area_mut(&mut self, queue: LoadingQueue) -> &mut LoadingArea {
        let loading = self.loading.as_mut().expect("staged loading");
        match queue {
            LoadingQueue::Hbm => &mut loading.hbm,
            LoadingQueue::Dram => &mut loading.dram,
        }
    }

    /// Whether `queue`'s area has room for the read `charge` describes.
    pub(crate) fn area_fits(&self, queue: LoadingQueue, charge: StagedCharge) -> bool {
        self.area(queue).fits(charge.in_area(queue))
    }

    /// The read `charge` describes takes its share of `queue`'s area.
    pub(crate) fn take_area(&mut self, queue: LoadingQueue, charge: StagedCharge) {
        self.area_mut(queue).used += charge.in_area(queue);
    }

    /// The read `charge` describes gives its share of `queue`'s area back.
    pub(crate) fn release_area(&mut self, queue: LoadingQueue, charge: StagedCharge) {
        self.area_mut(queue).used -= charge.in_area(queue);
    }

    /// Hop an SSD read of `hit_tokens` from DRAM's area on to HBM's: queue
    /// what it lands on DRAM's channel behind its earlier reads; returns when
    /// it lands. Counts no tier access.
    pub(crate) fn hop(
        &mut self,
        session_id: u32,
        hit_tokens: u64,
        charge: StagedCharge,
        now: Time,
    ) -> Time {
        let per_token = self.bytes.per_token.max(1) as f64;
        let loc = self.at(0);
        let before = self.used(loc);
        let started = self.channel_free(0).max(now);
        let ready = started
            + tier_channel_time(
                charge.landed as f64 * per_token,
                self.specs[0].read_gb_per_s,
            );
        self.set_channel_free(0, ready);
        let entry_tokens = self
            .tier(loc)
            .entries
            .get(&session_id)
            .map_or(0, TierEntry::tokens);
        self.log(
            loc,
            TierEventKind::Hop,
            session_id,
            (entry_tokens, entry_tokens),
            before,
            hit_tokens,
            Some(ready),
        );
        ready
    }

    pub(crate) fn loading_report(&self) -> Option<LoadingReport> {
        self.loading.map(|loading| LoadingReport {
            fraction: loading.fraction,
            hbm_area: loading.hbm.size,
            dram_area: loading.dram.size,
        })
    }

    /// Keep every entry change from now on, for [`Self::take_events`].
    pub(crate) fn record_events(&mut self) {
        match &self.pool {
            Some(pool) => pool.borrow_mut().record_events(self.member),
            None => {
                self.events.get_or_insert_with(Vec::new);
            }
        }
    }

    /// The entry changes since the last call. A pool member's include what
    /// another member did to its SSD (a demotion, an invalidation) since.
    pub(crate) fn take_events(&mut self) -> Vec<TierEvent> {
        match &self.pool {
            Some(pool) => pool.borrow_mut().take_events(self.member),
            None => self.events.as_mut().map(std::mem::take).unwrap_or_default(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.tiers.len()
    }

    pub(crate) fn tier_name(&self, tier: usize) -> &'static str {
        self.specs[tier].name
    }

    pub(crate) fn bytes(&self) -> TierBytes {
        self.bytes
    }

    #[cfg(test)]
    pub(crate) fn counters(&self, tier: usize) -> TierCounters {
        self.tier(self.at(tier)).counters
    }

    #[cfg(test)]
    pub(crate) fn used_units(&self, tier: usize) -> u64 {
        self.tier(self.at(tier)).used
    }

    #[cfg(test)]
    pub(crate) fn earlier_states(&self, tier: usize) -> u64 {
        self.tier(self.at(tier)).earlier_states
    }

    /// `tier` now, given what admission counted reading from it. A shared
    /// pool's member reports its own segment: its capacity, what it holds,
    /// and what happened to its entries whoever did it, so the members'
    /// reports sum to the pool once; `hit_*` stay this member's admissions,
    /// from whichever segment they read.
    pub(crate) fn report(&self, tier: usize, hit_requests: u64, hit_tokens: u64) -> TierReport {
        let state = self.tier(self.at(tier));
        let pool = self.is_pool_dram(tier).then(|| state.segments[self.member]);
        TierReport {
            tier: state.spec.name,
            writes: state.spec.writes,
            capacity_gb: state.spec.capacity_gb,
            read_gb_per_s: state.spec.read_gb_per_s,
            capacity_units: pool.map_or(state.capacity, |segment| segment.capacity),
            used_units: pool.map_or(state.used, |segment| segment.used),
            used_tokens: pool.map_or(state.used_tokens, |segment| segment.used_tokens),
            earlier_states: pool.map_or(state.earlier_states, |segment| segment.earlier_states),
            hit_requests,
            hit_tokens,
            counters: pool.map_or(state.counters, |segment| segment.counters),
            shared_pool: pool.map(|segment| SharedPoolSegment {
                member: self.member,
                members: state.segments.len(),
                node: segment.node,
            }),
        }
    }

    /// Record an entry change of `loc`'s tier in the log of the member whose
    /// tier it is: this chain's, or for another member's SSD, that member's.
    #[allow(clippy::too_many_arguments)]
    fn log(
        &mut self,
        loc: Loc,
        kind: TierEventKind,
        session_id: u32,
        entry_tokens: (u64, u64),
        before: (u64, u64),
        hit_tokens: u64,
        ready: Option<Time>,
    ) {
        let after = self.used(loc);
        let event = TierEvent {
            tier: loc.tier,
            kind,
            session_id,
            entry_tokens_before: entry_tokens.0,
            entry_tokens_after: entry_tokens.1,
            used_tokens_before: before.0,
            used_tokens_after: after.0,
            used_units_before: before.1,
            used_units_after: after.1,
            hit_tokens,
            ready,
        };
        match &self.pool {
            Some(pool) => pool.borrow_mut().push_event(loc.member, event),
            None => {
                if let Some(events) = &mut self.events {
                    events.push(event);
                }
            }
        }
    }

    fn used(&self, loc: Loc) -> (u64, u64) {
        let tier = self.tier(loc);
        (tier.used_tokens, tier.used)
    }

    /// Of `states` (each below `end`), those the retention keeps beside the
    /// `end` state, ascending.
    fn kept_below(&self, mut states: Vec<RoundState>, end: RoundState) -> Vec<RoundState> {
        normalize(&mut states);
        states.push(end);
        let mut kept = self.retention.keep(states);
        kept.pop();
        kept
    }

    /// The earlier states a new entry for the session in `loc`'s tier ending
    /// at `end` keeps: of the old entry's states and `extra`'s at or before
    /// `limit`, those the retention keeps beside `end`.
    fn earlier_for(
        &self,
        loc: Loc,
        session_id: u32,
        limit: u64,
        extra: impl IntoIterator<Item = RoundState>,
        end: RoundState,
    ) -> Vec<RoundState> {
        let held: Vec<RoundState> = self
            .tier(loc)
            .entries
            .get(&session_id)
            .into_iter()
            .flat_map(TierEntry::states)
            .collect();
        let states: Vec<RoundState> = held
            .into_iter()
            .chain(extra)
            .filter(|state| state.at > 0 && state.at <= limit)
            .collect();
        self.kept_below(states, end)
    }

    /// Store the session's context in `loc`'s tier as one unit, written from
    /// `site`, and hand what leaves the tier for it (whole LRU entries, or
    /// the context itself when it is larger than the tier) to the tier behind
    /// it, if that is a victim tier. A shared pool places the entry by
    /// [`Tier::place`], evicting pool-wide least recently used entries until
    /// a segment has room; an entry it evicts goes behind the pool for the
    /// member whose segment held it (its own SSD), one too large goes behind
    /// it for `loc`'s member. Returns the segment it went to; `None` when it
    /// was too large.
    #[allow(clippy::too_many_arguments)]
    fn store_in(
        &mut self,
        loc: Loc,
        kind: TierEventKind,
        session_id: u32,
        positions: ResumePositions,
        end: StateTag,
        earlier: Vec<RoundState>,
        site: WriterSite,
        now: Time,
    ) -> Option<usize> {
        let state_tokens = self.state_tokens;
        let before = self.used(loc);
        let previous = self.tier_mut(loc).remove(session_id, state_tokens);
        let previous_tokens = previous.as_ref().map_or(0, TierEntry::tokens);
        let tokens = positions.end();
        let (charge, largest) = {
            let tier = self.tier(loc);
            (
                tier.charge(tokens, 1 + earlier.len(), state_tokens),
                tier.largest(),
            )
        };
        if charge > largest {
            self.log(
                loc,
                TierEventKind::TooLarge,
                session_id,
                (previous_tokens, 0),
                before,
                0,
                None,
            );
            self.pass_down(
                loc,
                LeavingContext {
                    session_id,
                    positions,
                    end,
                    earlier,
                },
                now,
            );
            return None;
        }
        let mut left = Vec::new();
        let segment = loop {
            if let Some(segment) = self.tier(loc).place(site, charge) {
                break segment;
            }
            let victim = *self
                .tier(loc)
                .lru
                .values()
                .next()
                .expect("a full tier has an entry to evict");
            let used_before = self.used(loc);
            let entry = {
                let mut tier = self.tier_mut(loc);
                let entry = tier.remove(victim, state_tokens).expect("indexed entry");
                tier.count(entry.segment, |counters| {
                    counters.evicted_entries += 1;
                    counters.evicted_tokens += entry.tokens();
                });
                entry
            };
            self.log(
                loc,
                TierEventKind::Evict,
                victim,
                (entry.tokens(), 0),
                used_before,
                0,
                None,
            );
            // A pool's entry leaves for the SSD of the member whose segment
            // held it.
            let owner = if self.is_pool_dram(loc.tier) {
                entry.segment
            } else {
                loc.member
            };
            left.push((
                LeavingContext {
                    session_id: victim,
                    positions: entry.positions,
                    end: entry.end,
                    earlier: entry.earlier,
                },
                entry.anchors_only,
                owner,
            ));
        };
        let written_states = std::iter::once(tokens)
            .chain(earlier.iter().map(|state| state.at))
            .filter(|&at| {
                !previous
                    .as_ref()
                    .is_some_and(|entry| entry.states().any(|state| state.at == at))
            })
            .count() as u64;
        // The write replaces the session's previous entry: its row counts
        // that entry as still held before.
        let previous_units = previous.as_ref().map_or(0, |entry| {
            entry.tokens() + (1 + entry.earlier.len() as u64) * state_tokens
        });
        let (used_tokens, used_units) = self.used(loc);
        let before = (used_tokens + previous_tokens, used_units + previous_units);
        // A pool write to another node's segment crosses the fabric: the
        // entry is in place when it lands.
        let available = if self.is_pool_dram(loc.tier) {
            let units = charge;
            self.pool()
                .borrow_mut()
                .price_write(site, segment, units, now)
        } else {
            None
        };
        {
            let mut tier = self.tier_mut(loc);
            let stamp = tier.take_stamp();
            tier.insert(
                session_id,
                TierEntry {
                    positions,
                    end,
                    earlier,
                    stamp,
                    anchors_only: false,
                    segment,
                    available: available.unwrap_or(Time::ZERO),
                },
                state_tokens,
            );
            tier.count(segment, |counters| {
                counters.stored_entries += 1;
                counters.written_tokens += tokens.saturating_sub(previous_tokens);
                counters.written_states += written_states;
            });
        }
        self.log(
            loc,
            kind,
            session_id,
            (previous_tokens, tokens),
            before,
            0,
            None,
        );
        for (leaving, anchors_only, owner) in left {
            self.pass_down_evicted(
                Loc {
                    tier: loc.tier,
                    member: owner,
                },
                leaving,
                anchors_only,
                now,
            );
        }
        Some(segment)
    }

    /// Hand a context that left `loc`'s tier to the tier behind it.
    fn pass_down(&mut self, loc: Loc, leaving: LeavingContext, now: Time) {
        self.take_victim(
            Loc {
                tier: loc.tier + 1,
                member: loc.member,
            },
            leaving,
            now,
        );
    }

    /// Hand an entry `loc`'s tier evicted to the tier behind it; with
    /// anchors in place, without its anchors, which leave with it (an entry
    /// of anchors alone passes nothing).
    fn pass_down_evicted(
        &mut self,
        loc: Loc,
        mut leaving: LeavingContext,
        anchors_only: bool,
        now: Time,
    ) {
        if self.options.anchors_in_place {
            if anchors_only {
                return;
            }
            let anchors = self.retention.anchors(&Self::states_of(&leaving));
            let mut is_anchor = anchors.into_iter();
            leaving
                .earlier
                .retain(|_| !is_anchor.next().unwrap_or(false));
        }
        self.pass_down(loc, leaving, now);
    }

    /// A leaving context's states, its end's last.
    fn states_of(leaving: &LeavingContext) -> Vec<RoundState> {
        let mut states = leaving.earlier.clone();
        states.push(RoundState {
            at: leaving.positions.end(),
            tag: leaving.end,
        });
        states
    }

    /// The tier above `loc`'s let go of a context: if `loc`'s tier is its
    /// victim tier, merge it into the session's entry (the longer context
    /// with the states the retention keeps among both), or only refresh an
    /// entry that already holds it all.
    fn take_victim(&mut self, loc: Loc, mut leaving: LeavingContext, now: Time) {
        if !self
            .specs
            .get(loc.tier)
            .is_some_and(|spec| spec.writes.is_victim())
        {
            return;
        }
        let session_id = leaving.session_id;
        if self.options.anchors_in_place {
            // An anchor another tier already holds is not written again.
            let anchors = self.retention.anchors(&Self::states_of(&leaving));
            let held_elsewhere: Vec<Vec<u64>> = (0..self.tiers.len())
                .filter(|&other| other != loc.tier)
                .map(|other| {
                    self.tier(Loc {
                        tier: other,
                        member: loc.member,
                    })
                    .entries
                    .get(&session_id)
                    .map(|entry| entry.states().map(|s| s.at).collect())
                    .unwrap_or_default()
                })
                .collect();
            let mut is_anchor = anchors.into_iter();
            leaving.earlier.retain(|state| {
                !(is_anchor.next().unwrap_or(false)
                    && held_elsewhere.iter().any(|held| held.contains(&state.at)))
            });
        }
        let tokens = leaving.positions.end();
        let (positions, end) = match self.tier(loc).entries.get(&session_id) {
            Some(entry) if entry.tokens() > tokens => (entry.positions, entry.end),
            _ => (leaving.positions, leaving.end),
        };
        let incoming = leaving
            .earlier
            .iter()
            .copied()
            .chain(std::iter::once(RoundState {
                at: tokens,
                tag: leaving.end,
            }));
        let earlier = self.earlier_for(
            loc,
            session_id,
            positions.end().saturating_sub(1),
            incoming,
            RoundState {
                at: positions.end(),
                tag: end,
            },
        );
        let unchanged = self
            .tier(loc)
            .entries
            .get(&session_id)
            .is_some_and(|entry| {
                entry.positions == positions && entry.end == end && entry.earlier == earlier
            });
        if unchanged {
            self.tier_mut(loc).touch(session_id);
        } else {
            let site = self.site_of(loc.member);
            self.store_in(
                loc,
                TierEventKind::Victim,
                session_id,
                positions,
                end,
                earlier,
                site,
                now,
            );
        }
    }

    /// Where a write on `member`'s behalf lands in the pool.
    fn site_of(&self, member: usize) -> WriterSite {
        match &self.pool {
            Some(pool) => pool.borrow().member_site(member),
            None => WriterSite::default(),
        }
    }

    /// Whether HBM's evictions go to the fastest tier (a victim tier).
    pub(crate) fn takes_hbm_evictions(&self) -> bool {
        self.specs
            .first()
            .is_some_and(|spec| spec.writes.is_victim())
    }

    /// Sessions whose context `horizon` more tokens written into the tiers
    /// would evict from every tier holding it, the next victims first. An LRU
    /// tier evicts an entry once the writes exceed its free space plus the
    /// entries older than it (its LRU stack distance to eviction). A shared
    /// pool counts the whole pool.
    pub(crate) fn sessions_at_risk(&self, horizon: u64) -> Vec<u32> {
        let state_tokens = self.state_tokens;
        let tiers: Vec<TierRef<'_>> = (0..self.tiers.len())
            .map(|tier| self.tier(self.at(tier)))
            .collect();
        // Per tier: entries with an older stamp than this are at risk there.
        let frontiers: Vec<u64> = tiers
            .iter()
            .map(|tier| {
                let mut slack = tier.capacity.saturating_sub(tier.used);
                for (&stamp, session_id) in &tier.lru {
                    if slack >= horizon {
                        return stamp;
                    }
                    let entry = &tier.entries[session_id];
                    slack += tier.charge(entry.tokens(), 1 + entry.earlier.len(), state_tokens);
                }
                u64::MAX
            })
            .collect();
        let mut sessions = Vec::new();
        let mut seen = HashSet::new();
        for (tier, &frontier) in tiers.iter().zip(&frontiers) {
            for (_, &session_id) in tier.lru.range(..frontier) {
                let safe_elsewhere = tiers.iter().zip(&frontiers).any(|(other, &f)| {
                    other
                        .entries
                        .get(&session_id)
                        .is_some_and(|entry| entry.stamp >= f)
                });
                if !safe_elsewhere && seen.insert(session_id) {
                    sessions.push(session_id);
                }
            }
        }
        sessions
    }

    /// HBM evicted a context or could not keep it at `now`: a victim fastest
    /// tier takes it.
    pub(crate) fn take_hbm_eviction(&mut self, leaving: LeavingContext, now: Time) {
        let loc = self.at(0);
        self.take_victim(loc, leaving, now);
    }

    /// Write a finished context through to every write-through tier at
    /// `now`; what that pushes out of a tier goes to a victim tier behind it.
    /// An entry keeping earlier round-end states keeps the old entry's within
    /// what the round shares with it, and the round's prompt end when the
    /// context goes past it, the context's end then being a handed-back
    /// decode's.
    pub(crate) fn store_round(&mut self, session_id: u32, round: RoundContext, now: Time) {
        let site = self.own_site();
        for tier in 0..self.tiers.len() {
            if self.specs[tier].writes != TierWrites::EveryContext {
                continue;
            }
            let loc = self.at(tier);
            self.write_round(
                loc,
                TierEventKind::WriteThrough,
                session_id,
                round,
                &[],
                site,
                now,
            );
        }
    }

    /// Write a finished round into `loc`'s tier (see [`Self::store_round`]),
    /// keeping, of the tier's old entry's states and `lineage`'s (states the
    /// session's HBM copy keeps), those within what the round shares;
    /// returns the segment it went to, `None` when too large.
    #[allow(clippy::too_many_arguments)]
    fn write_round(
        &mut self,
        loc: Loc,
        kind: TierEventKind,
        session_id: u32,
        round: RoundContext,
        lineage: &[RoundState],
        site: WriterSite,
        now: Time,
    ) -> Option<usize> {
        let tokens = round.positions.end();
        let prompt_end = (round.prompt_end < tokens).then_some(round.prompt_end);
        let limit = round.shared.min(tokens.saturating_sub(1));
        let mut states: Vec<RoundState> = self
            .tier(loc)
            .entries
            .get(&session_id)
            .into_iter()
            .flat_map(TierEntry::states)
            .chain(lineage.iter().copied())
            .filter(|state| state.at > 0 && state.at <= limit)
            .collect();
        normalize(&mut states);
        // The round is one past the latest state it shares.
        let pass = StateTag {
            round: states.last().map_or(0, |state| state.tag.round + 1),
            handback: false,
        };
        let end = StateTag {
            handback: prompt_end.is_some(),
            ..pass
        };
        states.extend(prompt_end.map(|at| RoundState { at, tag: pass }));
        let earlier = self.kept_below(
            states,
            RoundState {
                at: tokens,
                tag: end,
            },
        );
        self.store_in(
            loc,
            kind,
            session_id,
            round.positions,
            end,
            earlier,
            site,
            now,
        )
    }

    /// Put a PD decode's finished round into the shared pool at `now`, from
    /// the decode rank's comm group `writer_gid` (a `writeback_target:
    /// shared-pool` write-back): placed by [`Tier::place`] for a writer on
    /// that group's node, priced from the decode rank to the segment (its own
    /// node's host link, or the fabric), and written through to the SSD of
    /// the member whose segment took it when that SSD is write-through.
    /// Returns when the round is in place; `None` when it is larger than
    /// every segment (nothing is written).
    pub(crate) fn put_round(
        &mut self,
        session_id: u32,
        round: RoundContext,
        writer_gid: u16,
        now: Time,
    ) -> Option<Time> {
        assert!(
            self.is_pool_dram(0),
            "only a shared pool member puts a decode's round into the pool"
        );
        let site = self.pool().borrow().group_site(writer_gid);
        let loc = self.at(0);
        let segment = self.write_round(
            loc,
            TierEventKind::Writeback,
            session_id,
            round,
            &[],
            site,
            now,
        )?;
        // Priced here, not by `store_in`: the writer is the decode rank.
        let units = {
            let tier = self.tier(loc);
            let entry = &tier.entries[&session_id];
            tier.charge(entry.tokens(), 1 + entry.earlier.len(), self.state_tokens)
        };
        let ready = self
            .pool()
            .borrow_mut()
            .price_group_write(writer_gid, segment, units, now);
        self.tier_mut(loc)
            .entries
            .get_mut(&session_id)
            .expect("just written")
            .available = ready;
        if self
            .specs
            .get(1)
            .is_some_and(|spec| spec.writes == TierWrites::EveryContext)
        {
            let ssd = Loc {
                tier: 1,
                member: segment,
            };
            let site = self.site_of(segment);
            self.write_round(
                ssd,
                TierEventKind::WriteThrough,
                session_id,
                round,
                &[],
                site,
                now,
            );
        }
        Some(ready)
    }

    /// Land a PD decode's finished round in this chain's DRAM tier at `now`
    /// (`writeback_landing: dram`): written into the fastest tier whatever it
    /// is written otherwise, which makes room by evicting its least recently
    /// used entries to the victim tier behind it; a round larger than the
    /// tier goes behind it instead (into a victim SSD, if it fits there).
    /// Every slower write-through tier also takes it, as a finished round.
    /// It keeps, beside the tier entries' states, `lineage`'s within what
    /// the round shares. Returns whether a tier now holds the whole round.
    /// Older copies stay: the caller supersedes them.
    pub(crate) fn land_round(
        &mut self,
        session_id: u32,
        round: RoundContext,
        lineage: &[RoundState],
        now: Time,
    ) -> bool {
        assert!(
            self.pool.is_none(),
            "a shared pool member takes a decode's round through `put_round`"
        );
        let site = self.own_site();
        let loc = self.at(0);
        self.write_round(
            loc,
            TierEventKind::Writeback,
            session_id,
            round,
            lineage,
            site,
            now,
        );
        for tier in 1..self.tiers.len() {
            if self.specs[tier].writes == TierWrites::EveryContext {
                let loc = self.at(tier);
                self.write_round(
                    loc,
                    TierEventKind::WriteThrough,
                    session_id,
                    round,
                    lineage,
                    site,
                    now,
                );
            }
        }
        let tokens = round.positions.end();
        (0..self.tiers.len()).any(|tier| {
            self.tier(self.at(tier))
                .entries
                .get(&session_id)
                .is_some_and(|entry| entry.tokens() >= tokens)
        })
    }

    /// Put a context that predates the run into the slowest tier only, where
    /// a long-lived session's context would have settled.
    pub(crate) fn seed(&mut self, session_id: u32, positions: ResumePositions, now: Time) {
        let Some(slowest) = self.tiers.len().checked_sub(1) else {
            return;
        };
        let loc = self.at(slowest);
        let site = self.own_site();
        self.store_in(
            loc,
            TierEventKind::WarmStart,
            session_id,
            positions,
            StateTag::default(),
            Vec::new(),
            site,
            now,
        );
    }

    /// Whether [`Self::staged_charge`] can put a read on DRAM's loading
    /// queue: DRAM's area is in use (an SSD sits behind it).
    pub(crate) fn dram_queue_in_use(&self) -> bool {
        self.loading.is_some_and(|loading| loading.dram.size > 0)
    }

    /// Whether `tier` holds an entry of `session_id`.
    pub(crate) fn has_entry(&self, tier: usize, session_id: u32) -> bool {
        tier < self.tiers.len() && self.tier(self.at(tier)).entries.contains_key(&session_id)
    }

    /// The fastest tier whose entry a prompt sharing `declared` tokens with
    /// it resumes the most of.
    pub(crate) fn lookup(&self, session_id: u32, declared: u64) -> Option<TierHit> {
        let mut best: Option<TierHit> = None;
        for tier in 0..self.tiers.len() {
            let state = self.tier(self.at(tier));
            let Some(entry) = state.entries.get(&session_id) else {
                continue;
            };
            let tokens = entry.resume_state(declared).map_or(0, |state| state.at);
            if tokens > 0 && best.is_none_or(|hit| tokens > hit.tokens) {
                best = Some(TierHit { tier, tokens });
            }
        }
        best
    }

    /// The session's states every tier's entry keeps at positions in
    /// `1..=limit`, ascending, one per position: the lineage a newer context
    /// of the session sharing `limit` tokens keeps from copies it supersedes.
    pub(crate) fn states_within(&self, session_id: u32, limit: u64) -> Vec<RoundState> {
        let mut states: Vec<RoundState> = (0..self.tiers.len())
            .flat_map(|tier| {
                self.tier(self.at(tier))
                    .entries
                    .get(&session_id)
                    .into_iter()
                    .flat_map(TierEntry::states)
                    .filter(|state| state.at > 0 && state.at <= limit)
                    .collect::<Vec<_>>()
            })
            .collect();
        normalize(&mut states);
        states
    }

    /// Whether anchors stay in the tier they first land in.
    pub(crate) fn anchors_in_place(&self) -> bool {
        self.options.anchors_in_place
    }

    /// The states a read of `hit` moves below it: of the entry's states at or
    /// before the hit, those that survive the round it serves; with anchors
    /// in place none, as those are anchors and stay.
    pub(crate) fn read_states(&self, session_id: u32, hit: TierHit) -> Vec<RoundState> {
        if self.options.anchors_in_place {
            return Vec::new();
        }
        self.surviving_states(session_id, hit)
    }

    /// Of the entry's states below `hit`, those that survive the round it
    /// serves, ascending.
    fn surviving_states(&self, session_id: u32, hit: TierHit) -> Vec<RoundState> {
        let (below, resume) = {
            let tier = self.tier(self.at(hit.tier));
            let Some(entry) = tier.entries.get(&session_id) else {
                return Vec::new();
            };
            let resume = entry
                .resume_state(hit.tokens)
                .expect("a hit resumes from a state");
            let below: Vec<RoundState> = entry
                .states()
                .filter(|state| state.at <= hit.tokens)
                .collect();
            (below, resume)
        };
        let mut moved = self
            .retention
            .survivors(&below, resume.tag, self.added_per_round);
        moved.retain(|state| state.at < hit.tokens);
        moved
    }

    /// Tier tokens a read of `hit` moves: the KV past HBM's `resident`, the
    /// state at the hit and the earlier states it moves.
    pub(crate) fn read_units(&self, session_id: u32, hit: TierHit, resident: u64) -> u64 {
        let states = 1 + self.read_states(session_id, hit).len() as u64;
        self.read_units_of(hit.tier, hit.tokens.saturating_sub(resident), states)
    }

    /// Tier tokens `tier`'s channel moves for `kv` context tokens and `states`
    /// states: DRAM's copies each state decoded, any other reads it stored.
    fn read_units_of(&self, tier: usize, kv: u64, states: u64) -> u64 {
        let state_tokens = if self.specs[tier].name == DRAM_TIER {
            self.decoded_state_tokens
        } else {
            self.state_tokens
        };
        kv + states * state_tokens
    }

    /// Tier tokens `kv` context tokens and `states` states take in HBM.
    fn landed_units_of(&self, kv: u64, states: u64) -> u64 {
        kv + states * self.decoded_state_tokens
    }

    /// How long a read queued on `tier` now waits for its channel (a shared
    /// pool's: this member's host link).
    pub(crate) fn queue_wait(&self, tier: usize, now: Time) -> Time {
        Time(self.channel_free(tier).0.saturating_sub(now.0))
    }

    /// Queue a read of `hit`, of what HBM's `resident` tokens lack, behind the
    /// tier's earlier reads. The entry stays, refreshed, or an exclusive tier
    /// releases it; every faster write-through tier receives a copy. A
    /// shared pool's entry in a segment on another node is read over the
    /// fabric instead of this member's host link; either read starts no
    /// earlier than the entry is in place.
    pub(crate) fn read(
        &mut self,
        session_id: u32,
        hit: TierHit,
        resident: u64,
        now: Time,
    ) -> TierRead {
        self.read_from(session_id, hit, resident, now, false)
    }

    /// [`Self::read`] of another session's context for a cross-stream shared
    /// prefix: a copy, so the entry stays whole whatever the tier's writes
    /// (only its recency is refreshed) and no faster tier is written, as the
    /// copy lands under the reader's own session.
    pub(crate) fn read_shared(
        &mut self,
        session_id: u32,
        hit: TierHit,
        resident: u64,
        now: Time,
    ) -> TierRead {
        self.read_from(session_id, hit, resident, now, true)
    }

    fn read_from(
        &mut self,
        session_id: u32,
        hit: TierHit,
        resident: u64,
        now: Time,
        shared: bool,
    ) -> TierRead {
        let state_tokens = self.state_tokens;
        let loc = self.at(hit.tier);
        let earlier = self.read_states(session_id, hit);
        let units = self.read_units(session_id, hit, resident);
        let (positions, end, segment, available, entry_tokens) = {
            let tier = self.tier(loc);
            let entry = &tier.entries[&session_id];
            let resume = entry
                .resume_state(hit.tokens)
                .expect("a hit resumes from a state");
            (
                entry.positions_cut_at(hit.tokens),
                resume.tag,
                entry.segment,
                entry.available,
                entry.tokens(),
            )
        };
        // Anchors in place: what the read tier's entry keeps below the hit,
        // the surviving anchors and the hit's state when it is an anchor.
        let in_place = self.options.anchors_in_place.then(|| {
            let mut kept = self.surviving_states(session_id, hit);
            if hit.tokens < entry_tokens {
                kept.push(RoundState {
                    at: hit.tokens,
                    tag: end,
                });
            }
            kept
        });
        let per_token = self.bytes.per_token.max(1) as f64;
        let before = self.used(loc);
        let remote = self.is_pool_dram(hit.tier) && {
            let pool = self.pool().borrow();
            pool.is_remote(self.member, segment)
        };
        let ready = if remote {
            let member = self.member;
            self.pool()
                .borrow_mut()
                .price_remote_read(member, segment, units, now.max(available))
        } else {
            let started = self.channel_free(hit.tier).max(now).max(available);
            let ready = started
                + tier_channel_time(units as f64 * per_token, self.specs[hit.tier].read_gb_per_s);
            self.set_channel_free(hit.tier, ready);
            ready
        };
        {
            let mut tier = self.tier_mut(loc);
            tier.count(segment, |counters| {
                counters.loads += 1;
                counters.loaded_tokens += hit.tokens.saturating_sub(resident);
                counters.loaded_states += 1 + earlier.len() as u64;
            });
            tier.touch(session_id);
            if shared {
                // A copy for another session: the entry stays as it is.
            } else if tier.spec.writes == TierWrites::EvictionsExclusive {
                let entry = tier
                    .remove(session_id, state_tokens)
                    .expect("a hit has an entry");
                tier.count(segment, |counters| counters.released_entries += 1);
                if let Some(kept) = in_place.filter(|kept| !kept.is_empty()) {
                    // Exclusivity does not apply to anchors: the entry stays,
                    // cut to its latest surviving anchor.
                    tier.keep_only(session_id, &entry, kept, true, state_tokens);
                }
            } else if let Some(kept) = in_place {
                // States below the hit that no longer survive leave the entry.
                let entry = tier.entries[&session_id].clone();
                let states: Vec<RoundState> = entry
                    .states()
                    .filter(|state| state.at >= hit.tokens || kept.contains(state))
                    .collect();
                if states.len() < 1 + entry.earlier.len() {
                    tier.keep_only(session_id, &entry, states, entry.anchors_only, state_tokens);
                }
            }
        }
        let entry_tokens_after = self
            .tier(loc)
            .entries
            .get(&session_id)
            .map_or(0, TierEntry::tokens);
        self.log(
            loc,
            TierEventKind::Read,
            session_id,
            (entry_tokens, entry_tokens_after),
            before,
            hit.tokens,
            Some(ready),
        );
        let site = self.own_site();
        for faster in 0..hit.tier {
            if !shared && self.specs[faster].writes == TierWrites::EveryContext {
                // The copy is a prefix of the session's latest context, as is
                // the faster tier's own entry: the latest states of both stay.
                let faster_loc = self.at(faster);
                let kept = self.earlier_for(
                    faster_loc,
                    session_id,
                    hit.tokens.saturating_sub(1),
                    earlier.iter().copied(),
                    RoundState {
                        at: hit.tokens,
                        tag: end,
                    },
                );
                self.store_in(
                    faster_loc,
                    TierEventKind::ReadCopy,
                    session_id,
                    positions,
                    end,
                    kept,
                    site,
                    now,
                );
            }
        }
        TierRead {
            started: now,
            ready,
            positions,
            end,
            earlier,
        }
    }

    /// A newer context of the session superseded every copy the tiers hold:
    /// drop the session's entry in each tier, passing nothing down.
    pub(crate) fn invalidate(&mut self, session_id: u32) {
        for tier in 0..self.tiers.len() {
            let loc = self.at(tier);
            self.invalidate_in(loc, session_id, u64::MAX);
        }
    }

    /// A PD decode put the session's `tokens`-token round into the shared
    /// pool: drop every copy of the session shorter than it, in the pool and
    /// in each member's SSD (an older round; the round itself, wherever it
    /// went since, is kept). Without a pool, this chain's tiers alone.
    pub(crate) fn invalidate_older(&mut self, session_id: u32, tokens: u64) {
        for tier in 0..self.tiers.len() {
            let members = match self.tiers[tier] {
                TierSlot::Pool(PoolTier::Ssd) => 0..self.pool().borrow().len(),
                _ => self.member..self.member + 1,
            };
            for member in members {
                self.invalidate_in(Loc { tier, member }, session_id, tokens);
            }
        }
    }

    /// Drop the session's entry in `loc`'s tier if it holds fewer than
    /// `below` tokens, passing nothing down.
    fn invalidate_in(&mut self, loc: Loc, session_id: u32, below: u64) {
        let state_tokens = self.state_tokens;
        let before = self.used(loc);
        let entry = {
            let mut tier = self.tier_mut(loc);
            if !tier
                .entries
                .get(&session_id)
                .is_some_and(|entry| entry.tokens() < below)
            {
                return;
            }
            tier.remove(session_id, state_tokens)
                .expect("checked above")
        };
        self.log(
            loc,
            TierEventKind::Invalidate,
            session_id,
            (entry.tokens(), 0),
            before,
            0,
            None,
        );
    }

    /// The session's next request shares `declared` tokens with its previous
    /// context: cut each victim entry to what that request can resume from.
    pub(crate) fn cut(&mut self, session_id: u32, declared: u64) {
        let state_tokens = self.state_tokens;
        for tier in 0..self.tiers.len() {
            if !self.specs[tier].writes.is_victim() {
                continue;
            }
            let loc = self.at(tier);
            let (tokens, kept) = {
                let state = self.tier(loc);
                let Some(entry) = state.entries.get(&session_id) else {
                    continue;
                };
                (
                    entry.tokens(),
                    entry.resume_state(declared).map_or(0, |state| state.at),
                )
            };
            if kept >= tokens {
                continue;
            }
            let before = self.used(loc);
            {
                let mut state = self.tier_mut(loc);
                let mut entry = state
                    .remove(session_id, state_tokens)
                    .expect("checked above");
                if kept > 0 {
                    // States past the cut go; one at the cut becomes the end.
                    if let Some(cut) = entry.earlier.iter().find(|state| state.at == kept) {
                        entry.end = cut.tag;
                    }
                    entry.earlier.retain(|state| state.at < kept);
                    entry.positions = entry.positions_cut_at(kept);
                    state.insert(session_id, entry, state_tokens);
                }
            }
            self.log(
                loc,
                TierEventKind::Cut,
                session_id,
                (tokens, kept),
                before,
                0,
                None,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DRAM: &str = "dram";
    const SSD: &str = "ssd";

    fn spec(name: &'static str, gb: f64, gb_per_s: f64, writes: TierWrites) -> TierSpec {
        TierSpec {
            name,
            capacity_gb: gb,
            read_gb_per_s: gb_per_s,
            writes,
        }
    }

    /// 1000 B per token: `gb` holds `gb * 1e6` tokens, read at `gb_per_s *
    /// 1e3` tokens per ms.
    fn chain(specs: &[TierSpec], state_bytes: u64, states: u32) -> TierChain {
        TierChain::new(
            specs,
            TierBytes {
                per_token: 1000,
                state: state_bytes,
            },
            StateRetention::Latest { k: states },
            1,
            TierStateOptions::default(),
        )
    }

    fn dram_ssd(dram: TierWrites, ssd: TierWrites) -> TierChain {
        chain(
            &[spec(DRAM, 1e-3, 1.0, dram), spec(SSD, 1e-2, 0.1, ssd)],
            0,
            1,
        )
    }

    /// A context resumable at its end only, as `context_end` keeps it.
    fn at(tokens: u64) -> ResumePositions {
        ResumePositions::at_state(tokens)
    }

    /// A round ending at its prompt's end: no output past it.
    fn round(tokens: u64, shared: u64) -> RoundContext {
        RoundContext {
            positions: at(tokens),
            prompt_end: tokens,
            shared,
        }
    }

    fn leaving(session_id: u32, tokens: u64, earlier: &[u64]) -> LeavingContext {
        LeavingContext {
            session_id,
            positions: at(tokens),
            end: StateTag::default(),
            earlier: earlier
                .iter()
                .map(|&at| RoundState {
                    at,
                    tag: StateTag::default(),
                })
                .collect(),
        }
    }

    fn hit(chain: &TierChain, session_id: u32, declared: u64) -> Option<(usize, u64)> {
        chain
            .lookup(session_id, declared)
            .map(|hit| (hit.tier, hit.tokens))
    }

    fn positions_of(states: &[RoundState]) -> Vec<u64> {
        states.iter().map(|state| state.at).collect()
    }

    fn entry_states(chain: &TierChain, tier: usize, session_id: u32) -> Vec<u64> {
        chain
            .tier(chain.at(tier))
            .entries
            .get(&session_id)
            .map(|entry| entry.states().map(|state| state.at).collect())
            .unwrap_or_default()
    }

    #[test]
    fn a_store_reaches_every_write_through_tier_and_the_fastest_serves_it() {
        let mut chain = dram_ssd(TierWrites::EveryContext, TierWrites::EveryContext);
        chain.store_round(1, round(400, 0), Time::ZERO);
        assert_eq!(hit(&chain, 1, 400), Some((0, 400)));
        assert_eq!(hit(&chain, 1, 1_000), Some((0, 400)));
        assert_eq!(
            hit(&chain, 1, 300),
            None,
            "a context-end entry resumes at its end only"
        );
        for tier in 0..2 {
            assert_eq!(chain.counters(tier).stored_entries, 1);
            assert_eq!(chain.counters(tier).written_tokens, 400);
        }
    }

    #[test]
    fn sessions_at_risk_are_those_the_horizon_evicts_from_every_tier_holding_them() {
        // DRAM 1000 tokens holds 2 and 3 (1 was evicted); SSD 2000 holds all
        // three with 800 free.
        let mut chain = chain(
            &[
                spec(DRAM, 1e-3, 1.0, TierWrites::EveryContext),
                spec(SSD, 2e-3, 0.1, TierWrites::EveryContext),
            ],
            0,
            1,
        );
        for session in 1..=3 {
            chain.store_round(session, round(400, 0), Time::ZERO);
        }
        // 300 more: DRAM would drop 2, which SSD still keeps.
        assert!(chain.sessions_at_risk(300).is_empty());
        // 1000 more: SSD drops 1 (no DRAM copy); 2 and 3 keep their SSD copies.
        assert_eq!(chain.sessions_at_risk(1_000), [1]);
        // 2000 more evicts everything, DRAM's next victims first.
        assert_eq!(chain.sessions_at_risk(2_000), [2, 3, 1]);
    }

    #[test]
    fn dram_evicts_least_recent_while_ssd_keeps_it() {
        let mut chain = dram_ssd(TierWrites::EveryContext, TierWrites::EveryContext);
        chain.store_round(1, round(600, 0), Time::ZERO);
        chain.store_round(2, round(600, 0), Time::ZERO);
        assert_eq!(
            hit(&chain, 1, 600),
            Some((1, 600)),
            "DRAM's 1000 tokens hold one"
        );
        assert_eq!(hit(&chain, 2, 600), Some((0, 600)));
        assert_eq!(chain.counters(0).evicted_entries, 1);
        assert_eq!(chain.counters(0).evicted_tokens, 600);
        assert_eq!(chain.counters(1).evicted_entries, 0);
    }

    #[test]
    fn a_rewrite_counts_only_the_new_tokens() {
        let mut chain = dram_ssd(TierWrites::EveryContext, TierWrites::EveryContext);
        chain.store_round(1, round(300, 0), Time::ZERO);
        chain.store_round(1, round(500, 300), Time::ZERO);
        assert_eq!(chain.counters(0).stored_entries, 2);
        assert_eq!(chain.counters(0).written_tokens, 500);
        assert_eq!(chain.used_units(0), 500);
    }

    #[test]
    fn a_context_larger_than_a_tier_drops_its_entry_there() {
        let mut chain = dram_ssd(TierWrites::EveryContext, TierWrites::EveryContext);
        chain.store_round(1, round(300, 0), Time::ZERO);
        chain.store_round(1, round(2_000, 300), Time::ZERO);
        assert_eq!(hit(&chain, 1, 2_000), Some((1, 2_000)));
        assert_eq!(chain.used_units(0), 0);
        assert_eq!(chain.counters(0).stored_entries, 1);
    }

    #[test]
    fn reads_queue_on_the_tier_channel_and_copy_into_faster_write_through_tiers() {
        let mut chain = dram_ssd(TierWrites::EveryContext, TierWrites::EveryContext);
        chain.store_round(1, round(600, 0), Time::ZERO);
        chain.store_round(2, round(600, 0), Time::ZERO);
        // SSD reads 100 tokens/ms: session 1's 600 take 6 ms, session 2's
        // DRAM read (1000 tokens/ms) its own channel.
        let first = chain.read(1, chain.lookup(1, 600).unwrap(), 0, Time::ZERO);
        assert_eq!(first.ready, Time::from_ms(6.0));
        assert_eq!(chain.queue_wait(1, Time::from_ms(2.0)), Time::from_ms(4.0));
        assert_eq!(
            hit(&chain, 1, 600),
            Some((0, 600)),
            "the read passed through DRAM"
        );
        assert_eq!(
            hit(&chain, 2, 600),
            Some((1, 600)),
            "and evicted session 2 there"
        );
        chain.store_round(3, round(100, 0), Time::ZERO);
        let second = chain.read(2, chain.lookup(2, 600).unwrap(), 200, Time::from_ms(1.0));
        assert_eq!(second.started, Time::from_ms(1.0));
        assert_eq!(
            second.ready,
            Time::from_ms(10.0),
            "queued behind the first, 400 tokens"
        );
        assert_eq!(chain.counters(1).loads, 2);
        assert_eq!(chain.counters(1).loaded_tokens, 1_000);
    }

    #[test]
    fn a_hybrid_entry_charges_one_state_and_a_read_moves_it() {
        // A 50,000-byte state is 50 tier tokens.
        let mut chain = chain(
            &[spec(DRAM, 1e-3, 1.0, TierWrites::EveryContext)],
            50_000,
            1,
        );
        chain.store_round(1, round(400, 0), Time::ZERO);
        assert_eq!(chain.used_units(0), 450);
        let hit = chain.lookup(1, 400).unwrap();
        assert_eq!(chain.read_units(1, hit, 100), 300 + 50);
        assert_eq!(
            chain.read(1, hit, 100, Time::ZERO).ready,
            Time::from_ms(0.35)
        );
        assert_eq!(chain.counters(0).loaded_states, 1);
    }

    #[test]
    fn a_victim_tier_takes_only_what_hbm_evicts() {
        let mut chain = dram_ssd(TierWrites::Evictions, TierWrites::EveryContext);
        chain.store_round(1, round(400, 0), Time::ZERO);
        assert_eq!(
            hit(&chain, 1, 400),
            Some((1, 400)),
            "only SSD is written through"
        );
        chain.take_hbm_eviction(leaving(1, 400, &[]), Time::ZERO);
        assert_eq!(hit(&chain, 1, 400), Some((0, 400)));
        assert_eq!(chain.counters(0).written_tokens, 400);
    }

    #[test]
    fn a_victim_tier_writes_only_what_its_entry_lacks() {
        let mut chain = dram_ssd(TierWrites::Evictions, TierWrites::Evictions);
        chain.take_hbm_eviction(leaving(1, 400, &[]), Time::ZERO);
        chain.take_hbm_eviction(leaving(1, 400, &[]), Time::ZERO);
        assert_eq!(
            chain.counters(0).stored_entries,
            1,
            "an identical context only refreshes"
        );
        chain.take_hbm_eviction(leaving(1, 300, &[]), Time::ZERO);
        assert_eq!(
            hit(&chain, 1, 400),
            Some((0, 400)),
            "the longer context stays"
        );
        chain.take_hbm_eviction(leaving(1, 700, &[]), Time::ZERO);
        assert_eq!(chain.counters(0).written_tokens, 700);
    }

    #[test]
    fn a_read_back_keeps_the_victim_entry_and_refreshes_it() {
        let mut chain = dram_ssd(TierWrites::Evictions, TierWrites::Evictions);
        chain.take_hbm_eviction(leaving(1, 500, &[]), Time::ZERO);
        chain.take_hbm_eviction(leaving(2, 400, &[]), Time::ZERO);
        chain.read(1, chain.lookup(1, 500).unwrap(), 0, Time::ZERO);
        // DRAM is full: session 2, now the least recent, leaves for SSD.
        chain.take_hbm_eviction(leaving(3, 300, &[]), Time::ZERO);
        assert_eq!(hit(&chain, 1, 500), Some((0, 500)));
        assert_eq!(hit(&chain, 2, 400), Some((1, 400)));
    }

    #[test]
    fn an_ssd_read_does_not_copy_into_a_victim_dram() {
        let mut chain = dram_ssd(TierWrites::Evictions, TierWrites::EveryContext);
        chain.store_round(1, round(400, 0), Time::ZERO);
        chain.read(1, chain.lookup(1, 400).unwrap(), 0, Time::ZERO);
        assert_eq!(hit(&chain, 1, 400), Some((1, 400)));
        assert_eq!(chain.counters(0).stored_entries, 0);
    }

    #[test]
    fn an_exclusive_victim_tier_releases_what_a_read_moves_into_hbm() {
        let mut chain = dram_ssd(TierWrites::EvictionsExclusive, TierWrites::Evictions);
        chain.take_hbm_eviction(leaving(1, 400, &[]), Time::ZERO);
        chain.read(1, chain.lookup(1, 400).unwrap(), 0, Time::ZERO);
        assert_eq!(hit(&chain, 1, 400), None);
        assert_eq!(chain.counters(0).released_entries, 1);
        assert_eq!(chain.used_units(0), 0);
        // HBM evicting it again writes it whole.
        chain.take_hbm_eviction(leaving(1, 400, &[]), Time::ZERO);
        assert_eq!(chain.counters(0).written_tokens, 800);
    }

    #[test]
    fn a_victim_chain_writes_each_tier_only_with_what_the_one_above_evicts() {
        let mut chain = dram_ssd(TierWrites::Evictions, TierWrites::Evictions);
        chain.take_hbm_eviction(leaving(1, 600, &[]), Time::ZERO);
        assert_eq!(chain.counters(1).stored_entries, 0);
        chain.take_hbm_eviction(leaving(2, 600, &[]), Time::ZERO);
        assert_eq!(hit(&chain, 1, 600), Some((1, 600)));
        assert_eq!(hit(&chain, 2, 600), Some((0, 600)));
        assert_eq!(chain.counters(1).written_tokens, 600);
    }

    #[test]
    fn a_write_through_dram_hands_its_evictions_to_a_victim_ssd() {
        let mut chain = dram_ssd(TierWrites::EveryContext, TierWrites::Evictions);
        chain.store_round(1, round(600, 0), Time::ZERO);
        assert_eq!(chain.counters(1).stored_entries, 0);
        chain.store_round(2, round(600, 0), Time::ZERO);
        assert_eq!(hit(&chain, 1, 600), Some((1, 600)));
        // A context larger than DRAM goes straight down.
        chain.store_round(3, round(5_000, 0), Time::ZERO);
        assert_eq!(hit(&chain, 3, 5_000), Some((1, 5_000)));
    }

    #[test]
    fn dram_evicting_a_longer_context_writes_ssd_only_what_it_lacks() {
        let mut chain = dram_ssd(TierWrites::Evictions, TierWrites::Evictions);
        chain.take_hbm_eviction(leaving(1, 400, &[]), Time::ZERO);
        chain.take_hbm_eviction(leaving(2, 700, &[]), Time::ZERO);
        assert_eq!(chain.counters(1).written_tokens, 400);
        chain.take_hbm_eviction(leaving(1, 900, &[]), Time::ZERO);
        // Session 1's 900 evict session 2 (700) into SSD, then session 2's
        // 800 evict session 1's 900, of which SSD lacks 500.
        chain.take_hbm_eviction(leaving(2, 800, &[]), Time::ZERO);
        assert_eq!(hit(&chain, 2, 800), Some((0, 800)));
        assert_eq!(chain.counters(1).written_tokens, 400 + 700 + 500);
    }

    #[test]
    fn a_round_that_shares_less_cuts_every_victim_tier() {
        let mut chain = dram_ssd(TierWrites::Evictions, TierWrites::Evictions);
        chain.take_hbm_eviction(leaving(1, 600, &[]), Time::ZERO);
        chain.take_hbm_eviction(leaving(2, 600, &[]), Time::ZERO);
        chain.take_hbm_eviction(leaving(1, 600, &[]), Time::ZERO);
        assert_eq!(entry_states(&chain, 1, 1), [600]);
        // A context-end entry shared below its end resumes nowhere: dropped.
        chain.cut(1, 500);
        assert_eq!(hit(&chain, 1, 600), None);
        assert_eq!(chain.used_units(1), 600, "session 2's entry only");
        chain.cut(2, 600);
        assert_eq!(hit(&chain, 2, 600), Some((1, 600)), "shared whole: kept");
    }

    #[test]
    fn a_write_through_tier_is_not_cut() {
        let mut chain = dram_ssd(TierWrites::EveryContext, TierWrites::EveryContext);
        chain.store_round(1, round(600, 0), Time::ZERO);
        chain.cut(1, 100);
        assert_eq!(hit(&chain, 1, 600), Some((0, 600)));
    }

    /// The tag of round `round`'s pass end.
    fn pass(round: u32) -> StateTag {
        StateTag {
            round,
            handback: false,
        }
    }

    fn tagged(at: u64, round: u32) -> RoundState {
        RoundState {
            at,
            tag: pass(round),
        }
    }

    #[test]
    fn a_write_through_entry_keeps_the_latest_round_ends_it_shares() {
        let mut chain = chain(&[spec(DRAM, 1e-2, 1e-3, TierWrites::EveryContext)], 0, 3);
        chain.store_round(1, round(100, 0), Time::ZERO);
        chain.store_round(1, round(200, 100), Time::ZERO);
        chain.store_round(1, round(300, 200), Time::ZERO);
        chain.store_round(1, round(400, 300), Time::ZERO);
        assert_eq!(entry_states(&chain, 0, 1), [200, 300, 400]);
        // A round sharing only 250 tokens keeps the states at or below them.
        chain.store_round(1, round(500, 250), Time::ZERO);
        assert_eq!(entry_states(&chain, 0, 1), [200, 500]);
        assert_eq!(chain.tier(chain.at(0)).entries[&1].end, pass(2));
        assert_eq!(chain.earlier_states(0), 1);
    }

    #[test]
    fn earlier_states_serve_a_prompt_that_ends_inside_the_context() {
        let mut chain = chain(&[spec(DRAM, 1e-2, 1e-3, TierWrites::EveryContext)], 0, 2);
        chain.store_round(1, round(100, 0), Time::ZERO);
        chain.store_round(1, round(300, 100), Time::ZERO);
        assert_eq!(hit(&chain, 1, 250), Some((0, 100)));
        assert_eq!(hit(&chain, 1, 300), Some((0, 300)));
    }

    #[test]
    fn a_full_tier_evicts_whole_entries_with_all_their_states() {
        // A state is 100 tier tokens; DRAM holds 1000.
        let mut chain = chain(
            &[spec(DRAM, 1e-3, 1e-3, TierWrites::EveryContext)],
            100_000,
            2,
        );
        chain.store_round(1, round(100, 0), Time::ZERO);
        chain.store_round(1, round(300, 100), Time::ZERO);
        assert_eq!(chain.used_units(0), 300 + 2 * 100);
        chain.store_round(2, round(600, 0), Time::ZERO);
        assert_eq!(hit(&chain, 1, 300), None);
        assert_eq!(chain.used_units(0), 700);
        assert_eq!(chain.earlier_states(0), 0);
    }

    #[test]
    fn a_handed_back_round_keeps_its_prompt_end_state() {
        // A state is 50 tier tokens.
        let mut chain = chain(
            &[spec(DRAM, 1e-2, 1e-3, TierWrites::EveryContext)],
            50_000,
            2,
        );
        // The prompt ends at 1_000; the decode hands back 10 more.
        chain.store_round(
            1,
            RoundContext {
                positions: at(1_010),
                prompt_end: 1_000,
                shared: 0,
            },
            Time::ZERO,
        );
        assert_eq!(chain.used_units(0), 1_010 + 2 * 50);
        assert_eq!(chain.counters(0).written_states, 2);
        assert_eq!(
            chain.tier(chain.at(0)).entries[&1].end,
            StateTag {
                round: 0,
                handback: true
            }
        );
        // The next prompt keeps only part of the output.
        assert_eq!(hit(&chain, 1, 1_005), Some((0, 1_000)));
        assert_eq!(hit(&chain, 1, 1_011), Some((0, 1_010)));
        assert_eq!(hit(&chain, 1, 999), None);
    }

    #[test]
    fn states_within_lists_a_tier_copys_states_up_to_the_limit() {
        let mut chain = chain(
            &[spec(DRAM, 1e-2, 1e-3, TierWrites::EveryContext)],
            50_000,
            2,
        );
        chain.store_round(
            1,
            RoundContext {
                positions: at(1_010),
                prompt_end: 1_000,
                shared: 0,
            },
            Time::ZERO,
        );
        let positions = |limit| {
            chain
                .states_within(1, limit)
                .iter()
                .map(|state| state.at)
                .collect::<Vec<_>>()
        };
        // A write-back of this round sharing up to its prompt's end keeps the
        // prompt-end state the tier holds.
        assert_eq!(positions(1_000), [1_000]);
        assert_eq!(positions(1_010), [1_000, 1_010]);
        assert!(positions(999).is_empty());
        assert!(chain.states_within(2, 1_010).is_empty());
    }

    #[test]
    fn a_read_moves_only_the_states_that_survive_its_round() {
        // Four rounds leave states at 100, 120, 150 and 180; a state is 10
        // tier tokens, read at one tier token per ms.
        let entry = |k, added_per_round| {
            let mut chain = TierChain::new(
                &[spec(DRAM, 1e-2, 1e-3, TierWrites::EveryContext)],
                TierBytes {
                    per_token: 1000,
                    state: 10_000,
                },
                StateRetention::Latest { k },
                added_per_round,
                TierStateOptions::default(),
            );
            for (tokens, shared) in [(100, 0), (120, 100), (150, 120), (180, 150)] {
                chain.store_round(1, round(tokens, shared), Time::ZERO);
            }
            chain
        };
        // (k, states a round adds) -> the earlier states a hit at the end moves.
        for (k, added, earlier) in [
            (1, 2, vec![]),
            (2, 2, vec![]),
            (4, 2, vec![150]),
            (2, 1, vec![]),
            (4, 1, vec![120, 150]),
        ] {
            let mut chain = entry(k, added);
            let hit = chain.lookup(1, 181).unwrap();
            assert_eq!(hit.tokens, 180);
            let moved = 1 + earlier.len() as u64;
            assert_eq!(chain.read_units(1, hit, 0), 180 + moved * 10);
            let read = chain.read(1, hit, 0, Time::ZERO);
            assert_eq!(positions_of(&read.earlier), earlier, "k {k} added {added}");
            assert_eq!(read.end, pass(3));
            assert_eq!(read.ready, Time::from_ms((180 + moved * 10) as f64));
            assert_eq!(chain.counters(0).loaded_states, moved);
        }
        // A hit at an earlier state moves the survivors below it.
        let chain = entry(4, 1);
        let hit = chain.lookup(1, 160).unwrap();
        assert_eq!(hit.tokens, 150);
        assert_eq!(positions_of(&chain.read_states(1, hit)), [100, 120]);
    }

    fn tag(round: u32, handback: bool) -> StateTag {
        StateTag { round, handback }
    }

    /// m1s2 anchors with a hand-back per round, over victim tiers of 1000 B
    /// per token read at 1 GB/s, a state 50k tier tokens; HBM evicts session
    /// 1's context ending at round 4's decode (5_010k), with round 4's
    /// prefill end and round 2's anchor.
    fn anchor_chain(specs: &[TierSpec]) -> TierChain {
        anchor_chain_with(specs, false)
    }

    /// [`anchor_chain`], with anchors in place when `in_place`.
    fn anchor_chain_with(specs: &[TierSpec], in_place: bool) -> TierChain {
        let mut chain = TierChain::new(
            specs,
            TierBytes {
                per_token: 1000,
                state: 50_000_000,
            },
            StateRetention::Anchors {
                count: 1,
                stride: 2,
            },
            2,
            TierStateOptions {
                anchors_in_place: in_place,
                ..TierStateOptions::default()
            },
        );
        chain.take_hbm_eviction(
            LeavingContext {
                session_id: 1,
                positions: at(5_010_000),
                end: tag(4, true),
                earlier: vec![
                    RoundState {
                        at: 3_000_000,
                        tag: tag(2, false),
                    },
                    RoundState {
                        at: 5_000_000,
                        tag: tag(4, false),
                    },
                ],
            },
            Time::ZERO,
        );
        chain
    }

    #[test]
    fn a_read_moves_the_anchors_that_survive_its_round_and_charges_every_state() {
        let mut chain = anchor_chain(&[spec(DRAM, 10.0, 1.0, TierWrites::Evictions)]);
        assert_eq!(chain.used_units(0), 5_010_000 + 3 * 50_000);
        assert_eq!(chain.earlier_states(0), 2);
        // An extending round resumes at the decode end: of the earlier states
        // only round 4's prefill end survives it (the next anchor).
        let hit = chain.lookup(1, 5_010_001).unwrap();
        assert_eq!(hit.tokens, 5_010_000);
        assert_eq!(positions_of(&chain.read_states(1, hit)), [5_000_000]);
        assert_eq!(chain.read_units(1, hit, 0), 5_010_000 + 2 * 50_000);
        // An inside round resumes at the round-2 anchor and moves it alone.
        let hit = chain.lookup(1, 4_000_000).unwrap();
        assert_eq!(hit.tokens, 3_000_000);
        assert!(chain.read_states(1, hit).is_empty());
        assert_eq!(chain.read_units(1, hit, 0), 3_000_000 + 50_000);
        let read = chain.read(1, hit, 0, Time::ZERO);
        assert!(read.earlier.is_empty());
        assert_eq!(read.end, tag(2, false));
        assert_eq!(chain.counters(0).loaded_states, 1);
    }

    /// [`anchor_chain`] with anchors in place, over an exclusive DRAM of
    /// `dram_gb` and a victim SSD.
    fn in_place_chain(dram_gb: f64) -> TierChain {
        anchor_chain_with(
            &[
                spec(DRAM, dram_gb, 1.0, TierWrites::EvictionsExclusive),
                spec(SSD, 100.0, 1.0, TierWrites::Evictions),
            ],
            true,
        )
    }

    /// HBM evicts session `session_id`'s context of `tokens`, ending at a
    /// hand-back of `round` with `earlier` (position, round) pass ends.
    fn hbm_evicts(
        chain: &mut TierChain,
        session_id: u32,
        tokens: u64,
        round: u32,
        earlier: &[(u64, u32)],
    ) {
        chain.take_hbm_eviction(
            LeavingContext {
                session_id,
                positions: at(tokens),
                end: tag(round, true),
                earlier: earlier
                    .iter()
                    .map(|&(at, round)| RoundState {
                        at,
                        tag: tag(round, false),
                    })
                    .collect(),
            },
            Time::ZERO,
        );
    }

    #[test]
    fn an_anchor_in_place_is_written_once_and_never_moved_by_a_read() {
        let mut chain = in_place_chain(10.0);
        assert_eq!(chain.counters(0).written_states, 3);
        // An extending round moves only the decode end it resumes from.
        let hit = chain.lookup(1, 5_010_001).unwrap();
        assert!(chain.read_states(1, hit).is_empty());
        assert_eq!(chain.read_units(1, hit, 0), 5_010_000 + 50_000);
        let read = chain.read(1, hit, 0, Time::ZERO);
        assert!(read.earlier.is_empty());
        assert_eq!(read.end, tag(4, true));
        assert_eq!(chain.counters(0).loaded_states, 1);
        // Exclusive DRAM keeps round 4's prefill end, the next anchor, with
        // its KV; round 2's, which the round pushes out, is dropped.
        assert_eq!(chain.used_units(0), 5_000_000 + 50_000);
        assert_eq!(chain.earlier_states(0), 0);
        // HBM evicting round 5's context writes only its new KV and states.
        hbm_evicts(&mut chain, 1, 6_010_000, 5, &[(6_000_000, 5)]);
        assert_eq!(chain.counters(0).written_states, 3 + 2);
        assert_eq!(chain.counters(0).written_tokens, 5_010_000 + 1_010_000);
        assert_eq!(chain.used_units(0), 6_010_000 + 3 * 50_000);
        // DRAM evicting it drops the anchor: SSD gets round 5's two states.
        hbm_evicts(&mut chain, 2, 9_000_000, 0, &[]);
        assert_eq!(chain.used_units(1), 6_010_000 + 2 * 50_000);
        assert_eq!(chain.counters(1).written_states, 2);
        assert_eq!(chain.earlier_states(1), 1);
    }

    #[test]
    fn an_inside_round_moves_the_anchor_it_resumes_from_and_leaves_it_in_place() {
        let mut chain = in_place_chain(10.0);
        let hit = chain.lookup(1, 4_000_000).unwrap();
        assert_eq!(hit.tokens, 3_000_000);
        // HBM still holds the context's KV: only the anchor moves.
        assert_eq!(chain.read_units(1, hit, 3_000_000), 50_000);
        let read = chain.read(1, hit, 3_000_000, Time::ZERO);
        assert!(read.earlier.is_empty());
        assert_eq!(read.end, tag(2, false));
        // The anchor stays in DRAM with its KV prefix; nothing else does.
        assert_eq!(chain.used_units(0), 3_000_000 + 50_000);
        // An entry of anchors alone leaves DRAM whole, writing SSD nothing.
        hbm_evicts(&mut chain, 2, 9_900_000, 0, &[]);
        assert_eq!(chain.used_units(0), 9_900_000 + 50_000);
        assert_eq!(chain.used_units(1), 0);
        assert_eq!(chain.counters(1).stored_entries, 0);
    }

    #[test]
    fn a_demotion_does_not_rewrite_an_anchor_another_tier_holds() {
        // DRAM too small for the entry: it lands in SSD with its anchor.
        let mut chain = in_place_chain(5.1);
        assert_eq!(chain.used_units(1), 5_010_000 + 3 * 50_000);
        // An inside round resumes from round 2's anchor in SSD, and HBM later
        // evicts its context (round 3, carrying the anchor) into DRAM: DRAM is
        // written its KV and new states, not the anchor.
        let hit = chain.lookup(1, 3_500_000).unwrap();
        assert_eq!((hit.tier, hit.tokens), (1, 3_000_000));
        chain.read(1, hit, 0, Time::ZERO);
        hbm_evicts(
            &mut chain,
            1,
            4_000_000,
            3,
            &[(3_000_000, 2), (3_900_000, 3)],
        );
        assert_eq!(chain.counters(0).written_states, 2);
        assert_eq!(chain.used_units(0), 4_000_000 + 2 * 50_000);
    }

    #[test]
    fn an_ssd_entry_drops_the_anchors_a_read_round_pushes_out() {
        // DRAM too small for the entry: it lands in SSD with its anchor.
        let mut chain = in_place_chain(1.0);
        assert_eq!(chain.used_units(0), 0);
        assert_eq!(chain.counters(1).written_states, 3);
        // A read moves the decode end alone; SSD keeps the entry but drops
        // round 2's anchor, which the round pushes out.
        let hit = chain.lookup(1, 5_010_001).unwrap();
        chain.read(1, hit, 0, Time::ZERO);
        assert_eq!(chain.used_units(1), 5_010_000 + 2 * 50_000);
        // HBM evicts round 5's context, whose round-4 anchor SSD holds: DRAM
        // (too small) passes it to SSD, which writes only the new states.
        hbm_evicts(&mut chain, 1, 6_010_000, 5, &[(6_000_000, 5)]);
        assert_eq!(chain.counters(1).written_states, 3 + 2);
        assert_eq!(chain.used_units(1), 6_010_000 + 3 * 50_000);
    }

    #[test]
    fn a_victim_merge_keeps_the_longer_context_and_the_latest_k_states() {
        let mut chain = chain(&[spec(DRAM, 1e-2, 1e-3, TierWrites::Evictions)], 0, 2);
        chain.take_hbm_eviction(leaving(1, 300, &[100]), Time::ZERO);
        chain.take_hbm_eviction(leaving(1, 200, &[50]), Time::ZERO);
        assert_eq!(entry_states(&chain, 0, 1), [200, 300]);
        let mut tagged_leaving = leaving(1, 500, &[]);
        tagged_leaving.earlier = vec![tagged(400, 3)];
        chain.take_hbm_eviction(tagged_leaving, Time::ZERO);
        assert_eq!(entry_states(&chain, 0, 1), [400, 500]);
    }

    #[test]
    fn a_cut_keeps_the_states_at_or_before_it() {
        let mut chain = chain(&[spec(DRAM, 1e-2, 1e-3, TierWrites::Evictions)], 10_000, 3);
        let mut entry = leaving(1, 300, &[]);
        entry.earlier = vec![tagged(100, 0), tagged(200, 1)];
        entry.end = pass(2);
        chain.take_hbm_eviction(entry, Time::ZERO);
        chain.cut(1, 250);
        assert_eq!(entry_states(&chain, 0, 1), [100, 200]);
        assert_eq!(chain.tier(chain.at(0)).entries[&1].end, pass(1));
        assert_eq!(chain.used_units(0), 200 + 2 * 10);
        assert_eq!(hit(&chain, 1, 250), Some((0, 200)));
    }

    #[test]
    fn an_exclusive_tier_moves_an_entry_and_its_states_into_hbm() {
        let mut chain = chain(
            &[spec(DRAM, 1e-2, 1e-3, TierWrites::EvictionsExclusive)],
            10_000,
            2,
        );
        chain.take_hbm_eviction(leaving(1, 300, &[100, 200]), Time::ZERO);
        let read = chain.read(1, chain.lookup(1, 300).unwrap(), 0, Time::ZERO);
        assert!(
            read.earlier.is_empty(),
            "k = 2 moves the resume state alone"
        );
        assert_eq!(chain.used_units(0), 0);
        assert_eq!(chain.earlier_states(0), 0);
    }

    #[test]
    fn a_victim_chain_demotes_states_with_their_kv() {
        let mut chain = chain(
            &[
                spec(DRAM, 1e-3, 1e-3, TierWrites::Evictions),
                spec(SSD, 1e-2, 1e-4, TierWrites::Evictions),
            ],
            50_000,
            2,
        );
        chain.take_hbm_eviction(leaving(1, 400, &[200]), Time::ZERO);
        chain.take_hbm_eviction(leaving(2, 600, &[]), Time::ZERO);
        assert_eq!(entry_states(&chain, 1, 1), [200, 400]);
        assert_eq!(chain.counters(1).written_states, 2);
    }

    #[test]
    fn warm_start_seeds_the_slowest_tier() {
        let mut chain = dram_ssd(TierWrites::EveryContext, TierWrites::EveryContext);
        chain.seed(7, at(500), Time::ZERO);
        assert_eq!(hit(&chain, 7, 500), Some((1, 500)));
        assert_eq!(chain.counters(1).stored_entries, 1);
    }

    #[test]
    fn the_event_log_keeps_writes_evictions_cuts_and_reads() {
        let mut chain = dram_ssd(TierWrites::Evictions, TierWrites::Evictions);
        chain.record_events();
        chain.take_hbm_eviction(leaving(1, 600, &[]), Time::ZERO);
        chain.take_hbm_eviction(leaving(2, 600, &[]), Time::ZERO);
        chain.read(2, chain.lookup(2, 600).unwrap(), 100, Time::ZERO);
        chain.cut(1, 10);
        let kinds: Vec<(usize, TierEventKind, u32)> = chain
            .take_events()
            .iter()
            .map(|event| (event.tier, event.kind, event.session_id))
            .collect();
        assert_eq!(
            kinds,
            [
                (0, TierEventKind::Victim, 1),
                (0, TierEventKind::Evict, 1),
                (0, TierEventKind::Victim, 2),
                (1, TierEventKind::Victim, 1),
                (0, TierEventKind::Read, 2),
                (1, TierEventKind::Cut, 1),
            ]
        );
        assert!(chain.take_events().is_empty());
    }

    #[test]
    fn tier_bytes_follow_the_most_loaded_stage_unless_balanced() {
        // PP8 of GLM-5.3-Flash: 11 DSA layers of 545 B, at most 2 per stage.
        let stages: Vec<TierBytes> = [1, 2, 2, 1, 1, 2, 1, 1]
            .into_iter()
            .map(|layers| TierBytes {
                per_token: layers * 545,
                state: 0,
            })
            .collect();
        assert_eq!(TierBytes::of_stages(&stages, false).per_token, 1_090);
        assert_eq!(
            TierBytes::of_stages(&stages, true).per_token,
            750,
            "5995 B over 8 stages, rounded up"
        );
    }

    #[test]
    fn a_layout_stores_its_per_token_parts_and_its_reusable_states_unpadded() {
        use crate::arch::kv_layout::KvCachePart;
        let layout = KvCacheLayout::new()
            .with_part(KvCachePart::per_token(
                "mla",
                512,
                crate::arch::kv_layout::KvPrecision::FP8_E4M3,
            ))
            .with_part(KvCachePart::compressed(
                "indexer",
                4,
                132,
                crate::arch::kv_layout::KvPrecision::FP8_E4M3,
            ))
            .with_part(
                KvCachePart::per_request(
                    "kda",
                    1_000,
                    crate::arch::kv_layout::KvPrecision::FP8_E4M3,
                )
                .padded_to(4_096),
            )
            .with_part(
                KvCachePart::per_request("tail", 64, crate::arch::kv_layout::KvPrecision::FP8_E4M3)
                    .not_prefix_reusable(),
            );
        assert_eq!(
            TierBytes::of_layout(&layout),
            TierBytes {
                per_token: 545,
                state: 1_000
            }
        );
    }

    #[test]
    fn a_pipeline_folds_its_stage_layouts() {
        use crate::arch::kv_layout::KvCachePart;
        // A 1-DSA stage with a 30 B state, then a 2-DSA one with 20 B.
        let stages = [(1, 30), (2, 20)].map(|(layers, state)| {
            KvCacheLayout::new()
                .with_part(KvCachePart::per_token(
                    "mla",
                    layers * 545,
                    crate::arch::kv_layout::KvPrecision::FP8_E4M3,
                ))
                .with_part(KvCachePart::per_request(
                    "kda",
                    state,
                    crate::arch::kv_layout::KvPrecision::FP8_E4M3,
                ))
        });
        assert_eq!(
            TierBytes::of_pipeline(&stages, false),
            TierBytes {
                per_token: 1_090,
                state: 20
            }
        );
        assert_eq!(
            TierBytes::of_pipeline(&stages, true),
            TierBytes {
                per_token: 818,
                state: 25
            },
            "1635 B and 50 B over 2 stages, rounded up"
        );
    }

    #[test]
    fn tiers_read_one_state_per_context_on_the_same_gpu_as_the_kv() {
        let stages = [(545, 30), (1_090, 20), (1_090, 50), (0, 7)]
            .map(|(per_token, state)| TierBytes { per_token, state });
        assert_eq!(
            TierBytes::of_stages(&stages, false).state,
            20,
            "the first stage with the most KV bytes per token"
        );
        assert_eq!(
            TierBytes::of_stages(&stages, true).state,
            27,
            "107 B over 4 stages, rounded up"
        );
        assert_eq!(TierBytes::of_stages(&[], false), TierBytes::default());
        assert_eq!(
            TierBytes {
                per_token: 1_635,
                state: 39_081_984
            }
            .state_tokens(),
            23_904
        );
    }

    #[test]
    fn a_loading_area_shrinks_the_tier_and_hops_queue_on_its_channel() {
        // DRAM holds 1M tokens and reads 10,000 tokens per ms.
        let mut chain = chain(
            &[
                spec(DRAM, 1.0, 10.0, TierWrites::Evictions),
                spec(SSD, 10.0, 1.0, TierWrites::Evictions),
            ],
            0,
            1,
        );
        let capacity = chain.tier(chain.at(0)).capacity;
        chain.set_loading_area(0.05, 100_000_500);
        let report = chain.loading_report().unwrap();
        assert_eq!(report.dram_area, capacity / 20);
        assert_eq!(chain.tier(chain.at(0)).capacity, capacity - capacity / 20);
        assert_eq!(report.hbm_area, 100_000, "whole tier tokens");
        // 1M tokens take 100 ms, back to back, and a DRAM read queues behind.
        let charge = StagedCharge {
            queue: LoadingQueue::Dram,
            landed: 1_000_000,
            read: 1_000_000,
        };
        assert_eq!(
            chain.hop(1, 1_000_000, charge, Time::ZERO),
            Time::from_ms(100.0)
        );
        assert_eq!(
            chain.hop(2, 1_000_000, charge, Time::ZERO),
            Time::from_ms(200.0)
        );
        assert_eq!(chain.queue_wait(0, Time::ZERO), Time::from_ms(200.0));
        assert_eq!(chain.counters(0).loads, 0, "a hop is no tier access");
    }

    #[test]
    fn only_an_ssd_read_behind_a_dram_area_lands_in_dram_first() {
        // A state is one tier token.
        let staged = |specs: &[TierSpec], tier: usize| {
            let mut chain = chain(specs, 1_000, 1);
            chain.set_loading_area(0.1, 100_000_000);
            chain
                .staged_charge(tier, 400, 1)
                .map(|charge| (charge.queue, charge.landed, charge.read))
        };
        let dram = spec(DRAM, 1.0, 10.0, TierWrites::EveryContext);
        let ssd = spec(SSD, 10.0, 1.0, TierWrites::EveryContext);
        assert_eq!(
            staged(&[dram, ssd], 1),
            Some((LoadingQueue::Dram, 401, 401))
        );
        assert_eq!(staged(&[dram, ssd], 0), Some((LoadingQueue::Hbm, 401, 401)));
        assert_eq!(
            staged(&[ssd], 0),
            Some((LoadingQueue::Hbm, 401, 401)),
            "SSD alone is the fastest tier"
        );
        assert_eq!(chain(&[dram], 0, 1).staged_charge(0, 400, 1), None);
    }

    /// HBM -> DRAM -> SSD victim chain, 1000 B per token, 1 GB/s (1,000
    /// tokens per ms), a 50k-token state stored over `ratio`, two states kept.
    fn compressed_chain(dram_gb: f64, ratio: f64) -> TierChain {
        TierChain::new(
            &[
                spec(DRAM, dram_gb, 1.0, TierWrites::Evictions),
                spec(SSD, 10.0, 1.0, TierWrites::Evictions),
            ],
            TierBytes {
                per_token: 1000,
                state: 50_000_000,
            },
            StateRetention::Latest { k: 2 },
            1,
            TierStateOptions {
                compression_ratio: ratio,
                ..TierStateOptions::default()
            },
        )
    }

    #[test]
    fn a_compressed_state_costs_its_stored_size_except_on_the_host_to_gpu_copy() {
        // Ratio 2: a state is stored as 25k tier tokens.
        let mut chain = compressed_chain(1.0, 2.0);
        chain.take_hbm_eviction(leaving(1, 100_000, &[60_000]), Time::ZERO);
        assert_eq!(
            chain.used_units(0),
            100_000 + 2 * 25_000,
            "DRAM stores both states compressed"
        );
        assert_eq!(chain.counters(0).written_states, 2);
        let hit = chain.lookup(1, 100_000).unwrap();
        assert_eq!(hit.tier, 0);
        // With k = 2 and one state added per round, the read moves the end
        // state only, decoded on the host before the copy.
        assert_eq!(chain.read_units(1, hit, 0), 100_000 + 50_000);
        assert_eq!(
            chain.read(1, hit, 0, Time::ZERO).ready,
            Time::from_ms(150.0)
        );

        // A DRAM too small for the entry passes it to SSD, compressed.
        let mut chain = compressed_chain(0.1, 2.0);
        chain.set_loading_area(0.1, 1_000_000_000);
        chain.take_hbm_eviction(leaving(2, 100_000, &[60_000]), Time::ZERO);
        assert_eq!(chain.used_units(0), 0);
        assert_eq!(chain.used_units(1), 100_000 + 2 * 25_000);
        let hit = chain.lookup(2, 100_000).unwrap();
        assert_eq!(hit.tier, 1);
        assert_eq!(
            chain.read_units(2, hit, 0),
            100_000 + 25_000,
            "SSD reads the stored state"
        );
        let charge = chain.staged_charge(1, 100_000, 1).unwrap();
        assert_eq!(charge.queue, LoadingQueue::Dram);
        assert_eq!(charge.read, 100_000 + 25_000, "DRAM's area holds it stored");
        assert_eq!(charge.landed, 100_000 + 50_000, "HBM lands it decoded");
        assert_eq!(
            chain.read(2, hit, 0, Time::ZERO).ready,
            Time::from_ms(125.0)
        );
        assert_eq!(
            chain.hop(2, 100_000, charge, Time::from_ms(125.0)),
            Time::from_ms(275.0),
            "the hop copies it decoded on DRAM's channel"
        );
    }

    #[test]
    fn uncompressed_states_cost_the_same_everywhere() {
        let chain = compressed_chain(1.0, 1.0);
        assert_eq!(chain.state_tokens, 50_000);
        assert_eq!(chain.read_units_of(0, 0, 1), 50_000);
        assert_eq!(chain.read_units_of(1, 0, 1), 50_000);
        assert_eq!(chain.landed_units_of(0, 1), 50_000);
        // A ratio rounds the stored bytes up, then whole tier tokens.
        let options = TierStateOptions {
            compression_ratio: 1.86,
            ..TierStateOptions::default()
        };
        assert_eq!(options.stored_state_bytes(36_904_960), 19_841_377);
        assert_eq!(
            TierStateOptions::default().stored_state_bytes(36_904_960),
            36_904_960
        );
    }

    #[test]
    fn a_read_starts_in_an_area_it_fits_in_or_an_empty_one() {
        let area = |used| LoadingArea { size: 100, used };
        assert!(area(0).fits(500));
        assert!(area(40).fits(60));
        assert!(!area(41).fits(60));
    }
}
