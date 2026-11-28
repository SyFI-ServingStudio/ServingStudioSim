//! Reusable pieces the KV store is built from — algorithms, not orchestration.
//!
//! What lives here is only what has real algorithmic content and no
//! store-specific behavior:
//!
//! - [`kv_accounting`] — the arch's `KvCacheLayout` resolved into the units
//!   every charge is counted in: what a request holds, needs to be admitted
//!   and leaves behind for prefix reuse.
//! - [`handoff_bytes`] — what a PD hand-off moves from each stage of a
//!   prefill pipeline, and whether a decode layout can take it.
//! - [`kv_cache_report`] — one resolved pool restated as numbers for
//!   `raw/kv_cache.json` and `simulator kv-cache`.
//! - [`resident_partition`] — one partition's resident set and its
//!   peak-occupancy projection.
//! - [`request_ledger`] — the request-keyed side tables (placement, promised,
//!   held, resolved prefill context) and their per-partition sums.
//! - [`phase_switch_kv`] — a phase-switched server's TP-prefill replica and
//!   KDA-state gather beside the owner's charge.
//! - [`prefix_cache`] — the evictable retained-session tier and its four
//!   replacement policies.
//! - [`prefix_cache_journal`] — turning cache mutations into logged events.
//! - [`balanced_retention`] — a pipeline's retained prefixes stored once over
//!   its stages, and the copy-engine pull a hit makes.
//! - [`state_retention`] — which round-end recurrent states a retained
//!   context keeps.
//! - [`tier_chain`] — the host DRAM/SSD tiers behind one partition's prefix
//!   cache: writes, victim merges, cuts and read channels.
//! - [`tier_reads`] — reads from those tiers in flight, and what admissions
//!   found where.
//! - [`shared_pool`] — a DRAM tier shared by a PD deployment's prefill
//!   instances (Mooncake-like): segments, placement, and its read/write cost.

pub(crate) mod balanced_retention;
pub(crate) mod handoff_bytes;
pub(crate) mod host_tier;
pub(crate) mod kv_accounting;
pub(crate) mod kv_cache_report;
pub(crate) mod phase_switch_kv;
pub(crate) mod prefix_cache;
pub(crate) mod prefix_cache_journal;
pub(crate) mod request_ledger;
pub(crate) mod resident_partition;
pub(crate) mod shared_pool;
pub(crate) mod state_retention;
pub(crate) mod tier_chain;
pub(crate) mod tier_reads;
