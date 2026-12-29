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
//! - [`eviction_order`] — which retained context leaves first, in HBM and in
//!   every tier behind it.
//! - [`prefix_cache`] — the evictable retained-session tier.
//! - [`prefix_cache_journal`] — turning cache mutations into logged events.
//! - [`balanced_retention`] — a pipeline's retained prefixes stored once over
//!   its stages, and the copy-engine pull a hit makes.
//! - [`state_retention`] — which round-end recurrent states a retained
//!   context keeps.
//! - [`prefix_tiers`] — the host DRAM/SSD tiers behind every partition's
//!   prefix cache, and the reads from them.
//! - [`loading_area`] — the room staged reads land in.
//! - [`tier_spec`] — a host tier's size, bandwidth and writes, and the bytes
//!   one GPU stores in it.
//! - [`tier_contents`] — one tier's entries, the room they take and the order
//!   they leave in.
//! - [`tier_chain`] — how contexts move between HBM and one partition's tiers:
//!   writes, victim merges, cuts and reads.
//! - [`stage_tier_space`] — one pipeline stage's ranks sharing their tiers.
//! - [`tier_reads`] — reads from those tiers in flight, and what admissions
//!   found where.

pub(crate) mod balanced_retention;
pub(crate) mod eviction_order;
pub(crate) mod handoff_bytes;
pub(crate) mod host_tier;
pub(crate) use ledger::kv_accounting;
pub(crate) mod kv_cache_report;
pub(crate) mod loading_area;
pub(crate) mod prefix_cache;
pub(crate) mod prefix_cache_journal;
pub(crate) mod prefix_tiers;
pub(crate) mod request_ledger;
pub(crate) mod resident_partition;
pub(crate) use ledger::state_retention;
mod stage_tier_space;
pub(crate) mod tier_chain;
mod tier_contents;
pub(crate) mod tier_reads;
pub(crate) mod tier_spec;
