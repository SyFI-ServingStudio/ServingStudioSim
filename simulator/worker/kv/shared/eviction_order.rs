//! Which retained context leaves first when a cache needs room.
//!
//! HBM's prefix cache and the DRAM/SSD tiers behind it order their entries by
//! the same key. Each decides on its own when an entry counts as used (a hit
//! takes HBM's entry out; a tier's usually stays) and updates its
//! [`Residency`]; this file only turns that into an order.

use serde::Deserialize;

/// Victim selection when retained session KV must be evicted.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum PrefixCachePolicy {
    /// Hits refresh recency; the least recently used session is evicted first.
    #[default]
    Lru,
    /// Hits do not refresh order; the oldest inserted session is evicted first.
    Fifo,
    /// The least frequently consumed session is evicted, with age as the tie-break.
    Lfu,
    /// The largest retained session is evicted, with age as the tie-break.
    LargestFirst,
}

/// What a cache remembers of an entry's stay. The times are readings of the
/// cache's own counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Residency {
    pub(super) inserted: u64,
    pub(super) last_used: u64,
    pub(super) uses: u64,
}

impl Residency {
    /// An entry stored at `at` in place of one whose stay was `earlier`: its
    /// age and uses go on.
    pub(super) fn continuing(at: u64, earlier: Self) -> Self {
        Self {
            last_used: at,
            ..earlier
        }
    }

    /// An entry stored at `at` and not used yet.
    pub(super) fn starting(at: u64) -> Self {
        Self {
            inserted: at,
            last_used: at,
            uses: 0,
        }
    }
}

/// Where an entry stands: the smallest leaves first. The session breaks
/// every tie, so no two entries of one cache compare equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct EvictionKey {
    rank: (u64, u64),
    pub(super) session_id: u32,
}

impl PrefixCachePolicy {
    /// The key of `session_id`'s entry, which occupies `charge` units.
    pub(super) fn key(self, session_id: u32, residency: Residency, charge: u64) -> EvictionKey {
        let rank = match self {
            Self::Lru => (residency.last_used, 0),
            Self::Fifo => (residency.inserted, 0),
            Self::Lfu => (residency.uses, residency.inserted),
            Self::LargestFirst => (u64::MAX - charge, residency.inserted),
        };
        EvictionKey { rank, session_id }
    }
}
