//! Which waiting request goes first, one policy per file or line.

mod shortest;

use common::Time;
use ledger::{Facts, Key, Order, ReqView};

pub use shortest::{ShortestPrefill, ShortestWithDeadline};

/// Arrival order. A retracted request returns to its old place, ahead of
/// everything that arrived after it (vLLM).
pub struct Fifo;

impl Order for Fifo {
    fn best(&self, r: &Facts) -> Key {
        (r.arrived_seq(), 0, 0)
    }
}

/// The order requests joined the queue. A retracted request joins behind the
/// rest (SGLang).
pub struct QueueTime;

impl Order for QueueTime {
    fn best(&self, r: &Facts) -> Key {
        (r.queued_seq(), 0, 0)
    }
}

/// The oldest conversation first.
pub struct ConversationStart;

impl Order for ConversationStart {
    fn best(&self, r: &Facts) -> Key {
        (r.conversation_start().as_ns(), 0, 0)
    }
}

/// The longest prefix found in memory now first.
pub struct LongestPrefix;

impl Order for LongestPrefix {
    fn best(&self, r: &Facts) -> Key {
        (u64::MAX - u64::from(r.most_cached()), 0, 0)
    }

    fn key(&self, r: &ReqView, _now: Time) -> Key {
        (u64::MAX - u64::from(r.resume_at()), 0, 0)
    }
}
