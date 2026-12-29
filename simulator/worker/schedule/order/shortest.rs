use common::Time;
use ledger::{Facts, Key, Order, ReqView};

/// The fewest prompt tokens left to compute first.
pub struct ShortestPrefill;

impl Order for ShortestPrefill {
    fn best(&self, r: &Facts) -> Key {
        (u64::from(r.prompt_end() - r.most_cached()), 0, 0)
    }

    fn key(&self, r: &ReqView, _now: Time) -> Key {
        (u64::from(r.prefill_left()), 0, 0)
    }
}

/// [`ShortestPrefill`], but a request that has waited `max_wait` goes before
/// all that have not, in arrival order.
pub struct ShortestWithDeadline {
    pub max_wait: Time,
}

impl Order for ShortestWithDeadline {
    fn best(&self, r: &Facts) -> Key {
        (0, r.arrived_seq(), 0)
    }

    fn key(&self, r: &ReqView, now: Time) -> Key {
        if now >= r.arrived() + self.max_wait {
            (0, r.arrived_seq(), 0)
        } else {
            (1, u64::from(r.prefill_left()), 0)
        }
    }
}
