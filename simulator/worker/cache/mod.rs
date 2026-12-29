//! Eviction policies: which retained prefix leaves first. One function each,
//! the smallest score first; the ledger keeps the order.

use ledger::{Key, Prefix};

/// The one stored longest ago.
pub fn least_recent(p: &Prefix) -> Key {
    (p.last_stored, 0, u64::from(p.session))
}

/// The session that has been kept longest, however often it was used.
pub fn first_in(p: &Prefix) -> Key {
    (p.first_stored, 0, u64::from(p.session))
}

pub fn least_used(p: &Prefix) -> Key {
    (p.hits, p.first_stored, u64::from(p.session))
}

pub fn largest(p: &Prefix) -> Key {
    (u64::MAX - p.units, p.first_stored, u64::from(p.session))
}
