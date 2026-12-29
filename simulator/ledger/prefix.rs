//! Prefixes finished requests left in one rank's memory.
//!
//! They fill only memory nothing else needs. The cache knows no eviction
//! policy: it is given one [`Score`] and drops the smallest first.

use std::collections::{BTreeSet, HashMap};

use crate::kv_accounting::{KvAccounting, ResumePositions};
use crate::Key;

/// What an eviction policy may know of a retained prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefix {
    pub session: u32,
    pub tokens: u64,
    pub units: u64,
    /// When the session was first stored, and last stored, as sequence numbers.
    pub first_stored: u64,
    pub last_stored: u64,
    /// How many requests resumed from it.
    pub hits: u64,
}

/// An eviction policy: the smallest score is dropped first.
pub type Score = fn(&Prefix) -> Key;

#[derive(Clone, Debug)]
struct Entry {
    prefix: Prefix,
    positions: ResumePositions,
}

#[derive(Clone, Debug)]
pub(crate) struct PrefixCache {
    score: Score,
    /// A ceiling below the rank's memory; free memory limits it further.
    max_units: u64,
    entries: HashMap<u32, Entry>,
    order: BTreeSet<(Key, u32)>,
    used: u64,
    next_seq: u64,
}

impl PrefixCache {
    pub(crate) fn new(max_units: u64, score: Score) -> Self {
        Self {
            score,
            max_units,
            entries: HashMap::new(),
            order: BTreeSet::new(),
            used: 0,
            next_seq: 0,
        }
    }

    pub(crate) fn used(&self) -> u64 {
        self.used
    }

    pub(crate) fn units(&self, session: u32) -> Option<u64> {
        self.entries.get(&session).map(|entry| entry.prefix.units)
    }

    /// Tokens a request sharing `shared` tokens with `session` resumes from.
    pub(crate) fn hit(&self, session: u32, shared: u32) -> u32 {
        self.entries
            .get(&session)
            .map_or(0, |entry| entry.positions.floor(u64::from(shared)) as u32)
    }

    /// Prefixes in the order they would be dropped, after `last`.
    pub(crate) fn victims_after(
        &self,
        last: Option<(Key, u32)>,
    ) -> impl Iterator<Item = ((Key, u32), u64)> + '_ {
        use std::ops::Bound::{Excluded, Unbounded};
        self.order
            .range((last.map_or(Unbounded, Excluded), Unbounded))
            .map(|&at| (at, self.entries[&at.1].prefix.units))
    }

    pub(crate) fn remove(&mut self, session: u32) -> Option<Prefix> {
        let entry = self.entries.remove(&session)?;
        self.order.remove(&((self.score)(&entry.prefix), session));
        self.used -= entry.prefix.units;
        Some(entry.prefix)
    }

    /// Keep what fits of a finished context within `room` units, dropping
    /// others for it. `taken` is what the request found when it took the
    /// session's previous entry.
    pub(crate) fn store(
        &mut self,
        accounting: &KvAccounting,
        session: u32,
        prompt_end: u64,
        context: u64,
        room: u64,
        taken: Option<(u64, u64)>,
    ) {
        self.remove(session);
        let room = room.min(self.max_units);
        self.shrink_to(room);
        let positions =
            accounting.largest_fitting(&accounting.resume_positions(prompt_end, context), room);
        if positions.end() == 0 {
            return;
        }
        let units = accounting.entry_charge(&positions);
        self.shrink_to(room - units);
        let seq = self.next_seq;
        self.next_seq += 1;
        let (first_stored, hits) = taken.unwrap_or((seq, 0));
        let prefix = Prefix {
            session,
            tokens: positions.end(),
            units,
            first_stored,
            last_stored: seq,
            hits,
        };
        self.order.insert(((self.score)(&prefix), session));
        self.entries.insert(session, Entry { prefix, positions });
        self.used += units;
    }

    fn shrink_to(&mut self, room: u64) {
        while self.used > room {
            let &(_, session) = self.order.first().expect("used units belong to entries");
            self.remove(session);
        }
    }
}
