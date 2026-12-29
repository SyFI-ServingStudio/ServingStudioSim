//! What one host tier holds: its entries, the room they take and the order
//! they leave in.
//!
//! It counts tier tokens and knows nothing of what a tier is written, of the
//! tiers around it or of reads; [`super::tier_chain`] decides those. Nothing
//! outside this file changes the charges, so they always add up.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::rc::Rc;

use common::IdMap;

use super::eviction_order::{EvictionKey, PrefixCachePolicy, Residency};
use super::kv_accounting::ResumePositions;
use super::state_retention::{RoundState, StateTag};

/// One session's context in a tier.
#[derive(Clone, Debug)]
pub(super) struct TierEntry {
    pub(super) positions: ResumePositions,
    /// The state at `positions.end()`.
    pub(super) end: StateTag,
    /// Earlier round-end states, ascending, each below the end.
    pub(super) earlier: Vec<RoundState>,
    /// Anchors in place: what an exclusive tier keeps of an entry a read
    /// moved into HBM, every state an anchor.
    pub(super) anchors_only: bool,
    pub(super) residency: Residency,
}

impl TierEntry {
    pub(super) fn tokens(&self) -> u64 {
        self.positions.end()
    }

    /// Its states, the end's last.
    pub(super) fn states(&self) -> impl Iterator<Item = RoundState> + '_ {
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
    pub(super) fn positions_cut_at(&self, last: u64) -> ResumePositions {
        if self.positions.floor(last) == last {
            self.positions.truncated(last)
        } else {
            ResumePositions::at_state(last)
        }
    }
}

pub(super) struct TierContents {
    capacity: u64,
    /// One state in tier tokens, as the tier stores it.
    state_tokens: u64,
    used: u64,
    used_tokens: u64,
    earlier_states: u64,
    entries: IdMap<u32, TierEntry>,
    policy: PrefixCachePolicy,
    /// `entries` by the policy's key: the first leaves first.
    eviction_order: BTreeSet<EvictionKey>,
    /// The counter residencies read: the tier's own, or one the same tier of
    /// several ranks shares ([`Self::share_clock`]).
    clock: Rc<Cell<u64>>,
}

impl TierContents {
    pub(super) fn new(capacity: u64, state_tokens: u64, policy: PrefixCachePolicy) -> Self {
        Self {
            capacity,
            state_tokens,
            used: 0,
            used_tokens: 0,
            earlier_states: 0,
            entries: IdMap::default(),
            policy,
            eviction_order: BTreeSet::new(),
            clock: Rc::new(Cell::new(0)),
        }
    }

    pub(super) fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Tier tokens the entries take.
    pub(super) fn used(&self) -> u64 {
        self.used
    }

    /// Context tokens the entries hold.
    pub(super) fn used_tokens(&self) -> u64 {
        self.used_tokens
    }

    /// Earlier round-end states the entries hold.
    pub(super) fn earlier_states(&self) -> u64 {
        self.earlier_states
    }

    /// Room left, in tier tokens.
    pub(super) fn room(&self) -> u64 {
        self.capacity.saturating_sub(self.used)
    }

    /// Give up `units` of the capacity to another use.
    pub(super) fn carve_out(&mut self, units: u64) {
        self.capacity -= units;
    }

    /// Read `clock` from now on, so that keys order entries across every tier
    /// that does.
    pub(super) fn share_clock(&mut self, clock: &Rc<Cell<u64>>) {
        assert!(self.entries.is_empty(), "space is shared before any store");
        self.clock = Rc::clone(clock);
    }

    pub(super) fn entry(&self, session_id: u32) -> Option<&TierEntry> {
        self.entries.get(&session_id)
    }

    /// Context tokens of the session's entry, 0 without one.
    pub(super) fn entry_tokens(&self, session_id: u32) -> u64 {
        self.entry(session_id).map_or(0, TierEntry::tokens)
    }

    /// What `tokens` of context with `earlier` states below its end takes.
    pub(super) fn charge(&self, tokens: u64, earlier: usize) -> u64 {
        tokens + (1 + earlier as u64) * self.state_tokens
    }

    pub(super) fn charge_of(&self, entry: &TierEntry) -> u64 {
        self.charge(entry.tokens(), entry.earlier.len())
    }

    /// Where `session_id`'s `entry` stands, or would, in this tier's order.
    pub(super) fn key(&self, session_id: u32, entry: &TierEntry) -> EvictionKey {
        self.policy
            .key(session_id, entry.residency, self.charge_of(entry))
    }

    /// The entry that leaves first.
    pub(super) fn first_out(&self) -> Option<EvictionKey> {
        self.eviction_order.first().copied()
    }

    /// What has to leave for `charge` more to fit when only entries before
    /// `limit` may: the last of them, `Some(None)` when it fits as is, `None`
    /// when they do not free enough.
    pub(super) fn last_out_for(
        &self,
        charge: u64,
        limit: EvictionKey,
    ) -> Option<Option<EvictionKey>> {
        let mut room = self.room();
        let mut last_out = None;
        let mut leaving = self.eviction_order.iter().take_while(|&&key| key < limit);
        while room < charge {
            let &key = leaving.next()?;
            room += self.charge_of(&self.entries[&key.session_id]);
            last_out = Some(key);
        }
        Some(last_out)
    }

    /// The first entry that stays once `units` more are written, of the
    /// entries held now; `None` when all leave.
    pub(super) fn first_kept(&self, units: u64) -> Option<EvictionKey> {
        let mut room = self.room();
        self.eviction_order.iter().copied().find(|key| {
            let stays = room >= units;
            room += self.charge_of(&self.entries[&key.session_id]);
            stays
        })
    }

    /// Sessions whose entries leave before `kept` (`None`: all), in order.
    pub(super) fn leaving_before(
        &self,
        kept: Option<EvictionKey>,
    ) -> impl Iterator<Item = u32> + '_ {
        self.eviction_order
            .iter()
            .take_while(move |&&key| kept.is_none_or(|kept| key < kept))
            .map(|key| key.session_id)
    }

    /// Whether the session has an entry that does not leave before `kept`.
    pub(super) fn keeps(&self, session_id: u32, kept: Option<EvictionKey>) -> bool {
        self.entry(session_id)
            .is_some_and(|entry| kept.is_some_and(|kept| self.key(session_id, entry) >= kept))
    }

    /// Store a context as the session's new entry; its stay goes on from
    /// `stay`, or starts now. The caller has removed the old one and made
    /// room.
    pub(super) fn store(
        &mut self,
        session_id: u32,
        positions: ResumePositions,
        end: StateTag,
        earlier: Vec<RoundState>,
        anchors_only: bool,
        stay: Option<Residency>,
    ) {
        let now = self.next_time();
        let residency = stay.map_or(Residency::starting(now), |stay| {
            Residency::continuing(now, stay)
        });
        self.put(
            session_id,
            TierEntry {
                positions,
                end,
                earlier,
                anchors_only,
                residency,
            },
        );
    }

    /// Put in an entry taken from here or from a tier sharing the clock; its
    /// stay goes on.
    pub(super) fn put(&mut self, session_id: u32, entry: TierEntry) {
        self.used += self.charge_of(&entry);
        self.used_tokens += entry.tokens();
        self.earlier_states += entry.earlier.len() as u64;
        self.eviction_order.insert(self.key(session_id, &entry));
        let replaced = self.entries.insert(session_id, entry);
        debug_assert!(replaced.is_none(), "one entry per session");
    }

    pub(super) fn remove(&mut self, session_id: u32) -> Option<TierEntry> {
        let entry = self.entries.remove(&session_id)?;
        self.eviction_order.remove(&self.key(session_id, &entry));
        self.used -= self.charge_of(&entry);
        self.used_tokens -= entry.tokens();
        self.earlier_states -= entry.earlier.len() as u64;
        Some(entry)
    }

    /// The session's entry was read.
    pub(super) fn note_read(&mut self, session_id: u32) {
        self.refresh(session_id, 1);
    }

    /// The session's entry was written what it already holds: current again,
    /// but nothing was gained from it.
    pub(super) fn note_rewritten(&mut self, session_id: u32) {
        self.refresh(session_id, 0);
    }

    fn refresh(&mut self, session_id: u32, uses: u64) {
        if let Some(mut entry) = self.remove(session_id) {
            entry.residency.last_used = self.next_time();
            entry.residency.uses += uses;
            self.put(session_id, entry);
        }
    }

    /// Keep the session's entry as `states` (ascending, the last its end; at
    /// least one): its context cut there, with only these states (all anchors
    /// when `anchors_only`), its stay going on.
    pub(super) fn keep_only(
        &mut self,
        session_id: u32,
        mut states: Vec<RoundState>,
        anchors_only: bool,
    ) {
        let entry = self.remove(session_id).expect("an entry to cut");
        let end = states.pop().expect("a state to keep");
        let positions = entry.positions_cut_at(end.at);
        self.store(
            session_id,
            positions,
            end.tag,
            states,
            anchors_only,
            Some(entry.residency),
        );
    }

    fn next_time(&self) -> u64 {
        let time = self.clock.get();
        self.clock.set(time + 1);
        time
    }
}
