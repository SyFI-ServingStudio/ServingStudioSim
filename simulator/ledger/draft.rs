//! A step being decided. A schedule tries actions here and reads their effect
//! at once; the ledger underneath does not change.

use std::cell::OnceCell;
use std::collections::HashSet;

use common::{IdMap, RequestId, SessionInput, Time};

use crate::future::Future;
use crate::ledger::Ledger;
use crate::plan::{Chunk, DecodeRow, Evicted, Start, StepPlan};
use crate::queue::InOrder;
use crate::rank::{RankView, Reserve};
use crate::request::{Facts, Phase, ReqView};
use crate::{Key, Rank};

/// Why an action was refused. A refused action changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocked {
    /// No row budget left for it.
    Rows,
    /// Not enough KV memory, with every retained prefix dropped.
    Memory,
    /// Already in this step or in an unfinished batch, retracted in this
    /// step, or bound to another rank.
    NotReady,
    /// A retraction undid part of this step; the schedule runs again from
    /// the start. Nothing more happens until it returns.
    Restarting,
}

/// A draft's changes to one rank.
#[derive(Clone, Debug, Default)]
pub(crate) struct RankDraft {
    pub(crate) rows_left: u32,
    pub(crate) promised: u64,
    pub(crate) growth: u64,
    pub(crate) freed: u64,
    pub(crate) freed_checkpoints: u64,
    pub(crate) decode_rows: u32,
    pub(crate) starts: usize,
    pub(crate) retracted: Vec<RequestId>,
    /// The rank's future without the retracted ones, once read.
    pub(crate) future: OnceCell<Future>,
    cache_freed: u64,
    /// Sessions taken by a request or evicted in this step.
    gone: HashSet<u32>,
    last_evicted: Option<(Key, u32)>,
}

/// What one action would do.
struct Effect {
    rank: Rank,
    rows: u32,
    from: u32,
    decodes: bool,
    start: Option<Start>,
    growth: u64,
    /// The session's entry it takes, and that entry's units.
    takes: Option<(u32, u64)>,
    evicts: Vec<((Key, u32), u64)>,
}

pub struct Draft<'a> {
    ledger: &'a Ledger,
    reserve: &'a dyn Reserve,
    now: Time,
    ranks: Vec<RankDraft>,
    chosen: IdMap<RequestId, Rank>,
    restarting: bool,
    plan: StepPlan,
}

impl<'a> Draft<'a> {
    /// Run `schedule` until it finishes without undoing its own choices.
    pub(crate) fn decide(
        ledger: &'a Ledger,
        reserve: &'a dyn Reserve,
        now: Time,
        schedule: &mut dyn FnMut(&mut Draft),
    ) -> StepPlan {
        let mut retracted: Vec<(Rank, RequestId)> = Vec::new();
        let decoding = ledger.ranks.iter().map(|rank| rank.decoding.len()).sum();
        loop {
            let mut draft = Draft {
                ledger,
                reserve,
                now,
                ranks: vec![
                    RankDraft {
                        rows_left: ledger.rows_per_rank,
                        ..RankDraft::default()
                    };
                    ledger.ranks.len()
                ],
                chosen: IdMap::with_capacity_and_hasher(decoding, Default::default()),
                restarting: false,
                plan: StepPlan {
                    revision: ledger.revision,
                    decode: Vec::with_capacity(decoding),
                    ..StepPlan::default()
                },
            };
            for &(rank, id) in &retracted {
                draft.free_retracted(rank, id);
            }
            schedule(&mut draft);
            if !draft.restarting {
                return draft.plan;
            }
            // Each restart adds a retraction, so this ends.
            retracted = draft
                .ranks
                .iter()
                .enumerate()
                .flat_map(|(rank, d)| d.retracted.iter().map(move |&id| (rank, id)))
                .collect();
        }
    }

    // --- Reading ---

    pub fn now(&self) -> Time {
        self.now
    }

    pub fn ranks(&self) -> std::ops::Range<Rank> {
        0..self.ranks.len()
    }

    /// Rows a rank may compute in one step.
    pub fn rows_per_rank(&self) -> u32 {
        self.ledger.rows_per_rank
    }

    /// Rows this rank may still compute in this step.
    pub fn rows_left(&self, rank: Rank) -> u32 {
        self.ranks[rank].rows_left
    }

    /// Requests decoding on `rank`, in the order they entered, without the
    /// retracted ones.
    pub fn decoding(&self, rank: Rank) -> impl Iterator<Item = RequestId> + 'a {
        let gone = self.ranks[rank].retracted.clone();
        let decoding = &self.ledger.ranks[rank].decoding;
        decoding
            .iter()
            .copied()
            .filter(move |id| !gone.contains(id))
    }

    /// Requests with part of their prompt done, in start order.
    pub fn started(&self, rank: Rank) -> impl Iterator<Item = RequestId> + 'a {
        self.ledger.ranks[rank].started.iter().copied()
    }

    /// The requests waiting to start on `rank`, first the one to try first.
    pub fn waiting(&self, rank: Rank) -> InOrder<'a> {
        InOrder::new(&self.ledger.ranks[rank].waiting, rank)
    }

    /// `id`'s place in the order if it started on `rank`; the smallest first.
    pub fn key(&self, id: RequestId, rank: Rank) -> Key {
        self.ledger.order.key(&self.view(id, rank), self.now)
    }

    /// Waiting requests that may start on any rank.
    pub fn unplaced(&self) -> impl Iterator<Item = RequestId> + 'a {
        self.ledger.unplaced.ids()
    }

    pub fn view(&self, id: RequestId, rank: Rank) -> ReqView<'_> {
        ReqView {
            draft: self,
            facts: Facts {
                request: &self.ledger.requests[&id],
            },
            id,
            rank,
        }
    }

    pub fn rank(&self, rank: Rank) -> RankView<'_> {
        self.ledger.rank_view(rank, &self.ranks[rank])
    }

    /// Whether this step retracted a request on `rank`.
    pub fn retracted(&self, rank: Rank) -> bool {
        !self.ranks[rank].retracted.is_empty()
    }

    /// Context tokens `id` would find in `rank`'s memory if it started now.
    pub fn prefix_hit(&self, id: RequestId, rank: Rank) -> u32 {
        let request = &self.ledger.requests[&id];
        let hit = match request.session {
            SessionInput::Standalone => 0,
            SessionInput::PinnedPrefix { prefix_tokens } => prefix_tokens,
            SessionInput::Session { session_id, .. } => {
                if self.ranks[rank].gone.contains(&session_id) {
                    0
                } else {
                    self.ledger.ranks[rank]
                        .cache
                        .hit(session_id, request.session.declared_prefix_tokens())
                }
            }
        };
        // Its last token must be computed for the first output token.
        hit.min(request.prompt_end().saturating_sub(1))
    }

    /// If nothing has started anywhere: how many requests wait, and when the
    /// first of them arrived.
    pub fn only_fresh(&self) -> Option<(usize, Time)> {
        let ledger = self.ledger;
        if ledger
            .ranks
            .iter()
            .any(|rank| !rank.started.is_empty() || !rank.decoding.is_empty())
        {
            return None;
        }
        let waiting = || {
            let placed = ledger.ranks.iter().flat_map(|rank| rank.waiting.ids());
            placed.chain(ledger.unplaced.ids())
        };
        let oldest = waiting().map(|id| ledger.requests[&id].arrived).min()?;
        Some((waiting().count(), oldest))
    }

    // --- Acting ---

    /// Compute `id`'s next output token, or up to `max_rows` of its prompt,
    /// starting it if it waits.
    pub fn run(&mut self, id: RequestId, rank: Rank, max_rows: u32) -> Result<u32, Blocked> {
        let effect = self.attempt(id, rank, max_rows)?;
        let rows = effect.rows;
        self.apply(id, effect);
        Ok(rows)
    }

    /// The sessions whose prefixes [`Self::run`] would drop.
    pub fn would_evict(
        &self,
        id: RequestId,
        rank: Rank,
        max_rows: u32,
    ) -> Result<Vec<u32>, Blocked> {
        let effect = self.attempt(id, rank, max_rows)?;
        Ok(effect
            .evicts
            .iter()
            .map(|((_, session), _)| *session)
            .collect())
    }

    /// Free a decoding request's KV; it waits again, keeping what it emitted.
    /// If it is already in this step, or its rank already evicted a prefix, the
    /// whole step is decided again without it: those choices relied on it.
    pub fn retract(&mut self, id: RequestId) {
        if self.restarting {
            return;
        }
        let request = &self.ledger.requests[&id];
        assert_eq!(
            request.phase,
            Phase::Decoding,
            "only a decoding request can be retracted"
        );
        assert!(!request.in_flight, "its batch has not finished");
        let rank = request.rank.expect("a decoding request has a rank");
        assert!(!self.ranks[rank].retracted.contains(&id), "retracted twice");
        self.free_retracted(rank, id);
        // Evictions made without the memory it frees may not be needed.
        let evicted = self.plan.evict.iter().any(|evicted| evicted.rank == rank);
        self.restarting = evicted || self.chosen.contains_key(&id);
    }

    /// Decide again at `at` even if nothing else happens.
    pub fn wake_at(&mut self, at: Time) {
        assert!(at > self.now, "a wake-up must lie ahead");
        let earliest = self.plan.wake_at.map_or(at, |other| other.min(at));
        self.plan.wake_at = Some(earliest);
    }

    fn free_retracted(&mut self, rank: Rank, id: RequestId) {
        let request = &self.ledger.requests[&id];
        let draft = &mut self.ranks[rank];
        draft.freed += request.held;
        draft.freed_checkpoints += request.checkpoints;
        draft.retracted.push(id);
        draft.future = OnceCell::new();
        self.plan.retract.push(id);
    }

    /// The one place that decides whether an action fits and what it evicts.
    #[inline]
    fn attempt(&self, id: RequestId, index: Rank, max_rows: u32) -> Result<Effect, Blocked> {
        if self.restarting {
            return Err(Blocked::Restarting);
        }
        let request = &self.ledger.requests[&id];
        let draft = &self.ranks[index];
        if request.in_flight
            || self.chosen.contains_key(&id)
            || request.rank.is_some_and(|rank| rank != index)
            || draft.retracted.contains(&id)
        {
            return Err(Blocked::NotReady);
        }
        let accounting = &self.ledger.accounting;
        let rank = self.rank(index);
        let room = max_rows.min(draft.rows_left);
        let mut effect = Effect {
            rank: index,
            rows: 1,
            from: request.context,
            decodes: request.phase == Phase::Decoding,
            start: None,
            growth: 0,
            takes: None,
            evicts: Vec::new(),
        };
        match request.phase {
            Phase::Decoding => {
                if room == 0 {
                    return Err(Blocked::Rows);
                }
                let next = u64::from(request.context) + 1;
                effect.growth = accounting.held_while_running(next, 1) - request.held;
            }
            Phase::Prefilling {
                cached, computed, ..
            } => {
                effect.from = cached + computed;
                effect.rows = room.min(request.prompt_end() - effect.from);
                if effect.rows == 0 {
                    return Err(Blocked::Rows);
                }
                // Its memory was set aside when it started.
                return Ok(effect);
            }
            Phase::Waiting => {
                effect.from = self.prefix_hit(id, index);
                effect.rows = room.min(request.prompt_end() - effect.from);
                if effect.rows == 0 {
                    return Err(Blocked::Rows);
                }
                let units = self.reserve.start_units(
                    accounting,
                    request.prompt_end(),
                    request.output_left(),
                );
                if !self.reserve.may_start(&rank, units) {
                    return Err(Blocked::Memory);
                }
                effect.start = Some(Start {
                    cached: effect.from,
                    units,
                });
                effect.takes = request.session.session_id().and_then(|session| {
                    let units = self.ledger.ranks[index].cache.units(session)?;
                    (!draft.gone.contains(&session)).then_some((session, units))
                });
            }
        }
        self.make_room(&rank, &mut effect)?;
        Ok(effect)
    }

    /// Add the prefixes to drop so that `effect` fits; an error if none would
    /// do.
    fn make_room(&self, rank: &RankView, effect: &mut Effect) -> Result<(), Blocked> {
        let draft = &self.ranks[effect.rank];
        let held = rank.resident_units() + draft.growth + effect.growth;
        let started = effect.start.as_ref().map_or(0, |start| start.units);
        let needed =
            held.max(self.reserve.kept_for_running(rank)) + rank.promised_units() + started;
        let slack = rank
            .capacity_units()
            .checked_sub(needed)
            .ok_or(Blocked::Memory)?;
        let state = &self.ledger.ranks[effect.rank];
        // Resume points of running requests outlive retained prefixes.
        let room = slack.saturating_sub(state.checkpoints - draft.freed_checkpoints);
        let taken = effect.takes.map_or(0, |(_, units)| units);
        let mut used = state.cache.used() - draft.cache_freed - taken;
        if used > room {
            let taken = effect.takes.map(|(session, _)| session);
            for (at, units) in state.cache.victims_after(draft.last_evicted) {
                if draft.gone.contains(&at.1) || taken == Some(at.1) {
                    continue;
                }
                used -= units;
                effect.evicts.push((at, units));
                if used <= room {
                    break;
                }
            }
        }
        Ok(())
    }

    fn apply(&mut self, id: RequestId, effect: Effect) {
        let draft = &mut self.ranks[effect.rank];
        draft.rows_left -= effect.rows;
        draft.growth += effect.growth;
        if let Some((session, units)) = effect.takes {
            draft.gone.insert(session);
            draft.cache_freed += units;
        }
        for (at, units) in effect.evicts {
            draft.gone.insert(at.1);
            draft.cache_freed += units;
            draft.last_evicted = Some(at);
            self.plan.evict.push(Evicted {
                rank: effect.rank,
                session: at.1,
            });
        }
        if let Some(start) = &effect.start {
            draft.promised += start.units;
            draft.starts += 1;
        }
        if effect.decodes {
            draft.decode_rows += 1;
            self.plan.decode.push(DecodeRow {
                request: id,
                rank: effect.rank,
                context: effect.from,
                held: self.ledger.requests[&id].held + effect.growth,
            });
        } else {
            self.plan.prefill.push(Chunk {
                request: id,
                rank: effect.rank,
                from: effect.from,
                rows: effect.rows,
                start: effect.start,
            });
        }
        self.chosen.insert(id, effect.rank);
    }
}
