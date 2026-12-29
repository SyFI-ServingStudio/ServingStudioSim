//! The ledger itself: arrivals, commits and settlements.

use std::collections::HashSet;
use std::sync::Arc;

use common::{IdMap, RequestId, SessionInput, Time};

use crate::draft::{Draft, RankDraft};
use crate::kv_accounting::KvAccounting;
use crate::plan::{Batch, DecodeRow, StepPlan};
use crate::prefix::{PrefixCache, Score};
use crate::queue::{Order, Queue};
use crate::rank::{RankState, RankView, Reserve};
use crate::request::{Facts, Phase, Request};
use crate::Rank;

/// A request as it enters a worker.
#[derive(Clone, Copy, Debug)]
pub struct Arrival {
    pub id: RequestId,
    /// `None`: it may start on any rank.
    pub rank: Option<Rank>,
    pub at: Time,
    pub session: SessionInput,
    /// Prompt tokens after the declared prefix.
    pub prompt_tokens: u32,
    pub target_output: u32,
}

/// What a settled batch did for one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub request: RequestId,
    pub rank: Rank,
    /// Prompt tokens computed.
    pub prefilled: u32,
    /// It emitted a token.
    pub emitted: bool,
    /// The prompt included output it had already emitted before a retraction.
    pub restarted: bool,
    pub finished: bool,
}

pub struct Ledger {
    pub(crate) accounting: Arc<KvAccounting>,
    pub(crate) rows_per_rank: u32,
    pub(crate) requests: IdMap<RequestId, Request>,
    pub(crate) ranks: Vec<RankState>,
    pub(crate) order: Box<dyn Order>,
    pub(crate) unplaced: Queue,
    pub(crate) revision: u64,
    next_seq: u64,
    no_draft: RankDraft,
}

impl Ledger {
    /// `rows_per_rank` is the most tokens a rank computes in one step;
    /// `cache_units` caps each rank's retained prefixes below its free memory.
    pub fn new(
        ranks: usize,
        rows_per_rank: u32,
        accounting: Arc<KvAccounting>,
        order: Box<dyn Order>,
        cache_units: u64,
        evict_first: Score,
    ) -> Self {
        assert!(ranks > 0, "a worker has at least one rank");
        Self {
            accounting,
            rows_per_rank,
            requests: IdMap::default(),
            ranks: (0..ranks)
                .map(|_| RankState::new(PrefixCache::new(cache_units, evict_first)))
                .collect(),
            order,
            unplaced: Queue::default(),
            revision: 0,
            next_seq: 0,
            no_draft: RankDraft::default(),
        }
    }

    // --- Reading ---

    pub fn ranks(&self) -> impl Iterator<Item = RankView<'_>> {
        (0..self.ranks.len()).map(|rank| self.rank_view(rank, &self.no_draft))
    }

    /// Requests not started, placed or not.
    pub fn waiting(&self) -> usize {
        self.unplaced.len()
            + self
                .ranks
                .iter()
                .map(|rank| rank.waiting.len())
                .sum::<usize>()
    }

    pub fn active(&self) -> usize {
        self.requests.len() - self.waiting()
    }

    /// Tokens of `session` that `rank` would resume for a prefix of `shared`.
    pub fn retained(&self, rank: Rank, session: u32, shared: u32) -> u32 {
        self.ranks[rank].cache.hit(session, shared)
    }

    /// Share of `rank`'s KV memory that requests hold or have set aside.
    pub fn usage(&self, rank: Rank) -> f64 {
        let state = &self.ranks[rank];
        (state.resident + state.promised) as f64 / self.accounting.capacity_units() as f64
    }

    pub(crate) fn rank_view<'a>(&'a self, rank: Rank, draft: &'a RankDraft) -> RankView<'a> {
        RankView {
            index: rank,
            accounting: &self.accounting,
            rows_per_rank: self.rows_per_rank,
            requests: &self.requests,
            state: &self.ranks[rank],
            draft,
        }
    }

    // --- Changing ---

    pub fn arrive(&mut self, arrival: Arrival) {
        let seq = self.next_seq();
        let request = Request {
            phase: Phase::Waiting,
            rank: arrival.rank,
            arrived: arrival.at,
            arrived_seq: seq,
            queued_seq: seq,
            started_seq: 0,
            decoding_seq: 0,
            session: arrival.session,
            prompt_tokens: arrival.prompt_tokens,
            target_output: arrival.target_output,
            emitted: 0,
            recomputed_output: 0,
            in_flight: false,
            queued_by: (0, 0, 0),
            taken_entry: None,
            context: 0,
            held: 0,
            checkpoints: 0,
        };
        assert!(
            request.prompt_end() > 0,
            "request {} has no prompt",
            arrival.id.0
        );
        assert!(
            request.session.prefix_source().is_none(),
            "request {} shares another session's prefix, which this worker does not support",
            arrival.id.0
        );
        let previous = self.requests.insert(arrival.id, request);
        assert!(previous.is_none(), "request {} arrived twice", arrival.id.0);
        self.join_waiting(arrival.id);
        self.revision += 1;
    }

    /// Decide the next step with `schedule`, without changing anything.
    pub fn plan(
        &self,
        reserve: &dyn Reserve,
        now: Time,
        mut schedule: impl FnMut(&mut Draft),
    ) -> StepPlan {
        Draft::decide(self, reserve, now, &mut schedule)
    }

    pub fn commit(&mut self, plan: StepPlan, reserve: &mut dyn Reserve) -> Batch {
        assert_eq!(
            plan.revision, self.revision,
            "the ledger changed after this plan was made"
        );
        self.revision += 1;
        let mut decided = vec![RankDraft::default(); self.ranks.len()];
        for &id in &plan.retract {
            let rank = self.retract(id);
            decided[rank].retracted.push(id);
            // They have left already.
            decided[rank].future = self.ranks[rank].future.clone().into();
        }
        for evicted in &plan.evict {
            let removed = self.ranks[evicted.rank].cache.remove(evicted.session);
            assert!(removed.is_some(), "evicted a prefix that is not there");
        }
        for chunk in &plan.prefill {
            if let Some(start) = &chunk.start {
                self.start(chunk.request, chunk.rank, start.cached, start.units);
            }
            self.requests
                .get_mut(&chunk.request)
                .expect("planned")
                .in_flight = true;
        }
        for row in &plan.decode {
            self.requests
                .get_mut(&row.request)
                .expect("planned")
                .in_flight = true;
            decided[row.rank].decode_rows += 1;
        }
        for (rank, draft) in decided.iter().enumerate() {
            reserve.decided(rank, &self.rank_view(rank, draft));
        }
        Batch {
            prefill: plan.prefill,
            decode: plan.decode,
        }
    }

    /// Take in a computed batch. Returns each request's progress by rank,
    /// decode rows first.
    pub fn settle(&mut self, batch: Batch) -> Vec<Progress> {
        self.revision += 1;
        let mut progress = Vec::with_capacity(batch.decode.len() + batch.prefill.len());
        for rank in 0..self.ranks.len() {
            let first = progress.len();
            let rows: Vec<_> = batch.decode.iter().filter(|row| row.rank == rank).collect();
            if !rows.is_empty() {
                // The others leave later relative to these.
                let stalled = self.stalled(rank, &rows);
                for &id in &stalled {
                    self.leave_future(id, rank);
                }
                progress.extend(rows.iter().map(|row| self.settle_decode(row)));
                self.ranks[rank].future.advance();
                for &id in &stalled {
                    self.join_future(id, rank);
                }
            }
            for chunk in batch.prefill.iter().filter(|chunk| chunk.rank == rank) {
                progress.push(self.settle_prefill(chunk.request, rank, chunk.rows));
            }
            // Room for retained prefixes counts everything this batch did.
            let finished = progress[first..].iter().filter(|p| p.finished);
            for request in finished.map(|p| p.request).collect::<Vec<_>>() {
                self.finish(request, rank);
            }
        }
        progress
    }

    fn next_seq(&mut self) -> u64 {
        self.next_seq += 1;
        self.next_seq
    }

    fn join_waiting(&mut self, id: RequestId) {
        let request = self.requests.get_mut(&id).expect("known request");
        request.queued_by = self.order.best(&Facts { request });
        let queue = match request.rank {
            Some(rank) => &mut self.ranks[rank].waiting,
            None => &mut self.unplaced,
        };
        queue.insert((request.queued_by, request.queued_seq, id));
    }

    fn leave_waiting(&mut self, id: RequestId) {
        let request = &self.requests[&id];
        let queue = match request.rank {
            Some(rank) => &mut self.ranks[rank].waiting,
            None => &mut self.unplaced,
        };
        queue.remove(&(request.queued_by, request.queued_seq, id));
    }

    fn start(&mut self, id: RequestId, rank: Rank, cached: u32, units: u64) {
        self.leave_waiting(id);
        let seq = self.next_seq();
        let state = &mut self.ranks[rank];
        state.started.push(id);
        state.promised += units;
        let request = self.requests.get_mut(&id).expect("known request");
        let session = request.session.session_id();
        let taken = session.and_then(|session| state.cache.remove(session));
        request.taken_entry = taken.map(|prefix| (prefix.first_stored, prefix.hits + 1));
        request.rank = Some(rank);
        request.started_seq = seq;
        request.phase = Phase::Prefilling {
            cached,
            computed: 0,
            units,
        };
    }

    fn settle_decode(&mut self, row: &DecodeRow) -> Progress {
        let (id, rank) = (row.request, row.rank);
        let request = self.requests.get_mut(&id).expect("known request");
        assert!(request.in_flight && request.phase == Phase::Decoding);
        request.in_flight = false;
        request.context += 1;
        request.emitted += 1;
        let state = &mut self.ranks[rank];
        state.resident -= request.held;
        state.checkpoints -= request.checkpoints;
        request.held = row.held;
        request.checkpoints = checkpoints(&self.accounting, request);
        state.resident += request.held;
        state.checkpoints += request.checkpoints;
        Progress {
            request: id,
            rank,
            prefilled: 0,
            emitted: true,
            restarted: false,
            finished: request.output_left() == 0,
        }
    }

    fn settle_prefill(&mut self, id: RequestId, rank: Rank, rows: u32) -> Progress {
        let seq = self.next_seq();
        let request = self.requests.get_mut(&id).expect("known request");
        assert!(request.in_flight);
        request.in_flight = false;
        let Phase::Prefilling {
            cached,
            computed,
            units,
        } = request.phase
        else {
            unreachable!("a prompt chunk belongs to a started request")
        };
        let computed = computed + rows;
        let mut progress = Progress {
            request: id,
            rank,
            prefilled: rows,
            emitted: false,
            restarted: request.recomputed_output > 0,
            finished: false,
        };
        if cached + computed < request.prompt_end() {
            request.phase = Phase::Prefilling {
                cached,
                computed,
                units,
            };
            return progress;
        }
        request.phase = Phase::Decoding;
        request.context = request.prompt_end();
        request.decoding_seq = seq;
        request.emitted += 1;
        request.held = (self.accounting).held_while_running(u64::from(request.context), 1);
        request.checkpoints = checkpoints(&self.accounting, request);
        let state = &mut self.ranks[rank];
        state.started.retain(|&other| other != id);
        state.decoding.push(id);
        state.promised -= units;
        state.resident += request.held;
        state.checkpoints += request.checkpoints;
        progress.emitted = true;
        progress.finished = request.output_left() == 0;
        self.join_future(id, rank);
        progress
    }

    /// Decoding requests of `rank` without a row in this batch.
    fn stalled(&self, rank: Rank, rows: &[&DecodeRow]) -> Vec<RequestId> {
        let decoding = &self.ranks[rank].decoding;
        if rows.len() == decoding.len() {
            return Vec::new();
        }
        let advance: HashSet<RequestId> = rows.iter().map(|row| row.request).collect();
        let stalled = decoding.iter().filter(|id| !advance.contains(id));
        stalled.copied().collect()
    }

    fn join_future(&mut self, id: RequestId, rank: Rank) {
        let request = &self.requests[&id];
        let future = &mut self.ranks[rank].future;
        future.join(request.context, request.output_left(), &self.accounting);
    }

    fn leave_future(&mut self, id: RequestId, rank: Rank) {
        let request = &self.requests[&id];
        let future = &mut self.ranks[rank].future;
        future.drop_out(request.context, request.output_left(), &self.accounting);
    }

    /// Give up a decoding request's memory.
    fn release(&mut self, id: RequestId, rank: Rank) {
        let request = &self.requests[&id];
        let state = &mut self.ranks[rank];
        state.resident -= request.held;
        state.checkpoints -= request.checkpoints;
        state.decoding.retain(|&other| other != id);
    }

    fn retract(&mut self, id: RequestId) -> Rank {
        let rank = self.requests[&id]
            .rank
            .expect("a decoding request has a rank");
        self.leave_future(id, rank);
        self.release(id, rank);
        let seq = self.next_seq();
        let request = self.requests.get_mut(&id).expect("known request");
        assert!(request.phase == Phase::Decoding && !request.in_flight);
        request.phase = Phase::Waiting;
        request.queued_seq = seq;
        request.recomputed_output = request.emitted;
        request.taken_entry = None;
        self.join_waiting(id);
        rank
    }

    fn finish(&mut self, id: RequestId, rank: Rank) {
        self.release(id, rank);
        let request = self.requests.remove(&id).expect("known request");
        let Some(session) = request.session.session_id() else {
            return;
        };
        let state = &self.ranks[rank];
        let view = self.rank_view(rank, &self.no_draft);
        let needed = view.peak_units() + state.promised;
        let room = (self.accounting.capacity_units()).saturating_sub(needed + state.checkpoints);
        self.ranks[rank].cache.store(
            &self.accounting,
            session,
            u64::from(request.prompt_end()),
            u64::from(request.context),
            room,
            request.taken_entry,
        );
    }
}

/// Units of the resume points `request`'s context has now.
fn checkpoints(accounting: &KvAccounting, request: &Request) -> u64 {
    accounting.checkpoint_units(u64::from(request.prompt_end()), u64::from(request.context))
}
