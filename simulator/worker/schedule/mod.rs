//! What a worker computes next.
//!
//! A schedule is one function that tries actions on a [`Draft`] in the order
//! it wants. Each lives in its own file and may repeat what another does: to
//! try an idea, write a new function. The draft checks every action against
//! memory and budget, so a schedule cannot overcommit.
//!
//! Choices that combine with any schedule are values in [`Rules`]: which
//! request goes first ([`Order`]), how much of it runs ([`Budget`]), and who
//! gives way when memory runs out ([`Victim`]).

mod budget;
mod coalesce;
mod mixed;
mod order;
mod prefill_first;
mod reserve;
mod victim;

use common::RequestId;
use ledger::{Blocked, Draft, Key, Rank, ReqView};

pub use budget::Budget;
pub use coalesce::coalesce;
pub use mixed::mixed;
pub use order::{
    ConversationStart, Fifo, LongestPrefix, QueueTime, ShortestPrefill, ShortestWithDeadline,
};
pub use prefill_first::prefill_first;
pub use reserve::{BoundedFuture, WholeOutput};
pub use victim::{fewest_outputs, newest};

/// One way to form a step.
pub type Schedule = fn(&mut Draft, &Rules);

/// Which waiting request goes first: the smallest key. Equal keys keep the
/// queue's order. A shorter prefix in memory must not make the key smaller,
/// because [`run_fresh`] reads a key again only when its request comes up.
pub trait Order {
    fn key(&self, request: &ReqView, now: common::Time) -> Key;
}

/// Which decoding request gives way first: the smallest key.
pub type Victim = fn(&ReqView) -> Key;

pub struct Rules {
    pub order: Box<dyn Order>,
    pub budget: Budget,
    pub victim: Victim,
}

/// Continue the started prompts of `rank`, in start order. One that cannot
/// run keeps its place and the next is tried. Returns how many run.
pub fn run_started(draft: &mut Draft, rank: Rank, rules: &Rules) -> usize {
    let mut ran = 0;
    for id in draft.started(rank) {
        ran += usize::from(run_chunk(draft, id, rank, rules).is_ok());
    }
    ran
}

/// Start waiting requests of `rank` in the rules' order, until the first that
/// cannot start: a later one does not overtake it (vLLM's waiting loop).
/// Returns how many start.
pub fn run_fresh(draft: &mut Draft, rank: Rank, rules: &Rules) -> usize {
    use std::cmp::Reverse;
    if draft.rows_left(rank) == 0 || draft.waiting(rank).is_empty() {
        return 0;
    }
    let place = |draft: &Draft, id| {
        let request = draft.view(id, rank);
        let key = rules.order.key(&request, draft.now());
        Reverse((key, request.queued_seq(), id))
    };
    let waiting = draft.waiting(rank).iter();
    let mut queue: std::collections::BinaryHeap<_> = waiting.map(|&id| place(draft, id)).collect();
    let mut ran = 0;
    while let Some(first) = queue.pop() {
        let Reverse((_, _, id)) = first;
        // A start may have evicted this one's prefix. Within a step a prefix
        // is only lost, so a request can only move back.
        let now = place(draft, id);
        if now < first {
            queue.push(now);
            continue;
        }
        if run_chunk(draft, id, rank, rules).is_err() {
            break;
        }
        ran += 1;
    }
    ran
}

fn run_chunk(draft: &mut Draft, id: RequestId, rank: Rank, rules: &Rules) -> Result<u32, Blocked> {
    let request = draft.view(id, rank);
    let rows = rules.budget.chunk_rows(
        request.resume_at(),
        request.prefill_left(),
        draft.rows_left(rank),
        draft.rows_per_rank(),
    );
    draft.run(id, rank, rows)
}

/// Run every decoding request of `rank`. While one lacks memory, the rules'
/// victim gives its memory up.
pub fn run_decodes(draft: &mut Draft, rank: Rank, rules: &Rules) {
    for id in draft.decoding(rank) {
        while draft.run(id, rank, 1) == Err(Blocked::Memory) {
            let decoding = draft.decoding(rank);
            assert!(
                decoding.len() > 1,
                "request {} cannot grow and no other can give way: its context does not fit",
                id.0
            );
            let victim = decoding
                .into_iter()
                .min_by_key(|&id| (rules.victim)(&draft.view(id, rank)))
                .expect("more than one");
            draft.retract(victim);
        }
    }
}
