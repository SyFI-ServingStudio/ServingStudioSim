//! The three schedules and the parts they share, on small ledgers whose every
//! step can be followed by hand. One KV unit is one token.

use common::{RequestId, SessionInput, Time};
use ledger::kv_accounting::KvAccounting;
use ledger::{
    Arrival, Batch, Blocked, Draft, Ledger, Order, Progress, RankView, Reserve, StepPlan,
};

use crate::worker::cache::least_recent;
use crate::worker::schedule::{
    coalesce, fewest_outputs, mixed, newest, prefill_first, run_fresh, BoundedFuture, Budget, Fifo,
    LongestPrefix, QueueTime, Rules, Schedule, ShortestWithDeadline, Victim, WholeOutput,
};

const NO_LIMIT: u64 = u64::MAX;

/// A ledger with its rules, stepped by hand.
struct Bench {
    ledger: Ledger,
    reserve: Box<dyn Reserve>,
    rules: Rules,
    schedule: Schedule,
    now: Time,
}

fn rules(victim: Victim) -> Rules {
    Rules {
        budget: Budget { cut_every: None },
        victim,
    }
}

impl Bench {
    fn new(ranks: usize, capacity: u64, rows: u32, schedule: Schedule) -> Self {
        let accounting = KvAccounting::tokens_for_test(capacity);
        Self {
            ledger: Ledger::new(
                ranks,
                rows,
                accounting,
                Box::new(Fifo),
                NO_LIMIT,
                least_recent,
            ),
            reserve: Box::new(WholeOutput),
            rules: rules(newest),
            schedule,
            now: Time::ZERO,
        }
    }

    /// Before anything arrives: wait in this order.
    fn ordered(mut self, order: impl Order + 'static) -> Self {
        let rank = self.ledger.ranks().next().unwrap();
        let (capacity, rows) = (rank.capacity_units(), rank.rows_per_rank());
        let ranks = self.ledger.ranks().count();
        let accounting = KvAccounting::tokens_for_test(capacity);
        self.ledger = Ledger::new(
            ranks,
            rows,
            accounting,
            Box::new(order),
            NO_LIMIT,
            least_recent,
        );
        self
    }

    /// SGLang's reservation, counting at most 4 output tokens.
    fn bounded(mut self) -> Self {
        let ranks = self.ledger.ranks().count();
        self.reserve = Box::new(BoundedFuture::new(ranks, 4, 0.7, 0.098, 600, 2));
        self.rules.victim = fewest_outputs;
        self
    }

    fn arrive(&mut self, id: u32, rank: usize, prompt: u32, output: u32) {
        self.arrive_with(id, Some(rank), prompt, output, SessionInput::Standalone);
    }

    fn arrive_with(
        &mut self,
        id: u32,
        rank: Option<usize>,
        prompt_tokens: u32,
        target_output: u32,
        session: SessionInput,
    ) {
        self.ledger.arrive(Arrival {
            id: RequestId(id),
            rank,
            at: self.now,
            session,
            prompt_tokens,
            target_output,
        });
    }

    fn plan(&self) -> StepPlan {
        self.ledger.plan(&*self.reserve, self.now, |draft| {
            (self.schedule)(draft, &self.rules)
        })
    }

    fn commit(&mut self, plan: StepPlan) -> Batch {
        self.ledger.commit(plan, &mut *self.reserve)
    }

    fn step(&mut self) -> (StepPlan, Vec<Progress>) {
        let plan = self.plan();
        let batch = self.commit(plan.clone());
        (plan, self.ledger.settle(batch))
    }

    /// Run one step in which `run` alone decides.
    fn step_by(&mut self, run: impl FnMut(&mut Draft)) -> StepPlan {
        let plan = self.ledger.plan(&*self.reserve, self.now, run);
        let batch = self.commit(plan.clone());
        self.ledger.settle(batch);
        plan
    }
}

fn session(session_id: u32, declared_prefix_tokens: u32) -> SessionInput {
    SessionInput::Session {
        session_id,
        session_start_time: Time::ZERO,
        declared_prefix_tokens,
        prefix_source: None,
    }
}

/// `(request, rows)` of each prompt chunk.
fn chunks(plan: &StepPlan) -> Vec<(u32, u32)> {
    plan.prefill.iter().map(|c| (c.request.0, c.rows)).collect()
}

fn decodes(plan: &StepPlan) -> Vec<u32> {
    plan.decode.iter().map(|row| row.request.0).collect()
}

#[test]
fn mixed_keeps_decoding_and_continues_prompts_after_a_retraction() {
    let mut bench = Bench::new(1, 24, 3, mixed).bounded();
    bench.arrive(0, 0, 1, 20);
    bench.arrive(1, 0, 1, 20);
    bench.arrive(2, 0, 8, 1);
    let retracting = loop {
        let (plan, _) = bench.step();
        if !plan.retract.is_empty() {
            break plan;
        }
        assert!(bench.ledger.active() == 3, "no retraction came");
    };
    assert_eq!(retracting.retract, [RequestId(1)]);
    assert_eq!(decodes(&retracting), [0]);
    assert_eq!(chunks(&retracting), [(2, 1)]);
}

#[test]
fn prefill_first_lets_each_rank_choose() {
    let mut bench = Bench::new(2, 1_000, 8, prefill_first);
    bench.arrive(0, 0, 4, 5);
    bench.step();
    bench.arrive(1, 1, 16, 1);
    let plan = bench.plan();
    assert_eq!(decodes(&plan), [0]);
    assert_eq!(chunks(&plan), [(1, 8)]);
}

/// The memory a retraction frees must not start the next prompt: the rank
/// would then not decode, and the retraction would have been for nothing.
#[test]
fn prefill_first_decodes_in_the_step_that_retracts() {
    let mut bench = Bench::new(1, 31, 100, prefill_first)
        .ordered(QueueTime)
        .bounded();
    // The longer one gives way, after it has already joined the step.
    bench.arrive(0, 0, 11, 20);
    bench.arrive(1, 0, 9, 20);
    bench.step();
    // Too large beside both, small enough once one has left.
    bench.arrive(2, 0, 4, 20);
    for _ in 0..40 {
        let plan = bench.plan();
        if !plan.retract.is_empty() {
            assert!(
                !plan.decode.is_empty() && plan.prefill.is_empty(),
                "{plan:?}"
            );
            return;
        }
        let batch = bench.commit(plan);
        bench.ledger.settle(batch);
    }
    panic!("no retraction came");
}

#[test]
fn decode_rows_stay_within_the_budget() {
    let mut bench = Bench::new(1, 1_000, 8, mixed);
    for id in 0..12 {
        bench.arrive(id, 0, 1, 10);
    }
    for _ in 0..20 {
        let (plan, _) = bench.step();
        let rows: u32 = plan.prefill.iter().map(|chunk| chunk.rows).sum();
        assert!(rows as usize + plan.decode.len() <= 8);
    }
}

#[test]
fn a_deadline_overrides_the_shortest_prompt() {
    let max_wait = Time::from_ms_u64(5);
    let order = ShortestWithDeadline { max_wait };
    let mut bench = Bench::new(1, 10_000, 1_000, mixed).ordered(order);
    for (id, at, prompt) in [(0, 0, 100), (1, 6, 10), (2, 7, 1)] {
        bench.now = Time::from_ms_u64(at);
        bench.arrive(id, 0, prompt, 1);
    }
    bench.now = Time::from_ms_u64(10);
    assert_eq!(chunks(&bench.plan()), [(0, 100), (2, 1), (1, 10)]);
}

/// A prefix can grow while a request waits, so the order reads it anew.
#[test]
fn longest_prefix_sees_a_prefix_that_grew() {
    let mut bench = Bench::new(1, 10_000, 1_000, mixed).ordered(LongestPrefix);
    bench.arrive_with(0, Some(0), 60, 4, session(7, 0));
    bench.arrive_with(1, Some(0), 90, 6, session(8, 0));
    while bench.ledger.active() + bench.ledger.waiting() > 0 {
        bench.step();
    }
    bench.arrive_with(2, Some(0), 5, 1, session(7, 300));
    bench.arrive_with(3, Some(0), 5, 1, session(8, 300));
    let first = |bench: &Bench| bench.plan().prefill[0].request.0;
    assert_eq!(first(&bench), 3);
    // Session 7 runs once more and leaves 127 tokens, against 95.
    bench.arrive_with(4, Some(0), 60, 5, session(7, 63));
    loop {
        let decoding = |draft: &mut Draft| {
            let _ = draft.run(RequestId(4), 0, 100);
        };
        bench.step_by(decoding);
        if bench.ledger.active() == 0 {
            break;
        }
    }
    assert_eq!(first(&bench), 2);
}

/// Two requests that fit alone but not together: the second reads the first.
#[test]
fn a_start_counts_the_starts_before_it() {
    let mut bench = Bench::new(1, 11, 100, mixed);
    bench.arrive(0, 0, 5, 1);
    bench.arrive(1, 0, 5, 1);
    let mut results = Vec::new();
    bench.step_by(|draft| {
        results = vec![draft.run(RequestId(0), 0, 5), draft.run(RequestId(1), 0, 5)];
    });
    assert_eq!(results, [Ok(5), Err(Blocked::Memory)]);
}

/// Request and rank chosen together, for the smallest batch on the fullest
/// rank: no shared code needs to know that such a schedule exists.
fn even_ranks(draft: &mut Draft, _rules: &Rules) {
    let mut open: Vec<_> = draft.unplaced().collect();
    loop {
        let rows = |draft: &Draft, rank| draft.rows_per_rank() - draft.rows_left(rank);
        let mut pairs: Vec<_> = open
            .iter()
            .flat_map(|&id| draft.ranks().map(move |rank| (id, rank)))
            .map(|(id, rank)| {
                let new = draft.view(id, rank).prefill_left();
                let fullest = draft
                    .ranks()
                    .map(|r| rows(draft, r) + if r == rank { new } else { 0 })
                    .max();
                (fullest, new, id, rank)
            })
            .collect();
        pairs.sort_unstable();
        let started = pairs
            .into_iter()
            .find(|&(_, new, id, rank)| draft.run(id, rank, new).is_ok());
        match started {
            Some((_, _, id, _)) => open.retain(|&other| other != id),
            None => return,
        }
    }
}

#[test]
fn a_schedule_may_choose_the_request_and_its_rank_together() {
    // Request 9 needs 1 more token on rank 0, where its prefix is, or 4 on 1.
    let setup = |busy: bool| {
        let mut bench = Bench::new(2, 1_000, 100, even_ranks);
        bench.arrive_with(0, Some(0), 3, 1, session(9, 0));
        bench.step_by(|draft| {
            draft.run(RequestId(0), 0, 3).unwrap();
        });
        bench.arrive_with(9, None, 1, 1, session(9, 3));
        if busy {
            bench.arrive(1, 0, 10, 1);
        }
        bench
    };
    assert_eq!(setup(false).plan().prefill[0].rank, 0);
    let busy = setup(true);
    let plan = busy.ledger.plan(&*busy.reserve, busy.now, |draft| {
        draft.run(RequestId(1), 0, 10).unwrap();
        even_ranks(draft, &busy.rules);
    });
    assert_eq!((plan.prefill[1].rank, plan.prefill[1].rows), (1, 4));
}

#[test]
fn coalesce_waits_for_eight_requests_or_two_milliseconds() {
    let mut bench = Bench::new(1, 1_000, 100, coalesce);
    bench.arrive(0, 0, 4, 2);
    let plan = bench.plan();
    assert_eq!(plan.wake_at, Some(Time::from_ms_u64(2)));
    assert!(bench.commit(plan).is_empty());
    for id in 1..8 {
        bench.arrive(id, 0, 4, 2);
    }
    assert_eq!(bench.plan().prefill.len(), 8);

    let mut late = Bench::new(1, 1_000, 100, coalesce);
    late.arrive(0, 0, 4, 2);
    late.now = Time::from_ms_u64(2);
    late.step();
    // Once it is busy, a newcomer does not wait.
    late.arrive(1, 0, 4, 2);
    let plan = late.plan();
    assert_eq!(
        (plan.decode.len(), plan.prefill.len(), plan.wake_at),
        (1, 1, None)
    );
}

/// A starts and drops prefix X; B was then sized as a miss. Retracting a
/// request of this step decides it all again, with the memory it frees.
#[test]
fn retracting_a_request_of_this_step_decides_the_step_again() {
    let mut bench = Bench::new(1, 100, 1_000, mixed);
    bench.arrive_with(0, Some(0), 40, 1, session(5, 0));
    bench.step();
    bench.arrive(1, 0, 20, 10);
    bench.step_by(|draft| {
        draft.run(RequestId(1), 0, 20).unwrap();
    });
    bench.arrive(2, 0, 45, 1);
    bench.arrive_with(3, Some(0), 1, 1, session(5, 40));
    let mut hits = Vec::new();
    let plan = bench.ledger.plan(&*bench.reserve, bench.now, |draft| {
        let _ = draft.run(RequestId(1), 0, 1);
        draft.run(RequestId(2), 0, 45).unwrap();
        hits.push(draft.prefix_hit(RequestId(3), 0));
        if !draft.retracted(0) {
            draft.retract(RequestId(1));
            assert_eq!(draft.run(RequestId(3), 0, 1), Err(Blocked::Restarting));
        }
    });
    assert_eq!(hits, [0, 40]);
    assert!(plan.evict.is_empty() && plan.decode.is_empty());
}

/// A's start drops B's prefix, so C now has the longer one.
#[test]
fn longest_prefix_sees_what_this_step_evicted() {
    let mut bench = Bench::new(1, 100, 1_000, mixed).ordered(LongestPrefix);
    for (id, prompt) in [(1, 30), (2, 20)] {
        bench.arrive_with(id, Some(0), prompt, 1, session(id, 0));
        bench.step();
    }
    let pinned = SessionInput::PinnedPrefix { prefix_tokens: 40 };
    bench.arrive_with(10, Some(0), 14, 1, pinned);
    bench.arrive_with(11, Some(0), 1, 1, session(1, 30));
    bench.arrive_with(12, Some(0), 1, 1, session(2, 20));
    let plan = bench.plan();
    let second = &plan.prefill[1];
    assert_eq!((second.request.0, second.from, second.rows), (12, 20, 1));
}

/// What a reservation rule is told after each decision.
struct Watch(std::rc::Rc<std::cell::RefCell<Vec<(usize, usize)>>>);

impl Reserve for Watch {
    fn start_units(&self, accounting: &KvAccounting, prompt_end: u32, _output_left: u32) -> u64 {
        accounting.footprint(u64::from(prompt_end), 1)
    }
    fn kept_for_running(&self, _rank: &RankView) -> u64 {
        0
    }
    fn may_start(&self, _rank: &RankView, _units: u64) -> bool {
        true
    }
    fn decided(&mut self, _index: usize, rank: &RankView) {
        self.0.borrow_mut().push((rank.active(), rank.retracted()));
    }
}

#[test]
fn a_rule_sees_each_retraction_once() {
    let seen = std::rc::Rc::default();
    let mut bench = Bench::new(1, 100, 100, mixed);
    bench.reserve = Box::new(Watch(std::rc::Rc::clone(&seen)));
    bench.arrive(0, 0, 2, 10);
    bench.arrive(1, 0, 2, 10);
    bench.step();
    bench.step_by(|draft| draft.retract(RequestId(1)));
    assert_eq!(*seen.borrow(), [(2, 0), (1, 1)]);
}

/// The first row drops the prefix, then the second gives its own memory up:
/// with that memory the prefix fits after all.
#[test]
fn a_retraction_takes_back_the_evictions_before_it() {
    let mut bench = Bench::new(1, 13, 100, mixed);
    bench.reserve = Box::new(BoundedFuture::new(1, 1, 0.7, 0.098, 600, 2));
    bench.arrive_with(0, Some(0), 1, 1, session(1, 0));
    bench.step();
    bench.arrive(1, 0, 2, 10);
    bench.arrive(2, 0, 2, 10);
    for _ in 0..20 {
        let (plan, _) = bench.step();
        if !plan.retract.is_empty() {
            assert_eq!(plan.retract, [RequestId(2)]);
            assert!(plan.evict.is_empty(), "{plan:?}");
            assert_eq!(bench.ledger.retained(0, 1, 1), 1);
            return;
        }
    }
    panic!("no retraction came");
}

/// More running requests than rows would leave some behind, and those keep
/// their memory longer than the reservation counted on.
#[test]
fn a_whole_output_reservation_never_retracts() {
    for schedule in [mixed as Schedule, prefill_first] {
        for rows in 1..6 {
            for capacity in 13..40 {
                let mut bench = Bench::new(1, capacity, rows, schedule);
                bench.arrive(0, 0, 1, 10);
                for id in 1..12 {
                    bench.arrive(id, 0, 1 + id * 7 % 4, 2 + id * 5 % 7);
                }
                for step in 0.. {
                    let (plan, _) = bench.step();
                    let case = format!("rows {rows}, capacity {capacity}, step {step}");
                    assert!(plan.retract.is_empty(), "{case}");
                    if bench.ledger.active() + bench.ledger.waiting() == 0 {
                        break;
                    }
                    assert!(step < 1_000, "{case}: stuck");
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "the ledger changed after this plan was made")]
fn a_plan_is_committed_only_on_the_state_it_read() {
    let mut bench = Bench::new(1, 100, 10, mixed);
    bench.arrive(0, 0, 5, 1);
    let plan = bench.plan();
    bench.arrive(1, 0, 5, 1);
    bench.commit(plan);
}

/// A request that cannot start is tried once per step, not again and again.
#[test]
fn a_blocked_head_ends_the_search() {
    let mut bench = Bench::new(1, 100, 1_000, mixed);
    bench.arrive(0, 0, 90, 5);
    bench.arrive(1, 0, 90, 5);
    bench.arrive(2, 0, 1, 1);
    let rules = &bench.rules;
    let mut started = 0;
    bench.ledger.plan(&*bench.reserve, bench.now, |draft| {
        started = run_fresh(draft, 0, rules);
    });
    assert_eq!(started, 1);
}
