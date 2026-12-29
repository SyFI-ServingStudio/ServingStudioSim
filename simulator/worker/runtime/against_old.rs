//! The ledger worker beside the worker it replaces: the same random requests
//! through both, compared step by step.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use common::{PoolId, RequestId, SessionInput, SharedRequests, Time, WorkerId};
use contract::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision};
use contract::{IterwiseUnifiedModel, UnifiedArchInput};
use kernel::LeafMetrics;

use super::build_local_worker;
use crate::test_helpers::{lm, shared_with, test_cluster};
use crate::worker::admission::PendingOrderKind;
use crate::worker::config::{
    BatchPolicy, BoundedFutureKvAdmissionConfig, DecodeRetractionPolicy, DpPlacement,
    KvAdmissionConfig,
};
use crate::worker::iter_worker::IterWorker;
use crate::worker::kv::{PrefixCacheConfig, PrefixCachePolicy};
use crate::worker::types::{WorkerConfig, WorkerEventCommon, WorkerMsgCommon};
use crate::worker::workers::iter::build_chunked_prefill_worker;

/// Per rank: prompt chunks `(from, rows)` and the context of each decode row.
pub(super) type Step = Vec<(Vec<(u32, u32)>, Vec<u32>)>;

/// Keeps every input; a step's time depends on its rows and context.
pub(super) struct Probe {
    pub(super) ranks: u16,
    pub(super) layout: KvCacheLayout,
    pub(super) steps: Mutex<Vec<Step>>,
}

impl Probe {
    pub(super) fn new(ranks: u16, layout: KvCacheLayout) -> Arc<Self> {
        Arc::new(Self {
            ranks,
            layout,
            steps: Mutex::default(),
        })
    }
}

impl IterwiseUnifiedModel for Probe {
    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        _scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        slots.clear();
        let step = batch.groups.iter();
        let step = step.map(|g| (g.prefill_chunk_pairs.clone(), g.decode_kv_lens.clone()));
        self.steps.lock().unwrap().push(step.collect());
        let work = |g: &contract::ArchGroupInput| g.batch_tokens * 10 + g.total_kv_len;
        let slowest = batch.groups.iter().map(work).max().unwrap();
        lm(1.0 + f64::from(slowest) * 1e-3)
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.layout.clone()
    }
    fn gpus_per_replica(&self) -> u16 {
        self.ranks
    }
    fn num_attn_dp_groups(&self) -> u16 {
        self.ranks
    }
}

pub(super) fn plain() -> KvCacheLayout {
    KvCacheLayout::new().with_part(KvCachePart::per_token("kv", 1, KvPrecision::FP8_E4M3))
}

/// Per-token KV in 64-token blocks beside a reusable 200-byte state.
fn hybrid() -> KvCacheLayout {
    plain()
        .with_part(KvCachePart::per_request(
            "state",
            200,
            KvPrecision::FP8_E4M3,
        ))
        .with_engine(EngineOverhead {
            block_tokens: Some(64),
            fixed_device_bytes: 0,
        })
}

/// A small generator, so that a case is named by its seed.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % limit
    }

    fn pick<T: Clone>(&mut self, values: &[T]) -> T {
        values[self.below(values.len() as u64) as usize].clone()
    }
}

/// Requests, and for each the one whose end it follows and after how long.
struct Load {
    requests: Vec<(u32, u32, SessionInput)>,
    follows: Vec<Option<usize>>,
    delay: Vec<Time>,
}

impl Load {
    fn random(seed: u64) -> Self {
        let mut random = Random(seed * 2 + 1);
        for _ in 0..8 {
            random.below(2);
        }
        let (mut requests, mut follows, mut delay) = (Vec::new(), Vec::new(), Vec::new());
        for session_id in 0..20 {
            let rounds = random.pick(&[1, 1, 3, 5]);
            let start = Time::from_us(random.below(60) * 1000 + 371);
            let mut context = 0;
            for round in 0..rounds {
                let prompt = 1 + random.below(300) as u32;
                let output = 1 + random.below(60) as u32;
                let session = if rounds == 1 {
                    SessionInput::Standalone
                } else {
                    SessionInput::Session {
                        session_id,
                        session_start_time: start,
                        declared_prefix_tokens: context,
                        prefix_source: None,
                    }
                };
                context += prompt + output;
                follows.push((round > 0).then(|| requests.len() - 1));
                delay.push(if round > 0 {
                    Time::from_us(random.below(20) * 1000 + 137)
                } else {
                    start
                });
                requests.push((prompt, output, session));
            }
        }
        Self {
            requests,
            follows,
            delay,
        }
    }

    fn store(&self) -> SharedRequests {
        let rows: Vec<_> = (0..)
            .zip(&self.requests)
            .map(|(id, &(prompt, output, _))| (id, prompt, output))
            .collect();
        let store = shared_with(&rows);
        for (id, &(_, _, session)) in (0..).zip(&self.requests) {
            store.borrow_mut()[RequestId(id)].request.definition.session = session;
        }
        store
    }
}

#[derive(Debug, PartialEq)]
struct Seen {
    outputs: Vec<Time>,
    hit: Option<u32>,
    retractions: u32,
    stages: Vec<(Time, u16)>,
    recomputed: Vec<common::request::ReprocessedPrefillEpisode>,
}

type Outcome = (Vec<Step>, Vec<(Time, RequestId)>, Vec<Seen>);

fn drive<W>(mut worker: W, load: &Load, store: &SharedRequests, model: &Probe) -> Outcome
where
    W: IterWorker<Msg = WorkerMsgCommon, Event = WorkerEventCommon>,
{
    let mut due: BTreeMap<(Time, usize), ()> = BTreeMap::new();
    for (id, follows) in load.follows.iter().enumerate() {
        if follows.is_none() {
            due.insert((load.delay[id], id), ());
        }
    }
    let mut finished = Vec::new();
    let mut now = Time::ZERO;
    for _ in 0..200_000 {
        while let Some((&(at, id), ())) = due.first_key_value() {
            if at > now {
                break;
            }
            due.pop_first();
            let id = RequestId(id as u32);
            store.borrow_mut()[id].request.core.arrival_time = at;
            worker.enqueue(WorkerMsgCommon::Request(id));
        }
        let mut events = Vec::new();
        let wake = worker.tick(now, &mut events);
        for WorkerEventCommon::RequestComplete { req, .. } in events {
            finished.push((now, req));
            for (id, follows) in load.follows.iter().enumerate() {
                if *follows == Some(req.0 as usize) {
                    due.insert((now + load.delay[id], id), ());
                }
            }
        }
        let arrival = due.keys().next().map(|&(at, _)| at);
        // A worker that can do nothing until something arrives says `now`.
        let wake = wake.filter(|&at| at > now);
        match wake.into_iter().chain(arrival).min() {
            Some(next) => now = next,
            None => break,
        }
    }
    let store = store.borrow();
    let seen = (0..load.requests.len()).map(|id| {
        let record = &store[RequestId(id as u32)];
        Seen {
            outputs: record.telemetry.output_times.clone(),
            hit: record.telemetry.prefix_cache_hit_tokens,
            retractions: record.telemetry.retraction_count,
            stages: record
                .lifecycle
                .stage_log
                .iter()
                .map(|s| (s.time, s.code))
                .collect(),
            recomputed: record.telemetry.reprocessed_prefills.clone(),
        }
    });
    let steps = std::mem::take(&mut *model.steps.lock().unwrap());
    (steps, finished, seen.collect())
}

fn config(random: &mut Random, ranks: u16) -> WorkerConfig {
    let retraction_policy =
        random.pick(&[DecodeRetractionPolicy::Length, DecodeRetractionPolicy::Fcfs]);
    let bounded = KvAdmissionConfig::BoundedFuture(BoundedFutureKvAdmissionConfig {
        page_size: 1,
        max_future_tokens: random.pick(&[4, 20, 4096]),
        initial_new_token_ratio: 0.7,
        minimum_new_token_ratio: 0.098,
        new_token_ratio_decay_steps: 60,
        retract_decode_steps: 2,
        retraction_policy,
    });
    WorkerConfig {
        // The longest context is 1,800 tokens.
        attn_kv_bytes: random.pick(&[3_000, 6_000, 50_000]),
        max_batch_tokens: Some(random.pick(&[64, 256, 2_048])),
        batch_policy: random.pick(&[BatchPolicy::Mix, BatchPolicy::SeparatePrefillPriority]),
        kv_admission: if ranks == 1 && random.below(3) > 0 {
            bounded
        } else {
            KvAdmissionConfig::FullFootprint
        },
        pending_order: random.pick(&[
            PendingOrderKind::Fifo,
            PendingOrderKind::SessionStart,
            PendingOrderKind::ShortestPrefillFirst,
            PendingOrderKind::LongestPrefixMatch,
        ]),
        dp_placement: random.pick(&[DpPlacement::RoundRobin, DpPlacement::VllmLeastLoaded]),
        prefix_cache: PrefixCacheConfig::Opportunistic {
            policy: random.pick(&[
                PrefixCachePolicy::Lru,
                PrefixCachePolicy::Fifo,
                PrefixCachePolicy::Lfu,
                PrefixCachePolicy::LargestFirst,
            ]),
            max_retained_bytes: random.pick(&[None, Some(2_000)]),
        },
        log_output_token_times: true,
        ..WorkerConfig::default()
    }
}

struct Case {
    config: WorkerConfig,
    old: Outcome,
    new: Outcome,
}

/// `None` if `keep`, which may edit the drawn configuration, turns it down.
fn case_if(seed: u64, keep: impl Fn(&mut WorkerConfig, &KvCacheLayout) -> bool) -> Option<Case> {
    let load = Load::random(seed);
    let mut random = Random(seed * 77 + 5);
    let ranks = random.pick(&[1, 1, 2, 4]);
    let layout = random.pick(&[plain(), hybrid()]);
    let mut config = config(&mut random, ranks);
    if !keep(&mut config, &layout) {
        return None;
    }
    let old = {
        let (store, model) = (load.store(), Probe::new(ranks, layout.clone()));
        let worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::clone(&model),
            Rc::clone(&store),
            config.clone(),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        drive(worker, &load, &store, &model)
    };
    let new = {
        let (store, model) = (load.store(), Probe::new(ranks, layout));
        let worker = build_local_worker(
            WorkerId(0),
            "main",
            Arc::clone(&model),
            Rc::clone(&store),
            config.clone(),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            |_| {},
        )
        .unwrap();
        drive(worker, &load, &store, &model)
    };
    Some(Case { config, old, new })
}

fn case(seed: u64) -> Case {
    case_if(seed, |_, _| true).expect("keeps all")
}

/// The workers differ on purpose in what a retained prefix yields to, in
/// orders that read the prefix cache, and in the exact peak. These loads leave
/// the first two out and do not reach the third.
#[test]
fn both_workers_run_the_same_steps_where_their_rules_agree() {
    let same_rules = |config: &mut WorkerConfig, layout: &KvCacheLayout| {
        if matches!(config.kv_admission, KvAdmissionConfig::BoundedFuture(_)) {
            config.prefix_cache = PrefixCacheConfig::Disabled;
        }
        let by_queue = matches!(
            config.pending_order,
            PendingOrderKind::Fifo | PendingOrderKind::SessionStart
        );
        by_queue && layout.parts.len() == 1
    };
    let (mut compared, mut retracted) = (0, 0);
    for seed in 0..1_200 {
        let Some(case) = case_if(seed, same_rules) else {
            continue;
        };
        assert!(
            case.old == case.new,
            "seed {seed}: SEED={seed} report_differences shows where"
        );
        compared += 1;
        retracted += usize::from(case.new.2.iter().any(|r| r.retractions > 0));
    }
    assert!(
        compared > 50 && retracted > 3,
        "{compared} compared, {retracted} with retractions"
    );
}

#[test]
fn a_step_without_rows_is_refused() {
    let build = |max_batch_tokens| {
        let config = WorkerConfig {
            max_batch_tokens,
            ..WorkerConfig::default()
        };
        let (store, model) = (shared_with(&[]), Probe::new(1, plain()));
        build_local_worker(
            WorkerId(0),
            "main",
            model,
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            |_| {},
        )
        .is_ok()
    };
    assert_eq!([None, Some(0), Some(1)].map(build), [false, false, true]);
}

/// Prints every differing case; `cargo test against_old -- --ignored --nocapture`.
#[test]
#[ignore = "a report, not a check"]
fn report_differences() {
    let first = std::env::var("SEED").ok().map(|s| s.parse().unwrap());
    let seeds = first.map_or(0..3000, |seed: u64| seed..seed + 1);
    let (mut same, mut total, mut retracted) = (0, 0, 0);
    for seed in seeds {
        let Ok(case) = std::panic::catch_unwind(|| case(seed)) else {
            println!("seed {seed}: panicked");
            continue;
        };
        total += 1;
        retracted += usize::from(case.old.2.iter().any(|r| r.retractions > 0));
        if case.old == case.new {
            same += 1;
            continue;
        }
        let at = (0..)
            .find(|&i| case.old.0.get(i) != case.new.0.get(i) || i > 99_999)
            .unwrap();
        let c = &case.config;
        println!(
            "seed {seed}: step {at}/{} {:?} {:?} {} kv {} budget {:?}\n  old {:?}\n  new {:?}",
            case.old.0.len(),
            c.batch_policy,
            c.pending_order,
            match c.kv_admission {
                KvAdmissionConfig::FullFootprint => "full".to_string(),
                KvAdmissionConfig::BoundedFuture(b) => format!("{:?}", b.retraction_policy),
            },
            c.attn_kv_bytes,
            c.max_batch_tokens,
            case.old.0.get(at),
            case.new.0.get(at),
        );
    }
    println!("{same} of {total} identical; {retracted} with retractions");
}
