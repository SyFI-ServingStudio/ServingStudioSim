//! Host time per step with long queues, beside the worker it replaces.
//! `cargo test --release --lib runtime::speed -- --ignored --nocapture`

use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use common::{PoolId, RequestId, SessionInput, SharedRequests, Time, WorkerId};

use super::against_old::{plain, Probe};
use super::build_local_worker;
use crate::test_helpers::{shared_with, test_cluster};
use crate::worker::admission::PendingOrderKind;
use crate::worker::config::{
    BatchPolicy, BoundedFutureKvAdmissionConfig, DecodeRetractionPolicy, KvAdmissionConfig,
};
use crate::worker::iter_worker::IterWorker;
use crate::worker::kv::{PrefixCacheConfig, PrefixCachePolicy};
use crate::worker::types::{WorkerConfig, WorkerEventCommon, WorkerMsgCommon};
use crate::worker::workers::iter::build_chunked_prefill_worker;

const RUNNING: u32 = 64;
const STEPS: usize = 2_000;

/// `waiting` more requests than fit, each of its own conversation, so that
/// every finished one leaves a prefix that a later one pushes out.
fn requests(waiting: u32) -> SharedRequests {
    let rows: Vec<_> = (0..waiting + RUNNING)
        .map(|id| (id, 900 + id % 200, 20 + id * 37 % 400))
        .collect();
    let store = shared_with(&rows);
    for &(id, ..) in &rows {
        store.borrow_mut()[RequestId(id)].request.definition.session = SessionInput::Session {
            session_id: id,
            session_start_time: Time::ZERO,
            declared_prefix_tokens: 0,
            prefix_source: None,
        };
    }
    store
}

/// Mean and worst microseconds per step over the first [`STEPS`] steps, and
/// retractions.
fn time<W>(mut worker: W, store: &SharedRequests, waiting: u32) -> (f64, f64, u32)
where
    W: IterWorker<Msg = WorkerMsgCommon, Event = WorkerEventCommon>,
{
    for id in 0..waiting + RUNNING {
        worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
    }
    let (mut now, mut events, mut spent) = (Time::ZERO, Vec::new(), Vec::new());
    for _ in 0..STEPS {
        let start = Instant::now();
        let wake = worker.tick(now, &mut events);
        spent.push(start.elapsed().as_secs_f64() * 1e6);
        match wake {
            Some(at) if at > now => now = at,
            _ => break,
        }
    }
    // The first step fills the empty worker.
    let steady = &spent[1..];
    let mean = steady.iter().sum::<f64>() / steady.len() as f64;
    let worst = steady.iter().copied().fold(0.0, f64::max);
    let store = store.borrow();
    let retractions = (0..waiting + RUNNING)
        .map(|id| store[RequestId(id)].telemetry.retraction_count)
        .sum();
    (mean, worst, retractions)
}

#[test]
#[ignore = "a measurement, in release only"]
fn step_time_with_long_queues() {
    let bounded = KvAdmissionConfig::BoundedFuture(BoundedFutureKvAdmissionConfig {
        page_size: 1,
        max_future_tokens: 4096,
        initial_new_token_ratio: 0.02,
        minimum_new_token_ratio: 0.01,
        new_token_ratio_decay_steps: 60,
        retract_decode_steps: 2,
        retraction_policy: DecodeRetractionPolicy::Length,
    });
    println!(
        "order, reservation, waiting: old mean/worst, new mean/worst (us), retractions old/new"
    );
    let orders = [PendingOrderKind::Fifo, PendingOrderKind::LongestPrefixMatch];
    for order in orders {
        for admission in [KvAdmissionConfig::FullFootprint, bounded] {
            for waiting in [1, 128, 4096] {
                let config = WorkerConfig {
                    attn_kv_bytes: u64::from(RUNNING) * 1_000,
                    max_batch_tokens: Some(2_048),
                    batch_policy: BatchPolicy::Mix,
                    kv_admission: admission,
                    pending_order: order,
                    prefix_cache: PrefixCacheConfig::Opportunistic {
                        policy: PrefixCachePolicy::Lru,
                        max_retained_bytes: None,
                    },
                    ..WorkerConfig::default()
                };
                let (store, model) = (requests(waiting), Probe::new(1, plain()));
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
                let old = time(worker, &store, waiting);
                let (store, model) = (requests(waiting), Probe::new(1, plain()));
                let worker = build_local_worker(
                    WorkerId(0),
                    "main",
                    model,
                    Rc::clone(&store),
                    config,
                    None,
                    PoolId(0),
                    "test-gpu",
                    test_cluster(),
                    |_| {},
                )
                .unwrap();
                let new = time(worker, &store, waiting);
                println!(
                    "{order:?}, {}, {waiting}: {:.1}/{:.0}, {:.1}/{:.0}, {}/{}",
                    if matches!(admission, KvAdmissionConfig::FullFootprint) {
                        "whole"
                    } else {
                        "bounded"
                    },
                    old.0,
                    old.1,
                    new.0,
                    new.1,
                    old.2,
                    new.2,
                );
            }
        }
    }
}
