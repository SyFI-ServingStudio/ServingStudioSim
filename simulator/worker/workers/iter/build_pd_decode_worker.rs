//! Builds the PD decode worker of a model that does not speculate: the engine
//! `build_chunked_prefill_worker` builds, with `Handoffs` beside it. See
//! `build_pd_speculative_decode_worker` for the speculating one.

use std::path::PathBuf;
use std::sync::Arc;

use common::{PoolId, SharedRequests, WorkerId};
use contract::IterwiseUnifiedModel;
use crate::worker::admission::request_steps::LifecycleStages;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::types::WorkerConfig;
use crate::worker::workers::iter_build_essentials::{pd_handoffs, pd_rank_cap};

use super::build_chunked_prefill_worker::chunked_prefill_parts;
use super::chunked_prefill_worker::PdDecodeWorker;

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pd_decode_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> PdDecodeWorker<M> {
    assert!(
        !config.external_decode,
        "external_decode models a decode outside the simulation; a pd decode pool is the decode"
    );
    let parts = chunked_prefill_parts(
        id,
        pool_tag,
        model,
        requests,
        &config,
        cost_log_dir,
        pool,
        gpu_name,
        &cluster,
        LifecycleStages::PD,
    );
    let mut engine = parts.engine;
    // One token per decode.
    let rank_cap = pd_rank_cap(
        &config,
        engine.prompts.max_batch_tokens,
        engine.prompts.max_running_requests,
    );
    engine.prompts.max_running_requests = Some(rank_cap);
    let handoffs = pd_handoffs(
        id,
        pool_tag,
        &config,
        cluster,
        engine.kv_store.num_partitions() as u16,
        parts.allocation_base,
        parts.num_attn_shards,
        rank_cap,
    );
    PdDecodeWorker { engine, handoffs }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{prefilled_store, reset_to_unprefilled, FakeModel};
    use crate::worker::{CostSource, GpuCluster, IterWorker, PdDecodeEvent, PdDecodeMsg};
    use common::{RequestId, Time};
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn local_prompts_on_a_pd_decode_worker_restart_the_interval_after_idle() {
        use crate::test_helpers::{shared_with, test_cluster};

        let store = shared_with(&[(0, 4, 1), (1, 4, 10), (2, 4, 1), (3, 4, 1)]);
        let mut worker = build_pd_decode_worker(
            WorkerId(0),
            "decode",
            Arc::new(FakeModel::with_dp_groups(1.0, 2)),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(64),
                prefill_schedule_interval: 2,
                ..WorkerConfig::default()
            },
            None,
            PoolId(1),
            "test-gpu",
            test_cluster(),
        );
        let mut events = Vec::new();
        worker.enqueue(PdDecodeMsg::Request(RequestId(0)));
        worker.tick(Time::ZERO, &mut events);
        worker.tick(Time::from_ms(1.0), &mut events);
        assert!(store.borrow()[RequestId(0)].lifecycle.completed);

        // Round-robin places 1 and 3 on the same rank. The first wave ran
        // just once, so lifetime step 2 is step 1 of the second wave.
        worker.enqueue(PdDecodeMsg::Request(RequestId(1)));
        worker.tick(Time::from_ms(5.0), &mut events);
        worker.enqueue(PdDecodeMsg::Request(RequestId(2)));
        worker.enqueue(PdDecodeMsg::Request(RequestId(3)));
        worker.tick(Time::from_ms(6.0), &mut events);
        assert_eq!(worker.status().queued_requests, 1);
        worker.tick(Time::from_ms(7.0), &mut events);
        assert_eq!(worker.status().queued_requests, 0);
    }

    /// Catches a decode rank that pulls in more requests than its step's token
    /// budget holds: every resident decode takes one token of every step.
    #[test]
    fn a_rank_takes_in_no_more_decodes_than_one_step_holds() {
        let cluster = Rc::new(RefCell::new(GpuCluster::new(CostSource::analytic(1.0))));
        let mut worker = build_pd_decode_worker(
            WorkerId(0),
            "decode",
            Arc::new(FakeModel::for_ms(1.0)),
            prefilled_store(&[(0, 10, 20), (1, 10, 20), (2, 10, 20)]),
            WorkerConfig {
                max_batch_tokens: Some(2),
                ..WorkerConfig::default()
            },
            None,
            PoolId(1),
            "test-gpu",
            Rc::clone(&cluster),
        );
        let sender = cluster
            .borrow_mut()
            .register_comm_group(1_000, 1, "prefill", 9);
        for req in 0..3 {
            worker.enqueue(PdDecodeMsg::Handoff {
                req: RequestId(req),
                source: [(sender, 10)].into(),
                tokens: 10,
                prefill_worker: WorkerId(9),
            });
        }
        let mut events = Vec::new();
        for step in 0..100 {
            worker.tick(Time::from_ms(f64::from(step)), &mut events);
        }
        let position = |wanted: &dyn Fn(&PdDecodeEvent) -> bool| {
            events.iter().position(wanted).expect("the event happens")
        };
        let third_pulled = position(
            &|e| matches!(e, PdDecodeEvent::PullComplete { req, .. } if *req == RequestId(2)),
        );
        let first_done = position(&|e| matches!(e, PdDecodeEvent::RequestComplete { .. }));
        assert!(first_done < third_pulled);
    }

    /// Catches a local prefill that takes the place of a request still pulling:
    /// once the pull lands, the rank would decode more than its cap.
    #[test]
    fn a_pull_in_flight_holds_its_place_against_a_local_prefill() {
        // 100 bytes per ms: request 0's pull takes 100 ms.
        let cluster = Rc::new(RefCell::new(GpuCluster::new(CostSource::analytic(1e-4))));
        let store = prefilled_store(&[(0, 10_000, 5), (1, 10, 5)]);
        reset_to_unprefilled(&store, RequestId(1));
        let mut worker = build_pd_decode_worker(
            WorkerId(0),
            "decode",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig {
                pd_decode_rank_cap: Some(1),
                max_batch_tokens: Some(256),
                ..WorkerConfig::default()
            },
            None,
            PoolId(1),
            "test-gpu",
            Rc::clone(&cluster),
        );
        let sender = cluster
            .borrow_mut()
            .register_comm_group(1_000, 1, "prefill", 9);
        worker.enqueue(PdDecodeMsg::Handoff {
            req: RequestId(0),
            source: [(sender, 10_000)].into(),
            tokens: 10_000,
            prefill_worker: WorkerId(9),
        });
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.enqueue(PdDecodeMsg::Request(RequestId(1)));
        for step in 1..90 {
            worker.tick(Time::from_ms(f64::from(step)), &mut events);
        }
        let prefilled = |store: &common::SharedRequests| {
            store.borrow()[RequestId(1)]
                .progress
                .prefill_tokens_processed
        };
        assert_eq!(prefilled(&store), 0, "the pull holds the only place");
        for step in 90..200 {
            worker.tick(Time::from_ms(f64::from(step)), &mut events);
        }
        assert!(store.borrow()[RequestId(1)].lifecycle.completed);
    }
}
