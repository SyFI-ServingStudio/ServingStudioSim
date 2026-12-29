//! Builds the PD decode worker of a speculating model: the flow
//! `build_speculative_worker` builds, with `Handoffs` beside it, so a
//! colocated run and a PD decode pool decode alike.
//!
//! Each attention DP rank receives on its own comm group, over its own
//! `num_attn_shards` GPUs (rank `r` holds GPUs `r * num_attn_shards ..` of the
//! worker's block, the layout `num_attn_shards` derives from), so pulls to
//! different ranks do not share a receive link. With `pd_writeback` the same
//! group sends each finished session round's context back to its prefill
//! (`Handoffs::with_writeback`).

use std::path::PathBuf;
use std::sync::Arc;

use common::{PoolId, SharedRequests, WorkerId};
use contract::SpeculativeUnifiedModel;
use crate::worker::admission::request_steps::LifecycleStages;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::types::WorkerConfig;
use crate::worker::workers::iter_build_essentials::{pd_handoffs, pd_rank_cap};

use super::build_speculative_worker::speculative_parts;
use super::speculative_worker::PdSpeculativeDecodeWorker;

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pd_speculative_decode_worker<M: SpeculativeUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> PdSpeculativeDecodeWorker<M> {
    assert!(
        config.dsa_cp.is_none(),
        "dsa_cp is a prefill placement; a pd decode pool runs none"
    );
    assert!(
        !config.external_decode,
        "external_decode models a decode outside the simulation; a pd decode pool is the decode"
    );
    let parts = speculative_parts(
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
    let mut flow = parts.flow;
    let rank_cap = pd_rank_cap(&config, flow.verifies_per_step(), flow.max_running_requests);
    flow.max_running_requests = Some(rank_cap);
    let handoffs = pd_handoffs(
        id,
        pool_tag,
        &config,
        cluster,
        flow.kv_store.num_partitions() as u16,
        parts.allocation_base,
        parts.num_attn_shards,
        rank_cap,
    );
    PdSpeculativeDecodeWorker { flow, handoffs }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;
    use common::{AcceptanceProfile, DecodingStrategy, RequestId, Time};
    use crate::test_helpers::{reset_to_unprefilled, prefilled_store, FakeSpeculativeModel};
    use crate::worker::admission::HandoffQueue;
    use crate::worker::config::DpPlacement;
    use crate::worker::gpu_cluster::{CostSource, GpuCluster};
    use crate::worker::iter_worker::IterWorker;
    use crate::worker::types::{PdDecodeEvent, PdDecodeMsg};

    const DRAFT_TOKENS: u32 = 3;
    const PREFILL: WorkerId = WorkerId(9);

    #[test]
    fn the_recipe_speaks_the_pd_decode_protocol() {
        // Compile-time proof: `PdFlow`'s decode bound accepts the tuple, for the
        // fake and for the DSL models `programs::speculative` builds.
        fn assert_pd_decode<W: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>>() {}
        assert_pd_decode::<PdSpeculativeDecodeWorker<FakeSpeculativeModel>>();
        assert_pd_decode::<PdSpeculativeDecodeWorker<Arc<dyn SpeculativeUnifiedModel>>>();
    }

    /// 100 bytes per ms per link: a one-byte-per-token context of `t` tokens
    /// pulls in `t / 100` ms.
    fn slow_cluster() -> SharedGpuCluster {
        Rc::new(RefCell::new(GpuCluster::new(CostSource::analytic(1e-4))))
    }

    fn config(dp_placement: DpPlacement, attn_kv_bytes: u64) -> WorkerConfig {
        WorkerConfig {
            attn_kv_bytes,
            max_batch_tokens: Some(256),
            speculative_draft_tokens: DRAFT_TOKENS,
            speculative_acceptance_seed: Some(3),
            dp_placement,
            ..WorkerConfig::default()
        }
    }

    /// `(id, prompt, output)` rows, prefilled elsewhere and speculating.
    fn handed_off(rows: &[(u32, u32, u32)]) -> SharedRequests {
        let store = prefilled_store(rows);
        for &(id, ..) in rows {
            store.borrow_mut()[RequestId(id)]
                .request
                .definition
                .decoding = DecodingStrategy::Speculative {
                accept_rate: AcceptanceProfile::Uniform(1.0),
            };
        }
        store
    }

    fn build(
        requests: SharedRequests,
        config: WorkerConfig,
        cluster: &SharedGpuCluster,
    ) -> PdSpeculativeDecodeWorker<FakeSpeculativeModel> {
        build_pd_speculative_decode_worker(
            WorkerId(0),
            "decode",
            Arc::new(FakeSpeculativeModel {
                ms: 1.0,
                dp_groups: 2,
                draft_tokens: DRAFT_TOKENS,
            }),
            requests,
            config,
            None,
            PoolId(1),
            "test-gpu",
            Rc::clone(cluster),
        )
    }

    /// A prefill instance's send group over its own GPU.
    fn send_group(cluster: &SharedGpuCluster) -> u16 {
        let mut cluster = cluster.borrow_mut();
        let base = cluster.num_groups() as u16;
        cluster.register_comm_group(1000 + base, 1, "prefill", PREFILL.0)
    }

    fn handoff(req: u32, send_gid: u16, tokens: u64) -> PdDecodeMsg {
        PdDecodeMsg::Handoff {
            req: RequestId(req),
            // The fake model caches one byte per token.
            source: [(send_gid, tokens)].into(),
            tokens,
            prefill_worker: PREFILL,
        }
    }

    /// Ticks every 0.5 ms over `[from, to)`, recording each event's time.
    fn run(
        worker: &mut PdSpeculativeDecodeWorker<FakeSpeculativeModel>,
        from: f64,
        to: f64,
        log: &mut Vec<(Time, PdDecodeEvent)>,
    ) {
        let mut events = Vec::new();
        let mut now = from;
        while now < to {
            worker.tick(Time::from_ms(now), &mut events);
            log.extend(events.drain(..).map(|event| (Time::from_ms(now), event)));
            now += 0.5;
        }
    }

    fn pulled_at(log: &[(Time, PdDecodeEvent)], req: u32) -> Time {
        log.iter()
            .find_map(|(at, event)| match event {
                PdDecodeEvent::PullComplete { req: r, .. } if *r == RequestId(req) => Some(*at),
                _ => None,
            })
            .unwrap_or_else(|| panic!("request {req} was never pulled"))
    }

    fn completed_at(log: &[(Time, PdDecodeEvent)], req: u32) -> Time {
        log.iter()
            .find_map(|(at, event)| match event {
                PdDecodeEvent::RequestComplete { req: r, .. } if *r == RequestId(req) => Some(*at),
                _ => None,
            })
            .unwrap_or_else(|| panic!("request {req} never completed"))
    }

    #[test]
    fn each_rank_receives_on_its_own_gpus() {
        let cluster = slow_cluster();
        let worker = build(
            handed_off(&[]),
            config(DpPlacement::RoundRobin, 1_000_000),
            &cluster,
        );
        let groups: Vec<_> = cluster
            .borrow()
            .comm_groups()
            .filter(|&(.., tag, owner)| tag == "decode" && owner == 0)
            .map(|(gid, base, count, ..)| (gid, base, count))
            .collect();
        // Two DP ranks of one GPU each, at GPUs 0 and 1.
        assert_eq!(groups, vec![(0, 0, 1), (1, 1, 1)]);
        drop(worker);
    }

    #[test]
    fn a_hand_off_is_placed_before_its_pull_and_ranks_pull_in_parallel() {
        // Two 100-token contexts from two senders: the balancer puts them on
        // different ranks before either pull starts, so the pulls share no link
        // and both land after 1 ms. On one receive group the second would
        // land at 2 ms.
        for placement in [DpPlacement::RoundRobin, DpPlacement::VllmLeastLoaded] {
            let cluster = slow_cluster();
            let store = handed_off(&[(0, 100, 9), (1, 100, 9)]);
            let mut worker = build(Rc::clone(&store), config(placement, 1_000_000), &cluster);
            let (a, b) = (send_group(&cluster), send_group(&cluster));
            worker.enqueue(handoff(0, a, 100));
            worker.enqueue(handoff(1, b, 100));
            let mut log = Vec::new();
            run(&mut worker, 0.0, 40.0, &mut log);
            assert_eq!(pulled_at(&log, 0), Time::from_ms(1.0), "{placement:?}");
            assert_eq!(pulled_at(&log, 1), Time::from_ms(1.0), "{placement:?}");
            let store = store.borrow();
            let (r0, r1) = (&store[RequestId(0)], &store[RequestId(1)]);
            assert!(r0.lifecycle.completed && r1.lifecycle.completed);
            assert_eq!(r0.progress.output_tokens_emitted, 9);
            assert_eq!(r1.progress.output_tokens_emitted, 9);
        }
    }

    #[test]
    fn a_head_that_does_not_fit_stalls_only_its_own_rank() {
        // Round robin: 0 and 2 on rank 0, 1 and 3 on rank 1. Rank 0 holds 0's
        // context, so 2 waits for 0 to finish; 3 on rank 1 pulls at once.
        let cluster = slow_cluster();
        let store = handed_off(&[(0, 600, 40), (1, 10, 9), (2, 600, 40), (3, 10, 9)]);
        let mut worker = build(
            Rc::clone(&store),
            config(DpPlacement::RoundRobin, 1_000),
            &cluster,
        );
        for (req, tokens) in [(0, 600), (1, 10), (2, 600), (3, 10)] {
            let sender = send_group(&cluster);
            worker.enqueue(handoff(req, sender, tokens));
        }
        let mut log = Vec::new();
        run(&mut worker, 0.0, 200.0, &mut log);
        assert!(pulled_at(&log, 3) < completed_at(&log, 0));
        assert!(pulled_at(&log, 2) >= completed_at(&log, 0));
        assert!(store.borrow()[RequestId(2)].lifecycle.completed);
    }

    /// [`a_head_that_does_not_fit_stalls_only_its_own_rank`]'s hand-offs
    /// plus a small one (4) behind the stalled head on rank 0, queued as
    /// `queue`; returns the event log.
    fn queued_as(queue: HandoffQueue) -> Vec<(Time, PdDecodeEvent)> {
        let cluster = slow_cluster();
        let store = handed_off(&[
            (0, 600, 40),
            (1, 10, 9),
            (2, 600, 40),
            (3, 10, 9),
            (4, 10, 9),
        ]);
        let mut worker = build(
            Rc::clone(&store),
            WorkerConfig {
                pd_handoff_queue: queue,
                ..config(DpPlacement::RoundRobin, 1_000)
            },
            &cluster,
        );
        for (req, tokens) in [(0, 600), (1, 10), (2, 600), (3, 10), (4, 10)] {
            let sender = send_group(&cluster);
            worker.enqueue(handoff(req, sender, tokens));
        }
        let mut log = Vec::new();
        run(&mut worker, 0.0, 300.0, &mut log);
        for req in 0..5 {
            assert!(
                store.borrow()[RequestId(req)].lifecycle.completed,
                "{queue:?} {req}"
            );
        }
        log
    }

    #[test]
    fn a_backfilling_rank_starts_what_fits_behind_a_stalled_head() {
        // Rank 0's FIFO holds 4 behind 2, which waits for 0 to finish; with
        // backfill 4 pulls at once.
        let fifo = queued_as(HandoffQueue::RankFifo);
        assert!(pulled_at(&fifo, 4) >= completed_at(&fifo, 0));
        let backfill = queued_as(HandoffQueue::RankBackfill);
        assert!(pulled_at(&backfill, 4) < completed_at(&backfill, 0));
        assert!(pulled_at(&backfill, 2) >= completed_at(&backfill, 0));
    }

    #[test]
    fn a_worker_queue_starts_a_hand_off_on_whichever_rank_fits_it() {
        // Round robin bound 2 to rank 0, behind 0; one queue for the worker
        // sends it to rank 1, which has room, at once. Node FIFO then holds
        // later hand-offs behind any head that fits nowhere; node backfill
        // does not.
        for queue in [HandoffQueue::NodeFifo, HandoffQueue::NodeBackfill] {
            let log = queued_as(queue);
            assert!(pulled_at(&log, 2) < completed_at(&log, 0), "{queue:?}");
        }
    }

    #[test]
    fn a_rank_at_its_cap_starts_no_pull_until_a_request_leaves() {
        // Round robin: 0, 2 and 4 on rank 0, 1 on rank 1, room for all. With
        // pd_decode_rank_cap 2, or a step budget of two verifies, rank 0 pulls
        // 0 and 2 and holds 4's pull until one of them finishes; rank 1 is not
        // held. With neither 4 pulls at once.
        let run_with = |cap, max_batch_tokens| {
            let cluster = slow_cluster();
            let store = handed_off(&[(0, 10, 40), (1, 10, 9), (2, 10, 40), (3, 10, 9), (4, 10, 9)]);
            let mut worker = build(
                Rc::clone(&store),
                WorkerConfig {
                    pd_decode_rank_cap: cap,
                    max_batch_tokens: Some(max_batch_tokens),
                    ..config(DpPlacement::RoundRobin, 1_000_000)
                },
                &cluster,
            );
            for req in 0..5 {
                let sender = send_group(&cluster);
                worker.enqueue(handoff(req, sender, 10));
            }
            let mut log = Vec::new();
            run(&mut worker, 0.0, 200.0, &mut log);
            assert!(store.borrow()[RequestId(4)].lifecycle.completed);
            log
        };
        for capped in [
            run_with(Some(2), 256),
            run_with(None, 2 * (DRAFT_TOKENS + 1)),
        ] {
            let first_done = completed_at(&capped, 0).min(completed_at(&capped, 2));
            assert!(
                pulled_at(&capped, 4) > first_done,
                "held until a request left"
            );
            assert!(pulled_at(&capped, 3) < first_done, "rank 1 is not held");
        }
        let free = run_with(None, 256);
        assert!(pulled_at(&free, 4) < completed_at(&free, 0));
    }

    /// Catches a local prefill that takes the place of a request still pulling:
    /// once the pull lands, both would verify in one step.
    #[test]
    fn a_pull_in_flight_holds_its_place_against_a_local_prefill() {
        let cluster = slow_cluster();
        // 0 and 1 fill the two ranks with 80 ms pulls; 2 arrives unprefilled.
        let store = handed_off(&[(0, 8_000, 5), (1, 8_000, 5), (2, 10, 5)]);
        reset_to_unprefilled(&store, RequestId(2));
        let mut worker = build(
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(DRAFT_TOKENS + 1),
                ..config(DpPlacement::RoundRobin, 1_000_000)
            },
            &cluster,
        );
        for req in 0..2 {
            let sender = send_group(&cluster);
            worker.enqueue(handoff(req, sender, 8_000));
        }
        let mut log = Vec::new();
        run(&mut worker, 0.0, 10.0, &mut log);
        worker.enqueue(PdDecodeMsg::Request(RequestId(2)));
        run(&mut worker, 10.0, 70.0, &mut log);
        let prefilled = |store: &SharedRequests| {
            store.borrow()[RequestId(2)]
                .progress
                .prefill_tokens_processed
        };
        assert_eq!(prefilled(&store), 0, "both ranks are full of pulls");
        run(&mut worker, 70.0, 400.0, &mut log);
        assert!(store.borrow()[RequestId(2)].lifecycle.completed);
        assert!(completed_at(&log, 2) > completed_at(&log, 0).min(completed_at(&log, 1)));
    }
}
