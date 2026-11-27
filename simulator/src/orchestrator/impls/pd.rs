//! `pd` — prefill/decode-disaggregated deployment. Two DP pools of unified-style
//! workers: a prefill pool (whose workers only prefill, then hand off) and a
//! decode pool (whose workers pull the handed-off KV, then decode). L6b routes
//! the handoff: a prefill worker emits `PrefillDone` carrying its KV layout
//! (`send_gid`, `kv_tokens`); this flow forwards that to a placement-chosen
//! decode worker as a `WorkerMsg::Handoff`, which the decode worker assembles
//! into a full `TransferPlan` by combining the sender side with its own pre-
//! resolved destination block (L6 design.md §「PD handoff」).
//!
//! Workers own their own GPU id ranges (self-allocated from the shared cluster
//! at construction), so there is no flow-side endpoint lookup table — `tick`
//! simply forwards the sender side and the decode worker fills in its own
//! destination side.
//!
//! The KV transfer cost is modeled via the shared [`GpuCluster`] (the merged
//! GPU registry + send/recv stream contention oracle, fed by the `p2p_inter`
//! curve). One cluster is built here and threaded into both pool controllers;
//! workers register their GPU blocks in it at construction, and PD decode
//! workers keep a handle for runtime `submit_transfer`. All PD-specific
//! orchestration lives here; the reused `SimpleDpPoolController` stays
//! deployment-agnostic (the generic `admit_msg` primitive routes a `Handoff`,
//! and the shared `RequestStore` carries the request's prefill state across
//! pools).

use crate::common::{PoolId, Request, RequestId, SharedRequests, Time};
use crate::worker::{
    ClusterNetwork, GpuCluster, IterWorker, KvSource, PdDecodeEvent, PdDecodeMsg, PdPrefillEvent,
    PdPrefillMsg, SharedGpuCluster,
};

use super::super::{Flow, OrchAction, UnifiedWorkerFactory};
use super::simple_dp::{SimpleDpPoolConfig, SimpleDpPoolController};

// ── L6b: PD deployment flow (the object L7 calls) ──────────────────────────────

/// Prefill + decode pools. Generic over each pool's (model, worker) pair so the
/// two halves can carry distinct archs/workers (`MP`/`WP` prefill, `MD`/`WD`
/// decode). The models are construction details of each pool's factory, so
/// neither is bound to a model trait here: a decode pool may run an ordinary
/// (`IterwiseUnifiedModel`) or a speculating (`SpeculativeUnifiedModel`) model,
/// as long as its worker speaks the PD decode protocol. The shared cluster
/// aggregates GPUs from both pools with globally-unique ids (prefill pool first,
/// then decode) and doubles as the transfer timing oracle.
pub struct PdFlow<MP, WP, MD, WD>
where
    WP: IterWorker<Msg = PdPrefillMsg, Event = PdPrefillEvent>,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>,
{
    requests: SharedRequests,
    prefill_pool: SimpleDpPoolController<WP>,
    decode_pool: SimpleDpPoolController<WD>,
    /// Shared run-level GPU cluster — both the registry (workers `allocate`
    /// their own block into it at construction) and the transfer oracle (PD
    /// decode workers retain a handle for `submit_transfer`). One object, two
    /// roles; see `worker::gpu_cluster`.
    cluster: SharedGpuCluster,
    /// Reused per-tick event sinks, typed per pool (`PdPrefillEvent` for the
    /// producer side, `PdDecodeEvent` for the consumer). Drained + cleared
    /// each tick; the typed sinks make "decode never emits PrefillDone" a
    /// compile-time fact rather than a silent ignore arm.
    prefill_events: Vec<PdPrefillEvent>,
    decode_events: Vec<PdDecodeEvent>,
    /// Models are construction-time factory details. Keep these type markers
    /// only to preserve `PdFlow`'s public concrete type while the pool itself
    /// stays correctly generic over workers alone.
    _models: std::marker::PhantomData<(MP, MD)>,
}

impl<MP, WP, MD, WD> PdFlow<MP, WP, MD, WD>
where
    WP: IterWorker<Msg = PdPrefillMsg, Event = PdPrefillEvent>,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>,
{
    /// Build the shared `GpuCluster` with the production transfer cost, then
    /// both pools (their workers self-register their GPU blocks in the cluster
    /// at construction). `cost` is the cluster's per-link transfer cost: a bare
    /// `CostSource` prices every pair alike (the `p2p_inter` kernel in
    /// production, an analytic curve in tests); a `ClusterNetwork::by_domain`
    /// prices each pair by NVLink domain.
    pub fn new(
        prefill_cfg: &SimpleDpPoolConfig,
        prefill_factory: &UnifiedWorkerFactory<MP, WP>,
        decode_cfg: &SimpleDpPoolConfig,
        decode_factory: &UnifiedWorkerFactory<MD, WD>,
        cost: impl Into<ClusterNetwork>,
    ) -> Self {
        let requests = std::rc::Rc::clone(&prefill_factory.requests);
        let cluster: SharedGpuCluster =
            std::rc::Rc::new(std::cell::RefCell::new(GpuCluster::new(cost)));
        // Allocate prefill GPUs first, then decode — ids continue across pools.
        let prefill_pool = SimpleDpPoolController::new(prefill_cfg, prefill_factory, &cluster);
        let decode_pool = SimpleDpPoolController::new(decode_cfg, decode_factory, &cluster);
        Self {
            requests,
            prefill_pool,
            decode_pool,
            cluster,
            prefill_events: Vec::new(),
            decode_events: Vec::new(),
            _models: std::marker::PhantomData,
        }
    }
}

impl<MP, WP, MD, WD> Flow for PdFlow<MP, WP, MD, WD>
where
    WP: IterWorker<Msg = PdPrefillMsg, Event = PdPrefillEvent>,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>,
    WP::Msg: From<RequestId>,
{
    fn on_arrival(&mut self, req: Request) {
        let rid = req.core.id;
        self.requests.borrow_mut().insert(req);
        self.prefill_pool.admit(rid);
    }

    fn tick(&mut self, now: Time) -> Vec<OrchAction> {
        let mut actions = Vec::new();

        // Producer first (L6 INV-11): tick + collect the prefill pool. A finished
        // prefill either completes immediately (single-token request) or hands off
        // to the decode pool this same tick (so the decode pool can admit it below).
        let mut prefill_events = std::mem::take(&mut self.prefill_events);
        prefill_events.clear();
        self.prefill_pool.tick_collect(now, &mut prefill_events);
        // Each prefill event is either a request completion (single-token) or
        // a PrefillDone handoff. Decode-side acks (PullComplete) are absent at
        // compile time — `PdPrefillEvent` simply has no such variant.
        for ev in prefill_events.drain(..) {
            match ev {
                PdPrefillEvent::RequestComplete { req, .. } => {
                    actions.push(OrchAction::Complete { req });
                }
                PdPrefillEvent::PrefillDone {
                    worker,
                    req,
                    send_gid,
                    kv_tokens,
                } => {
                    // Carry the prefill worker id through so the decode side can
                    // later ack it (`ReleaseKv`) and let it drop the held KV
                    // reservation. The send-side comm group alone is not enough
                    // — multiple prefill workers may share an arch.
                    self.decode_pool.admit_msg(PdDecodeMsg::Handoff {
                        req,
                        source: KvSource::Group(send_gid),
                        tokens: kv_tokens,
                        prefill_worker: worker,
                    });
                }
            }
        }
        self.prefill_events = prefill_events;

        // Consumer: tick + collect the decode pool. It completes requests and
        // emits PD pull acks (PullComplete) when KV lands at its workers.
        let mut decode_events = std::mem::take(&mut self.decode_events);
        decode_events.clear();
        self.decode_pool.tick_collect(now, &mut decode_events);
        for ev in decode_events.drain(..) {
            match ev {
                PdDecodeEvent::RequestComplete { req, .. } => {
                    actions.push(OrchAction::Complete { req });
                }
                // KV has fully landed at decode — tell the originating prefill
                // worker to drop its held reservation. Targeted route (by
                // `prefill_worker` id), *not* placement-chosen: only that
                // worker tracks this request's held KV.
                PdDecodeEvent::PullComplete {
                    req,
                    prefill_worker,
                    ..
                } => {
                    self.prefill_pool
                        .route_msg_to(prefill_worker, PdPrefillMsg::ReleaseKv { req, at: now });
                }
                PdDecodeEvent::WritebackReady { .. } => {
                    unreachable!("a pd_decode worker does not write its context back")
                }
            }
        }
        self.decode_events = decode_events;

        actions
    }

    fn cluster(&self) -> &SharedGpuCluster {
        &self.cluster
    }
}

/// Convenience: the two pool ids a PD deployment uses (prefill = 0, decode = 1).
pub const PD_PREFILL_POOL: PoolId = PoolId(0);
pub const PD_DECODE_POOL: PoolId = PoolId(1);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{PdStage, RequestId, RequestRecord, RequestStore};
    use crate::orchestrator::DpPlacementPolicy;
    use crate::test_helpers::{text_request, FakeModel};
    use crate::worker::{
        build_pd_decode_worker, build_pd_prefill_worker, CostSource, PdDecodeWorker,
        PdPrefillWorker, WorkerConfig,
    };
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    type TestFlow =
        PdFlow<FakeModel, PdPrefillWorker<FakeModel>, FakeModel, PdDecodeWorker<FakeModel>>;

    fn build_flow() -> (TestFlow, SharedRequests) {
        build_flow_on(CostSource::analytic(100.0))
    }

    /// [`build_flow`] with the KV pulls priced by `network`.
    fn build_flow_on(network: CostSource) -> (TestFlow, SharedRequests) {
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let prefill_factory = UnifiedWorkerFactory::new(
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            "test-gpu".to_string(),
            "prefill",
            build_pd_prefill_worker::<FakeModel>,
        );
        let decode_factory = UnifiedWorkerFactory::new(
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            "test-gpu".to_string(),
            "decode",
            build_pd_decode_worker::<FakeModel>,
        );
        let prefill_cfg = SimpleDpPoolConfig {
            pool: PD_PREFILL_POOL,
            num_workers: 1,
            placement: DpPlacementPolicy::RoundRobin,
            sticky_sessions: false,
        };
        let decode_cfg = SimpleDpPoolConfig {
            pool: PD_DECODE_POOL,
            num_workers: 1,
            placement: DpPlacementPolicy::RoundRobin,
            sticky_sessions: false,
        };
        // FakeModel: 1 gpu/replica, 1 attn dp group → num_attn_shards = 1.
        // Analytic cost so the transfer path is exercised without a real kernel.
        let flow = PdFlow::new(
            &prefill_cfg,
            &prefill_factory,
            &decode_cfg,
            &decode_factory,
            network,
        );
        (flow, store)
    }

    #[test]
    fn request_prefills_then_decodes_to_completion() {
        let (mut flow, store) = build_flow();
        flow.on_arrival(text_request(RequestId(0), 16, 3, Time::ZERO));
        let mut completed = Vec::new();
        for step in 0..500u64 {
            for a in flow.tick(Time::from_ms(step as f64)) {
                let OrchAction::Complete { req } = a;
                completed.push(req);
            }
        }
        assert_eq!(completed, vec![RequestId(0)]);
        let s = store.borrow();
        let r = &s[RequestId(0)];
        assert!(r.lifecycle.completed);
        assert_eq!(
            r.progress.output_tokens_emitted, 3,
            "1 prefill token + 2 decode tokens"
        );
    }

    /// When `record` entered stage `stage`.
    fn entered(record: &RequestRecord, stage: PdStage) -> Time {
        record
            .lifecycle
            .stage_log
            .iter()
            .find(|event| event.code == stage as u16)
            .map(|event| event.time)
            .expect("stage logged")
    }

    #[test]
    fn the_client_sees_the_first_token_when_the_decode_takes_over() {
        // A slow link (1 kB/ms), so the pull outlasts the prefill's tick.
        let (mut flow, store) = build_flow_on(CostSource::analytic(1e-3));
        flow.on_arrival(text_request(RequestId(0), 16, 3, Time::ZERO));
        for step in 0..5_000u64 {
            flow.tick(Time::from_ms(step as f64));
        }
        let s = store.borrow();
        let r = &s[RequestId(0)];
        let prefill_end = entered(r, PdStage::PrefillDoneAwaitPull);
        let takeover = entered(r, PdStage::Decode);
        assert!(prefill_end < takeover, "the pull takes time");
        // TTFT spans the hand-off; the decode span starts at the takeover.
        assert_eq!(r.telemetry.first_output_time, Some(takeover));
        assert!(r.telemetry.last_output_time.unwrap() > takeover);
    }

    #[test]
    fn single_token_request_completes_at_prefill() {
        let (mut flow, _store) = build_flow();
        flow.on_arrival(text_request(RequestId(0), 16, 1, Time::ZERO));
        let mut completed = Vec::new();
        for step in 0..100u64 {
            for a in flow.tick(Time::from_ms(step as f64)) {
                let OrchAction::Complete { req } = a;
                completed.push(req);
            }
        }
        assert_eq!(completed, vec![RequestId(0)]);
    }

    #[test]
    fn a_speculating_decode_pool_pulls_then_verifies_several_tokens_per_step() {
        use crate::common::{AcceptanceProfile, DecodingStrategy};
        use crate::test_helpers::FakeSpeculativeModel;
        use crate::worker::workers::iter::build_pd_speculative_decode_worker;
        use crate::worker::PdSpeculativeDecodeWorker;

        const OUTPUT: u32 = 20;
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        // The prefill instance holds one prompt's KV at a time, so the second
        // request prefills only after the decode pool's pull of the first
        // released it.
        let prefill_factory = UnifiedWorkerFactory::new(
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig {
                attn_kv_bytes: 24,
                ..WorkerConfig::default()
            },
            None,
            "test-gpu".to_string(),
            "prefill",
            build_pd_prefill_worker::<FakeModel>,
        );
        let decode_factory = UnifiedWorkerFactory::new(
            Arc::new(FakeSpeculativeModel {
                ms: 1.0,
                dp_groups: 2,
                draft_tokens: 3,
            }),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(256),
                speculative_draft_tokens: 3,
                speculative_acceptance_seed: Some(1),
                ..WorkerConfig::default()
            },
            None,
            "test-gpu".to_string(),
            "decode",
            build_pd_speculative_decode_worker::<FakeSpeculativeModel>,
        );
        let pool = |pool| SimpleDpPoolConfig {
            pool,
            num_workers: 1,
            placement: DpPlacementPolicy::RoundRobin,
            sticky_sessions: false,
        };
        let mut flow: PdFlow<
            FakeModel,
            PdPrefillWorker<FakeModel>,
            FakeSpeculativeModel,
            PdSpeculativeDecodeWorker<FakeSpeculativeModel>,
        > = PdFlow::new(
            &pool(PD_PREFILL_POOL),
            &prefill_factory,
            &pool(PD_DECODE_POOL),
            &decode_factory,
            CostSource::analytic(100.0),
        );
        // Two requests: one per decode rank under round robin.
        for id in 0..2 {
            let mut request = text_request(RequestId(id), 16, OUTPUT, Time::ZERO);
            request.definition.decoding = DecodingStrategy::Speculative {
                accept_rate: AcceptanceProfile::Uniform(1.0),
            };
            flow.on_arrival(request);
        }
        let mut completed = Vec::new();
        for step in 0..500u64 {
            for a in flow.tick(Time::from_ms(step as f64)) {
                let OrchAction::Complete { req } = a;
                completed.push(req);
            }
        }
        completed.sort();
        assert_eq!(completed, vec![RequestId(0), RequestId(1)]);
        let s = store.borrow();
        for id in 0..2 {
            let r = &s[RequestId(id)];
            assert!(r.lifecycle.completed);
            assert_eq!(r.progress.output_tokens_emitted, OUTPUT);
            // Prefill emitted the first token; decode verified the rest at up
            // to 4 tokens per step.
            let spec = r
                .telemetry
                .speculative
                .as_ref()
                .expect("decoded speculatively");
            assert_eq!(spec.prefill_chunks, 0, "no prefill ran on the decode pool");
            assert_eq!(spec.emitted_tokens, u64::from(OUTPUT - 1));
            assert_eq!(spec.decode_rounds, u64::from((OUTPUT - 1).div_ceil(4)));
        }
        // Each request's first token reached the client when the decode took
        // it over, after the prefill handed it off.
        for id in 0..2 {
            let r = &s[RequestId(id)];
            let takeover = entered(r, PdStage::Decode);
            assert!(entered(r, PdStage::PrefillDoneAwaitPull) < takeover);
            assert_eq!(r.telemetry.first_output_time, Some(takeover));
        }
        // The second prompt waited for the first's KV to be released.
        assert!(
            s[RequestId(1)].telemetry.first_output_time
                > s[RequestId(0)].telemetry.first_output_time
        );
    }

    #[test]
    fn cluster_aggregates_both_pools() {
        let (flow, _store) = build_flow();
        // 1 prefill worker + 1 decode worker, 1 gpu each → 2 gpus, dense 0..2 ids.
        let cluster = flow.cluster().borrow();
        assert_eq!(cluster.num_gpus(), 2);
        let ids: Vec<u16> = cluster.gpus.iter().map(|g| g.id).collect();
        assert_eq!(ids, vec![0, 1]);
    }
}
