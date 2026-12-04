//! `pd` with a pipeline-parallel prefill: a [`PpStagePoolController`] pool of
//! prefill pipelines and a [`SimpleDpPoolController`] pool of decode workers
//! (a speculative decode in production) on one shared [`GpuCluster`].
//!
//! A pipeline head prefills a request's prompt, emits its first token, and
//! hands the request off with its context held on every stage
//! (`PipelineHeadEvent::PrefillDone`). The stage pool turns that into a
//! [`PipelineHandoff`] whose source is each stage's slice of the context and
//! the stage's send group (`KvSource::Slices`); this flow forwards it to a
//! placement-chosen decode worker as `PdDecodeMsg::Handoff`, exactly as
//! [`PdFlow`](super::pd::PdFlow) forwards a single-group hand-off. The decode
//! worker pulls every slice at once (`GpuCluster::submit_kv_pull`, a gather
//! into its receive group), decodes, and completes the request; its
//! `PullComplete` routes back to the holding head as
//! `PipelineHeadMsg::ReleaseKv`, which drops the hold (and, by the head's
//! `pd_release`, keeps the prompt's context as the session's retained prefix).
//!
//! With a write-back (`writeback_target: sticky-prefill`) a decode that
//! finishes a session round holds its whole context and emits
//! `WritebackReady`; this flow sends it to the head that prefilled the round
//! ([`PpStagePoolController::write_back`]), whose stages take their slices
//! back (a scatter from the decode rank, kind `pd_kv_writeback`). Each landing
//! the head acknowledges returns to the decode as
//! `PdDecodeMsg::WritebackLanded`, which frees the decode's copy. The
//! session's next round is placed on that head, where it hits its prompt and
//! outputs.
//!
//! With a shared DRAM pool (`shared_pool`) the heads' DRAM tiers are one
//! cluster-owned tier, attached here to the cluster with each pipeline's
//! stage groups ([`PpStagePoolController::with_shared_pool`]): the router
//! scores HBM hits, then pool hits, then load, and with `writeback_target:
//! shared-pool` a finished round goes into the pool through the head that
//! prefilled it, which then supersedes the session's shorter copies on every
//! head.
//!
//! Stage-to-stage activations and the KV pulls share the cluster, so one
//! `ClusterNetwork` prices both: NVLink inside a domain, the inter fabric
//! across domains.
//!
//! N independent single-node PD instances side by side are this flow with
//! two options: a [`CacheAwareRouter`] in front of the pipelines
//! ([`PpPdFlow::with_router`], `placement: cache-aware`; a request's load
//! lasts until its decode completes) and node-local hand-offs
//! ([`PpPdFlow::with_node_handoff`], `network.handoff_scope: node`: a head
//! hands off only to the decode workers in its NVLink domain). Without them
//! the flow is one cluster: the heads' own rule places arrivals and any decode
//! worker takes any hand-off.

use crate::common::{Request, RequestId, SharedRequests, Time, WorkerId};

use super::router::{CacheAwareConfig, CacheAwareRouter};
use super::PD_DECODE_POOL;
use crate::worker::kv::SharedDramPool;
use crate::worker::{
    ClusterNetwork, GpuCluster, IterWorker, PdDecodeEvent, PdDecodeMsg, PipelineHeadEvent,
    PipelineHeadMsg, PipelineSendGroup, PipelineStageEvent, PipelineStageMsg, SharedGpuCluster,
};

use super::super::{Flow, OrchAction, WorkerFactory};
use super::pp::{PipelineHandoff, PpStagePoolConfig, PpStagePoolController, WritebackAck};
use super::simple_dp::{SimpleDpPoolConfig, SimpleDpPoolController};

/// Prefill pipelines (`H` heads, `S` later stages) feeding a decode pool of
/// `WD` workers.
pub struct PpPdFlow<H, S, WD>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent>,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent>,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>,
{
    requests: SharedRequests,
    prefill_pool: PpStagePoolController<H, S>,
    decode_pool: SimpleDpPoolController<WD>,
    cluster: SharedGpuCluster,
    /// Per-tick sinks, drained each tick.
    completed: Vec<RequestId>,
    handed_off: Vec<PipelineHandoff>,
    decode_events: Vec<PdDecodeEvent>,
    writeback_acks: Vec<WritebackAck>,
    /// The router in front of the pipelines (`placement: cache-aware`).
    router: Option<CacheAwareRouter>,
    /// With node-local hand-offs: per pipeline replica, which decode workers
    /// share its head's NVLink domain.
    node_decodes: Option<Vec<Vec<bool>>>,
}

impl<H, S, WD> PpPdFlow<H, S, WD>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent> + PipelineSendGroup,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent> + PipelineSendGroup,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>,
{
    /// Build the shared cluster on `network`, then the prefill pipelines
    /// (their GPUs first) and the decode pool. `build_head(id, cluster)`
    /// builds a pipeline's stage 0 and `build_follower(id, stage, cluster)`
    /// its stage `stage >= 1`, as for [`PpFlow`](super::pp::PpFlow). The
    /// heads built joined `shared_pool`, if any, in replica order.
    #[allow(clippy::too_many_arguments)]
    pub fn new<F>(
        requests: SharedRequests,
        prefill_cfg: &PpStagePoolConfig,
        mut build_head: impl FnMut(WorkerId, &SharedGpuCluster) -> H,
        mut build_follower: impl FnMut(WorkerId, u16, &SharedGpuCluster) -> S,
        decode_cfg: &SimpleDpPoolConfig,
        decode_factory: &F,
        network: impl Into<ClusterNetwork>,
        shared_pool: Option<SharedDramPool>,
    ) -> Self
    where
        F: WorkerFactory<WD>,
    {
        let cluster: SharedGpuCluster =
            std::rc::Rc::new(std::cell::RefCell::new(GpuCluster::new(network)));
        let prefill_pool = PpStagePoolController::new(
            prefill_cfg,
            |id| build_head(id, &cluster),
            |id, stage| build_follower(id, stage, &cluster),
        );
        let prefill_pool = match shared_pool {
            Some(pool) => prefill_pool.with_shared_pool(pool, std::rc::Rc::clone(&cluster)),
            None => prefill_pool,
        };
        let decode_pool = SimpleDpPoolController::new(decode_cfg, decode_factory, &cluster);
        Self {
            requests,
            prefill_pool,
            decode_pool,
            cluster,
            completed: Vec::new(),
            handed_off: Vec::new(),
            decode_events: Vec::new(),
            writeback_acks: Vec::new(),
            router: None,
            node_decodes: None,
        }
    }

    /// Put a [`CacheAwareRouter`] in front of the pipelines: it, not the
    /// heads' own rule, places every arrival.
    pub fn with_router(mut self, config: CacheAwareConfig) -> Self {
        self.router = Some(CacheAwareRouter::new(
            self.prefill_pool.num_replicas(),
            config,
        ));
        self
    }

    /// Hand each request off only to a decode worker in its head's NVLink
    /// domain. Every head's domain must hold at least one decode worker whose
    /// GPUs all sit in it.
    pub fn with_node_handoff(mut self) -> anyhow::Result<Self> {
        let cluster = self.cluster.borrow();
        let decodes = self.decode_pool.num_workers();
        let mut decode_domain: Vec<Option<u16>> = vec![None; decodes];
        let mut spans = vec![false; decodes];
        for gpu in &cluster.gpus {
            if gpu.pool != PD_DECODE_POOL.0 {
                continue;
            }
            let worker = usize::from(gpu.worker_id);
            match decode_domain[worker] {
                None => decode_domain[worker] = Some(gpu.nvl_domain),
                Some(domain) if domain != gpu.nvl_domain => spans[worker] = true,
                Some(_) => {}
            }
        }
        anyhow::ensure!(
            !spans.iter().any(|&s| s),
            "network.handoff_scope: node needs every decode worker inside one NVLink domain"
        );
        let mut node_decodes = Vec::with_capacity(self.prefill_pool.num_replicas());
        for replica in 0..self.prefill_pool.num_replicas() {
            let domain = cluster.group_domain(self.prefill_pool.head_send_group(replica));
            let allowed: Vec<bool> = decode_domain
                .iter()
                .map(|&d| d.is_some() && d == domain)
                .collect();
            anyhow::ensure!(
                allowed.iter().any(|&a| a),
                "network.handoff_scope: node: prefill pipeline {replica}'s node (NVLink domain \
                 {domain:?}) holds no decode worker"
            );
            node_decodes.push(allowed);
        }
        drop(cluster);
        self.node_decodes = Some(node_decodes);
        Ok(self)
    }
}

impl<H, S, WD> Flow for PpPdFlow<H, S, WD>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent>,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent>,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>,
{
    fn on_arrival(&mut self, req: Request) {
        let id = req.core.id;
        let prompt_tokens = u64::from(req.definition.prompt_tokens);
        let session = req.definition.session;
        self.requests.borrow_mut().insert(req);
        match self.router.as_mut() {
            Some(router) => {
                let replica = router.route(id, prompt_tokens, session);
                self.prefill_pool
                    .admit_to(replica, id, prompt_tokens, session);
            }
            None => self.prefill_pool.admit(id, prompt_tokens, session),
        }
    }

    fn tick(&mut self, now: Time) -> Vec<OrchAction> {
        // Producer first (L6 INV-11): a request handed off this tick reaches
        // the decode pool in the same tick.
        self.prefill_pool
            .tick_collect(now, &mut self.completed, &mut self.handed_off);
        for handoff in self.handed_off.drain(..) {
            let head = handoff.head;
            let msg = PdDecodeMsg::Handoff {
                req: handoff.req,
                source: handoff.source,
                tokens: handoff.kv_tokens,
                prefill_worker: head,
            };
            match &self.node_decodes {
                Some(node_decodes) => {
                    let allowed = &node_decodes[self.prefill_pool.replica_of(head)];
                    self.decode_pool.admit_msg_among(msg, allowed);
                }
                None => self.decode_pool.admit_msg(msg),
            }
        }
        // Write-backs the heads took in: the decodes holding them free them
        // in this tick.
        self.prefill_pool
            .take_writeback_acks(&mut self.writeback_acks);
        for ack in self.writeback_acks.drain(..) {
            self.decode_pool.route_msg_to(
                ack.decode_worker,
                PdDecodeMsg::WritebackLanded {
                    req: ack.req,
                    at: ack.at,
                },
            );
        }
        if let Some(router) = self.router.as_mut() {
            for &req in &self.completed {
                router.complete(req);
            }
        }
        let mut actions: Vec<OrchAction> = self
            .completed
            .drain(..)
            .map(|req| OrchAction::Complete { req })
            .collect();

        self.decode_pool.tick_collect(now, &mut self.decode_events);
        for event in self.decode_events.drain(..) {
            match event {
                PdDecodeEvent::RequestComplete { req, .. } => {
                    if let Some(router) = self.router.as_mut() {
                        router.complete(req);
                    }
                    actions.push(OrchAction::Complete { req });
                }
                // The hand-off named its pipeline's head, which holds the
                // context on every stage.
                PdDecodeEvent::PullComplete {
                    req,
                    prefill_worker,
                    ..
                } => self.prefill_pool.release_kv(prefill_worker, req, now),
                PdDecodeEvent::WritebackReady {
                    worker,
                    req,
                    prefill_worker,
                    kv_tokens,
                    source_gid,
                    at,
                } => self.prefill_pool.write_back(
                    prefill_worker,
                    req,
                    kv_tokens,
                    source_gid,
                    worker,
                    at,
                ),
            }
        }
        actions
    }

    fn cluster(&self) -> &SharedGpuCluster {
        &self.cluster
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use crate::arch::kv_layout::{KvCacheLayout, KvCachePart, PipelineKvShares};
    use crate::common::{
        AcceptanceProfile, DecodingStrategy, PdStage, PoolId, RequestStore, SessionInput,
    };
    use crate::orchestrator::{DpPlacementPolicy, UnifiedWorkerFactory};
    use crate::test_helpers::{text_request, FakeModel, FakeSpeculativeModel};
    use crate::worker::config::PdRelease;
    use crate::worker::kv::{SharedTierPool, TierSpec, TierWrites};
    use crate::worker::workers::iter::build_pd_speculative_decode_worker;
    use crate::worker::{
        build_pipeline_head_worker, build_pipeline_stage_worker, CostSource,
        PdSpeculativeDecodeWorker, PipelineHead, PipelineLayout, PipelineStage, WorkerConfig,
    };

    use super::super::pp::PpPlacement;

    type Flow2 = PpPdFlow<
        PipelineHead<FakeModel>,
        PipelineStage<FakeModel>,
        PdSpeculativeDecodeWorker<FakeSpeculativeModel>,
    >;

    const OUTPUT: u32 = 9;

    /// One two-stage prefill pipeline (1 ms per stage, 1 B/token per stage)
    /// and one speculative decode worker of two ranks drafting 3 tokens.
    fn build_flow(release: PdRelease) -> (Flow2, SharedRequests) {
        build_flow_with(release, false, 1)
    }

    /// [`build_flow`] with `replicas` pipelines, and the decode writing each
    /// finished session round back to its prefill when `writeback`.
    fn build_flow_with(
        release: PdRelease,
        writeback: bool,
        replicas: u16,
    ) -> (Flow2, SharedRequests) {
        build_flow_pooled(release, writeback, replicas, None)
    }

    /// The heads' shared DRAM pool in [`build_flow_pooled`]: how it is
    /// written, and whether the decode writes each round into it.
    #[derive(Clone, Copy)]
    struct TestPool {
        writes: TierWrites,
        pool_writeback: bool,
    }

    /// [`build_flow_with`] with the heads sharing a DRAM pool of 1000-token
    /// segments (1 B per token per GPU, read at 1 GB/s), when `pool`.
    fn build_flow_pooled(
        release: PdRelease,
        writeback: bool,
        replicas: u16,
        pool: Option<TestPool>,
    ) -> (Flow2, SharedRequests) {
        build_flow_on(
            release,
            writeback,
            replicas,
            pool,
            1,
            CostSource::analytic(100.0).into(),
        )
    }

    /// [`build_flow_pooled`] with `decode_workers` decode workers on `network`.
    fn build_flow_on(
        release: PdRelease,
        writeback: bool,
        replicas: u16,
        pool: Option<TestPool>,
        decode_workers: u16,
        network: ClusterNetwork,
    ) -> (Flow2, SharedRequests) {
        let shared_pool = pool.map(|_| SharedTierPool::shared());
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let model = Arc::new(FakeModel::for_ms(1.0));
        let stage_layout = KvCacheLayout::new().with_part(KvCachePart::per_token("kv", 1, crate::arch::kv_layout::KvPrecision::FP8_E4M3));
        let shares = PipelineKvShares::without_copies(vec![stage_layout.clone(); 2]);
        let layout = PipelineLayout {
            depth: 2,
            activation_bytes_per_token: 0,
            tier_bytes: crate::worker::kv::TierBytes {
                per_token: 1,
                state: 0,
            },
        };
        let prefill_config = WorkerConfig {
            max_batch_tokens: Some(64),
            attn_kv_bytes: 1_000,
            pd_handoff: Some(release),
            pd_writeback: writeback,
            pd_writeback_pool: pool.is_some_and(|pool| pool.pool_writeback),
            shared_dram_pool: shared_pool.clone(),
            prefix_tiers: pool
                .map(|pool| TierSpec {
                    name: crate::worker::kv::DRAM_TIER,
                    capacity_gb: 1e-6,
                    read_gb_per_s: 1.0,
                    writes: pool.writes,
                })
                .into_iter()
                .collect(),
            ..WorkerConfig::default()
        };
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
                pd_writeback: writeback,
                ..WorkerConfig::default()
            },
            None,
            "test-gpu".to_string(),
            "decode",
            build_pd_speculative_decode_worker::<FakeSpeculativeModel>,
        );
        let flow = PpPdFlow::new(
            Rc::clone(&store),
            &PpStagePoolConfig {
                replicas,
                depth: 2,
                placement: PpPlacement::LeastQueued,
            },
            |id, cluster| {
                build_pipeline_head_worker(
                    id,
                    "prefill",
                    Arc::clone(&model),
                    layout,
                    &stage_layout,
                    &shares,
                    Rc::clone(&store),
                    prefill_config.clone(),
                    None,
                    PoolId(0),
                    "test-gpu",
                    Rc::clone(cluster),
                )
            },
            |id, _stage, cluster| {
                build_pipeline_stage_worker(
                    id,
                    "prefill",
                    Arc::clone(&model),
                    Rc::clone(&store),
                    prefill_config.clone(),
                    None,
                    PoolId(0),
                    "test-gpu",
                    Rc::clone(cluster),
                )
            },
            &SimpleDpPoolConfig {
                pool: PoolId(1),
                num_workers: decode_workers,
                placement: DpPlacementPolicy::RoundRobin,
                sticky_sessions: false,
            },
            &decode_factory,
            network,
            shared_pool,
        );
        (flow, store)
    }

    /// Round `round` of session 7: a `prompt`-token input after `declared`
    /// tokens of context, decoded speculatively.
    fn round(id: u32, prompt: u32, declared: u32, at: Time) -> Request {
        let mut request = text_request(RequestId(id), prompt, OUTPUT, at);
        request.definition.session = SessionInput::Session {
            session_id: 7,
            session_start_time: Time::ZERO,
            declared_prefix_tokens: declared,
            prefix_source: None,
        };
        request.definition.decoding = DecodingStrategy::Speculative {
            accept_rate: AcceptanceProfile::Uniform(1.0),
        };
        request
    }

    /// Run session 7's two rounds; the second arrives once the first is done.
    fn run_session(release: PdRelease) -> SharedRequests {
        run_session_on(build_flow(release))
    }

    fn run_session_on(built: (Flow2, SharedRequests)) -> SharedRequests {
        run_session_after(built, 0.0)
    }

    /// [`run_session_on`] with round 1 arriving `think_ms` after round 0
    /// completes.
    fn run_session_after(
        (mut flow, store): (Flow2, SharedRequests),
        think_ms: f64,
    ) -> SharedRequests {
        flow.on_arrival(round(0, 32, 0, Time::ZERO));
        let mut completed = Vec::new();
        let mut second_sent = false;
        let mut first_done = None;
        for step in 0..2_000u64 {
            let now = Time::from_ms(step as f64 * 0.1);
            if first_done.is_none() && completed.contains(&RequestId(0)) {
                first_done = Some(now);
            }
            if !second_sent && first_done.is_some_and(|done| now >= done + Time::from_ms(think_ms))
            {
                // The second round's context is the first's prompt and outputs.
                flow.on_arrival(round(1, 8, 32 + OUTPUT, now));
                second_sent = true;
            }
            for OrchAction::Complete { req } in flow.tick(now) {
                completed.push(req);
            }
        }
        assert_eq!(completed, vec![RequestId(0), RequestId(1)]);
        store
    }

    #[test]
    fn a_session_prefills_on_the_pipeline_decodes_speculatively_and_hits_its_prompt() {
        let store = run_session(PdRelease::Retain);
        let s = store.borrow();
        for id in 0..2 {
            let r = &s[RequestId(id)];
            assert!(r.lifecycle.completed);
            assert_eq!(r.progress.output_tokens_emitted, OUTPUT);
            let spec = r
                .telemetry
                .speculative
                .as_ref()
                .expect("decoded speculatively");
            // The pipeline emitted the first token; the decode the rest, at up
            // to 4 per step.
            assert_eq!(spec.prefill_chunks, 0, "no prefill ran on the decode pool");
            assert_eq!(spec.emitted_tokens, u64::from(OUTPUT - 1));
            assert_eq!(spec.decode_rounds, u64::from((OUTPUT - 1).div_ceil(4)));
        }
        // The client saw each round's first token when the decode took it over
        // (KV landed, decode entered), not when the pipeline produced it.
        for id in 0..2 {
            let r = &s[RequestId(id)];
            let entered = |stage: PdStage| {
                r.lifecycle
                    .stage_log
                    .iter()
                    .find(|event| event.code == stage as u16)
                    .map(|event| event.time)
                    .expect("stage logged")
            };
            let takeover = entered(PdStage::Decode);
            assert!(entered(PdStage::PrefillDoneAwaitPull) < takeover);
            assert_eq!(r.telemetry.first_output_time, Some(takeover));
        }
        // The pipeline kept round 0's prompt: round 1 reads it from the cache
        // and prefills only the outputs decoded elsewhere and its own input.
        assert_eq!(s[RequestId(1)].telemetry.prefix_cache_hit_tokens, Some(32));
        assert_eq!(
            s[RequestId(1)].progress.prefill_tokens_processed,
            OUTPUT + 8,
            "computed: round 0's outputs and round 1's input"
        );
    }

    #[test]
    fn a_dropped_context_leaves_the_next_round_nothing_to_hit() {
        let store = run_session(PdRelease::Drop);
        let s = store.borrow();
        assert!(s[RequestId(1)].lifecycle.completed);
        assert_eq!(
            s[RequestId(1)]
                .telemetry
                .prefix_cache_hit_tokens
                .unwrap_or(0),
            0
        );
    }

    #[test]
    fn a_written_back_round_lets_the_next_round_hit_its_prompt_and_outputs() {
        // Round 1 arrives 2 ms after round 0, once the write-back has landed.
        let store = run_session_after(build_flow_with(PdRelease::Retain, true, 1), 2.0);
        let s = store.borrow();
        // Round 0's prompt and every output but the last came back from the
        // decode: round 1 computes only that last output and its own input.
        assert_eq!(
            s[RequestId(1)].telemetry.prefix_cache_hit_tokens,
            Some(32 + OUTPUT - 1)
        );
        assert_eq!(s[RequestId(1)].progress.prefill_tokens_processed, 1 + 8);
        assert_eq!(s[RequestId(1)].progress.output_tokens_emitted, OUTPUT);
    }

    #[test]
    fn a_dropped_prompt_is_still_replaced_by_the_written_back_round() {
        // `pd_release: drop` frees the prompt at the pull; the write-back
        // still returns the whole round.
        let store = run_session_after(build_flow_with(PdRelease::Drop, true, 1), 2.0);
        assert_eq!(
            store.borrow()[RequestId(1)]
                .telemetry
                .prefix_cache_hit_tokens,
            Some(32 + OUTPUT - 1)
        );
    }

    #[test]
    fn a_sessions_next_round_returns_to_the_pipeline_it_wrote_back_to() {
        let (mut flow, store) = build_flow_with(PdRelease::Retain, true, 2);
        // A standalone request takes pipeline 0, so session 7's round 0 goes
        // to pipeline 1 (least queued). By round 1 both are idle; only the
        // pipeline holding the write-back can give it the whole round.
        let mut standalone = round(0, 32, 0, Time::ZERO);
        standalone.definition.session = SessionInput::Standalone;
        flow.on_arrival(standalone);
        flow.on_arrival(round(1, 32, 0, Time::ZERO));
        let mut completed = Vec::new();
        let mut second_sent = false;
        let mut first_done = None;
        for step in 0..2_000u64 {
            let now = Time::from_ms(step as f64 * 0.1);
            if first_done.is_none() && completed.contains(&RequestId(1)) {
                first_done = Some(now);
            }
            // 2 ms after round 0, once its write-back has landed.
            if !second_sent && first_done.is_some_and(|done| now >= done + Time::from_ms(2.0)) {
                flow.on_arrival(round(2, 8, 32 + OUTPUT, now));
                second_sent = true;
            }
            for OrchAction::Complete { req } in flow.tick(now) {
                completed.push(req);
            }
        }
        completed.sort();
        assert_eq!(completed, vec![RequestId(0), RequestId(1), RequestId(2)]);
        assert_eq!(
            store.borrow()[RequestId(2)]
                .telemetry
                .prefix_cache_hit_tokens,
            Some(32 + OUTPUT - 1),
            "round 1 ran on the pipeline holding round 0's write-back"
        );
    }

    /// Session 7's round 0 on pipeline 1 (a standalone request takes
    /// pipeline 0 first), then round 1 2 ms after it completes; returns the
    /// replica round 1 was placed on.
    fn run_session_on_two(flow: &mut Flow2, declared: u32) -> usize {
        let mut standalone = round(0, 32, 0, Time::ZERO);
        standalone.definition.session = SessionInput::Standalone;
        flow.on_arrival(standalone);
        flow.on_arrival(round(1, 32, 0, Time::ZERO));
        let mut completed = Vec::new();
        let mut second_sent = false;
        let mut first_done = None;
        for step in 0..2_000u64 {
            let now = Time::from_ms(step as f64 * 0.1);
            if first_done.is_none() && completed.contains(&RequestId(1)) {
                first_done = Some(now);
                assert_eq!(flow.prefill_pool.session_replica(7), Some(1));
            }
            if !second_sent && first_done.is_some_and(|done| now >= done + Time::from_ms(2.0)) {
                flow.on_arrival(round(2, 8, declared, now));
                second_sent = true;
            }
            for OrchAction::Complete { req } in flow.tick(now) {
                completed.push(req);
            }
        }
        completed.sort();
        assert_eq!(completed, vec![RequestId(0), RequestId(1), RequestId(2)]);
        flow.prefill_pool
            .session_replica(7)
            .expect("session 7 was placed")
    }

    #[test]
    fn a_round_written_into_the_shared_pool_is_hit_on_the_other_pipeline() {
        let pool = TestPool {
            writes: TierWrites::EvictionsExclusive,
            pool_writeback: true,
        };
        let (mut flow, store) = build_flow_pooled(PdRelease::Retain, true, 2, Some(pool));
        // The landing superseded pipeline 1's retained prompt: no head holds
        // the session in HBM, the pool does, and both heads are on its node,
        // so least queued (tied) picks pipeline 0.
        let replica = run_session_on_two(&mut flow, 32 + OUTPUT);
        assert_eq!(replica, 0, "round 1 went to the other pipeline");
        let s = store.borrow();
        assert_eq!(
            s[RequestId(2)].telemetry.prefix_cache_hit_tokens,
            Some(32 + OUTPUT - 1),
            "pipeline 0 read round 0's prompt and outputs from the pool"
        );
        assert_eq!(s[RequestId(2)].progress.prefill_tokens_processed, 1 + 8);
    }

    #[test]
    fn the_router_prefers_a_heads_hbm_hit_over_a_pool_hit() {
        // Write-through: pipeline 1 retains round 0's prompt in HBM and the
        // pool holds a copy, which both heads would hit.
        let pool = TestPool {
            writes: TierWrites::EveryContext,
            pool_writeback: false,
        };
        let (mut flow, store) = build_flow_pooled(PdRelease::Retain, false, 2, Some(pool));
        let replica = run_session_on_two(&mut flow, 32);
        assert_eq!(replica, 1, "the head retaining the prompt in HBM");
        assert_eq!(
            store.borrow()[RequestId(2)]
                .telemetry
                .prefix_cache_hit_tokens,
            Some(32)
        );
    }

    #[test]
    fn without_a_pool_the_session_keeps_its_pipeline() {
        // The control: private tiers, no write-back; round 0's prompt is in
        // pipeline 1's HBM, and round 1 goes there.
        let (mut flow, _store) = build_flow_pooled(PdRelease::Drop, false, 2, None);
        assert_eq!(run_session_on_two(&mut flow, 32), 1);
    }

    #[test]
    fn the_cluster_holds_the_stages_first_then_the_decode_ranks() {
        let (flow, _store) = build_flow(PdRelease::Retain);
        // Two one-GPU stages, then the decode worker's two ranks.
        assert_eq!(flow.cluster().borrow().num_gpus(), 4);
    }
    /// Two pipelines and two decode workers, pipeline `i` and decode `i` on
    /// node `i`, on a cluster with NO inter-node curve: any byte crossing
    /// nodes panics. Pipeline GPUs 0-3 (two 2-stage pipelines), then the two
    /// 2-rank decode workers' GPUs 4-7.
    fn two_node_flow() -> (Flow2, SharedRequests) {
        let network = ClusterNetwork::within_domain(CostSource::analytic(100.0)).with_placement(
            crate::worker::NvlPlacement::Explicit(vec![0, 0, 1, 1, 0, 0, 1, 1]),
        );
        build_flow_on(PdRelease::Retain, true, 2, None, 2, network)
    }

    /// Standalone requests 0..n, each arriving once the previous completed:
    /// every one is placed on the (idle) pipeline 0, while round-robin decode
    /// placement alternates between the two decode workers.
    fn run_one_by_one(flow: &mut Flow2, n: u32) {
        let mut completed = 0;
        let mut sent = 0;
        for step in 0..20_000u64 {
            let now = Time::from_ms(step as f64 * 0.1);
            if sent < n && completed == sent as usize {
                let mut request = round(sent, 32, 0, now);
                request.definition.session = SessionInput::Standalone;
                flow.on_arrival(request);
                sent += 1;
            }
            completed += flow.tick(now).len();
        }
        assert_eq!(completed, n as usize);
    }

    #[test]
    fn node_handoff_keeps_every_transfer_inside_its_node() {
        // Pipeline 0 hands both requests to the decode on its node; each pull
        // and write-back stays there (a crossing would panic on the
        // inter-less cluster).
        let (flow, _store) = two_node_flow();
        let mut flow = flow.with_node_handoff().expect("each node holds a decode");
        run_one_by_one(&mut flow, 2);
    }

    #[test]
    #[should_panic(expected = "inter-domain transfer")]
    fn without_node_handoff_a_pull_crosses_nodes() {
        // The control: round-robin decode placement sends pipeline 0's second
        // hand-off to the decode on node 1.
        let (mut flow, _store) = two_node_flow();
        run_one_by_one(&mut flow, 2);
    }

    #[test]
    fn the_router_places_sessions_and_balances_load() {
        // A cache-aware router in front of two pipelines: two standalone
        // requests go to the least-loaded pipeline in turn, and all complete.
        let (flow, _store) = two_node_flow();
        let mut flow = flow
            .with_router(CacheAwareConfig::default())
            .with_node_handoff()
            .expect("each node holds a decode");
        let mut a = round(0, 32, 0, Time::ZERO);
        a.definition.session = SessionInput::Standalone;
        let mut b = round(1, 32, 0, Time::ZERO);
        b.definition.session = SessionInput::Standalone;
        flow.on_arrival(a);
        flow.on_arrival(b);
        let router = flow.router.as_ref().expect("a router");
        assert_eq!(router.instance_of(RequestId(0)), Some(0));
        assert_eq!(router.instance_of(RequestId(1)), Some(1));
        let mut completed = 0;
        for step in 0..4_000u64 {
            completed += flow.tick(Time::from_ms(step as f64 * 0.1)).len();
        }
        assert_eq!(completed, 2);
        let router = flow.router.as_ref().expect("a router");
        assert_eq!(router.instance_of(RequestId(0)), None, "completion unloads");
    }
}
