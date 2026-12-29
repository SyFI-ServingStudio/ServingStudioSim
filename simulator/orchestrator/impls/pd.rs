//! `pd`: a [`PpStagePoolController`] pool of prefill pipelines and a
//! [`SimpleDpPoolController`] pool of decode workers (speculating or not) on
//! one shared [`GpuCluster`]. A prefill whose model is not split into stages is
//! a pipeline of one.
//!
//! A pipeline head prefills a request's prompt, emits its first token, and
//! hands the request off with its context held on every stage
//! (`PipelineHeadEvent::PrefillDone`). The stage pool turns that into a
//! [`PipelineHandoff`] whose source is each stage's slice of the context and
//! the stage's send group (`KvSource::Slices`); this flow forwards it to a
//! placement-chosen decode worker as `PdDecodeMsg::Handoff`. The decode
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
//! With `pd_early_handoff` the decode reserves a request's context before
//! its prefill ends: at its arrival, at the formation of the microbatch
//! carrying its last chunk, or when that microbatch finishes stage `S`. The
//! head reports the last chunk at formation (`PipelineHeadEvent::
//! EarlyHandoff`, with what each stage holds: all but that chunk); this flow
//! sends `PdDecodeMsg::EarlyHandoff`s to one decode worker, chosen at the
//! reservation (or at arrival, `pd_decode_select: arrival`), and the final
//! `Handoff` follows to it. The rank pulls what the pipeline holds once both
//! the reservation and the formation came, and the rest at the prefill's end
//! (`handoffs.rs`).
//!
//! Stage-to-stage activations and the KV pulls share the cluster, so one
//! `ClusterNetwork` prices both: NVLink inside a domain, the inter fabric
//! across domains.

use std::collections::HashMap;

use common::{PoolId, Request, RequestId, SharedRequests, Time, WorkerId};
use crate::worker::config::{PdDecodeSelect, PdEarlyHandoff};
use crate::worker::{
    ClusterNetwork, GpuCluster, IterWorker, KvSource, PdDecodeEvent, PdDecodeMsg,
    PipelineHeadEvent, PipelineHeadMsg, PipelineSendGroup, PipelineStageEvent, PipelineStageMsg,
    SharedGpuCluster,
};

use super::super::{Flow, OrchAction, WorkerFactory};
use super::pp::{
    EarlyPipelineHandoff, PipelineHandoff, PpStagePoolConfig, PpStagePoolController, WritebackAck,
};
use super::simple_dp::{SimpleDpPoolConfig, SimpleDpPoolController};

pub const PD_PREFILL_POOL: PoolId = PoolId(0);
pub const PD_DECODE_POOL: PoolId = PoolId(1);

/// Prefill pipelines (`H` heads, `S` later stages) feeding a decode pool of
/// `WD` workers.
pub struct PdFlow<H, S, WD>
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
    /// `pd_early_handoff`: the early hand-offs taken this tick, the decode
    /// worker each request went to (its later hand-offs follow), and what
    /// the pipeline holds of a request whose worker is not chosen yet.
    early: Vec<EarlyPipelineHandoff>,
    early_route: HashMap<RequestId, WorkerId>,
    held_source: HashMap<RequestId, KvSource>,
    /// `pd_decode_select: arrival`: choose the decode worker at the
    /// request's arrival on the prefill pool.
    select_at_arrival: bool,
}

impl<H, S, WD> PdFlow<H, S, WD>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent> + PipelineSendGroup,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent> + PipelineSendGroup,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>,
{
    /// Build the shared cluster on `network`, then the prefill pipelines
    /// (their GPUs first) and the decode pool. `build_head(id, cluster)`
    /// builds a pipeline's stage 0 and `build_follower(id, stage, cluster)`
    /// its stage `stage >= 1`, as for [`PpFlow`](super::pp::PpFlow).
    pub fn new<F>(
        requests: SharedRequests,
        prefill_cfg: &PpStagePoolConfig,
        mut build_head: impl FnMut(WorkerId, &SharedGpuCluster) -> H,
        mut build_follower: impl FnMut(WorkerId, u16, &SharedGpuCluster) -> S,
        decode_cfg: &SimpleDpPoolConfig,
        decode_factory: &F,
        network: impl Into<ClusterNetwork>,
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
            early: Vec::new(),
            early_route: HashMap::new(),
            held_source: HashMap::new(),
            select_at_arrival: false,
        }
    }

    /// Reserve each request's context on a decode rank before its prefill
    /// ends (`pd_early_handoff`), the decode worker chosen at the reservation
    /// or, with `pd_decode_select: arrival`, at the request's arrival.
    pub fn with_early_handoff(mut self, trigger: PdEarlyHandoff, select: PdDecodeSelect) -> Self {
        self.prefill_pool = self.prefill_pool.with_early_trigger(trigger);
        self.select_at_arrival = select == PdDecodeSelect::Arrival;
        self
    }
}

impl<H, S, WD> Flow for PdFlow<H, S, WD>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent>,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent>,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent>,
{
    fn on_arrival(&mut self, req: Request) {
        let id = req.core.id;
        let prompt_tokens = u64::from(req.definition.prompt_tokens);
        let session = req.definition.session;
        // A request with one output token completes on the prefill; the
        // context handed off is its session's prefix and its prompt.
        let handed_off = req.definition.target_output_tokens > 1;
        let context_tokens = prompt_tokens + u64::from(session.declared_prefix_tokens());
        self.requests.borrow_mut().insert(req);
        self.prefill_pool.admit(id, prompt_tokens, session);
        // `pd_early_handoff: arrival` reserves now; `pd_decode_select:
        // arrival` chooses the decode worker now.
        let reserve_now = self.prefill_pool.early_trigger() == Some(PdEarlyHandoff::Arrival);
        if handed_off && (reserve_now || self.select_at_arrival) {
            let head = self
                .prefill_pool
                .head_of(id)
                .expect("an arrival is admitted to a pipeline");
            let worker = self.decode_pool.admit_msg(PdDecodeMsg::EarlyHandoff {
                req: id,
                source: None,
                tokens: context_tokens,
                prefill_worker: head,
                reservable: reserve_now,
            });
            self.early_route.insert(id, worker);
        }
    }

    fn tick(&mut self, now: Time) -> Vec<OrchAction> {
        // Producer first (L6 INV-11): a request handed off this tick reaches
        // the decode pool in the same tick.
        self.prefill_pool
            .tick_collect(now, &mut self.completed, &mut self.handed_off);
        self.prefill_pool.take_early_handoffs(&mut self.early);
        for early in std::mem::take(&mut self.early) {
            let route = self.early_route.get(&early.req).copied();
            if route.is_none() && !early.reservable {
                // Held until the reservation chooses the decode worker.
                if let Some(ready) = early.ready {
                    self.held_source.insert(early.req, ready);
                }
                continue;
            }
            let msg = PdDecodeMsg::EarlyHandoff {
                req: early.req,
                source: early.ready.or_else(|| self.held_source.remove(&early.req)),
                tokens: early.kv_tokens,
                prefill_worker: early.head,
                reservable: early.reservable,
            };
            match route {
                Some(worker) => self.decode_pool.route_msg_to(worker, msg),
                None => {
                    let worker = self.decode_pool.admit_msg(msg);
                    self.early_route.insert(early.req, worker);
                }
            }
        }
        for handoff in self.handed_off.drain(..) {
            self.held_source.remove(&handoff.req);
            let msg = PdDecodeMsg::Handoff {
                req: handoff.req,
                source: handoff.source,
                tokens: handoff.kv_tokens,
                prefill_worker: handoff.head,
            };
            match self.early_route.remove(&handoff.req) {
                Some(worker) => self.decode_pool.route_msg_to(worker, msg),
                None => {
                    self.decode_pool.admit_msg(msg);
                }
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
        let mut actions: Vec<OrchAction> = self
            .completed
            .drain(..)
            .map(|req| OrchAction::Complete { req })
            .collect();

        self.decode_pool.tick_collect(now, &mut self.decode_events);
        for event in self.decode_events.drain(..) {
            match event {
                PdDecodeEvent::RequestComplete { req, .. } => {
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
    use common::{AcceptanceProfile, DecodingStrategy, PdStage, RequestStore, SessionInput};
    use contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, PipelineKvShares};
    use crate::orchestrator::{DpPlacementPolicy, UnifiedWorkerFactory};
    use crate::test_helpers::{text_request, FakeModel, FakeSpeculativeModel};
    use crate::worker::config::{PdDecodeSelect, PdEarlyHandoff, PdRelease};
    use crate::worker::workers::iter::build_pd_speculative_decode_worker;
    use crate::worker::{
        build_pipeline_head_worker, build_pipeline_stage_worker, CostSource,
        PdSpeculativeDecodeWorker, PipelineHeadWorker, PipelineLayout, PipelineStageWorker,
        WorkerConfig,
    };

    use super::super::pp::PpPlacement;

    type Flow2 = PdFlow<
        PipelineHeadWorker<FakeModel>,
        PipelineStageWorker<FakeModel>,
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
        build_flow_on(
            release,
            writeback,
            replicas,
            CostSource::analytic(100.0),
            None,
            1,
        )
    }

    /// [`build_flow_with`] on `network`, handing off `early`, each prefill
    /// stage of `prefill_ranks` attention-DP ranks of one GPU.
    fn build_flow_on(
        release: PdRelease,
        writeback: bool,
        replicas: u16,
        network: CostSource,
        early: Option<(PdEarlyHandoff, PdDecodeSelect)>,
        prefill_ranks: u16,
    ) -> (Flow2, SharedRequests) {
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let model = Arc::new(FakeModel::with_dp_groups(1.0, prefill_ranks));
        let stage_layout =
            KvCacheLayout::new().with_part(KvCachePart::per_token("kv", 1, KvPrecision::FP8_E4M3));
        let shares = PipelineKvShares::without_copies(vec![stage_layout.clone(); 2]);
        let layout = PipelineLayout {
            depth: 2,
            activation_bytes_per_token: 0,
            tier_bytes: crate::worker::kv::TierBytes {
                per_token: 1_000,
                state: 0,
            },
        };
        // A write-back lands in the head's DRAM tier: HBM's victim tier.
        let prefix_tiers = if writeback {
            vec![crate::worker::kv::TierSpec {
                name: crate::worker::kv::DRAM_TIER,
                capacity_gb: 1.0,
                read_gb_per_s: 100.0,
                writes: crate::worker::kv::TierWrites::EvictionsExclusive,
                policy: crate::worker::PrefixCachePolicy::Lru,
            }]
        } else {
            Vec::new()
        };
        let prefill_config = WorkerConfig {
            max_batch_tokens: Some(64),
            attn_kv_bytes: 1_000,
            pd_handoff: Some(release),
            pd_writeback: writeback,
            pd_early_handoff: early.is_some(),
            prefix_tiers,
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
        let mut flow = PdFlow::new(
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
                    None,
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
                num_workers: 1,
                placement: DpPlacementPolicy::RoundRobin,
                sticky_sessions: false,
            },
            &decode_factory,
            network,
        );
        if let Some((trigger, select)) = early {
            flow = flow.with_early_handoff(trigger, select);
        }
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

    /// One 256-token prompt (four 64-token chunks) on a slow fabric (100 B
    /// per ms: each stage's 256-byte slice takes 2.56 ms), handed off early
    /// as `early`; returns (prefill end, decode takeover) in ms.
    fn early_run(early: Option<(PdEarlyHandoff, PdDecodeSelect)>) -> (f64, f64) {
        let (mut flow, store) = build_flow_on(
            PdRelease::Drop,
            false,
            1,
            CostSource::analytic(1e-4),
            early,
            1,
        );
        let mut request = round(0, 256, 0, Time::ZERO);
        request.definition.session = SessionInput::Standalone;
        flow.on_arrival(request);
        let mut completed = Vec::new();
        for step in 0..1_000u64 {
            for OrchAction::Complete { req } in flow.tick(Time::from_ms(step as f64 * 0.1)) {
                completed.push(req);
            }
        }
        assert_eq!(completed, vec![RequestId(0)], "{early:?}");
        let s = store.borrow();
        let r = &s[RequestId(0)];
        assert_eq!(r.progress.output_tokens_emitted, OUTPUT, "{early:?}");
        let at = |stage: PdStage| {
            r.lifecycle
                .stage_log
                .iter()
                .find(|event| event.code == stage as u16)
                .map(|event| event.time.as_ms())
                .expect("stage logged")
        };
        let takeover = at(PdStage::Decode);
        assert_eq!(
            r.telemetry.first_output_time.map(Time::as_ms),
            Some(takeover)
        );
        (at(PdStage::PrefillDoneAwaitPull), takeover)
    }

    #[test]
    fn an_early_hand_off_pulls_all_but_the_last_chunk_before_the_prefill_ends() {
        let (end, takeover) = early_run(None);
        // At the prefill's end the whole context: two 2.56 ms slices into one
        // receive group.
        assert!(takeover - end >= 5.0, "{end} {takeover}");
        for select in [PdDecodeSelect::Reserve, PdDecodeSelect::Arrival] {
            for trigger in [
                PdEarlyHandoff::Arrival,
                PdEarlyHandoff::Formation,
                PdEarlyHandoff::AfterStage(0),
            ] {
                let (early_end, early_takeover) = early_run(Some((trigger, select)));
                // The activations are empty here, so the early pull does not
                // delay the prefill.
                assert_eq!(early_end, end, "{trigger:?} {select:?}");
                // The receive link is the bottleneck, so the decode takes over
                // sooner by the early pull's head start: the last chunk's 1 ms
                // on each of the two stages, or on the second alone.
                let head_start = match trigger {
                    PdEarlyHandoff::AfterStage(0) => 1.0,
                    _ => 2.0,
                };
                let sooner = takeover - early_takeover;
                assert!(
                    (sooner - head_start).abs() < 0.05,
                    "{trigger:?} {select:?}: {early_takeover} against {takeover}"
                );
            }
        }
    }

    #[test]
    fn the_cluster_holds_the_stages_first_then_the_decode_ranks() {
        let (flow, _store) = build_flow(PdRelease::Retain);
        // Two one-GPU stages, then the decode worker's two ranks.
        assert_eq!(flow.cluster().borrow().num_gpus(), 4);
    }

    /// A DP stage's rank holds its requests' KV alone, so each stage's slice
    /// leaves from that rank's GPU, not over the whole stage's links.
    #[test]
    fn a_context_leaves_from_the_rank_that_holds_it() {
        let cost = CostSource::analytic(100.0);
        let (mut flow, _store) = build_flow_on(PdRelease::Drop, false, 1, cost, None, 2);
        for id in 0..2 {
            let mut request = round(id, 16, 0, Time::ZERO);
            request.definition.session = SessionInput::Standalone;
            flow.on_arrival(request);
        }
        let mut handed_off = Vec::new();
        for step in 0..100u64 {
            let now = Time::from_ms(step as f64 * 0.1);
            flow.prefill_pool
                .tick_collect(now, &mut flow.completed, &mut handed_off);
        }
        let cluster = flow.cluster.borrow();
        let groups: Vec<_> = cluster.comm_groups().collect();
        // Stage s is GPUs [2s, 2s + 2).
        let mut senders: Vec<Vec<(u16, u16)>> = handed_off
            .iter()
            .map(|handoff| {
                let KvSource::Slices(slices) = &handoff.source else {
                    panic!("a pipeline hands off one slice per stage");
                };
                let block = |&(gid, _): &(u16, u64)| {
                    let (_, base, count, ..) = groups[usize::from(gid)];
                    (base, count)
                };
                slices.iter().map(block).collect()
            })
            .collect();
        senders.sort_unstable();
        assert_eq!(senders, [[(0, 1), (2, 1)], [(1, 1), (3, 1)]]);
    }

    /// A model not split into stages prefills as a pipeline of one, and a model
    /// that does not speculate decodes one token per step; over a slow link the
    /// client sees the first token only when the decode takes over.
    #[test]
    fn a_whole_model_prefills_and_a_plain_worker_decodes() {
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let model = Arc::new(FakeModel::for_ms(1.0));
        let kv =
            KvCacheLayout::new().with_part(KvCachePart::per_token("kv", 1, KvPrecision::FP8_E4M3));
        let shares = PipelineKvShares::without_copies(vec![kv.clone()]);
        let prefill_config = WorkerConfig {
            max_batch_tokens: Some(8),
            attn_kv_bytes: 1_000,
            pd_handoff: Some(PdRelease::Drop),
            ..WorkerConfig::default()
        };
        let decode_factory = UnifiedWorkerFactory::new(
            Arc::clone(&model),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(64),
                log_stage_transitions: true,
                ..WorkerConfig::default()
            },
            None,
            "test-gpu".to_string(),
            "decode",
            crate::worker::build_pd_decode_worker::<FakeModel>,
        );
        let mut flow = PdFlow::new(
            Rc::clone(&store),
            &PpStagePoolConfig {
                replicas: 1,
                depth: 1,
                placement: PpPlacement::LeastQueued,
            },
            |id, cluster| {
                build_pipeline_head_worker(
                    id,
                    "prefill",
                    Arc::clone(&model),
                    PipelineLayout {
                        depth: 1,
                        activation_bytes_per_token: 0,
                        tier_bytes: crate::worker::kv::TierBytes {
                            per_token: 1,
                            state: 0,
                        },
                    },
                    &kv,
                    &shares,
                    Rc::clone(&store),
                    prefill_config.clone(),
                    None,
                    PD_PREFILL_POOL,
                    "test-gpu",
                    Rc::clone(cluster),
                    None,
                )
            },
            |_, _, _| -> PipelineStageWorker<FakeModel> { unreachable!("one stage") },
            &SimpleDpPoolConfig {
                pool: PD_DECODE_POOL,
                num_workers: 1,
                placement: DpPlacementPolicy::RoundRobin,
                sticky_sessions: false,
            },
            &decode_factory,
            // 1 B per us: a 16-token context takes 16 us or more, longer
            // than the tick below.
            CostSource::analytic(1e-6),
        );
        assert_eq!(flow.cluster().borrow().num_gpus(), 2);
        // Request 0 needs two chunks; request 1 ends at its first token.
        flow.on_arrival(text_request(RequestId(0), 16, 3, Time::ZERO));
        flow.on_arrival(text_request(RequestId(1), 4, 1, Time::ZERO));
        let mut completed = Vec::new();
        for step in 0..50_000u64 {
            for OrchAction::Complete { req } in flow.tick(Time::from_us(step * 10)) {
                completed.push(req);
            }
        }
        completed.sort();
        assert_eq!(completed, [RequestId(0), RequestId(1)]);
        let s = store.borrow();
        let request = &s[RequestId(0)];
        assert_eq!(request.progress.prefill_tokens_processed, 16);
        assert_eq!(request.progress.output_tokens_emitted, 3);
        let takeover = request
            .lifecycle
            .stage_log
            .iter()
            .find(|event| event.code == PdStage::Decode as u16)
            .expect("the decode takes over")
            .time;
        assert!(
            takeover > Time::from_ms(2.0),
            "after both chunks and the pull"
        );
        assert_eq!(request.telemetry.first_output_time, Some(takeover));
        assert!(request.telemetry.last_output_time.unwrap() >= takeover + Time::from_ms(2.0));
    }
}
