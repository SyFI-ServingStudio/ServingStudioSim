//! `pp` — pipeline-parallel deployment. One `stage` pool whose workers are the
//! stages of `replicas` independent pipelines. Worker `r * depth + s` is stage
//! `s` of replica `r`; stage 0 is a [`PipelineHeadWorker`]-style head that owns
//! admission and KV, and stages `1..depth` are followers that only pull and
//! compute.
//!
//! L6a (`PpStagePoolController`) places arrivals on heads (least-queued,
//! round-robin or least-work-ahead; a session's later rounds follow its first
//! to the replica holding its context), hands each finished microbatch to the next stage of its own
//! replica, and turns the last stage's `StageDone` into `MicrobatchExit` for the
//! head. L6b (`PpFlow`) is the object L7 calls.
//!
//! A stage hand-off costs no simulator tick: `tick` repeats the pool sweep at the
//! same `now` until no worker emits an event, so a microbatch that finishes on
//! one stage is already pulling on the next. Followers settle before heads tick,
//! so a head forms only after every exit up to `now` has reached it. Every routed message makes its
//! receiver due immediately, even one with a later compute wakeup: a head that
//! is computing must still complete an exited microbatch now, so L7 sees the
//! request finish at the right tick.
//!
//! Activation pulls use the shared [`GpuCluster`] with the NVLink `p2p_intra`
//! curve, since a replica's stages share one NVLink domain.
//!
//! As the prefill pool of a PD deployment ([`super::pp_pd::PpPdFlow`]) a head
//! hands a request off at its first token (`PrefillDone`). The controller
//! pairs each stage's slice of the context with that stage's send group (read
//! once per stage at construction, [`PipelineSendGroup`]) and passes the
//! [`PipelineHandoff`] up; [`PpStagePoolController::release_kv`] routes the
//! decode side's acknowledgement back to the head. A `pp` deployment's heads
//! complete every request and hand nothing off. With a PD write-back
//! ([`PpStagePoolController::write_back`]) a decode's finished round goes back
//! to the head that prefilled it, with every stage's send group as the
//! stage's receive group, and each landing the head acknowledges
//! (`WritebackLanded`) is collected for the flow to route back to the decode
//! ([`PpStagePoolController::take_writeback_acks`]). A session's next round
//! follows to that head: it retains the most of the session's prefix, and
//! failing that the session keeps its replica.
//!
//! [`PipelineHeadWorker`]: crate::worker::workers::pipeline::PipelineHeadWorker

use crate::common::{
    IdMap, PoolId, Request, RequestId, SessionInput, SharedRequests, Time, WorkerId,
};
use crate::worker::config::PdEarlyHandoff;
use crate::worker::{
    ClusterNetwork, DecodeWriteback, GpuCluster, IterWorker, KvSource, PipelineHeadEvent,
    PipelineHeadMsg, PipelineSendGroup, PipelineStageEvent, PipelineStageMsg, SharedGpuCluster,
};

use std::collections::HashMap;
use std::rc::Rc;

use super::super::{Flow, OrchAction};
use super::simple_dp::session_affine_worker;

/// The single pool of a `pp` deployment.
pub const PP_STAGE_POOL: PoolId = PoolId(0);

/// Same sentinel as `simple_dp`: a quiescent worker.
const NO_WAKEUP_TIME: Time = Time::from_ns(u64::MAX);

/// Config for the `stage` pool.
pub struct PpStagePoolConfig {
    pub replicas: u16,
    /// Stages per replica.
    pub depth: u16,
    pub placement: PpPlacement,
}

/// How arrivals are spread over a `pp` deployment's pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpPlacement {
    /// Fewest queued, then active, requests at the head.
    LeastQueued,
    RoundRobin,
    /// Least outstanding prompt work counted up to the new request's size, the
    /// work that would run ahead of it under shortest-remaining-first.
    LeastWorkAhead,
}

struct PpReplica<H, S> {
    head: H,
    head_wakeup: Time,
    /// Stage `s` (1-based) is `followers[s - 1]`.
    followers: Vec<S>,
    follower_wakeups: Vec<Time>,
    /// Each stage's send group, stage 0 first.
    send_groups: Rc<[u16]>,
    /// Each stage's rank send groups, stage 0 first.
    rank_send_groups: Vec<Rc<[u16]>>,
}

impl<H, S> PpReplica<H, S> {
    /// Each stage's slice of a context rank `partition` holds, with the group
    /// it is sent from.
    fn slices(&self, partition: u16, stage_bytes: &[u64]) -> Rc<[(u16, u64)]> {
        assert_eq!(
            stage_bytes.len(),
            self.rank_send_groups.len(),
            "a hand-off has one slice per stage"
        );
        self.rank_send_groups
            .iter()
            .map(|groups| groups[usize::from(partition)])
            .zip(stage_bytes.iter().copied())
            .collect()
    }
}

/// A request a PD prefill pipeline handed off: its context, held on the
/// pipeline's stages until the decode side pulls it, and where each stage's
/// slice of it is sent from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineHandoff {
    /// The head holding the context, which the pull acknowledgement returns to.
    pub head: WorkerId,
    pub req: RequestId,
    pub kv_tokens: u64,
    pub source: KvSource,
}

/// An early hand-off (`pd_early_handoff`) for the decode pool: the head that
/// will hand `req` off, the whole context, what the pipeline holds of it now
/// (`ready`, each stage's slice on its send group; `None`: a reservation
/// alone), and whether the reservation trigger came (`reservable`).
#[derive(Clone, Debug)]
pub struct EarlyPipelineHandoff {
    pub head: WorkerId,
    pub req: RequestId,
    pub kv_tokens: u64,
    pub ready: Option<KvSource>,
    pub reservable: bool,
}

/// A PD prefill head took a decode's write-back in (or found it could never
/// fit): the decode worker holding the context may free it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WritebackAck {
    pub decode_worker: WorkerId,
    pub req: RequestId,
    pub at: Time,
}

// ── L6a: the stage pool ──────────────────────────────────────────────────────

pub struct PpStagePoolController<H, S>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent>,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent>,
{
    depth: u16,
    replicas: Vec<PpReplica<H, S>>,
    placement: PpPlacement,
    rr_next: usize,
    /// Each admitted request's replica and prompt tokens, until it completes.
    assigned: IdMap<RequestId, (usize, u64)>,
    /// Each session's replica: a session's later rounds follow its first, to
    /// the pipeline holding its context.
    session_replica: IdMap<u32, usize>,
    head_events: Vec<PipelineHeadEvent>,
    stage_events: Vec<PipelineStageEvent>,
    /// PD write-back acknowledgements since the flow last took them.
    writeback_acks: Vec<WritebackAck>,
    /// `pd_early_handoff`; `None`: off.
    early_trigger: Option<PdEarlyHandoff>,
    /// With `after-stage:S`: reservations waiting for their microbatch to
    /// finish stage `S`, by (replica, microbatch id).
    early_pending: HashMap<(usize, u64), Vec<EarlyPipelineHandoff>>,
    /// Early hand-offs since the flow last took them.
    early_out: Vec<EarlyPipelineHandoff>,
}

impl<H, S> PpStagePoolController<H, S>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent> + PipelineSendGroup,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent> + PipelineSendGroup,
{
    /// Build each replica's stages in order, so a replica's GPUs are contiguous.
    /// `build_head(id)` builds stage 0; `build_follower(id, stage)` builds
    /// stage `stage >= 1`.
    pub fn new(
        cfg: &PpStagePoolConfig,
        mut build_head: impl FnMut(WorkerId) -> H,
        mut build_follower: impl FnMut(WorkerId, u16) -> S,
    ) -> Self {
        assert!(cfg.replicas > 0, "pp needs at least one replica");
        assert!(cfg.depth > 0, "pp needs at least one stage");
        let replicas = (0..cfg.replicas)
            .map(|replica| {
                let base = replica * cfg.depth;
                let head = build_head(WorkerId(base));
                let followers: Vec<S> = (1..cfg.depth)
                    .map(|stage| build_follower(WorkerId(base + stage), stage))
                    .collect();
                let send_groups = std::iter::once(head.send_group())
                    .chain(followers.iter().map(PipelineSendGroup::send_group))
                    .collect();
                let rank_send_groups = std::iter::once(head.rank_send_groups())
                    .chain(followers.iter().map(PipelineSendGroup::rank_send_groups))
                    .collect();
                PpReplica {
                    head,
                    head_wakeup: NO_WAKEUP_TIME,
                    follower_wakeups: vec![NO_WAKEUP_TIME; followers.len()],
                    followers,
                    send_groups,
                    rank_send_groups,
                }
            })
            .collect();
        Self {
            depth: cfg.depth,
            replicas,
            placement: cfg.placement,
            rr_next: 0,
            assigned: IdMap::default(),
            session_replica: IdMap::default(),
            head_events: Vec::new(),
            stage_events: Vec::new(),
            writeback_acks: Vec::new(),
            early_trigger: None,
            early_pending: HashMap::new(),
            early_out: Vec::new(),
        }
    }

    /// Hand requests off early (`pd_early_handoff`) at `trigger`.
    pub fn with_early_trigger(mut self, trigger: PdEarlyHandoff) -> Self {
        if let PdEarlyHandoff::AfterStage(stage) = trigger {
            assert!(
                stage + 1 < self.depth,
                "pd_early_handoff: after-stage:{stage} must precede the last stage (depth {})",
                self.depth
            );
        }
        self.early_trigger = Some(trigger);
        self
    }
}

impl<H, S> PpStagePoolController<H, S>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent>,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent>,
{
    /// Place `request`, whose prompt has `prompt_tokens` tokens to prefill:
    /// on the replica whose head retains the most of the session's prefix,
    /// else where the session's earlier rounds went, else by the placement
    /// policy.
    pub fn admit(&mut self, request: RequestId, prompt_tokens: u64, session_input: SessionInput) {
        let replica = self.choose_replica(prompt_tokens, session_input);
        if let Some(session) = session_input.session_id() {
            self.session_replica.insert(session, replica);
        }
        self.assigned.insert(request, (replica, prompt_tokens));
        self.route_to_head(replica, PipelineHeadMsg::Request(request));
    }

    /// The replica for a prompt of `prompt_tokens` tokens of `session_input`
    /// (see [`Self::admit`]).
    fn choose_replica(&mut self, prompt_tokens: u64, session_input: SessionInput) -> usize {
        let session = session_input.session_id();
        let retained = self
            .replicas
            .iter()
            .map(|pipeline| pipeline.head.retained_prefix_tokens(session_input));
        session_affine_worker(retained)
            // A session's first request with a cross-stream prefix follows
            // its source session.
            .or_else(|| {
                [session, session_input.prefix_source()]
                    .into_iter()
                    .flatten()
                    .find_map(|session| self.session_replica.get(&session).copied())
            })
            .unwrap_or_else(|| self.place(prompt_tokens))
    }

    fn place(&mut self, prompt_tokens: u64) -> usize {
        match self.placement {
            PpPlacement::LeastQueued => self.least_queued_replica(),
            PpPlacement::RoundRobin => {
                let replica = self.rr_next;
                self.rr_next = (self.rr_next + 1) % self.replicas.len();
                replica
            }
            PpPlacement::LeastWorkAhead => {
                let mut ahead = vec![0_u64; self.replicas.len()];
                for &(replica, tokens) in self.assigned.values() {
                    ahead[replica] += tokens.min(prompt_tokens);
                }
                ahead
                    .iter()
                    .enumerate()
                    .min_by_key(|&(replica, &tokens)| (tokens, replica))
                    .map(|(replica, _)| replica)
                    .expect("pp has at least one replica")
            }
        }
    }

    fn least_queued_replica(&self) -> usize {
        self.replicas
            .iter()
            .enumerate()
            .min_by_key(|(replica, pipeline)| {
                let status = pipeline.head.status();
                (status.queued_requests, status.active_requests, *replica)
            })
            .map(|(replica, _)| replica)
            .expect("pp has at least one replica")
    }

    /// Sweep due workers and route their hand-offs until none emits an event.
    /// Completed requests are appended to `completed`, and requests a PD
    /// prefill head handed off to `handed_off`.
    ///
    /// Followers run to their own fixpoint before any head ticks, so every
    /// microbatch that has left its last stage by `now` reaches its head before
    /// the head forms the next one: a returning decode joins that formation,
    /// and the exit's KV release is sampled before it.
    pub fn tick_collect(
        &mut self,
        now: Time,
        completed: &mut Vec<RequestId>,
        handed_off: &mut Vec<PipelineHandoff>,
    ) {
        loop {
            self.settle_followers(now);
            let mut head_events = std::mem::take(&mut self.head_events);
            for pipeline in &mut self.replicas {
                if pipeline.head_wakeup <= now {
                    pipeline.head_wakeup = pipeline
                        .head
                        .tick(now, &mut head_events)
                        .unwrap_or(NO_WAKEUP_TIME);
                }
            }
            let quiescent = head_events.is_empty();
            for event in head_events.drain(..) {
                self.on_head_event(event, completed, handed_off);
            }
            self.head_events = head_events;
            if quiescent {
                break;
            }
        }
    }

    /// Tick due followers and route their hand-offs until none emits an event.
    fn settle_followers(&mut self, now: Time) {
        loop {
            let mut stage_events = std::mem::take(&mut self.stage_events);
            for pipeline in &mut self.replicas {
                for (wakeup, follower) in pipeline
                    .follower_wakeups
                    .iter_mut()
                    .zip(pipeline.followers.iter_mut())
                {
                    if *wakeup <= now {
                        *wakeup = follower
                            .tick(now, &mut stage_events)
                            .unwrap_or(NO_WAKEUP_TIME);
                    }
                }
            }
            let quiescent = stage_events.is_empty();
            for event in stage_events.drain(..) {
                self.on_stage_event(event);
            }
            self.stage_events = stage_events;
            if quiescent {
                break;
            }
        }
    }

    fn on_head_event(
        &mut self,
        event: PipelineHeadEvent,
        completed: &mut Vec<RequestId>,
        handed_off: &mut Vec<PipelineHandoff>,
    ) {
        match event {
            PipelineHeadEvent::RequestComplete { req, .. } => {
                self.assigned
                    .remove(&req)
                    .expect("a completed request was admitted");
                completed.push(req);
            }
            // The prompt is done here: its work no longer counts ahead of
            // later arrivals.
            PipelineHeadEvent::PrefillDone {
                worker,
                req,
                partition,
                kv_tokens,
                stage_bytes,
            } => {
                self.assigned
                    .remove(&req)
                    .expect("a handed-off request was admitted");
                let (replica, _) = self.locate(worker);
                let slices = self.replicas[replica].slices(partition, &stage_bytes);
                handed_off.push(PipelineHandoff {
                    head: worker,
                    req,
                    kv_tokens,
                    source: KvSource::Slices(slices),
                });
            }
            PipelineHeadEvent::WritebackLanded {
                req,
                decode_worker,
                at,
                ..
            } => self.writeback_acks.push(WritebackAck {
                decode_worker,
                req,
                at,
            }),
            PipelineHeadEvent::EarlyHandoff {
                worker,
                microbatch,
                req,
                partition,
                kv_tokens,
                ready_stage_bytes,
                ..
            } => {
                let trigger = self
                    .early_trigger
                    .expect("only a pipeline with pd_early_handoff reports last chunks");
                let (replica, _) = self.locate(worker);
                let ready = self.replicas[replica].slices(partition, &ready_stage_bytes);
                // What the pipeline holds goes out at formation; the
                // reservation with it, or when the microbatch finishes the
                // trigger's stage (an arrival trigger came before).
                self.early_out.push(EarlyPipelineHandoff {
                    head: worker,
                    req,
                    kv_tokens,
                    ready: Some(KvSource::Slices(ready)),
                    reservable: trigger == PdEarlyHandoff::Formation,
                });
                if let PdEarlyHandoff::AfterStage(_) = trigger {
                    self.early_pending
                        .entry((replica, microbatch))
                        .or_default()
                        .push(EarlyPipelineHandoff {
                            head: worker,
                            req,
                            kv_tokens,
                            ready: None,
                            reservable: true,
                        });
                }
            }
            PipelineHeadEvent::MicrobatchLaunched { worker, microbatch } => {
                let (replica, stage) = self.locate(worker);
                debug_assert_eq!(stage, 0);
                self.release_early(replica, 0, microbatch.id);
                if self.depth == 1 {
                    self.route_to_head(
                        replica,
                        PipelineHeadMsg::MicrobatchExit {
                            microbatch: microbatch.id,
                            at: microbatch.ready_at,
                        },
                    );
                } else {
                    self.route_to_follower(replica, 1, PipelineStageMsg::Microbatch(microbatch));
                }
            }
        }
    }

    fn on_stage_event(&mut self, event: PipelineStageEvent) {
        let PipelineStageEvent::StageDone { worker, microbatch } = event;
        let (replica, stage) = self.locate(worker);
        self.release_early(replica, stage, microbatch.id);
        if stage + 1 == self.depth {
            self.route_to_head(
                replica,
                PipelineHeadMsg::MicrobatchExit {
                    microbatch: microbatch.id,
                    at: microbatch.ready_at,
                },
            );
        } else {
            self.route_to_follower(replica, stage + 1, PipelineStageMsg::Microbatch(microbatch));
        }
    }

    /// Microbatch `microbatch` of `replica` finished `stage`: release the
    /// reservations waiting for it there (`after-stage:S`).
    fn release_early(&mut self, replica: usize, stage: u16, microbatch: u64) {
        if self.early_trigger != Some(PdEarlyHandoff::AfterStage(stage)) {
            return;
        }
        if let Some(handoffs) = self.early_pending.remove(&(replica, microbatch)) {
            self.early_out.extend(handoffs);
        }
    }

    /// `pd_early_handoff`, if on.
    pub fn early_trigger(&self) -> Option<PdEarlyHandoff> {
        self.early_trigger
    }

    /// The head of the pipeline `req` was admitted to, until it leaves.
    pub fn head_of(&self, req: RequestId) -> Option<WorkerId> {
        self.assigned
            .get(&req)
            .map(|&(replica, _)| WorkerId(replica as u16 * self.depth))
    }

    /// Move the early hand-offs since the last call into `out`.
    pub fn take_early_handoffs(&mut self, out: &mut Vec<EarlyPipelineHandoff>) {
        out.append(&mut self.early_out);
    }

    /// The decode side pulled `req`'s context at `at`: let `head` release it.
    pub fn release_kv(&mut self, head: WorkerId, req: RequestId, at: Time) {
        let (replica, stage) = self.locate(head);
        debug_assert_eq!(stage, 0, "only a head holds a handed-off context");
        self.route_to_head(replica, PipelineHeadMsg::ReleaseKv { req, at });
    }

    /// A decode finished `req`, which `head` prefilled, at `at` and holds its
    /// `kv_tokens` of context on its rank's group `source_gid`: send it back
    /// to the head's stages, each into its own send group.
    pub fn write_back(
        &mut self,
        head: WorkerId,
        req: RequestId,
        kv_tokens: u64,
        source_gid: u16,
        decode_worker: WorkerId,
        at: Time,
    ) {
        let (replica, stage) = self.locate(head);
        debug_assert_eq!(
            stage, 0,
            "a write-back returns to the head that prefilled it"
        );
        let stage_groups = Rc::clone(&self.replicas[replica].send_groups);
        self.route_to_head(
            replica,
            PipelineHeadMsg::Writeback(DecodeWriteback {
                req,
                kv_tokens,
                source_gid,
                stage_groups,
                decode_worker,
                at,
            }),
        );
    }

    /// Move the write-back acknowledgements since the last call into `acks`.
    pub fn take_writeback_acks(&mut self, acks: &mut Vec<WritebackAck>) {
        acks.append(&mut self.writeback_acks);
    }

    /// `(replica, stage)` of a worker id.
    fn locate(&self, worker: WorkerId) -> (usize, u16) {
        (usize::from(worker.0 / self.depth), worker.0 % self.depth)
    }

    fn route_to_head(&mut self, replica: usize, msg: PipelineHeadMsg) {
        let pipeline = &mut self.replicas[replica];
        pipeline.head.enqueue(msg);
        pipeline.head_wakeup = Time::ZERO;
    }

    fn route_to_follower(&mut self, replica: usize, stage: u16, msg: PipelineStageMsg) {
        let pipeline = &mut self.replicas[replica];
        let index = usize::from(stage) - 1;
        pipeline.followers[index].enqueue(msg);
        pipeline.follower_wakeups[index] = Time::ZERO;
    }
}

// ── L6b: deployment flow ─────────────────────────────────────────────────────

pub struct PpFlow<H, S>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent>,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent>,
{
    requests: SharedRequests,
    stage_pool: PpStagePoolController<H, S>,
    cluster: SharedGpuCluster,
    completed: Vec<RequestId>,
    /// Always empty: a `pp` deployment's heads complete every request.
    handed_off: Vec<PipelineHandoff>,
}

impl<H, S> PpFlow<H, S>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent> + PipelineSendGroup,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent> + PipelineSendGroup,
{
    /// Build the shared cluster with the activation-transfer `cost`, then the
    /// stage pool. The builders receive the cluster so each worker allocates its
    /// own GPU and communication group in it. `cost` is a bare `CostSource`
    /// (every pair alike) or a fabric-aware `ClusterNetwork`.
    pub fn new(
        requests: SharedRequests,
        cfg: &PpStagePoolConfig,
        cost: impl Into<ClusterNetwork>,
        mut build_head: impl FnMut(WorkerId, &SharedGpuCluster) -> H,
        mut build_follower: impl FnMut(WorkerId, u16, &SharedGpuCluster) -> S,
    ) -> Self {
        let cluster: SharedGpuCluster =
            std::rc::Rc::new(std::cell::RefCell::new(GpuCluster::new(cost)));
        let stage_pool = PpStagePoolController::new(
            cfg,
            |id| build_head(id, &cluster),
            |id, stage| build_follower(id, stage, &cluster),
        );
        Self {
            requests,
            stage_pool,
            cluster,
            completed: Vec::new(),
            handed_off: Vec::new(),
        }
    }
}

impl<H, S> Flow for PpFlow<H, S>
where
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent>,
    S: IterWorker<Msg = PipelineStageMsg, Event = PipelineStageEvent>,
{
    fn on_arrival(&mut self, req: Request) {
        let id = req.core.id;
        let prompt_tokens = u64::from(req.definition.prompt_tokens);
        let session = req.definition.session;
        self.requests.borrow_mut().insert(req);
        self.stage_pool.admit(id, prompt_tokens, session);
    }

    fn tick(&mut self, now: Time) -> Vec<OrchAction> {
        self.stage_pool
            .tick_collect(now, &mut self.completed, &mut self.handed_off);
        assert!(
            self.handed_off.is_empty(),
            "a pp deployment's pipeline heads complete their requests; only a pd \
             deployment's prefill pipeline hands them off"
        );
        self.completed
            .drain(..)
            .map(|req| OrchAction::Complete { req })
            .collect()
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
    use crate::common::{RequestStore, SessionInput};
    use crate::test_helpers::{text_request, FakeModel};
    use crate::worker::{
        build_pipeline_head_worker, build_pipeline_stage_worker, CostSource, PipelineHead,
        PipelineLayout, PipelineStage, WorkerConfig,
    };

    const STAGE_MS: f64 = 1.0;

    fn build_flow(
        replicas: u16,
        depth: u16,
        max_batch_tokens: u32,
    ) -> (
        PpFlow<PipelineHead<FakeModel>, PipelineStage<FakeModel>>,
        SharedRequests,
    ) {
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let model = Arc::new(FakeModel::for_ms(STAGE_MS));
        let config = WorkerConfig {
            max_batch_tokens: Some(max_batch_tokens),
            ..WorkerConfig::default()
        };
        let layout = PipelineLayout {
            depth,
            activation_bytes_per_token: 0,
            tier_bytes: crate::worker::kv::TierBytes::default(),
        };
        let kv_cache_layout = crate::contract::kv_layout::KvCacheLayout::new().with_part(
            crate::contract::kv_layout::KvCachePart::per_token(
                "kv",
                1,
                crate::contract::kv_layout::KvPrecision::FP8_E4M3,
            ),
        );
        let flow = PpFlow::new(
            Rc::clone(&store),
            &PpStagePoolConfig {
                replicas,
                depth,
                placement: PpPlacement::LeastQueued,
            },
            CostSource::analytic(100.0),
            |id, cluster| {
                build_pipeline_head_worker(
                    id,
                    "stage",
                    Arc::clone(&model),
                    layout,
                    &kv_cache_layout,
                    &crate::contract::kv_layout::PipelineKvShares::without_copies(vec![
                        kv_cache_layout.clone(),
                    ]),
                    Rc::clone(&store),
                    config.clone(),
                    None,
                    PP_STAGE_POOL,
                    "test-gpu",
                    Rc::clone(cluster),
                    None,
                )
            },
            |id, _stage, cluster| {
                build_pipeline_stage_worker(
                    id,
                    "stage",
                    Arc::clone(&model),
                    Rc::clone(&store),
                    config.clone(),
                    None,
                    PP_STAGE_POOL,
                    "test-gpu",
                    Rc::clone(cluster),
                )
            },
        );
        (flow, store)
    }

    fn run(
        flow: &mut PpFlow<PipelineHead<FakeModel>, PipelineStage<FakeModel>>,
        steps: u64,
        step_ms: f64,
    ) -> Vec<(RequestId, Time)> {
        let mut completed = Vec::new();
        for step in 0..steps {
            let now = Time::from_ms(step as f64 * step_ms);
            for OrchAction::Complete { req } in flow.tick(now) {
                completed.push((req, now));
            }
        }
        completed
    }

    #[test]
    fn single_request_ttft_is_the_sum_of_stage_times() {
        let (mut flow, store) = build_flow(1, 4, 64);
        flow.on_arrival(text_request(RequestId(0), 16, 1, Time::ZERO));
        // 0.1 ms ticks, like the L7 driver. Hand-offs cost no tick, so the
        // request finishes at exactly 4 stage times and L7 sees it on that tick.
        let completed = run(&mut flow, 100, 0.1);
        assert_eq!(completed, vec![(RequestId(0), Time::from_ms(4.0))]);
        let first_output = store.borrow()[RequestId(0)].telemetry.first_output_time;
        assert_eq!(first_output, Some(Time::from_ms(4.0 * STAGE_MS)));
    }

    #[test]
    fn an_exit_on_the_formation_tick_joins_that_microbatch() {
        // A's prefill leaves stage 1 at 2 ms, the tick B arrives on. The head
        // must see that exit before it forms, so A's decode rides with B's
        // prefill in the microbatch starting at 2 ms instead of waiting for
        // stage 0 to finish it at 3 ms.
        let (mut flow, _store) = build_flow(1, 2, 64);
        flow.on_arrival(text_request(RequestId(0), 4, 2, Time::ZERO));
        let mut completed = Vec::new();
        for step in 0..10 {
            let now = Time::from_ms(step as f64);
            if step == 2 {
                flow.on_arrival(text_request(RequestId(1), 4, 1, now));
            }
            for OrchAction::Complete { req } in flow.tick(now) {
                completed.push((req, now));
            }
        }
        assert_eq!(
            completed,
            vec![
                (RequestId(0), Time::from_ms(4.0)),
                (RequestId(1), Time::from_ms(4.0)),
            ]
        );
    }

    #[test]
    fn a_long_prompt_fills_the_pipeline_one_chunk_per_stage() {
        // 64 tokens at 16 per microbatch: four chunks, one per stage time.
        let (mut flow, store) = build_flow(1, 4, 16);
        flow.on_arrival(text_request(RequestId(0), 64, 1, Time::ZERO));
        let completed = run(&mut flow, 100, 0.1);
        // Chunk k leaves stage 0 at k+1 ms and the pipeline at k+4 ms.
        assert_eq!(completed, vec![(RequestId(0), Time::from_ms(7.0))]);
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            64
        );
    }

    #[test]
    fn saturated_throughput_is_one_microbatch_per_stage_time() {
        let (mut flow, _store) = build_flow(1, 4, 16);
        for id in 0..8 {
            flow.on_arrival(text_request(RequestId(id), 16, 1, Time::ZERO));
        }
        let completed = run(&mut flow, 200, 0.1);
        let times: Vec<Time> = completed.into_iter().map(|(_, at)| at).collect();
        let expected: Vec<Time> = (4..12).map(|ms| Time::from_ms(ms as f64)).collect();
        assert_eq!(times, expected);
    }

    #[test]
    fn least_work_ahead_counts_long_prompts_only_up_to_the_new_ones_size() {
        let (mut flow, _store) = build_flow(2, 2, 64);
        flow.stage_pool.placement = PpPlacement::LeastWorkAhead;
        flow.on_arrival(text_request(RequestId(0), 10_000, 1, Time::ZERO));
        flow.on_arrival(text_request(RequestId(1), 300, 1, Time::ZERO));
        flow.on_arrival(text_request(RequestId(2), 100, 1, Time::ZERO));
        flow.on_arrival(text_request(RequestId(3), 5_000, 1, Time::ZERO));
        // Ahead of the 100-token prompt: 100 on replica 0 (the long one counts
        // up to 100), 100 on replica 1. Ahead of the 5000-token one: 5000 vs 400.
        let replica = |id| flow.stage_pool.assigned[&RequestId(id)].0;
        assert_eq!(
            [replica(0), replica(1), replica(2), replica(3)],
            [0, 1, 0, 1]
        );
    }

    #[test]
    fn a_sessions_later_rounds_follow_its_first_replica() {
        let (mut flow, _store) = build_flow(2, 2, 64);
        flow.stage_pool.placement = PpPlacement::RoundRobin;
        let round = |id, session_id| {
            let mut request = text_request(RequestId(id), 16, 1, Time::ZERO);
            request.definition.session = SessionInput::Session {
                session_id,
                session_start_time: Time::ZERO,
                declared_prefix_tokens: 0,
                prefix_source: None,
            };
            request
        };
        flow.on_arrival(round(0, 7));
        flow.on_arrival(round(1, 8));
        flow.on_arrival(round(2, 8));
        flow.on_arrival(round(3, 7));
        flow.on_arrival(text_request(RequestId(4), 16, 1, Time::ZERO));
        let replica = |id| flow.stage_pool.assigned[&RequestId(id)].0;
        // Round-robin advances only for a first round or a standalone request.
        assert_eq!(
            [replica(0), replica(1), replica(2), replica(3), replica(4)],
            [0, 1, 1, 0, 0]
        );
    }

    #[test]
    fn replicas_are_independent_pipelines_with_contiguous_gpus() {
        let (mut flow, _store) = build_flow(2, 2, 16);
        {
            let cluster = flow.cluster().borrow();
            let owners: Vec<u16> = cluster.gpus.iter().map(|gpu| gpu.worker_id).collect();
            assert_eq!(owners, vec![0, 1, 2, 3]);
        }
        flow.on_arrival(text_request(RequestId(0), 16, 1, Time::ZERO));
        flow.on_arrival(text_request(RequestId(1), 16, 1, Time::ZERO));
        let completed = run(&mut flow, 50, 0.1);
        // Least-queued placement sends one to each replica; both finish at 2 ms.
        assert_eq!(
            completed,
            vec![
                (RequestId(0), Time::from_ms(2.0)),
                (RequestId(1), Time::from_ms(2.0)),
            ]
        );
    }

    fn session(session_id: u32, declared_prefix_tokens: u32) -> SessionInput {
        SessionInput::Session {
            session_id,
            session_start_time: Time::ZERO,
            declared_prefix_tokens,
            prefix_source: None,
        }
    }

    #[test]
    fn a_session_turn_returns_to_the_replica_retaining_its_prefix() {
        let (mut flow, _store) = build_flow(2, 2, 64);
        let mut first = text_request(RequestId(0), 16, 1, Time::ZERO);
        first.definition.session = session(7, 0);
        flow.on_arrival(first);
        run(&mut flow, 50, 0.1);
        // Replica 0 now gets a queued request, so load alone would pick replica 1.
        flow.on_arrival(text_request(RequestId(1), 16, 1, Time::from_ms(5.0)));
        let pool = &mut flow.stage_pool;
        let retained: Vec<u32> = pool
            .replicas
            .iter()
            .map(|r| r.head.retained_prefix_tokens(session(7, 16)))
            .collect();
        assert!(retained[0] > 0 && retained[1] == 0, "{retained:?}");
        assert_eq!(pool.choose_replica(16, SessionInput::Standalone), 1);
        // The second turn must still go back to replica 0.
        assert_eq!(pool.choose_replica(16, session(7, 16)), 0);
        // A session with nothing retained (cold, or evicted everywhere) falls
        // back to least-queued.
        assert_eq!(pool.choose_replica(16, session(9, 16)), 1);
    }

    #[test]
    fn session_affinity_picks_the_most_retained_worker_or_none() {
        assert_eq!(session_affine_worker([0, 0]), None);
        assert_eq!(session_affine_worker([0, 5, 5]), Some(1));
        assert_eq!(session_affine_worker([3, 8, 2]), Some(1));
    }
}
