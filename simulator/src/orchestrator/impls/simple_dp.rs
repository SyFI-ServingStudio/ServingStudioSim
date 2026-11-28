//! `simple_dp` — a reusable DP pool controller plus the single-pool unified flow.
//! L6a (`SimpleDpPoolController`) + L6b (`SimpleDpFlow`) live in one file because
//! the deployment is tiny, but stay two structs (L6 design.md §「simple DP」).

use std::collections::HashMap;

use crate::common::{PoolId, Request, RequestId, SessionInput, SharedRequests, Time, WorkerId};

use super::router::{CacheAwareConfig, CacheAwareRouter};
use crate::worker::{CostSource, GpuCluster, IterWorker, SharedGpuCluster, WorkerEventCommon};

use super::super::{Flow, OrchAction, WorkerFactory};

/// Sentinel for a quiescent worker. `Option<Time>` would add a tag; the simulator
/// clock is a `u64` newtype, so this keeps the hot wakeup array dense while still
/// carrying a typed timestamp.
const NO_WAKEUP_TIME: Time = Time::from_ns(u64::MAX);

// ── Configs & policy (simple_dp-specific; L6 design.md §「simple DP」) ──────────

/// Worker placement within a DP pool.
#[derive(Clone, Copy, Debug)]
pub enum DpPlacementPolicy {
    LeastQueued,
    RoundRobin,
    /// A [`CacheAwareRouter`] the flow holds in front of the workers (each a
    /// whole serving instance); the pool itself is then only told where.
    CacheAware(CacheAwareConfig),
}

/// Session-affine placement over HBM-retained prefixes, the first step of the
/// pool-level form of the in-worker rule (`ChunkedPrefillAdmission::
/// affine_partition`: `retained_prefix_partition`, then a sticky session's
/// last partition): a session whose prefix KV is retained in some worker's HBM
/// prefix cache goes back to the worker retaining the most of it (ties to the
/// lower index). `retained_prefix_tokens` peeks HBM only, so `None` covers a
/// cold or standalone session and one whose context left HBM (dropped, or
/// evicted to that worker's own host tiers); the caller's second step — the
/// session's last worker ([`SimpleDpPoolController::admit_session`], PP's
/// `session_replica`) — or the load policy decides then.
pub(crate) fn session_affine_worker(
    retained_tokens: impl IntoIterator<Item = u32>,
) -> Option<usize> {
    let mut best = None;
    let mut best_tokens = 0;
    for (idx, tokens) in retained_tokens.into_iter().enumerate() {
        if tokens > best_tokens {
            best_tokens = tokens;
            best = Some(idx);
        }
    }
    best
}

/// Config for one DP pool — pure orchestration (which workers, how to place).
/// The GPU facts each worker spans live behind its [`WorkerFactory`] and on the
/// worker's paired model/arch contract, not here.
pub struct SimpleDpPoolConfig {
    pub pool: PoolId,
    pub num_workers: u16,
    pub placement: DpPlacementPolicy,
    /// A session's request with no HBM-retained prefix anywhere goes to the
    /// worker of its last request before the load policy
    /// ([`SimpleDpPoolController::admit_session`]). Set when the workers keep
    /// per-worker host tiers ([`crate::worker::WorkerConfig::sticky_sessions`],
    /// the in-worker rule's condition); `false` keeps the plain load policy.
    pub sticky_sessions: bool,
}

/// Config for the whole simple_dp deployment.
pub struct SimpleDpConfig {
    pub dp_pool: SimpleDpPoolConfig,
}

// ── L6a: pool-local orchestration ─────────────────────────────────────────────

pub struct SimpleDpPoolController<W: IterWorker> {
    pool: PoolId,
    workers: Vec<W>,
    /// Hot wakeup filter: `NO_WAKEUP_TIME` means quiescent; any real timestamp is
    /// the earliest sim time at which the worker may advance. The L7 driver still
    /// calls the flow at its configured tick cadence, so this wakes on the first
    /// outer tick whose `now >= wakeup_time`.
    worker_wakeup_times: Vec<Time>,
    placement: DpPlacementPolicy,
    rr_next: usize,
    /// Each session's last worker (`SimpleDpPoolConfig::sticky_sessions`);
    /// `None`: not sticky.
    session_workers: Option<HashMap<u32, usize>>,
}

impl<W: IterWorker> SimpleDpPoolController<W> {
    // ── Construction ──────────────────────────────────────────────────────────
    /// Build the pool's workers, each handed the shared `cluster` so it can
    /// self-register its GPU block. Sharing one cluster across pools keeps GPU
    /// ids globally unique — a multi-pool deployment threads the same cluster
    /// into every pool's `new`, so ids continue (`allocate` appends from the
    /// current length) instead of every pool restarting at 0.
    pub fn new<F>(cfg: &SimpleDpPoolConfig, factory: &F, cluster: &SharedGpuCluster) -> Self
    where
        F: WorkerFactory<W>,
    {
        assert!(cfg.num_workers > 0, "simple_dp needs at least one worker");
        let workers: Vec<W> = (0..cfg.num_workers)
            .map(|i| factory.build(i, cfg.pool, cluster))
            .collect();
        Self {
            pool: cfg.pool,
            worker_wakeup_times: vec![NO_WAKEUP_TIME; workers.len()],
            workers,
            placement: cfg.placement,
            rr_next: 0,
            session_workers: cfg.sticky_sessions.then(HashMap::new),
        }
    }

    // ── Outward API (called by L6b) ───────────────────────────────────────────

    /// Pick a worker via the pool's placement policy and enqueue `msg` into it.
    /// Deployment-agnostic primitive over `W::Msg`: the unified flow admits a
    /// plain `Request` (via [`Self::admit`] convenience); a PD flow uses this
    /// to enqueue a `Handoff` whose content does not depend on the chosen
    /// worker — the receiver fills in its own destination block.
    pub fn admit_msg(&mut self, msg: W::Msg) {
        let idx = self.choose_worker_idx();
        self.workers[idx].enqueue(msg);
        // An idle worker has no scheduled wakeup; new work must make it due
        // immediately. A computing worker already has a `compute_end` wakeup, so
        // keep that instead of forcing an early poll.
        if self.worker_wakeup_times[idx] == NO_WAKEUP_TIME {
            self.worker_wakeup_times[idx] = Time::ZERO;
        }
    }

    /// [`Self::admit_msg`] restricted to the workers `allowed` marks (at least
    /// one): the placement policy's pick among them. A PD flow whose prefill
    /// heads hand off only inside their node passes that node's workers.
    pub fn admit_msg_among(&mut self, msg: W::Msg, allowed: &[bool]) {
        assert_eq!(allowed.len(), self.workers.len(), "one flag per worker");
        let idx = match self.placement {
            DpPlacementPolicy::RoundRobin => {
                let workers = self.workers.len();
                let idx = (0..workers)
                    .map(|step| (self.rr_next + step) % workers)
                    .find(|&idx| allowed[idx])
                    .expect("at least one allowed worker");
                self.rr_next = (idx + 1) % workers;
                idx
            }
            DpPlacementPolicy::LeastQueued | DpPlacementPolicy::CacheAware(_) => self
                .workers
                .iter()
                .enumerate()
                .filter(|&(idx, _)| allowed[idx])
                .min_by_key(|(idx, w)| {
                    let s = w.status();
                    (s.queued_requests, s.active_requests, *idx)
                })
                .map(|(idx, _)| idx)
                .expect("at least one allowed worker"),
        };
        self.workers[idx].enqueue(msg);
        if self.worker_wakeup_times[idx] == NO_WAKEUP_TIME {
            self.worker_wakeup_times[idx] = Time::ZERO;
        }
    }

    /// The number of workers in the pool.
    pub fn num_workers(&self) -> usize {
        self.workers.len()
    }

    /// Route `msg` to a *specific* worker (bypasses placement). Used for
    /// targeted acks like PD's `ReleaseKv`, where the message must reach the
    /// exact worker that holds the addressed request's KV. Panics if
    /// `worker_id` is outside this pool — silently dropping the ack would
    /// leak the held reservation forever, so a bad id is treated as a bug.
    pub fn route_msg_to(&mut self, worker_id: WorkerId, msg: W::Msg) {
        let idx = worker_id.0 as usize;
        self.workers[idx].enqueue(msg);
        if self.worker_wakeup_times[idx] == NO_WAKEUP_TIME {
            self.worker_wakeup_times[idx] = Time::ZERO;
        }
    }

    fn choose_worker_idx(&mut self) -> usize {
        match self.placement {
            DpPlacementPolicy::LeastQueued => self.choose_least_queued_idx(),
            DpPlacementPolicy::RoundRobin => self.choose_round_robin_idx(),
            DpPlacementPolicy::CacheAware(_) => {
                unreachable!("a cache-aware pool is placed by its flow's router")
            }
        }
    }

    fn choose_least_queued_idx(&self) -> usize {
        self.workers
            .iter()
            .enumerate()
            .min_by_key(|(idx, w)| {
                let s = w.status();
                (s.queued_requests, s.active_requests, *idx)
            })
            .map(|(idx, _)| idx)
            .expect("simple_dp has at least one worker")
    }

    fn choose_round_robin_idx(&mut self) -> usize {
        let idx = self.rr_next;
        self.rr_next = (self.rr_next + 1) % self.workers.len();
        idx
    }

    pub fn pool(&self) -> PoolId {
        self.pool
    }

    // ── Tick driving ──────────────────────────────────────────────────────────
    /// Sweep worker wakeup times and tick only due workers, each pushing its
    /// self-tagged events into the caller's sink. One sweep — no separate drain
    /// pass; the worker already stamps its id so the pool needs no per-worker
    /// attribution loop. The sink type is `Vec<W::Event>` so each pool gets its
    /// own role-specific event stream (a barebone pool's sink takes
    /// `WorkerEventCommon`, a PD prefill pool's sink takes `PdPrefillEvent`,
    /// etc.).
    pub fn tick_collect(&mut self, now: Time, events: &mut Vec<W::Event>) {
        debug_assert_eq!(self.worker_wakeup_times.len(), self.workers.len());
        for (wakeup_time, worker) in self
            .worker_wakeup_times
            .iter_mut()
            .zip(self.workers.iter_mut())
        {
            if *wakeup_time <= now {
                *wakeup_time = worker.tick(now, events).unwrap_or(NO_WAKEUP_TIME);
            }
        }
    }
}

// Convenience: every Msg enum impls `From<RequestId>` so the universal
// "admit a request" entry point can stay one method. Decoupled into its own
// `impl` block so workers whose Msg does not (or cannot) carry Request — none
// today, but the bound keeps the trait surface minimal — still compile.
impl<W: IterWorker> SimpleDpPoolController<W>
where
    W::Msg: From<RequestId>,
{
    /// Admit a fresh request (the universal entry) — wraps in the chosen
    /// worker's `W::Msg::from(rid)`. PD-side admits via `admit_msg` directly.
    pub fn admit(&mut self, rid: RequestId) {
        self.admit_msg(W::Msg::from(rid));
    }

    /// [`Self::admit`] with session affinity first: the worker retaining the
    /// most of the session's prefix in HBM ([`session_affine_worker`]), else,
    /// with `sticky_sessions`, the worker of the session's last request (whose
    /// host tiers may hold the context no other worker can read), else the
    /// load policy. Workers that retain nothing across requests report 0; a
    /// non-sticky pool then keeps the plain load policy.
    pub fn admit_session(&mut self, rid: RequestId, session: SessionInput) {
        let retained = self
            .workers
            .iter()
            .map(|w| w.retained_prefix_tokens(session));
        let idx = session_affine_worker(retained)
            .or_else(|| self.session_last_worker(session))
            .unwrap_or_else(|| self.choose_worker_idx());
        if let (Some(workers), Some(session_id)) = (&mut self.session_workers, session.session_id())
        {
            workers.insert(session_id, idx);
        }
        self.workers[idx].enqueue(W::Msg::from(rid));
        if self.worker_wakeup_times[idx] == NO_WAKEUP_TIME {
            self.worker_wakeup_times[idx] = Time::ZERO;
        }
    }

    /// A sticky pool's last worker for `session`; `None` when not sticky,
    /// standalone, or the session's first request.
    /// A session's first request with a cross-stream prefix takes its source
    /// session's last worker.
    fn session_last_worker(&self, session: SessionInput) -> Option<usize> {
        let workers = self.session_workers.as_ref()?;
        [session.session_id(), session.prefix_source()]
            .into_iter()
            .flatten()
            .find_map(|session_id| workers.get(&session_id).copied())
    }
}

// ── L6b: deployment flow (the object L7 calls) ────────────────────────────────

pub struct SimpleDpFlow<W: IterWorker<Event = WorkerEventCommon>> {
    requests: SharedRequests,
    dp_pool: SimpleDpPoolController<W>,
    /// Shared run-level GPU cluster (registry + transfer oracle), built here and
    /// threaded into the pool's construction so workers self-register and (PD
    /// only) keep a handle for runtime transfers. simple_dp has one pool today,
    /// but the ownership shape generalizes to multi-pool (allocate into the
    /// same cluster, ids continue).
    cluster: SharedGpuCluster,
    /// The router in front of the workers with `placement: cache-aware`.
    router: Option<CacheAwareRouter>,
    /// Reused per-tick event sink — workers push `WorkerEventCommon`s (a unified
    /// deployment's workers only emit `RequestComplete`) into it during
    /// `tick_collect`, then it is drained here and cleared for the next tick.
    events: Vec<WorkerEventCommon>,
}

impl<W> SimpleDpFlow<W>
where
    W: IterWorker<Event = WorkerEventCommon>,
{
    pub fn new<F>(cfg: SimpleDpConfig, factory: F) -> Self
    where
        F: WorkerFactory<W>,
    {
        let requests = std::rc::Rc::clone(factory.requests());
        // simple_dp has no inter-worker transfers, but the cluster is still the
        // GPU registry — wire a sentinel `CostSource` whose `submit_transfer`
        // would return ~zero if ever called (it isn't: only PD decode workers
        // call it, and there are none here).
        let cluster: SharedGpuCluster = std::rc::Rc::new(std::cell::RefCell::new(GpuCluster::new(
            CostSource::analytic(f64::INFINITY),
        )));
        let dp_pool = SimpleDpPoolController::new(&cfg.dp_pool, &factory, &cluster);
        let router = match cfg.dp_pool.placement {
            DpPlacementPolicy::CacheAware(config) => Some(CacheAwareRouter::new(
                usize::from(cfg.dp_pool.num_workers),
                config,
            )),
            DpPlacementPolicy::LeastQueued | DpPlacementPolicy::RoundRobin => None,
        };
        Self {
            requests,
            dp_pool,
            cluster,
            router,
            events: Vec::new(),
        }
    }
}

impl<W> Flow for SimpleDpFlow<W>
where
    W: IterWorker<Event = WorkerEventCommon>,
    W::Msg: From<RequestId>,
{
    fn on_arrival(&mut self, req: Request) {
        let (rid, session) = (req.core.id, req.definition.session);
        let prompt_tokens = u64::from(req.definition.prompt_tokens);
        self.requests.borrow_mut().insert(req);
        match self.router.as_mut() {
            Some(router) => {
                let worker = router.route(rid, prompt_tokens, session);
                self.dp_pool
                    .route_msg_to(WorkerId(worker as u16), W::Msg::from(rid));
            }
            None => self.dp_pool.admit_session(rid, session),
        }
    }

    fn tick(&mut self, now: Time) -> Vec<OrchAction> {
        let mut events = std::mem::take(&mut self.events);
        events.clear();
        self.dp_pool.tick_collect(now, &mut events);
        let mut actions = Vec::new();
        for ev in events.drain(..) {
            let WorkerEventCommon::RequestComplete { req, .. } = ev;
            if let Some(router) = self.router.as_mut() {
                router.complete(req);
            }
            actions.push(OrchAction::Complete { req });
        }
        self.events = events;
        actions
    }

    fn cluster(&self) -> &SharedGpuCluster {
        &self.cluster
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::RequestStore;
    use crate::orchestrator::UnifiedWorkerFactory;
    use crate::test_helpers::{text_request, FakeModel};
    use crate::worker::{build_barebone_worker, BareboneWorker, WorkerConfig};
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    fn build_flow(
        num_workers: u16,
        placement: DpPlacementPolicy,
    ) -> (SimpleDpFlow<BareboneWorker<FakeModel>>, SharedRequests) {
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let factory = UnifiedWorkerFactory::new(
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            "test-gpu".to_string(),
            "main",
            build_barebone_worker::<FakeModel>,
        );
        let cfg = SimpleDpConfig {
            dp_pool: SimpleDpPoolConfig {
                pool: PoolId(0),
                num_workers,
                placement,
                sticky_sessions: false,
            },
        };
        (SimpleDpFlow::new(cfg, factory), store)
    }

    fn session_round(id: u32, session_id: u32) -> Request {
        let mut req = text_request(RequestId(id), 8, 2, Time::ZERO);
        req.definition.session = SessionInput::Session {
            session_id,
            session_start_time: Time::ZERO,
            declared_prefix_tokens: 0,
            prefix_source: None,
        };
        req
    }

    fn queued_per_worker(flow: &SimpleDpFlow<BareboneWorker<FakeModel>>) -> Vec<usize> {
        flow.dp_pool
            .workers
            .iter()
            .map(|w| w.status().queued_requests as usize)
            .collect()
    }

    /// No worker reports the session's prefix in HBM (a barebone worker
    /// retains none, as a worker whose copy went to its host tiers): a sticky
    /// pool sends the session's next round to its last worker although the
    /// other is idle; a non-sticky pool takes the load policy's pick.
    #[test]
    fn sticky_session_returns_to_its_last_worker_over_a_less_loaded_one() {
        for (sticky, expected) in [(true, vec![2, 0]), (false, vec![1, 1])] {
            let (mut flow, _store) = build_flow(2, DpPlacementPolicy::LeastQueued);
            flow.dp_pool.session_workers = sticky.then(HashMap::new);
            flow.on_arrival(session_round(0, 7));
            assert_eq!(queued_per_worker(&flow), vec![1, 0]);
            flow.on_arrival(session_round(1, 7));
            assert_eq!(queued_per_worker(&flow), expected, "sticky={sticky}");
        }
    }

    /// A session's first round with a cross-stream prefix follows its source
    /// session's last worker (whose host tiers hold the source's context),
    /// not the load policy.
    #[test]
    fn sticky_pool_sends_a_cross_stream_head_to_its_source_worker() {
        let (mut flow, _store) = build_flow(2, DpPlacementPolicy::LeastQueued);
        flow.dp_pool.session_workers = Some(HashMap::new());
        flow.on_arrival(session_round(0, 7));
        assert_eq!(queued_per_worker(&flow), vec![1, 0]);
        let mut head = session_round(1, 9);
        head.definition.session = SessionInput::Session {
            session_id: 9,
            session_start_time: Time::ZERO,
            declared_prefix_tokens: 4,
            prefix_source: Some(crate::common::PrefixSource {
                session_id: 7,
                own_prefix_tokens: 0,
            }),
        };
        flow.on_arrival(head);
        assert_eq!(queued_per_worker(&flow), vec![2, 0]);
        flow.on_arrival(session_round(2, 10));
        assert_eq!(
            queued_per_worker(&flow),
            vec![2, 1],
            "no source: the load policy"
        );
    }

    /// Stickiness is per session and leaves standalone requests and new
    /// sessions to the load policy.
    #[test]
    fn sticky_pool_places_new_sessions_and_standalone_by_load() {
        let (mut flow, _store) = build_flow(2, DpPlacementPolicy::LeastQueued);
        flow.dp_pool.session_workers = Some(HashMap::new());
        flow.on_arrival(session_round(0, 7));
        flow.on_arrival(session_round(1, 8));
        assert_eq!(queued_per_worker(&flow), vec![1, 1]);
        flow.on_arrival(text_request(RequestId(2), 8, 2, Time::ZERO));
        assert_eq!(queued_per_worker(&flow), vec![2, 1]);
        flow.on_arrival(session_round(3, 8));
        assert_eq!(queued_per_worker(&flow), vec![2, 2]);
        assert_eq!(flow.dp_pool.session_workers.as_ref().unwrap().len(), 2);
    }

    /// One worker (a single DP8 replica): stickiness cannot change a
    /// placement, so the completion stream is identical with and without it.
    #[test]
    fn single_worker_pool_is_unaffected_by_stickiness() {
        let run = |sticky: bool| {
            let (mut flow, _store) = build_flow(1, DpPlacementPolicy::LeastQueued);
            flow.dp_pool.session_workers = sticky.then(HashMap::new);
            let mut completed = Vec::new();
            for step in 0..400u64 {
                if step < 12 {
                    let id = step as u32;
                    flow.on_arrival(session_round(id, id % 3));
                }
                for a in flow.tick(Time::from_ms(step as f64)) {
                    let OrchAction::Complete { req } = a;
                    completed.push((step, req));
                }
            }
            completed
        };
        let sticky = run(true);
        assert_eq!(sticky.len(), 12);
        assert_eq!(sticky, run(false));
    }

    /// The pool config's flag is what turns stickiness on; without it no
    /// session is recorded (the pre-sticky behavior).
    #[test]
    fn sticky_sessions_follow_the_pool_config() {
        let (flow, _store) = build_flow(2, DpPlacementPolicy::LeastQueued);
        assert!(flow.dp_pool.session_workers.is_none());
        let mut config = WorkerConfig::default();
        assert!(!config.sticky_sessions());
        config.prefix_tiers.push(crate::worker::kv::TierSpec {
            name: crate::worker::kv::DRAM_TIER,
            capacity_gb: 1.0,
            read_gb_per_s: 1.0,
            writes: crate::worker::kv::TierWrites::EveryContext,
        });
        assert!(config.sticky_sessions());
    }

    #[test]
    fn all_arrivals_complete() {
        let (mut flow, _store) = build_flow(2, DpPlacementPolicy::RoundRobin);
        for id in 0..5u32 {
            flow.on_arrival(text_request(RequestId(id), 8, 2, Time::ZERO));
        }
        let mut completed = Vec::new();
        for step in 0..500u64 {
            for a in flow.tick(Time::from_ms(step as f64)) {
                let OrchAction::Complete { req } = a;
                completed.push(req);
            }
        }
        completed.sort_by_key(|r| r.0);
        assert_eq!(
            completed,
            (0..5).map(RequestId).collect::<Vec<_>>(),
            "every arrival should complete exactly once"
        );
    }

    #[test]
    fn round_robin_spreads_across_workers() {
        // 4 arrivals over 2 workers, RoundRobin → 2 each. We can't see worker
        // internals directly, but all must still complete (smoke for placement).
        let (mut flow, _store) = build_flow(2, DpPlacementPolicy::RoundRobin);
        for id in 0..4u32 {
            flow.on_arrival(text_request(RequestId(id), 4, 1, Time::ZERO));
        }
        let mut n = 0;
        for step in 0..200u64 {
            n += flow.tick(Time::from_ms(step as f64)).len();
        }
        assert_eq!(n, 4);
    }
}
