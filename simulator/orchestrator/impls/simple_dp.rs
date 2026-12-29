//! `simple_dp` — a reusable DP pool controller plus the single-pool unified flow.
//! L6a (`SimpleDpPoolController`) + L6b (`SimpleDpFlow`) live in one file because
//! the deployment is tiny, but stay two structs (`doc/detailed_design/L6.md`).

use common::{IdMap, PoolId, Request, RequestId, SessionInput, SharedRequests, Time, WorkerId};
use crate::worker::{CostSource, GpuCluster, IterWorker, SharedGpuCluster, WorkerEventCommon};

use super::super::{Flow, OrchAction, WorkerFactory};

/// Sentinel for a quiescent worker. `Option<Time>` would add a tag; the simulator
/// clock is a `u64` newtype, so this keeps the hot wakeup array dense while still
/// carrying a typed timestamp.
const NO_WAKEUP_TIME: Time = Time::from_ns(u64::MAX);

// ── Configs & policy ──────────────────────────────────────────────────────────

/// Worker placement within a DP pool.
#[derive(Clone, Copy, Debug)]
pub enum DpPlacementPolicy {
    LeastQueued,
    RoundRobin,
}

/// Session-affine placement over HBM-retained prefixes, the first step of the
/// pool-level form of the in-worker rule (`SessionPlacement::place`:
/// `retained_prefix_partition`, then a sticky session's
/// last partition): a session whose prefix KV is retained in some worker's HBM
/// prefix cache goes back to the worker retaining the most of it (ties to the
/// lower index). `retained_prefix_tokens` peeks HBM only, so `None` covers a
/// cold or standalone session and one whose context left HBM (dropped, or
/// evicted to that worker's own host tiers); the caller's second step
/// ([`session_home`]) or the load policy decides then.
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

/// Where a session with nothing in HBM goes back to: its last request's place
/// in `homes`, or, on its first request, that of the session it borrows its
/// prefix from. That is where a host tier may still hold the context.
pub(crate) fn session_home(homes: &IdMap<u32, usize>, session: SessionInput) -> Option<usize> {
    [session.session_id(), session.prefix_source()]
        .into_iter()
        .flatten()
        .find_map(|session| homes.get(&session).copied())
}

/// Config for one DP pool — pure orchestration (which workers, how to place).
/// The GPU facts each worker spans live behind its [`WorkerFactory`] and on the
/// worker's paired model/arch contract, not here.
pub struct SimpleDpPoolConfig {
    pub pool: PoolId,
    pub num_workers: u16,
    pub placement: DpPlacementPolicy,
    /// A session's request with no HBM-retained prefix anywhere goes to its
    /// [`session_home`] before the load policy
    /// ([`SimpleDpPoolController::admit_session`]). Set when the workers keep
    /// per-worker host tiers or decode externally
    /// ([`crate::worker::WorkerConfig::sticky_sessions`], the in-worker
    /// rule's condition); `false` keeps the plain load policy.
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
    session_workers: Option<IdMap<u32, usize>>,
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
            session_workers: cfg.sticky_sessions.then(IdMap::default),
        }
    }

    // ── Outward API (called by L6b) ───────────────────────────────────────────

    /// Pick a worker via the pool's placement policy and enqueue `msg` into it.
    /// Deployment-agnostic primitive over `W::Msg`: the unified flow admits a
    /// plain `Request` (via [`Self::admit`] convenience); a PD flow uses this
    /// to enqueue a `Handoff` whose content does not depend on the chosen
    /// worker — the receiver fills in its own destination block.
    pub fn admit_msg(&mut self, msg: W::Msg) -> WorkerId {
        let idx = self.choose_worker_idx();
        self.deliver(idx, msg);
        WorkerId(idx as u16)
    }

    /// Route `msg` to a *specific* worker (bypasses placement). Used for
    /// targeted acks like PD's `ReleaseKv`, where the message must reach the
    /// exact worker that holds the addressed request's KV. Panics if
    /// `worker_id` is outside this pool — silently dropping the ack would
    /// leak the held reservation forever, so a bad id is treated as a bug.
    pub fn route_msg_to(&mut self, worker_id: WorkerId, msg: W::Msg) {
        self.deliver(worker_id.0 as usize, msg);
    }

    /// Hand `msg` to a worker and make it due. A wakeup it already has is no
    /// reason to wait: the timer may be for something else (a read or a pull
    /// landing, its iteration's end), and only the worker knows whether it can
    /// act on the message before then.
    fn deliver(&mut self, idx: usize, msg: W::Msg) {
        self.workers[idx].enqueue(msg);
        self.worker_wakeup_times[idx] = Time::ZERO;
    }

    fn choose_worker_idx(&mut self) -> usize {
        match self.placement {
            DpPlacementPolicy::LeastQueued => self.choose_least_queued_idx(),
            DpPlacementPolicy::RoundRobin => self.choose_round_robin_idx(),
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
    /// `WorkerEventCommon`, a PD decode pool's sink takes `PdDecodeEvent`,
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
    /// in a sticky pool, the session's last worker or its prefix source's
    /// ([`session_home`]), else the load policy. Workers that retain nothing across requests report 0; a
    /// non-sticky pool then keeps the plain load policy.
    pub fn admit_session(&mut self, rid: RequestId, session: SessionInput) {
        let retained = self.workers.iter().map(|w| w.retained_prefix_tokens(session));
        let idx = session_affine_worker(retained)
            .or_else(|| session_home(self.session_workers.as_ref()?, session))
            .unwrap_or_else(|| self.choose_worker_idx());
        if let (Some(workers), Some(session_id)) = (&mut self.session_workers, session.session_id())
        {
            workers.insert(session_id, idx);
        }
        self.deliver(idx, W::Msg::from(rid));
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
        Self {
            requests,
            dp_pool,
            cluster,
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
        self.requests.borrow_mut().insert(req);
        self.dp_pool.admit_session(rid, session);
    }

    fn tick(&mut self, now: Time) -> Vec<OrchAction> {
        let mut events = std::mem::take(&mut self.events);
        events.clear();
        self.dp_pool.tick_collect(now, &mut events);
        let mut actions = Vec::new();
        for ev in events.drain(..) {
            let WorkerEventCommon::RequestComplete { req, .. } = ev;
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
    use common::RequestStore;
    use crate::orchestrator::UnifiedWorkerFactory;
    use crate::test_helpers::{text_request, FakeModel};
    use crate::worker::{build_whole_prompt_worker, WholePromptWorker, WorkerConfig};
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    fn build_flow(
        num_workers: u16,
        placement: DpPlacementPolicy,
    ) -> (SimpleDpFlow<WholePromptWorker<FakeModel>>, SharedRequests) {
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let factory = UnifiedWorkerFactory::new(
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            "test-gpu".to_string(),
            "main",
            build_whole_prompt_worker::<FakeModel>,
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

    fn queued_per_worker(flow: &SimpleDpFlow<WholePromptWorker<FakeModel>>) -> Vec<usize> {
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
            flow.dp_pool.session_workers = sticky.then(IdMap::default);
            flow.on_arrival(session_round(0, 7));
            assert_eq!(queued_per_worker(&flow), vec![1, 0]);
            flow.on_arrival(session_round(1, 7));
            assert_eq!(queued_per_worker(&flow), expected, "sticky={sticky}");
        }
    }

    /// A session's first request that shares another session's prefix goes
    /// where that session's host-tier copy is: no other worker can read it.
    #[test]
    fn a_borrowed_prefix_follows_its_source_session_in_a_sticky_pool() {
        let (mut flow, _store) = build_flow(2, DpPlacementPolicy::LeastQueued);
        flow.dp_pool.session_workers = Some(IdMap::default());
        flow.on_arrival(session_round(0, 7));
        let mut borrower = session_round(1, 8);
        let SessionInput::Session { prefix_source, .. } = &mut borrower.definition.session else {
            unreachable!()
        };
        *prefix_source = Some(common::PrefixSource {
            session_id: 7,
            own_prefix_tokens: 0,
        });
        flow.on_arrival(borrower);
        assert_eq!(queued_per_worker(&flow), vec![2, 0]);
    }

    /// Stickiness is per session and leaves standalone requests and new
    /// sessions to the load policy.
    #[test]
    fn sticky_pool_places_new_sessions_and_standalone_by_load() {
        let (mut flow, _store) = build_flow(2, DpPlacementPolicy::LeastQueued);
        flow.dp_pool.session_workers = Some(IdMap::default());
        flow.on_arrival(session_round(0, 7));
        flow.on_arrival(session_round(1, 8));
        assert_eq!(queued_per_worker(&flow), vec![1, 1]);
        flow.on_arrival(text_request(RequestId(2), 8, 2, Time::ZERO));
        assert_eq!(queued_per_worker(&flow), vec![2, 1]);
        flow.on_arrival(session_round(3, 8));
        assert_eq!(queued_per_worker(&flow), vec![2, 2]);
        assert_eq!(flow.dp_pool.session_workers.as_ref().unwrap().len(), 2);
    }

    /// Host tiers or an external decode make a worker config sticky.
    #[test]
    fn host_tiers_or_external_decode_make_sessions_sticky() {
        let mut config = WorkerConfig::default();
        assert!(!config.sticky_sessions());
        config.external_decode = true;
        assert!(config.sticky_sessions());
        let mut config = WorkerConfig::default();
        config.prefix_tiers.push(crate::worker::kv::TierSpec {
            name: crate::worker::kv::DRAM_TIER,
            capacity_gb: 1.0,
            read_gb_per_s: 1.0,
            writes: crate::worker::kv::TierWrites::EveryContext,
            policy: crate::worker::PrefixCachePolicy::Lru,
        });
        assert!(config.sticky_sessions());
    }

    /// Notes when it ticks, and always asks to be woken a second later.
    struct SleepyWorker {
        ticks: Rc<RefCell<Vec<Time>>>,
    }

    impl IterWorker for SleepyWorker {
        type Msg = RequestId;
        type Event = WorkerEventCommon;

        fn id(&self) -> WorkerId {
            WorkerId(0)
        }

        fn enqueue(&mut self, _request: RequestId) {}

        fn tick(&mut self, now: Time, _events: &mut Vec<WorkerEventCommon>) -> Option<Time> {
            self.ticks.borrow_mut().push(now);
            Some(now + Time::from_ms(1_000.0))
        }

        fn status(&self) -> crate::worker::types::WorkerStatus {
            Default::default()
        }
    }

    /// A worker may wait on a timer it set for something else (a host-tier
    /// read, a KV pull, its iteration's end). Only the worker knows whether a
    /// message can be acted on before then, so each one makes it due.
    #[test]
    fn a_message_wakes_a_worker_that_waits_on_a_timer() {
        let ticks = Rc::new(RefCell::new(Vec::new()));
        let mut pool = SimpleDpPoolController {
            pool: PoolId(0),
            workers: vec![SleepyWorker {
                ticks: Rc::clone(&ticks),
            }],
            worker_wakeup_times: vec![NO_WAKEUP_TIME],
            placement: DpPlacementPolicy::LeastQueued,
            rr_next: 0,
            session_workers: None,
        };
        let mut events = Vec::new();
        pool.admit(RequestId(0));
        pool.tick_collect(Time::ZERO, &mut events);
        pool.admit(RequestId(1));
        pool.tick_collect(Time::from_ms(1.0), &mut events);
        pool.route_msg_to(WorkerId(0), RequestId(2));
        pool.tick_collect(Time::from_ms(2.0), &mut events);
        pool.admit_session(RequestId(3), SessionInput::Standalone);
        pool.tick_collect(Time::from_ms(3.0), &mut events);
        pool.tick_collect(Time::from_ms(4.0), &mut events);
        assert_eq!(*ticks.borrow(), [0.0, 1.0, 2.0, 3.0].map(Time::from_ms));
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
