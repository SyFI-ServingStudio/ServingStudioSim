//! `IterBatchWorker` — the whole-iteration L5 shell.
//!
//! The shell owns cadence and cross-axis sequencing. KV, Admission, and Execution
//! are statically composed; the FSM itself is deliberately not an axis.

use crate::common::{RequestId, Time, WorkerId};
use crate::worker::admission::{
    ChunkedPrefillAdmission, IterAdmission, LocalPrefillDecodeAdmission, PendingOrder,
    PrefillHandoffAdmission, SpeculativeDecodeCompletion,
};
use crate::worker::execution::{
    IterModelExecution, SpeculativeIterExecution, UnifiedIterExecution,
};
use crate::worker::iter_worker::IterWorker;
use crate::worker::kv::{IterWorkerKv, KvCacheStore};
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{
    BatchFsmState, IterBatchPlan, IterCursor, WorkerFsmState, WorkerStatus,
};

struct IterationFsm {
    worker_state: WorkerFsmState,
    batch_state: BatchFsmState,
    iteration: u32,
}

impl IterationFsm {
    fn new() -> Self {
        Self {
            worker_state: WorkerFsmState::Idle,
            batch_state: BatchFsmState {
                cursor: IterCursor::Done,
                compute_end: Time::ZERO,
            },
            iteration: 0,
        }
    }
}

pub struct IterBatchWorker<K, A, E>
where
    K: IterWorkerKv,
    A: IterAdmission<K>,
    E: IterModelExecution<K>,
{
    context: WorkerContext,
    kv_store: K,
    admission: A,
    execution: E,
    input: E::Input,
    batch_plan: IterBatchPlan,
    iteration_fsm: IterationFsm,
}

/// Compatibility name retained for L6 factories and deployment selectors.
///
/// The pending order is `PendingOrder` (a runtime dispatcher) rather than a
/// concrete policy so the queue discipline stays a preset knob without fanning
/// this alias — and every alias below it — out by one type per policy. The
/// policy axis is still static: see `pending_policy_is_a_composition_axis_for_iter_lifecycles`.
pub type BareboneWorker<M> = IterBatchWorker<
    KvCacheStore,
    LocalPrefillDecodeAdmission<PendingOrder>,
    UnifiedIterExecution<M>,
>;
/// Multi-partition HP/DP recipe uses the same whole-iteration shell.
pub type HpUnifiedWorker<M> = BareboneWorker<M>;
pub type ChunkedPrefillWorker<M> =
    IterBatchWorker<KvCacheStore, ChunkedPrefillAdmission<PendingOrder>, UnifiedIterExecution<M>>;
/// `ChunkedPrefillWorker` with a speculating decode engine. Two axes change
/// together because they are two halves of one fact: the lifecycle's decode
/// completion retires an accepted chain instead of one token, and the execution
/// adapter submits the matching verify width to the model. KV, policy, and shell
/// are unchanged — speculation is not a cadence.
pub type SpeculativeWorker<M> = IterBatchWorker<
    KvCacheStore,
    ChunkedPrefillAdmission<PendingOrder, SpeculativeDecodeCompletion>,
    SpeculativeIterExecution<M>,
>;
pub type PdPrefillWorker<M> =
    IterBatchWorker<KvCacheStore, PrefillHandoffAdmission<PendingOrder>, UnifiedIterExecution<M>>;

impl<K, A, E> IterBatchWorker<K, A, E>
where
    K: IterWorkerKv,
    A: IterAdmission<K>,
    E: IterModelExecution<K>,
{
    pub(super) fn from_components(
        context: WorkerContext,
        kv_store: K,
        admission: A,
        execution: E,
    ) -> Self {
        Self {
            context,
            kv_store,
            admission,
            execution,
            input: Default::default(),
            batch_plan: IterBatchPlan::default(),
            iteration_fsm: IterationFsm::new(),
        }
    }

    pub fn enqueue(&mut self, msg: A::Msg) {
        self.admission
            .accept_message(&mut self.kv_store, msg, &self.context);
    }

    pub fn tick(&mut self, now: Time, events: &mut Vec<A::Event>) -> Option<Time> {
        use IterCursor::{Computing, Done, NotStarted};
        use WorkerFsmState::{Active, Idle};

        loop {
            match self.iteration_fsm.worker_state {
                Idle => {
                    if !self.form_batch(now) {
                        break;
                    }
                    self.iteration_fsm.worker_state = Active;
                    self.iteration_fsm.batch_state.cursor = NotStarted;
                    self.iteration_fsm.batch_state.compute_end = Time::ZERO;
                }
                Active => match self.iteration_fsm.batch_state.cursor {
                    NotStarted => {
                        let compute_end = self.start_iteration(now);
                        self.iteration_fsm.batch_state.cursor = Computing;
                        self.iteration_fsm.batch_state.compute_end = compute_end;
                        break;
                    }
                    Computing if now < self.iteration_fsm.batch_state.compute_end => break,
                    Computing => {
                        self.iteration_fsm.batch_state.cursor = Done;
                    }
                    Done => {
                        self.admission.complete_iteration(
                            &mut self.kv_store,
                            &self.context,
                            &self.batch_plan,
                            events,
                            now,
                        );
                        self.iteration_fsm.worker_state = Idle;
                    }
                },
            }
        }

        self.next_wakeup(now)
    }

    fn form_batch(&mut self, now: Time) -> bool {
        if !self
            .admission
            .form_batch(&mut self.kv_store, &self.context, &mut self.batch_plan, now)
        {
            return false;
        }
        self.iteration_fsm.iteration += 1;
        true
    }

    fn start_iteration(&mut self, now: Time) -> Time {
        self.execution.build_iteration_input(
            &self.kv_store,
            &self.context.requests,
            &self.batch_plan,
            &mut self.input,
        );
        let cost = self.execution.evaluate_iteration(
            &self.input,
            self.iteration_fsm.iteration as u64,
            now,
        );
        now + cost
    }

    fn next_wakeup(&self, now: Time) -> Option<Time> {
        match self.iteration_fsm.worker_state {
            WorkerFsmState::Idle => {
                // A request whose host-tier read runs can do nothing before
                // its read lands.
                let status = self.status();
                if status.active_requests > 0
                    || status.queued_requests > self.admission.reading_requests()
                {
                    Some(now)
                } else {
                    self.admission.next_read_landing(&self.kv_store)
                }
            }
            WorkerFsmState::Active => match self.iteration_fsm.batch_state.cursor {
                IterCursor::NotStarted | IterCursor::Done => Some(now),
                IterCursor::Computing => Some(self.iteration_fsm.batch_state.compute_end),
            },
        }
    }

    pub fn status(&self) -> WorkerStatus {
        let active_requests = (0..self.kv_store.num_partitions() as u16)
            .map(|partition| self.kv_store.status_active(partition))
            .sum();
        WorkerStatus {
            queued_requests: self.admission.queued_requests(),
            active_requests,
        }
    }

    pub fn release_request(&mut self, request: RequestId, current_kv: u64) -> Option<u16> {
        if self.admission.cancel_pending(request) {
            return None;
        }
        self.kv_store.release_external(request, current_kv)
    }

    pub fn id(&self) -> WorkerId {
        self.context.id
    }
}

impl<K, A, E> IterWorker for IterBatchWorker<K, A, E>
where
    K: IterWorkerKv,
    A: IterAdmission<K>,
    E: IterModelExecution<K>,
{
    type Msg = A::Msg;
    type Event = A::Event;

    fn id(&self) -> WorkerId {
        self.context.id
    }

    fn enqueue(&mut self, msg: Self::Msg) {
        IterBatchWorker::enqueue(self, msg);
    }

    fn tick(&mut self, now: Time, events: &mut Vec<Self::Event>) -> Option<Time> {
        IterBatchWorker::tick(self, now, events)
    }

    fn status(&self) -> WorkerStatus {
        IterBatchWorker::status(self)
    }

    fn retained_prefix_tokens(&self, session_input: crate::common::SessionInput) -> u32 {
        self.kv_store.retained_prefix_tokens(session_input)
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use crate::arch::contract::IterwiseUnifiedModel;
    use crate::common::{PoolId, SessionInput, SharedRequests, UnifiedStage};
    use crate::test_helpers::{shared_with, test_cluster, FakeModel};
    use crate::worker::admission::{
        FifoOrder, ForceSchedule, HitsFirst, LoadBudget, MicrobatchBudget, PendingOrderKind,
        ReadWait, ReadWaitPolicy, ShortestJobFirst, StartedOrder,
    };
    use crate::worker::config::{BoundedFutureKvAdmissionConfig, DpPlacement};
    use crate::worker::kv::{PrefixCacheConfig, PrefixKv, TieredPrefixKv};
    use crate::worker::types::{WorkerConfig, WorkerEventCommon, WorkerMsgCommon};
    use crate::worker::workers::iter::{
        build_barebone_worker, build_chunked_prefill_worker, build_hp_worker,
    };
    use crate::worker::{BatchPolicy, DecodeRetractionPolicy, KvAdmissionConfig};

    fn assert_iter_worker<W: IterWorker>() {}

    #[test]
    fn pending_policy_is_a_composition_axis_for_iter_lifecycles() {
        assert_iter_worker::<
            IterBatchWorker<
                KvCacheStore,
                LocalPrefillDecodeAdmission<FifoOrder>,
                UnifiedIterExecution<FakeModel>,
            >,
        >();
        assert_iter_worker::<
            IterBatchWorker<
                KvCacheStore,
                LocalPrefillDecodeAdmission<ShortestJobFirst>,
                UnifiedIterExecution<FakeModel>,
            >,
        >();
        assert_iter_worker::<
            IterBatchWorker<
                KvCacheStore,
                PrefillHandoffAdmission<FifoOrder>,
                UnifiedIterExecution<FakeModel>,
            >,
        >();
        assert_iter_worker::<
            IterBatchWorker<
                KvCacheStore,
                PrefillHandoffAdmission<ShortestJobFirst>,
                UnifiedIterExecution<FakeModel>,
            >,
        >();
    }

    fn run_to_quiescence<M: IterwiseUnifiedModel>(
        worker: &mut BareboneWorker<M>,
        max_steps: u64,
    ) -> Vec<WorkerEventCommon> {
        let mut events = Vec::new();
        for step in 0..max_steps {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        events
    }

    #[test]
    fn single_request_prefill_then_decode_completes() {
        let store = shared_with(&[(0, 16, 3)]);
        let mut worker = build_barebone_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));

        let events = run_to_quiescence(&mut worker, 50);
        assert_eq!(
            events,
            vec![WorkerEventCommon::RequestComplete {
                worker: WorkerId(0),
                req: RequestId(0),
            }]
        );
        let store = store.borrow();
        let record = &store[RequestId(0)];
        assert!(record.lifecycle.completed);
        assert_eq!(record.progress.output_tokens_emitted, 3);
        assert!(record.telemetry.first_output_time.is_some());
    }

    #[test]
    fn production_admission_prefers_the_oldest_session_start() {
        let store = shared_with(&[(0, 8, 2), (1, 8, 2)]);
        {
            let mut requests = store.borrow_mut();
            requests[RequestId(0)].request.definition.session = SessionInput::Session {
                session_id: 10,
                session_start_time: Time::from_ms_u64(10),
                declared_prefix_tokens: 0,
            };
            requests[RequestId(1)].request.definition.session = SessionInput::Session {
                session_id: 1,
                session_start_time: Time::from_ms_u64(1),
                declared_prefix_tokens: 0,
            };
        }
        let mut worker = worker_with(Rc::clone(&store), config_with_budget(8));

        // The older session arrives at this worker second, but starts first.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.tick(Time::from_ms_u64(20), &mut Vec::new());

        let requests = store.borrow();
        assert!(!requests[RequestId(0)].lifecycle.admitted);
        assert!(requests[RequestId(1)].lifecycle.admitted);
    }

    #[test]
    fn three_requests_all_complete() {
        let store = shared_with(&[(0, 8, 2), (1, 8, 2), (2, 8, 2)]);
        let mut worker = build_barebone_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        for request in [0, 1, 2] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(request)));
        }

        let events = run_to_quiescence(&mut worker, 200);
        assert_eq!(events.len(), 3);
        let store = store.borrow();
        for request in [0, 1, 2] {
            assert!(
                store[RequestId(request)].lifecycle.completed,
                "req {request} should complete"
            );
        }
    }

    #[test]
    fn completed_session_kv_is_reused_without_exceeding_total_attention_capacity() {
        let store = shared_with(&[(0, 20, 2), (1, 30, 2)]);
        {
            let mut requests = store.borrow_mut();
            for request in [RequestId(0), RequestId(1)] {
                requests[request].request.definition.session = SessionInput::Session {
                    session_id: 7,
                    session_start_time: Time::ZERO,
                    declared_prefix_tokens: 100,
                };
            }
        }
        let config = WorkerConfig {
            attn_kv_bytes: 1_000,
            ..WorkerConfig::default()
        };
        let mut worker = worker_with(Rc::clone(&store), config);
        let mut events = Vec::new();

        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        for step in 0..100 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            120,
            "a cold session recomputes its declared prefix"
        );
        assert_eq!(
            store.borrow()[RequestId(0)]
                .telemetry
                .prefix_cache_hit_tokens,
            Some(0),
            "the first request records a resolved cache miss"
        );

        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        for step in 100..200 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(
            store.borrow()[RequestId(1)]
                .progress
                .prefill_tokens_processed,
            30,
            "the same session consumes retained KV and computes only fresh prompt tokens"
        );
        assert_eq!(
            store.borrow()[RequestId(1)]
                .telemetry
                .prefix_cache_hit_tokens,
            Some(100),
            "the second request records the worker-local retained-prefix hit"
        );
        assert_eq!(events.len(), 2);
    }

    #[test]
    fn disabled_prefix_cache_is_a_no_reuse_baseline() {
        let store = shared_with(&[(0, 20, 2), (1, 30, 2)]);
        {
            let mut requests = store.borrow_mut();
            for request in [RequestId(0), RequestId(1)] {
                requests[request].request.definition.session = SessionInput::Session {
                    session_id: 7,
                    session_start_time: Time::ZERO,
                    declared_prefix_tokens: 100,
                };
            }
        }
        let config = WorkerConfig {
            attn_kv_bytes: 1_000,
            prefix_cache: PrefixCacheConfig::Disabled,
            ..WorkerConfig::default()
        };
        let mut worker = worker_with(Rc::clone(&store), config);
        let mut events = Vec::new();

        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        for step in 0..100 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        for step in 100..200 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }

        assert_eq!(
            store.borrow()[RequestId(1)]
                .progress
                .prefill_tokens_processed,
            130,
            "disabled mode recomputes the declared prefix for every request"
        );
        assert_eq!(events.len(), 2);
    }

    fn config_with_budget(max_batch_tokens: u32) -> WorkerConfig {
        WorkerConfig {
            max_batch_tokens: Some(max_batch_tokens),
            ..WorkerConfig::default()
        }
    }

    fn worker_with(store: SharedRequests, config: WorkerConfig) -> BareboneWorker<FakeModel> {
        build_barebone_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    #[test]
    fn budget_admits_multiple_prefills_in_one_iter() {
        let store = shared_with(&[(0, 8, 0), (1, 8, 0), (2, 8, 0), (3, 8, 0)]);
        let mut worker = worker_with(store, config_with_budget(20));
        for request in [0, 1, 2, 3] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(request)));
        }

        worker.form_batch(Time::ZERO);
        assert_eq!(worker.kv_store.prefill_admits(0).count(), 2);
        assert_eq!(worker.admission.queued_requests(), 2);
    }

    #[test]
    fn none_budget_admits_every_fitting_prefill() {
        let store = shared_with(&[(0, 8, 0), (1, 8, 0), (2, 8, 0)]);
        let mut worker = worker_with(store, WorkerConfig::default());
        for request in [0, 1, 2] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(request)));
        }

        worker.form_batch(Time::ZERO);
        assert_eq!(worker.kv_store.prefill_admits(0).count(), 3);
        assert_eq!(worker.admission.queued_requests(), 0);
    }

    #[test]
    fn budget_force_admits_single_overlong_prefill() {
        let store = shared_with(&[(0, 10, 0), (1, 10, 0)]);
        let mut worker = worker_with(store, config_with_budget(4));
        for request in [0, 1] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(request)));
        }

        worker.form_batch(Time::ZERO);
        assert_eq!(worker.kv_store.prefill_admits(0).count(), 1);
        assert_eq!(worker.admission.queued_requests(), 1);
    }

    fn hp_worker(
        store: SharedRequests,
        dp_groups: u16,
        config: WorkerConfig,
    ) -> HpUnifiedWorker<FakeModel> {
        build_hp_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::with_dp_groups(1.0, dp_groups)),
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    #[test]
    fn chunked_prefill_exposes_two_real_8192_token_iterations() {
        let store = shared_with(&[(0, 16_384, 2)]);
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(8_192),
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));

        assert!(worker.form_batch(Time::ZERO));
        let mut first_input = Default::default();
        worker.execution.build_iteration_input(
            &worker.kv_store,
            &worker.context.requests,
            &worker.batch_plan,
            &mut first_input,
        );
        assert_eq!(first_input.groups[0].prefill_chunk_pairs, [(0, 8_192)]);
        worker.admission.complete_iteration(
            &mut worker.kv_store,
            &worker.context,
            &worker.batch_plan,
            &mut Vec::new(),
            Time::from_ms(1.0),
        );
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            8_192
        );
        assert!(store.borrow()[RequestId(0)]
            .telemetry
            .first_output_time
            .is_none());

        assert!(worker.form_batch(Time::from_ms(1.0)));
        let mut second_input = Default::default();
        worker.execution.build_iteration_input(
            &worker.kv_store,
            &worker.context.requests,
            &worker.batch_plan,
            &mut second_input,
        );
        assert_eq!(second_input.groups[0].prefill_chunk_pairs, [(8_192, 8_192)]);
        worker.admission.complete_iteration(
            &mut worker.kv_store,
            &worker.context,
            &worker.batch_plan,
            &mut Vec::new(),
            Time::from_ms(2.0),
        );
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            16_384
        );
        assert!(store.borrow()[RequestId(0)]
            .telemetry
            .first_output_time
            .is_some());
    }

    fn chunked_worker_with(
        store: SharedRequests,
        model: FakeModel,
        config: WorkerConfig,
    ) -> ChunkedPrefillWorker<FakeModel> {
        build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(model),
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    /// Form one iteration at `now`, then complete it 1 ms later.
    fn run_iteration(worker: &mut ChunkedPrefillWorker<FakeModel>, now: Time) {
        assert!(worker.form_batch(now));
        worker.admission.complete_iteration(
            &mut worker.kv_store,
            &worker.context,
            &worker.batch_plan,
            &mut Vec::new(),
            now + Time::from_ms(1.0),
        );
    }

    // ---- prefill schedule interval (vLLM --prefill-schedule-interval) ------

    fn interval_worker(
        store: SharedRequests,
        max_batch_tokens: u32,
    ) -> ChunkedPrefillWorker<FakeModel> {
        chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(max_batch_tokens),
                prefill_schedule_interval: 4,
                ..WorkerConfig::default()
            },
        )
    }

    /// Run one iteration at `ms` and return the single group's prefill chunks.
    fn interval_step(worker: &mut ChunkedPrefillWorker<FakeModel>, ms: f64) -> Vec<(u32, u32)> {
        let pairs = formed_chunk_pairs(worker, Time::from_ms(ms));
        worker.admission.complete_iteration(
            &mut worker.kv_store,
            &worker.context,
            &worker.batch_plan,
            &mut Vec::new(),
            Time::from_ms(ms + 1.0),
        );
        pairs.into_iter().next().unwrap()
    }

    #[test]
    fn a_new_prompt_waits_for_the_next_prefill_step_while_a_decode_runs() {
        let store = shared_with(&[(0, 10, 100), (1, 10, 2)]);
        let mut worker = interval_worker(Rc::clone(&store), 64);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        // Steps 1-3 decode request 0 alone.
        for ms in [1.0, 2.0, 3.0] {
            assert_eq!(interval_step(&mut worker, ms), [], "step at {ms} ms");
        }
        assert_eq!(interval_step(&mut worker, 4.0), [(0, 10)]);
    }

    #[test]
    fn with_nothing_decoding_a_prompt_is_not_throttled() {
        let store = shared_with(&[(0, 10, 1), (1, 10, 1)]);
        let mut worker = interval_worker(Rc::clone(&store), 64);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
        // Request 0 finished at its first token: step 1 has no decode.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        assert_eq!(interval_step(&mut worker, 1.0), [(0, 10)]);
    }

    #[test]
    fn a_waiting_request_lifts_the_throttle_and_a_started_prompt_is_throttled() {
        let store = shared_with(&[(0, 10, 100), (1, 10, 100), (2, 10, 100)]);
        // 11 tokens: one decode row plus one 10-token prompt fill a step.
        let mut worker = interval_worker(Rc::clone(&store), 11);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        for ms in [1.0, 2.0, 3.0] {
            assert_eq!(interval_step(&mut worker, ms), []);
        }
        // Step 4 admits request 1; request 2 is left waiting...
        assert_eq!(interval_step(&mut worker, 4.0), [(0, 10)]);
        // ...so step 5 is not throttled and starts it with what two decodes leave.
        assert_eq!(interval_step(&mut worker, 5.0), [(0, 9)]);
        // Nothing waits now: its last token waits for step 8.
        for ms in [6.0, 7.0] {
            assert_eq!(interval_step(&mut worker, ms), []);
        }
        assert_eq!(interval_step(&mut worker, 8.0), [(9, 1)]);
    }

    #[test]
    fn a_dp_engine_restarts_the_prefill_cadence_after_going_idle() {
        // Round-robin over two ranks: A -> 0, B -> 1, C -> 0, D -> 1.
        let store = shared_with(&[(0, 10, 3), (1, 10, 100), (2, 10, 1), (3, 10, 2)]);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::with_dp_groups(1.0, 2),
            WorkerConfig {
                max_batch_tokens: Some(64),
                prefill_schedule_interval: 4,
                dp_placement: DpPlacement::RoundRobin,
                ..WorkerConfig::default()
            },
        );
        let step = |worker: &mut ChunkedPrefillWorker<FakeModel>, ms: f64| {
            let pairs = formed_chunk_pairs(worker, Time::from_ms(ms));
            worker.admission.complete_iteration(
                &mut worker.kv_store,
                &worker.context,
                &worker.batch_plan,
                &mut Vec::new(),
                Time::from_ms(ms + 1.0),
            );
            pairs
        };
        // First wave: A prefills, decodes twice and finishes; three steps ran.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(step(&mut worker, 0.0), [vec![(0, 10)], vec![]]);
        step(&mut worker, 1.0);
        step(&mut worker, 2.0);
        assert!(store.borrow()[RequestId(0)].lifecycle.completed);

        // Second wave starts at step 0: B and C prefill at once.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert_eq!(step(&mut worker, 10.0), [vec![(0, 10)], vec![(0, 10)]]);
        // D lands on B's rank while B decodes: it waits for the wave's step 4,
        // not the lifetime step 4 (which would be the very next step).
        worker.enqueue(WorkerMsgCommon::Request(RequestId(3)));
        for ms in [11.0, 12.0, 13.0] {
            assert_eq!(step(&mut worker, ms), [vec![], vec![]], "step at {ms} ms");
        }
        assert_eq!(step(&mut worker, 14.0), [vec![], vec![(0, 10)]]);
    }

    // ---- SGLang scheduling (--prefill-decode-interval and friends) ---------

    fn sglang_worker(
        store: SharedRequests,
        max_batch_tokens: u32,
        config: WorkerConfig,
    ) -> ChunkedPrefillWorker<FakeModel> {
        chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(max_batch_tokens),
                prefill_schedule_mode: crate::worker::config::PrefillScheduleMode::Sglang,
                ..config
            },
        )
    }

    #[test]
    fn sglang_owes_decode_rounds_after_each_prefill_even_with_a_backlog() {
        // Same setup as the vLLM backlog test above, interval 2: in SGLang a
        // waiting request does not lift the interval.
        let store = shared_with(&[(0, 10, 100), (1, 10, 100), (2, 10, 100)]);
        let mut worker = sglang_worker(
            Rc::clone(&store),
            11,
            WorkerConfig {
                prefill_schedule_interval: 2,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        // The prefill batch owes the next two rounds to decode.
        for ms in [1.0, 2.0] {
            assert_eq!(interval_step(&mut worker, ms), [], "round at {ms} ms");
        }
        assert_eq!(interval_step(&mut worker, 3.0), [(0, 10)]);
        // Request 2 is still waiting, but this prefill owes two rounds too.
        for ms in [4.0, 5.0] {
            assert_eq!(interval_step(&mut worker, ms), [], "round at {ms} ms");
        }
        assert_eq!(interval_step(&mut worker, 6.0), [(0, 9)]);
    }

    #[test]
    fn sglang_admits_prefill_when_nothing_decodes() {
        // Request 0 finishes at its first token: no decode to protect.
        let store = shared_with(&[(0, 10, 1), (1, 10, 100)]);
        let mut worker = sglang_worker(
            Rc::clone(&store),
            64,
            WorkerConfig {
                prefill_schedule_interval: 4,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        assert_eq!(interval_step(&mut worker, 1.0), [(0, 10)]);
    }

    #[test]
    fn sglang_min_decodes_applies_the_interval_only_to_a_large_enough_batch() {
        let run = |min_decodes: u32| {
            let store = shared_with(&[(0, 10, 100), (1, 10, 100)]);
            let mut worker = sglang_worker(
                Rc::clone(&store),
                64,
                WorkerConfig {
                    prefill_schedule_interval: 4,
                    prefill_schedule_min_decodes: min_decodes,
                    ..WorkerConfig::default()
                },
            );
            worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
            assert_eq!(interval_step(&mut worker, 0.0), [(0, 10)]);
            worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
            interval_step(&mut worker, 1.0)
        };
        // One request decoding: below a minimum of 2, prefill is not deferred.
        assert_eq!(run(2), [(0, 10)]);
        assert_eq!(run(1), []);
        assert_eq!(run(0), []);
    }

    #[test]
    fn shortest_prefill_aging_advances_by_scheduled_chunks() {
        // L (64 tokens) chunks 8 per step for 8 steps. W (7) arrives after one
        // chunk ran and N (5) after two: aged by chunk, W keys 7 + 8 = 15 and
        // N 5 + 16 = 21, so the older W starts first. (Charging L's whole
        // prompt when it was popped would key both at +64 and start N.)
        let store = shared_with(&[(0, 64, 100), (1, 7, 100), (2, 5, 100)]);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(8),
                pending_order: crate::worker::PendingOrderKind::ShortestPrefillFirst,
                pending_order_aging: 1.0,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 8)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        assert_eq!(interval_step(&mut worker, 1.0), [(8, 8)]);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        for (step, ms) in (2..8).zip(2..) {
            assert_eq!(interval_step(&mut worker, f64::from(ms)), [(8 * step, 8)]);
        }
        // L is done: W (7 tokens) starts first. Charging L's whole prompt at
        // pop would start N (5) here.
        let pairs = formed_chunk_pairs(&mut worker, Time::from_ms(8.0));
        assert_eq!(pairs[0].first(), Some(&(0, 7)));
    }

    #[test]
    fn max_running_requests_caps_decoding_plus_started_prefills() {
        // Request 0 decodes once and finishes; 1 and 2 decode for a long time.
        let store = shared_with(&[(0, 10, 2), (1, 10, 100), (2, 10, 100)]);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(64),
                max_running_requests: Some(2),
                ..WorkerConfig::default()
            },
        );
        for id in 0..3 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        // Budget for all three, but the cap admits two.
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10), (0, 10)]);
        // Two running: request 2 waits while request 0 takes its last token.
        assert_eq!(interval_step(&mut worker, 1.0), []);
        assert!(store.borrow()[RequestId(0)].lifecycle.completed);
        // Request 0 is done: one slot frees.
        assert_eq!(interval_step(&mut worker, 2.0), [(0, 10)]);

        // Without the cap all three start at once.
        let store = shared_with(&[(0, 10, 2), (1, 10, 100), (2, 10, 100)]);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(64),
                ..WorkerConfig::default()
            },
        );
        for id in 0..3 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        assert_eq!(interval_step(&mut worker, 0.0), [(0, 10), (0, 10), (0, 10)]);
    }

    /// Form one iteration at `now`; returns each DP group's prefill chunks.
    fn formed_chunk_pairs(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        now: Time,
    ) -> Vec<Vec<(u32, u32)>> {
        assert!(worker.form_batch(now));
        let mut input: crate::arch::UnifiedArchInput = Default::default();
        worker.execution.build_iteration_input(
            &worker.kv_store,
            &worker.context.requests,
            &worker.batch_plan,
            &mut input,
        );
        input
            .groups
            .into_iter()
            .map(|group| group.prefill_chunk_pairs)
            .collect()
    }

    /// A 5000-token prompt queued at 0 ms behind one 1000-token prompt arriving
    /// every ms, each filling an iteration under shortest-prefill-first;
    /// returns the long prompt's prefill tokens processed after 8 iterations.
    fn starved_spf_progress(force_schedule_after: Option<Time>) -> u32 {
        let mut requests = vec![(0, 5_000, 1)];
        requests.extend((1..=8).map(|id| (id, 1_000, 1)));
        let store = shared_with(&requests);
        for id in 1..=8 {
            store.borrow_mut()[RequestId(id)].request.core.arrival_time =
                Time::from_ms(f64::from(id - 1));
        }
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(1_000),
                pending_order: PendingOrderKind::ShortestPrefillFirst,
                force_schedule: force_schedule_after.map(|after| ForceSchedule {
                    after,
                    hits_first: HitsFirst::Off,
                }),
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        for step in 0..8_u32 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(step + 1)));
            run_iteration(&mut worker, Time::from_ms(f64::from(step)));
        }
        let progress = store.borrow()[RequestId(0)]
            .progress
            .prefill_tokens_processed;
        progress
    }

    #[test]
    fn a_request_waiting_past_the_force_bound_leaves_the_spf_queue_first() {
        assert_eq!(starved_spf_progress(None), 0, "SPF alone starves it");
        // Overdue at 3 ms: it starts then and, started, keeps its place.
        assert_eq!(starved_spf_progress(Some(Time::from_ms(3.0))), 5_000);
    }

    /// A 5000-token prompt starts alone under a 2048-token budget; a 500-token
    /// prompt then queues. Returns the next iteration's prefill chunks.
    fn chunks_after_a_short_prompt_queues_behind_a_long_one(
        started_order: StartedOrder,
    ) -> Vec<(u32, u32)> {
        let store = shared_with(&[(0, 5_000, 1), (1, 500, 1)]);
        let mut worker = chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(2_048),
                pending_order: PendingOrderKind::ShortestPrefillFirst,
                started_order,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        run_iteration(&mut worker, Time::ZERO);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        let mut chunks = formed_chunk_pairs(&mut worker, Time::from_ms(1.0)).remove(0);
        chunks.sort_unstable();
        chunks
    }

    #[test]
    fn srpt_runs_a_queued_prompt_shorter_than_the_started_one_first() {
        // vLLM order: the started prompt's 2952 tokens left fill the budget.
        assert_eq!(
            chunks_after_a_short_prompt_queues_behind_a_long_one(StartedOrder::StartOrder),
            [(2_048, 2_048)]
        );
        // srpt: the queued 500 go first; the started prompt takes the rest.
        assert_eq!(
            chunks_after_a_short_prompt_queues_behind_a_long_one(StartedOrder::ShortestRemaining),
            [(0, 500), (2_048, 1_548)]
        );
    }

    #[test]
    fn a_load_budget_follows_each_dp_rank_own_backlog() {
        // Round-robin: rank 0 queues 3000 tokens, rank 1 800.
        let store = shared_with(&[(0, 3_000, 1), (1, 800, 1)]);
        let mut worker = chunked_worker_with(
            store,
            FakeModel::with_dp_groups(1.0, 2),
            WorkerConfig {
                max_batch_tokens: Some(2_048),
                dp_placement: DpPlacement::RoundRobin,
                microbatch_budget: MicrobatchBudget {
                    load: Some(LoadBudget {
                        low_tokens: 512,
                        backlog_lo_tokens: 1_000,
                        backlog_hi_tokens: 5_000,
                    }),
                    ..MicrobatchBudget::default()
                },
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        // Rank 0's backlog is halfway from 1000 to 5000: halfway from 512 to
        // 2048. Rank 1's is below 1000: the floor. One shared backlog (3800)
        // would give both ranks 1459.
        assert_eq!(
            formed_chunk_pairs(&mut worker, Time::ZERO),
            [vec![(0, 1_280)], vec![(0, 512)]]
        );
    }

    #[test]
    fn long_prefill_threshold_lets_a_short_prompt_share_the_iteration() {
        let store = shared_with(&[(0, 16_384, 2), (1, 100, 2)]);
        let mut worker = chunked_worker_with(
            store,
            FakeModel::for_ms(1.0),
            WorkerConfig {
                max_batch_tokens: Some(8_192),
                microbatch_budget: MicrobatchBudget {
                    long_prefill_token_threshold: Some(4_096),
                    ..MicrobatchBudget::default()
                },
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        // Uncapped, the long prompt would take all 8192 and the short one wait.
        assert_eq!(
            formed_chunk_pairs(&mut worker, Time::ZERO),
            [vec![(0, 4_096), (0, 100)]]
        );
    }

    #[test]
    fn chunked_prefill_computes_only_the_fresh_prompt_after_a_pinned_prefix() {
        let store = shared_with(&[(0, 12_000, 2), (1, 12_000, 2)]);
        store.borrow_mut()[RequestId(0)].request.definition.session = SessionInput::PinnedPrefix {
            prefix_tokens: 30_000,
        };
        // Room for the pinned request's 30_000 + 12_000 + 2 context, not for a
        // second request beside it: the prefix counts toward capacity.
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(8_192),
                attn_kv_bytes: 50_000,
                prefix_cache: PrefixCacheConfig::Disabled,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        let mut chunk_pairs = Vec::new();
        for step in 0..2 {
            assert!(worker.form_batch(Time::from_ms(step as f64)));
            let mut input = Default::default();
            worker.execution.build_iteration_input(
                &worker.kv_store,
                &worker.context.requests,
                &worker.batch_plan,
                &mut input,
            );
            chunk_pairs.extend(input.groups[0].prefill_chunk_pairs.iter().copied());
            worker.admission.complete_iteration(
                &mut worker.kv_store,
                &worker.context,
                &worker.batch_plan,
                &mut Vec::new(),
                Time::from_ms(step as f64 + 1.0),
            );
        }
        // Attention sees the pinned prefix as context; only 12_000 tokens run.
        assert_eq!(chunk_pairs, [(30_000, 8_192), (38_192, 3_808)]);
        assert!(!store.borrow()[RequestId(1)].lifecycle.admitted);
        let requests = store.borrow();
        let record = &requests[RequestId(0)];
        assert_eq!(record.progress.prefill_tokens_processed, 12_000);
        assert_eq!(record.telemetry.prefix_cache_hit_tokens, Some(30_000));
        assert!(record.telemetry.first_output_time.is_some());
    }

    /// A chunked-prefill worker over a layout with a one-byte recurrent state
    /// on a `checkpoint_block`-token engine block, or plain per-token KV.
    fn hybrid_chunked_worker(
        store: SharedRequests,
        checkpoint_block: Option<u32>,
    ) -> ChunkedPrefillWorker<FakeModel> {
        hybrid_chunked_worker_aligned(store, checkpoint_block, None)
    }

    fn hybrid_chunked_worker_aligned(
        store: SharedRequests,
        checkpoint_block: Option<u32>,
        prefill_chunk_alignment: Option<crate::worker::config::PrefillChunkAlignment>,
    ) -> ChunkedPrefillWorker<FakeModel> {
        use crate::arch::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart};
        let kv_layout = checkpoint_block.map(|block| {
            KvCacheLayout::new()
                .with_part(KvCachePart::per_token(
                    "kv",
                    1,
                    crate::arch::kv_layout::KvPrecision::FP8_E4M3,
                ))
                .with_part(KvCachePart::per_request(
                    "state",
                    1,
                    crate::arch::kv_layout::KvPrecision::FP8_E4M3,
                ))
                .with_engine(EngineOverhead {
                    block_tokens: Some(block),
                    fixed_device_bytes: 0,
                })
        });
        build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel {
                kv_layout,
                ..FakeModel::for_ms(1.0)
            }),
            store,
            WorkerConfig {
                max_batch_tokens: Some(10),
                prefill_chunk_alignment,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    fn hybrid_chunk_pairs(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        now: Time,
    ) -> Vec<(u32, u32)> {
        assert!(worker.form_batch(now));
        let mut input: crate::arch::UnifiedArchInput = Default::default();
        worker.execution.build_iteration_input(
            &worker.kv_store,
            &worker.context.requests,
            &worker.batch_plan,
            &mut input,
        );
        worker.admission.complete_iteration(
            &mut worker.kv_store,
            &worker.context,
            &worker.batch_plan,
            &mut Vec::new(),
            now,
        );
        input.groups[0].prefill_chunk_pairs.clone()
    }

    #[test]
    fn checkpoint_aligned_chunks_leave_budget_for_a_second_prompt() {
        let store = shared_with(&[(0, 20, 2), (1, 2, 1)]);
        let mut worker = hybrid_chunked_worker(Rc::clone(&store), Some(4));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        // 10 tokens of budget reach context 10; the chunk ends on boundary 8
        // and the short prompt runs to completion in the two left over.
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::ZERO),
            [(0, 8), (0, 2)]
        );
        assert!(store.borrow()[RequestId(1)]
            .telemetry
            .first_output_time
            .is_some());
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(1.0)),
            [(8, 8)]
        );
        // The final chunk crosses no boundary and is not clipped.
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(2.0)),
            [(16, 4)]
        );
        assert!(store.borrow()[RequestId(0)]
            .telemetry
            .first_output_time
            .is_some());
    }

    #[test]
    fn plain_alignment_ignores_the_checkpoint_interval() {
        let store = shared_with(&[(0, 20, 2), (1, 2, 1)]);
        let mut worker = hybrid_chunked_worker_aligned(
            Rc::clone(&store),
            Some(4),
            Some(crate::worker::config::PrefillChunkAlignment::Plain),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        // Same interval as the checkpoint-aligned case, but the chunk spends
        // the whole budget instead of stopping on boundary 8.
        assert_eq!(hybrid_chunk_pairs(&mut worker, Time::ZERO), [(0, 10)]);
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(1.0)),
            [(10, 10)]
        );
    }

    #[test]
    fn without_a_checkpoint_interval_a_partial_chunk_spends_the_whole_budget() {
        let store = shared_with(&[(0, 20, 2), (1, 2, 1)]);
        let mut worker = hybrid_chunked_worker(Rc::clone(&store), None);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        assert_eq!(hybrid_chunk_pairs(&mut worker, Time::ZERO), [(0, 10)]);
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(1.0)),
            [(10, 10)]
        );
        assert_eq!(
            hybrid_chunk_pairs(&mut worker, Time::from_ms(2.0)),
            [(0, 2)]
        );
    }

    fn chunked_worker(
        store: SharedRequests,
        batch_policy: BatchPolicy,
        max_batch_tokens: u32,
    ) -> ChunkedPrefillWorker<FakeModel> {
        build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            store,
            WorkerConfig {
                max_batch_tokens: Some(max_batch_tokens),
                batch_policy,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    fn bounded_future_config(max_batch_tokens: u32, attn_kv_tokens: u64) -> WorkerConfig {
        WorkerConfig {
            attn_kv_bytes: attn_kv_tokens,
            max_batch_tokens: Some(max_batch_tokens),
            batch_policy: BatchPolicy::SeparatePrefillPriority,
            kv_admission: KvAdmissionConfig::BoundedFuture(BoundedFutureKvAdmissionConfig {
                page_size: 1,
                max_future_tokens: 4,
                initial_new_token_ratio: 0.7,
                minimum_new_token_ratio: 0.098,
                new_token_ratio_decay_steps: 600,
                retract_decode_steps: 2,
                retraction_policy: DecodeRetractionPolicy::Length,
            }),
            ..WorkerConfig::default()
        }
    }

    fn form_chunked_input(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        now: Time,
    ) -> crate::arch::UnifiedArchInput {
        assert!(worker.form_batch(now));
        let mut input = Default::default();
        worker.execution.build_iteration_input(
            &worker.kv_store,
            &worker.context.requests,
            &worker.batch_plan,
            &mut input,
        );
        input
    }

    fn complete_chunked_iteration(worker: &mut ChunkedPrefillWorker<FakeModel>, now: Time) {
        worker.admission.complete_iteration(
            &mut worker.kv_store,
            &worker.context,
            &worker.batch_plan,
            &mut Vec::new(),
            now,
        );
    }

    #[test]
    fn separate_prefill_priority_suspends_and_then_resumes_resident_decode() {
        let store = shared_with(&[(0, 4, 5), (1, 16, 1)]);
        let mut worker = chunked_worker(Rc::clone(&store), BatchPolicy::SeparatePrefillPriority, 8);

        // Establish request 0 as a resident decode before request 1 arrives.
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        let first = form_chunked_input(&mut worker, Time::ZERO);
        assert_eq!(first.groups[0].prefill_chunk_pairs, [(0, 4)]);
        assert_eq!(first.groups[0].decode_tokens, 0);
        complete_chunked_iteration(&mut worker, Time::from_ms(1.0));
        let output_before_prefill = store.borrow()[RequestId(0)].progress.output_tokens_emitted;
        assert_eq!(output_before_prefill, 1);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        for (step, prefix) in [(2, 0), (3, 8)] {
            let input = form_chunked_input(&mut worker, Time::from_ms(step as f64));
            assert_eq!(input.groups[0].prefill_chunk_pairs, [(prefix, 8)]);
            assert_eq!(
                input.groups[0].decode_tokens, 0,
                "a SGLang-style prefill iteration excludes resident decode"
            );
            complete_chunked_iteration(&mut worker, Time::from_ms((step + 1) as f64));
            assert_eq!(
                store.borrow()[RequestId(0)].progress.output_tokens_emitted,
                output_before_prefill,
                "excluded decode emits no token while retaining its lifecycle state"
            );
        }

        let decode = form_chunked_input(&mut worker, Time::from_ms(4.0));
        assert!(decode.groups[0].prefill_chunk_pairs.is_empty());
        assert_eq!(decode.groups[0].decode_tokens, 1);
        complete_chunked_iteration(&mut worker, Time::from_ms(5.0));
        assert_eq!(
            store.borrow()[RequestId(0)].progress.output_tokens_emitted,
            output_before_prefill + 1,
            "resident decode resumes when no prefill batch can run"
        );
    }

    #[test]
    fn mix_preserves_shared_prefill_decode_budget_and_progress() {
        let store = shared_with(&[(0, 4, 5), (1, 16, 1)]);
        let mut worker = chunked_worker(Rc::clone(&store), BatchPolicy::Mix, 8);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        let _ = form_chunked_input(&mut worker, Time::ZERO);
        complete_chunked_iteration(&mut worker, Time::from_ms(1.0));
        let output_before_mix = store.borrow()[RequestId(0)].progress.output_tokens_emitted;

        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        let mixed = form_chunked_input(&mut worker, Time::from_ms(2.0));
        assert_eq!(mixed.groups[0].prefill_chunk_pairs, [(0, 7)]);
        assert_eq!(mixed.groups[0].decode_tokens, 1);
        assert_eq!(mixed.groups[0].batch_tokens, 8);
        complete_chunked_iteration(&mut worker, Time::from_ms(3.0));
        assert_eq!(
            store.borrow()[RequestId(0)].progress.output_tokens_emitted,
            output_before_mix + 1
        );
    }

    #[test]
    fn fcfs_retraction_resumes_the_most_recent_preemption_first() {
        // Three requests fit the bounded estimate, then decode growth retracts
        // request 2 and later request 1. SGLang's length policy requeues each
        // behind the waiting set, so 2 resumes first; vLLM's FCFS prepends each
        // preempted request, so 1, preempted last, resumes first.
        for (policy, first_resumed) in [
            (DecodeRetractionPolicy::Length, 2),
            (DecodeRetractionPolicy::Fcfs, 1),
        ] {
            let store = shared_with(&[(0, 4, 20), (1, 4, 20), (2, 4, 20)]);
            let mut config = bounded_future_config(64, 24);
            config.pending_order = crate::worker::admission::PendingOrderKind::Fifo;
            let KvAdmissionConfig::BoundedFuture(bounded) = &mut config.kv_admission else {
                unreachable!("bounded_future_config builds bounded-future admission")
            };
            bounded.retraction_policy = policy;
            let mut worker = build_chunked_prefill_worker(
                WorkerId(0),
                "main",
                Arc::new(FakeModel::for_ms(1.0)),
                Rc::clone(&store),
                config,
                None,
                PoolId(0),
                "test-gpu",
                test_cluster(),
            );
            for id in 0..3 {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            }
            for step in 0..200 {
                worker.tick(Time::from_ms(step as f64), &mut Vec::new());
            }

            let requests = store.borrow();
            let resumed_at = |id: u32| {
                let record = &requests[RequestId(id)];
                assert!(record.lifecycle.completed, "{policy:?}: request {id}");
                assert_eq!(
                    record.telemetry.retraction_count, 1,
                    "{policy:?}: request {id}"
                );
                // The second Prefill stage is the re-prefill after retraction.
                record
                    .lifecycle
                    .stage_log
                    .iter()
                    .filter(|event| event.code == UnifiedStage::Prefill as u16)
                    .nth(1)
                    .expect("a retracted request re-prefills")
                    .time
            };
            let other = 3 - first_resumed;
            assert!(
                resumed_at(first_resumed) < resumed_at(other),
                "{policy:?}: request {first_resumed} must resume before request {other}"
            );
        }
    }

    #[test]
    fn bounded_future_retraction_requeues_reprefills_and_preserves_ttft() {
        // Each request needs 23 KV tokens by completion and therefore fits by
        // itself in 24 tokens. The source-style bounded estimate admits both,
        // then physical decode growth forces the later equal-length request to
        // retract. This exercises the real worker FSM rather than a KV helper.
        let store = shared_with(&[(0, 4, 20), (1, 4, 20)]);
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            bounded_future_config(64, 24),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));

        let mut events = Vec::new();
        for step in 0..100 {
            worker.tick(Time::from_ms(step as f64), &mut events);
            if events.len() == 2 && worker.status().active_requests == 0 {
                break;
            }
        }

        assert_eq!(events.len(), 2, "both requests must drain after requeue");
        let requests = store.borrow();
        let kept = &requests[RequestId(0)];
        let retracted = &requests[RequestId(1)];
        assert!(kept.lifecycle.completed && retracted.lifecycle.completed);
        assert_eq!(kept.progress.output_tokens_emitted, 20);
        assert_eq!(retracted.progress.output_tokens_emitted, 20);
        assert_eq!(kept.telemetry.retraction_count, 0);
        assert_eq!(retracted.telemetry.retraction_count, 1);
        assert_eq!(
            retracted.telemetry.first_output_time,
            Some(Time::from_ms(1.0))
        );
        assert_eq!(retracted.telemetry.reprocessed_prefills.len(), 1);
        let episode = retracted.telemetry.reprocessed_prefills[0];
        assert_eq!(episode.output_tokens_before, 9);
        assert_eq!(episode.prefix_cache_hit_tokens, 0);
        assert_eq!(episode.prefill_tokens_processed, 13);
        assert!(episode.completed);
        assert_eq!(
            retracted
                .lifecycle
                .stage_log
                .iter()
                .map(|event| event.code)
                .collect::<Vec<_>>(),
            vec![
                UnifiedStage::Pending as u16,
                UnifiedStage::Prefill as u16,
                UnifiedStage::Decode as u16,
                UnifiedStage::Pending as u16,
                UnifiedStage::Prefill as u16,
                UnifiedStage::Decode as u16,
                UnifiedStage::Done as u16,
            ],
            "retraction must be an observable decode→queue→prefill→decode episode"
        );
    }

    #[test]
    fn bounded_future_ratio_resets_after_the_worker_becomes_fully_idle() {
        let store = shared_with(&[(0, 4, 3)]);
        let mut config = bounded_future_config(64, 24);
        config.kv_admission = KvAdmissionConfig::BoundedFuture(BoundedFutureKvAdmissionConfig {
            new_token_ratio_decay_steps: 2,
            ..match config.kv_admission {
                KvAdmissionConfig::BoundedFuture(config) => config,
                KvAdmissionConfig::FullFootprint => unreachable!(),
            }
        });
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));

        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.tick(Time::from_ms(1.0), &mut events);
        assert!(
            worker.admission.current_new_token_ratio() < 0.7,
            "the first successful decode-capacity check must decay the ratio"
        );
        for step in 2..10 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }

        assert_eq!(events.len(), 1);
        assert_eq!(worker.status().active_requests, 0);
        assert_eq!(worker.status().queued_requests, 0);
        assert_eq!(worker.admission.current_new_token_ratio(), 0.7);
    }

    #[test]
    #[should_panic(
        expected = "bounded-future KV admission is validated only for one attention partition"
    )]
    fn bounded_future_rejects_unaudited_multi_partition_composition() {
        let _ = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::with_dp_groups(1.0, 2)),
            shared_with(&[]),
            bounded_future_config(64, 24),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
    }

    /// Two partitions; request 0 decodes for a long time on partition 0 while
    /// request 1 finishes on partition 1. Round-robin then sends request 2
    /// back to busy partition 0; vLLM's least-loaded balancer picks idle 1.
    fn third_request_partition(dp_placement: DpPlacement) -> (usize, usize) {
        let store = shared_with(&[(0, 4, 500), (1, 4, 1), (2, 4, 1)]);
        let mut worker = build_chunked_prefill_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::with_dp_groups(1.0, 2)),
            store,
            WorkerConfig {
                max_batch_tokens: Some(64),
                dp_placement,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        let mut events = Vec::new();
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        for step in 0..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(events.len(), 1, "only request 1 has finished");
        assert_eq!(worker.kv_store.decode_members(0).count(), 1);
        assert_eq!(worker.kv_store.decode_members(1).count(), 0);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert!(worker.form_batch(Time::from_ms(20.0)));
        (
            worker.kv_store.prefill_admits(0).count(),
            worker.kv_store.prefill_admits(1).count(),
        )
    }

    #[test]
    fn round_robin_dp_placement_ignores_partition_load() {
        assert_eq!(third_request_partition(DpPlacement::RoundRobin), (1, 0));
    }

    #[test]
    fn vllm_least_loaded_dp_placement_picks_the_idle_partition() {
        assert_eq!(
            third_request_partition(DpPlacement::VllmLeastLoaded),
            (0, 1)
        );
    }

    #[test]
    fn hp_builds_one_partition_per_dp_group() {
        let worker = hp_worker(shared_with(&[]), 2, WorkerConfig::default());
        assert_eq!(worker.kv_store.num_partitions(), 2);
    }

    #[test]
    fn hp_round_robin_spreads_prefills_across_partitions() {
        let store = shared_with(&[(0, 4, 50), (1, 4, 50)]);
        let mut worker = hp_worker(store, 2, WorkerConfig::default());
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        let mut events = Vec::new();
        for step in 0..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }

        let first_partition = worker.kv_store.decode_members(0).count();
        let second_partition = worker.kv_store.decode_members(1).count();
        assert_eq!((first_partition, second_partition), (1, 1));
    }

    #[test]
    fn hp_same_session_returns_to_its_retained_prefix_partition() {
        for max_batch_tokens in [None, Some(256)] {
            let store = shared_with(&[(0, 20, 1), (1, 30, 1)]);
            {
                let mut requests = store.borrow_mut();
                for request in [RequestId(0), RequestId(1)] {
                    requests[request].request.definition.session = SessionInput::Session {
                        session_id: 7,
                        session_start_time: Time::ZERO,
                        declared_prefix_tokens: 100,
                    };
                }
            }
            let config = WorkerConfig {
                attn_kv_bytes: 1_000,
                max_batch_tokens,
                ..WorkerConfig::default()
            };
            let mut worker = hp_worker(Rc::clone(&store), 2, config);

            worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
            let events = run_to_quiescence(&mut worker, 100);
            assert_eq!(events.len(), 1);
            assert_eq!(
                store.borrow()[RequestId(0)]
                    .progress
                    .prefill_tokens_processed,
                120
            );

            // The cold request advanced RR to partition 1. A cache-unaware
            // placement would therefore send this request away from its prefix.
            worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
            assert!(worker.form_batch(Time::from_ms(100.0)));
            assert_eq!(worker.kv_store.prefill_admits(0).count(), 1);
            assert_eq!(worker.kv_store.prefill_admits(1).count(), 0);
            assert_eq!(worker.kv_store.prefill_tokens_to_compute(RequestId(1)), 30);
        }
    }

    #[test]
    fn hp_input_has_one_group_per_partition() {
        let worker = hp_worker(shared_with(&[]), 3, WorkerConfig::default());
        let mut batch_plan = IterBatchPlan::default();
        batch_plan.reset_decode_participation(3, true);
        let mut input = Default::default();
        worker.execution.build_iteration_input(
            &worker.kv_store,
            &worker.context.requests,
            &batch_plan,
            &mut input,
        );
        assert_eq!(input.groups.len(), 3);
    }

    #[test]
    fn hp_all_arrivals_complete() {
        let store = shared_with(&[(0, 4, 2), (1, 4, 2), (2, 4, 2)]);
        let mut worker = hp_worker(store, 2, WorkerConfig::default());
        for request in 0..3 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(request)));
        }

        let mut completed = Vec::new();
        let mut events = Vec::new();
        for step in 0..500 {
            worker.tick(Time::from_ms(step as f64), &mut events);
            for event in events.drain(..) {
                let WorkerEventCommon::RequestComplete { req, .. } = event;
                completed.push(req);
            }
        }
        completed.sort_by_key(|request| request.0);
        assert_eq!(completed, (0..3).map(RequestId).collect::<Vec<_>>());
    }

    #[test]
    fn hp_budget_is_independent_per_partition() {
        let store = shared_with(&[
            (0, 8, 0),
            (1, 8, 0),
            (2, 8, 0),
            (3, 8, 0),
            (4, 8, 0),
            (5, 8, 0),
        ]);
        let config = WorkerConfig {
            max_batch_tokens: Some(16),
            ..WorkerConfig::default()
        };
        let mut worker = hp_worker(store, 2, config);
        for request in 0..6 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(request)));
        }

        worker.form_batch(Time::ZERO);
        assert_eq!(worker.kv_store.prefill_admits(0).count(), 2);
        assert_eq!(worker.kv_store.prefill_admits(1).count(), 2);
        assert_eq!(worker.admission.queued_requests(), 2);
    }

    // ── Per-rank prefix tiers ────────────────────────────────────────────────

    fn as_session(
        store: &SharedRequests,
        id: u32,
        session_id: u32,
        declared: u32,
        arrival_ms: f64,
    ) {
        let mut store = store.borrow_mut();
        let request = &mut store[RequestId(id)].request;
        request.definition.session = SessionInput::Session {
            session_id,
            session_start_time: Time::ZERO,
            declared_prefix_tokens: declared,
        };
        request.core.arrival_time = Time::from_ms(arrival_ms);
    }

    /// 1 B/token, 120 tokens of HBM per rank; each rank's DRAM holds 1000
    /// tokens and reads 1e5 B/s, so 50 tokens take 0.5 ms.
    fn rank_tiers_config() -> WorkerConfig {
        WorkerConfig {
            max_batch_tokens: Some(256),
            attn_kv_bytes: 120,
            prefix_tiers: vec![crate::worker::kv::TierSpec {
                name: "dram",
                capacity_gb: 1e-6,
                read_gb_per_s: 1e-4,
                writes: crate::worker::kv::TierWrites::EveryContext,
            }],
            ..WorkerConfig::default()
        }
    }

    /// Tick at every wakeup, at least 0.1 ms apart, up to `until`.
    fn run_ticks(
        worker: &mut ChunkedPrefillWorker<FakeModel>,
        from: Time,
        until: Time,
        events: &mut Vec<WorkerEventCommon>,
    ) {
        let mut now = from;
        while now <= until {
            let Some(next) = worker.tick(now, events) else {
                break;
            };
            now = next.max(now + Time::from_ms(0.1));
        }
    }

    fn hit(store: &SharedRequests, id: u32) -> Option<u32> {
        store.borrow()[RequestId(id)]
            .telemetry
            .prefix_cache_hit_tokens
    }

    /// Sessions 7 (40 pre-run tokens) and 9 (20) and a standalone 8-token
    /// prompt arrive at 0 ms on one rank. Session 7's read holds the DRAM
    /// channel until 0.4 ms, past a 0.1 ms read-wait bound for session 9.
    /// Returns the standalone prompt's first-token time.
    fn first_token_behind_a_read_past_the_bound(policy: ReadWaitPolicy) -> Time {
        let store = shared_with(&[(0, 4, 1), (1, 2, 1), (2, 8, 1)]);
        as_session(&store, 0, 7, 40, 0.0);
        as_session(&store, 1, 9, 20, 0.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                prefix_tier_warm_start: true,
                prefix_tier_read_wait: Some(ReadWait {
                    max: Time::from_ms(0.1),
                    policy,
                }),
                ..rank_tiers_config()
            },
        );
        let mut events = Vec::new();
        for id in 0..3 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        run_ticks(&mut worker, Time::ZERO, Time::from_ms(20.0), &mut events);
        assert_eq!(events.len(), 3, "{policy:?}");
        for (id, tokens) in [(0, 40), (1, 20)] {
            assert_eq!(hit(&store, id), Some(tokens), "{policy:?}");
        }
        let first_token = store.borrow()[RequestId(2)]
            .telemetry
            .first_output_time
            .expect("the standalone prompt finishes");
        first_token
    }

    #[test]
    fn a_rank_passes_over_a_read_past_the_bound_for_the_request_behind() {
        // Session 9 is passed over, holding nothing; the prompt runs at 0 ms.
        assert_eq!(
            first_token_behind_a_read_past_the_bound(ReadWaitPolicy::PassOver),
            Time::from_ms(1.0)
        );
    }

    #[test]
    fn a_rank_blocks_at_a_read_past_the_bound_under_the_block_policy() {
        // Session 9 stops admission until its read would start within the
        // bound: the tick at 0.3 ms, 0.1 ms before session 7's read lands.
        assert_eq!(
            first_token_behind_a_read_past_the_bound(ReadWaitPolicy::Block),
            Time::from_ms(1.3)
        );
    }

    #[test]
    fn a_rank_reads_an_evicted_session_back_from_its_dram() {
        // Session 7 round 0 (50 tokens), a 100-token prompt that evicts it from
        // HBM, then round 1 declaring 51 tokens, 50 of them with KV in DRAM.
        let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 51, 10.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            rank_tiers_config(),
        );
        let mut events = Vec::new();
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        run_ticks(&mut worker, Time::ZERO, Time::from_ms(4.0), &mut events);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        run_ticks(
            &mut worker,
            Time::from_ms(4.0),
            Time::from_ms(9.0),
            &mut events,
        );
        assert_eq!(events.len(), 2);

        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        assert_eq!(worker.status().queued_requests, 1);
        // Nothing runs until the read lands.
        assert_eq!(
            worker.tick(Time::from_ms(10.0), &mut events),
            Some(Time::from_ms(10.5))
        );
        assert_eq!(worker.status().queued_requests, 1);
        run_ticks(
            &mut worker,
            Time::from_ms(10.5),
            Time::from_ms(20.0),
            &mut events,
        );
        assert_eq!(events.len(), 3);
        assert_eq!(hit(&store, 2), Some(50));
    }

    #[test]
    fn without_tiers_the_evicted_session_is_computed() {
        let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 51, 10.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::for_ms(1.0),
            WorkerConfig {
                prefix_tiers: Vec::new(),
                ..rank_tiers_config()
            },
        );
        let mut events = Vec::new();
        for (id, from) in [(0, 0.0), (1, 4.0), (2, 10.0)] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            run_ticks(
                &mut worker,
                Time::from_ms(from),
                Time::from_ms(from + 5.0),
                &mut events,
            );
        }
        assert_eq!(events.len(), 3);
        assert_eq!(hit(&store, 2), Some(0));
    }

    #[test]
    fn each_rank_reads_from_its_own_tiers() {
        // Two ranks, round robin: session 7 runs on rank 0 and session 9 on
        // rank 1; each is evicted by a 100-token prompt on its rank, and each
        // later round reads its context back from its own rank's DRAM.
        let store = shared_with(&[
            (0, 50, 1),
            (1, 50, 1),
            (2, 100, 1),
            (3, 100, 1),
            (4, 4, 1),
            (5, 4, 1),
        ]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 1, 9, 0, 0.0);
        as_session(&store, 4, 7, 51, 10.0);
        as_session(&store, 5, 9, 51, 10.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::with_dp_groups(1.0, 2),
            rank_tiers_config(),
        );
        let mut events = Vec::new();
        for (ids, from) in [([0, 1], 0.0), ([2, 3], 4.0), ([4, 5], 10.0)] {
            for id in ids {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            }
            run_ticks(
                &mut worker,
                Time::from_ms(from),
                Time::from_ms(from + 5.0),
                &mut events,
            );
        }
        assert_eq!(events.len(), 6);
        assert_eq!((hit(&store, 4), hit(&store, 5)), (Some(50), Some(50)));
        // Each read used its own rank's DRAM channel: both landed together.
        assert_eq!(
            store.borrow()[RequestId(4)].telemetry.first_output_time,
            store.borrow()[RequestId(5)].telemetry.first_output_time,
        );
    }

    #[test]
    fn decode_elsewhere_on_a_dp_rank_keeps_the_session_on_it() {
        // Round 0 of session 7 has 5 target outputs and lands on rank 0; a
        // standalone prompt takes rank 1; round 1 finds the 54 tokens with KV
        // (all but the last output) back on rank 0.
        let store = shared_with(&[(0, 50, 5), (1, 8, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 55, 10.0);
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel::with_dp_groups(1.0, 2),
            WorkerConfig {
                external_decode: true,
                ..rank_tiers_config()
            },
        );
        let mut events = Vec::new();
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        run_ticks(&mut worker, Time::ZERO, Time::from_ms(9.0), &mut events);
        assert_eq!(events.len(), 2);
        assert_eq!(
            store.borrow()[RequestId(0)].progress.output_tokens_emitted,
            1
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        run_ticks(
            &mut worker,
            Time::from_ms(10.0),
            Time::from_ms(20.0),
            &mut events,
        );
        assert_eq!(events.len(), 3);
        assert_eq!(hit(&store, 2), Some(54));
    }

    #[test]
    fn hits_first_when_at_risk_reads_a_rank_context_first_only_while_it_is_at_risk() {
        // One rank, 120 tokens of HBM, a 64-token budget. Sessions 7 (50
        // tokens) and 8 (100) run and are written through DRAM; HBM keeps
        // only session 8. At 10 ms a 100-token prompt of session 9 (arrived
        // 4 ms) is overdue and session 7's round 1 (9 ms) is not. Oldest first
        // runs the prompt; written through a 150-token DRAM it evicts session
        // 7, so round 1 recomputes: the gated split reads it first. In a
        // 500-token DRAM nothing is at risk: the gate keeps oldest first and
        // round 1 still finds its context after the prompt.
        for (dram_tokens, order, hit_tokens, round1_first) in [
            (150, HitsFirst::Off, 0, false),
            (150, HitsFirst::Always, 50, true),
            (150, HitsFirst::WhenAtRisk, 50, true),
            (500, HitsFirst::Always, 50, true),
            (500, HitsFirst::WhenAtRisk, 50, false),
        ] {
            let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 100, 1), (3, 4, 1)]);
            as_session(&store, 0, 7, 0, 0.0);
            as_session(&store, 1, 8, 0, 3.0);
            as_session(&store, 2, 9, 0, 4.0);
            as_session(&store, 3, 7, 51, 9.0);
            let mut config = rank_tiers_config();
            config.max_batch_tokens = Some(64);
            config.prefix_tiers[0].capacity_gb = f64::from(dram_tokens) * 1e-9;
            let mut worker = chunked_worker_with(
                Rc::clone(&store),
                FakeModel::for_ms(1.0),
                WorkerConfig {
                    pending_order: PendingOrderKind::ShortestPrefillFirst,
                    started_order: StartedOrder::ShortestRemaining,
                    force_schedule: Some(ForceSchedule {
                        after: Time::from_ms(5.0),
                        hits_first: order,
                    }),
                    ..config
                },
            );
            let label = format!("DRAM {dram_tokens}, {order:?}");
            let mut events = Vec::new();
            worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
            run_ticks(&mut worker, Time::ZERO, Time::from_ms(2.9), &mut events);
            worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
            run_ticks(
                &mut worker,
                Time::from_ms(3.0),
                Time::from_ms(9.0),
                &mut events,
            );
            assert_eq!(events.len(), 2, "{label}");
            let round1 = store.borrow()[RequestId(3)].request.definition.session;
            assert_eq!(
                worker.kv_store.resident_prefix_tokens(4, round1),
                0,
                "{label}"
            );
            assert_eq!(
                worker.kv_store.reusable_prefix_tokens(0, 4, round1),
                50,
                "{label}"
            );
            worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
            worker.enqueue(WorkerMsgCommon::Request(RequestId(3)));
            run_ticks(
                &mut worker,
                Time::from_ms(10.0),
                Time::from_ms(80.0),
                &mut events,
            );
            let done: Vec<RequestId> = events
                .iter()
                .map(|event| {
                    let WorkerEventCommon::RequestComplete { req, .. } = event;
                    *req
                })
                .collect();
            assert_eq!(done.len(), 4, "{label}");
            assert_eq!(hit(&store, 3), Some(hit_tokens), "{label}");
            let position = |id| done.iter().position(|&request| request == RequestId(id));
            assert_eq!(position(3) < position(2), round1_first, "{label}: {done:?}");
        }
    }

    #[test]
    fn a_hybrid_rank_stages_its_read_through_the_loading_area() {
        // A 1-token KV byte and a 10-byte recurrent state resumed at the
        // context's end. Session 7's 50-token round is evicted from HBM; its
        // next round reads the 50 tokens and the state back through HBM's
        // loading area and resumes at its end.
        let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 51, 10.0);
        let layout = crate::arch::kv_layout::KvCacheLayout::new()
            .with_part(crate::arch::kv_layout::KvCachePart::per_token(
                "kv",
                1,
                crate::arch::kv_layout::KvPrecision::FP8_E4M3,
            ))
            .with_part(crate::arch::kv_layout::KvCachePart::per_request(
                "gdn",
                10,
                crate::arch::kv_layout::KvPrecision::FP8_E4M3,
            ));
        let mut worker = chunked_worker_with(
            Rc::clone(&store),
            FakeModel {
                kv_layout: Some(layout),
                ..FakeModel::for_ms(1.0)
            },
            WorkerConfig {
                attn_kv_bytes: 200,
                prefix_resume_points: Some(crate::worker::kv::PrefixResumePoints::ContextEnd),
                prefill_chunk_alignment: Some(crate::worker::config::PrefillChunkAlignment::Plain),
                prefix_tier_loading_area: 0.4,
                ..rank_tiers_config()
            },
        );
        assert!(worker.kv_store.stages_tier_reads());
        let mut events = Vec::new();
        for (id, from) in [(0, 0.0), (1, 4.0), (2, 10.0)] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            run_ticks(
                &mut worker,
                Time::from_ms(from),
                Time::from_ms(from + 5.0),
                &mut events,
            );
        }
        assert_eq!(events.len(), 3);
        assert_eq!(hit(&store, 2), Some(50));
    }
}
