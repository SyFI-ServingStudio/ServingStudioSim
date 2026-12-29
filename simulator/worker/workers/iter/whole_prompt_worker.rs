//! `WholePromptWorker`: serves requests from their first token to their last,
//! computing each prompt whole in one iteration.
//!
//! The whole flow is here, one iteration at a time: settle the batch that
//! ended, form the next, run it. `barebone` and `hp_unified` are this worker
//! with one KV partition and with one per attention-DP group.
//!
//! Requests wait in one queue and get a partition when they start. Running
//! decodes always run; prompts start in queue order until the head does not
//! fit its partition's token budget or KV.

use common::{SessionInput, Time, WorkerId};
use contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::worker::admission::request_steps::{
    finish_prefill, starts_left, new_candidate, record_admission, record_chunk, LifecycleStages,
};
use crate::worker::admission::{
    advance_one_token, prefill_fits_budget, EnqueueSequence, LoadBalance, PendingOrder,
    PendingOrderPolicy,
};
use crate::worker::execution::{IterModelExecution, UnifiedIterExecution};
use crate::worker::iter_worker::IterWorker;
use crate::worker::kv::KvCacheStore;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{IterBatchPlan, WorkerEventCommon, WorkerMsgCommon, WorkerStatus};

const STAGES: LifecycleStages = LifecycleStages::UNIFIED;

pub struct WholePromptWorker<M: IterwiseUnifiedModel> {
    pub(super) context: WorkerContext,
    pub(super) kv_store: KvCacheStore,
    pub(super) execution: UnifiedIterExecution<M>,
    pub(super) queue: PendingOrder,
    pub(super) enqueue_sequence: EnqueueSequence,
    pub(super) balance: LoadBalance,
    /// Tokens one iteration may run on a partition; one longer prompt may
    /// still run alone beside the decodes.
    pub(super) max_batch_tokens: u32,
    /// The most requests one partition runs at once
    /// (`WorkerConfig::max_num_seqs`).
    pub(super) max_running_requests: Option<u32>,
    pub(super) batch_plan: IterBatchPlan,
    pub(super) input: UnifiedArchInput,
    pub(super) iterations: u64,
    /// When the batch on the GPU ends.
    pub(super) compute_end: Option<Time>,
}

impl<M: IterwiseUnifiedModel> WholePromptWorker<M> {
    /// Start every waiting prompt that fits; `false`: nothing can run.
    fn form_batch(&mut self, now: Time) -> bool {
        let partitions = self.kv_store.num_partitions();
        self.batch_plan.reset_decode_participation(partitions, true);
        let mut started_tokens = vec![0u32; partitions];
        while let Some((partition, tokens)) = self.start_head(&started_tokens, now) {
            started_tokens[partition] += tokens;
        }
        self.kv_store.drain_ready();
        let runs = (0..partitions as u16).any(|partition| {
            self.kv_store.has_live_decode(partition) || self.kv_store.has_prefill_admit(partition)
        });
        self.iterations += u64::from(runs);
        runs
    }

    /// Start the head of the queue if it fits; returns its partition and the
    /// prompt tokens it computes. A blocked head blocks the queue.
    fn start_head(&mut self, started_tokens: &[u32], now: Time) -> Option<(usize, u32)> {
        // Every start can evict, and so change what the next head would reuse.
        self.queue.refresh_head(&mut |candidate| {
            self.kv_store
                .resident_prefix_tokens(candidate.fresh_prompt_tokens, candidate.session_input)
        });
        let candidate = self.queue.peek()?;
        // A session goes where its context is, even when it has to wait there:
        // a second copy elsewhere would cost more.
        let partition = self
            .kv_store
            .retained_prefix_partition(candidate.session_input)
            .unwrap_or_else(|| self.balance.choose(started_tokens.len()) as u16);
        if starts_left(self.max_running_requests, &self.kv_store, partition) == 0 {
            return None;
        }
        let resolved = self.kv_store.preview_prefill_context(
            partition,
            candidate.fresh_prompt_tokens,
            candidate.session_input,
        );
        let tokens = resolved.prefill_tokens_to_compute();
        if !prefill_fits_budget(
            self.max_batch_tokens,
            self.kv_store.live_decode_count(partition),
            started_tokens[usize::from(partition)],
            tokens,
        ) {
            return None;
        }
        let footprint = self.kv_store.footprint(
            candidate.request_id,
            resolved.post_prefill_context_tokens(),
            candidate.remaining_output_tokens,
        );
        if !self.kv_store.fits(partition, &footprint) {
            return None;
        }
        self.queue.pop();
        self.kv_store.reserve_prefill_context(
            candidate.request_id,
            partition,
            resolved,
            footprint,
            now,
        );
        record_admission(&self.context, candidate, resolved, STAGES, now);
        Some((usize::from(partition), tokens))
    }

    /// Run the batch just formed; returns when it ends.
    fn run_batch(&mut self, now: Time) -> Time {
        self.execution.build_iteration_input(
            &self.kv_store,
            &self.context.requests,
            &self.batch_plan,
            &mut self.input,
        );
        now + self
            .execution
            .evaluate_iteration(&self.input, self.iterations, now)
    }

    /// The batch ended: emit its tokens, then release what finished.
    fn settle(&mut self, events: &mut Vec<WorkerEventCommon>, now: Time) {
        for partition in 0..self.kv_store.num_partitions() as u16 {
            let mut finished = Vec::new();
            advance_one_token(
                &mut self.kv_store,
                partition,
                &self.context,
                &mut finished,
                STAGES.done,
                now,
            );
            let prefilled: Vec<_> = self.kv_store.prefill_admits(partition).collect();
            self.kv_store.clear_prefill_admits(partition);
            for request in prefilled {
                let tokens = self.kv_store.prefill_tokens_to_compute(request);
                record_chunk(
                    &mut self.context.requests.borrow_mut()[request],
                    tokens,
                    false,
                );
                if finish_prefill(
                    &mut self.kv_store,
                    &self.context,
                    request,
                    partition,
                    false,
                    STAGES,
                    now,
                ) {
                    finished.push(request);
                }
            }
            for request in finished {
                self.kv_store
                    .release_retaining_prefix(request, partition, now);
                events.push(WorkerEventCommon::RequestComplete {
                    worker: self.context.id,
                    req: request,
                });
            }
            self.kv_store.sample_submit(partition, now);
        }
    }
}

impl<M: IterwiseUnifiedModel> IterWorker for WholePromptWorker<M> {
    type Msg = WorkerMsgCommon;
    type Event = WorkerEventCommon;

    fn id(&self) -> WorkerId {
        self.context.id
    }

    fn enqueue(&mut self, WorkerMsgCommon::Request(request): WorkerMsgCommon) {
        let candidate = new_candidate(
            &mut self.enqueue_sequence,
            &self.kv_store,
            &self.context,
            request,
            STAGES.pending,
        );
        self.queue.push(candidate);
    }

    fn tick(&mut self, now: Time, events: &mut Vec<WorkerEventCommon>) -> Option<Time> {
        if let Some(end) = self.compute_end {
            if now < end {
                return Some(end);
            }
            self.compute_end = None;
            self.settle(events, now);
        }
        if self.form_batch(now) {
            self.compute_end = Some(self.run_batch(now));
            return self.compute_end;
        }
        let status = self.status();
        (status.active_requests > 0 || status.queued_requests > 0).then_some(now)
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus {
            queued_requests: self.queue.len() as u32,
            active_requests: (0..self.kv_store.num_partitions() as u16)
                .map(|partition| self.kv_store.status_active(partition))
                .sum(),
        }
    }

    fn retained_prefix_tokens(&self, session_input: SessionInput) -> u32 {
        self.kv_store.retained_prefix_tokens(session_input)
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use common::{PoolId, RequestId, SharedRequests};
    use contract::IterwiseUnifiedModel;
    use crate::test_helpers::{shared_with, test_cluster, FakeModel};
    use crate::worker::kv::PrefixCacheConfig;
    use crate::worker::types::WorkerConfig;
    use crate::worker::workers::iter::build_whole_prompt_worker;

    fn run_to_quiescence<M: IterwiseUnifiedModel>(
        worker: &mut WholePromptWorker<M>,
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
        let mut worker = build_whole_prompt_worker(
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
                prefix_source: None,
            };
            requests[RequestId(1)].request.definition.session = SessionInput::Session {
                session_id: 1,
                session_start_time: Time::from_ms_u64(1),
                declared_prefix_tokens: 0,
                prefix_source: None,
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
        let mut worker = build_whole_prompt_worker(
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
                    prefix_source: None,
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
                    prefix_source: None,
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

    fn worker_with(store: SharedRequests, config: WorkerConfig) -> WholePromptWorker<FakeModel> {
        build_whole_prompt_worker(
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
    fn the_workers_running_cap_bounds_what_starts() {
        let rows = [(0, 8, 3), (1, 8, 3), (2, 8, 3)];
        let store = shared_with(&rows);
        let mut worker = build_whole_prompt_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig { max_num_seqs: Some(2), ..WorkerConfig::default() },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        for (id, ..) in rows {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        let mut most = 0;
        for tick in 0..40 {
            worker.tick(Time::from_ms(f64::from(tick)), &mut Vec::new());
            most = most.max(worker.kv_store.status_active(0));
        }
        assert_eq!(most, 2);
        let store = store.borrow();
        assert!(rows
            .iter()
            .all(|&(id, ..)| store[RequestId(id)].lifecycle.completed));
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
        assert_eq!(worker.status().queued_requests, 2);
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
        assert_eq!(worker.status().queued_requests, 0);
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
        assert_eq!(worker.status().queued_requests, 1);
    }

    fn hp_worker(
        store: SharedRequests,
        dp_groups: u16,
        config: WorkerConfig,
    ) -> WholePromptWorker<FakeModel> {
        build_whole_prompt_worker(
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
                        prefix_source: None,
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
        assert_eq!(worker.status().queued_requests, 2);
    }
}
