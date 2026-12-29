//! `PipelineHeadWorker<M>` — stage 0 of a pipeline-parallel replica.
//!
//! Owns: request admission and KV for the whole pipeline, microbatch formation,
//! stage 0's compute timeline, the in-flight window, and request completion.
//! Does not own: later stages' compute or the activation transfers between
//! stages (each follower pulls its own input), or routing (L6).
//!
//! Cadence. Stage 0 runs one microbatch at a time. It forms the next one when it
//! is idle and fewer than `pipeline_depth` microbatches are in flight, so at most
//! one microbatch per stage exists, as in vLLM's batch queue. It starts that
//! microbatch at the exact time the state allowing it arose (stage 0's finish,
//! an exit, or a request's arrival tick), so stage 0, like the followers, is
//! not rounded to the simulator tick. A microbatch may mix
//! prefill chunks and decode steps; admission writes which resident decodes it
//! carries into the batch plan. When stage 0 finishes, the shell emits
//! `MicrobatchLaunched` and L6 hands the microbatch to stage 1. When the last
//! stage finishes, L6 sends `MicrobatchExit` back here.
//!
//! Invariants:
//! - `in_flight` holds one ticket per formed microbatch, in formation order,
//!   including the one stage 0 is computing. Exits arrive in the same order,
//!   because every stage is FIFO.
//! - Prefill progress is committed at formation. Token emission, decode KV
//!   advance, the Done stage, and KV release happen at exit, stamped with the
//!   exact exit time. A request has at most one microbatch in flight once its
//!   prompt is fully scheduled.
//! - A head blocked on the in-flight window or on KV has no wakeup: only an exit,
//!   a new request or a PD release can unblock it, and L6 ticks it on every
//!   message.
//!
//! As a PD prefill (the lifecycle's `with_pd_handoff`), a request whose prompt
//! exits with outputs left is handed off rather than completed: the head emits
//! `PrefillDone` with each stage's slice of the context after the exit's
//! completions, and holds the context until L6 routes the decode side's pull
//! acknowledgement back as `ReleaseKv`. Releases are applied before exits, at
//! the time the pull landed, so the KV they free is sampled in time order and
//! the next formation may start from that time.
//!
//! With a write-back (the lifecycle's `with_pd_writeback`) L6 routes a
//! decode's `Writeback` of a finished round here. Each tick, after releases,
//! exits and tier reads, and before any formation (which may then hit the
//! landed rounds), the admission puts the write-backs landed by now into the
//! DRAM tier and starts the ones that arrived, each at its arrival: a
//! write-back holds nothing on the head, so it never waits. The head emits
//! `WritebackLanded` for each landed (or foreign) one, for L6 to free the
//! decode's copy, and wakes at the next landing.
//!
//! Reading order: state types → struct → construction → `IterWorker` → message
//! handlers → tick (exits, stage-0 completion, formation) → wakeup → tests.

use std::collections::VecDeque;
use std::rc::Rc;

use common::{RequestId, Time, WorkerId};
use contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::worker::admission::pipeline::MicrobatchTicket;
use crate::worker::admission::{EarlyHandoffNote, LandedWriteback, PipelineAdmission, PrefillHandoff};
use crate::worker::execution::{IterModelExecution, UnifiedIterExecution};
use crate::worker::iter_worker::IterWorker;
use crate::worker::kv::{KvCacheStore, TierBytes};
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{
    DecodeWriteback, IterBatchPlan, PipelineHeadEvent, PipelineHeadMsg, PipelineMicrobatch,
    WorkerStatus,
};

/// Activation size and depth of the pipeline this head feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineLayout {
    /// Number of stages, and so the maximum number of microbatches in flight.
    pub depth: u16,
    /// Bytes one token's activations occupy between two stages.
    pub activation_bytes_per_token: u64,
    /// What each GPU stores in and reads from a host tier
    /// ([`TierBytes::of_stages`]).
    pub tier_bytes: TierBytes,
}

struct ComputingMicrobatch {
    microbatch: PipelineMicrobatch,
    compute_end: Time,
}

pub struct PipelineHeadWorker<M: IterwiseUnifiedModel> {
    context: WorkerContext,
    kv_store: KvCacheStore,
    admission: PipelineAdmission,
    execution: UnifiedIterExecution<M>,
    layout: PipelineLayout,
    /// Communication group the next stage pulls stage 0's output from.
    send_gid: u16,
    /// Per rank, where its handed-off contexts are sent from.
    rank_send_gids: Rc<[u16]>,
    /// The decodes the microbatch being formed carries, for input lowering.
    batch_plan: IterBatchPlan,
    next_microbatch: u64,
    computing: Option<ComputingMicrobatch>,
    /// Virtual-stage back dispatch: the back pass formed with the front stage
    /// 0 is computing, run on this GPU right after it as its own unit.
    pending_back: Option<(u64, UnifiedArchInput)>,
    /// Run a microbatch's back pass as its own work unit (`front` then
    /// `back` on every GPU, each unit FIFO through the stages) instead of
    /// inside the front's stage steps; the window then counts units, up to
    /// two per stage.
    split_back: bool,
    in_flight: VecDeque<(u64, MicrobatchTicket)>,
    /// Exits received since the last tick.
    exits: Vec<(u64, Time)>,
    /// PD prefill: pulls acknowledged since the last tick, with when each landed.
    releases: Vec<(RequestId, Time)>,
    /// Whether a request arrived since the last tick.
    request_arrived: bool,
    /// Latest time anything the next formation depends on changed: stage 0
    /// finishing, a microbatch exiting, or a request arriving (at the tick that
    /// delivered it). Nothing changes between this and `now`, so the next
    /// microbatch forms and starts here, not on the tick grid.
    state_changed_at: Time,
    completed: Vec<RequestId>,
    handed_off: Vec<PrefillHandoff>,
    /// `pd_early_handoff`: last chunks of the microbatches formed this tick,
    /// and their events, emitted at the tick's end.
    early_notes: Vec<EarlyHandoffNote>,
    early_events: Vec<PipelineHeadEvent>,
    /// PD write-back: whether a decode's write-back arrived since the last tick.
    writeback_arrived: bool,
    landed_writebacks: Vec<LandedWriteback>,
}

impl<M: IterwiseUnifiedModel> PipelineHeadWorker<M> {
    pub(super) fn from_components(
        context: WorkerContext,
        kv_store: KvCacheStore,
        admission: PipelineAdmission,
        execution: UnifiedIterExecution<M>,
        layout: PipelineLayout,
        send_gid: u16,
    ) -> Self {
        assert!(layout.depth > 0, "a pipeline needs at least one stage");
        let mut batch_plan = IterBatchPlan::default();
        batch_plan.reset_decode_participation(kv_store.num_partitions(), false);
        Self {
            context,
            kv_store,
            admission,
            execution,
            layout,
            send_gid,
            rank_send_gids: Rc::from([send_gid]),
            batch_plan,
            next_microbatch: 1,
            computing: None,
            pending_back: None,
            split_back: false,
            in_flight: VecDeque::new(),
            exits: Vec::new(),
            releases: Vec::new(),
            request_arrived: false,
            state_changed_at: Time::ZERO,
            completed: Vec::new(),
            handed_off: Vec::new(),
            early_notes: Vec::new(),
            early_events: Vec::new(),
            writeback_arrived: false,
            landed_writebacks: Vec::new(),
        }
    }

    pub fn send_gid(&self) -> u16 {
        self.send_gid
    }

    /// The groups the ranks' handed-off contexts are sent from.
    pub(super) fn with_rank_send_gids(mut self, groups: Rc<[u16]>) -> Self {
        self.rank_send_gids = groups;
        self
    }

    pub(super) fn rank_send_gids(&self) -> Rc<[u16]> {
        Rc::clone(&self.rank_send_gids)
    }

    /// Dispatch back passes as their own units (virtual stages).
    pub(super) fn with_split_back(mut self) -> Self {
        self.split_back = true;
        self
    }

    /// Units the head may keep in flight: one per stage, or one per virtual
    /// stage (front and back on each GPU) under split back dispatch.
    fn window(&self) -> usize {
        usize::from(self.layout.depth) * if self.split_back { 2 } else { 1 }
    }
}

impl<M: IterwiseUnifiedModel> IterWorker for PipelineHeadWorker<M> {
    type Msg = PipelineHeadMsg;
    type Event = PipelineHeadEvent;

    fn id(&self) -> WorkerId {
        self.context.id
    }

    fn enqueue(&mut self, msg: Self::Msg) {
        match msg {
            PipelineHeadMsg::Request(request) => self.on_msg_request(request),
            PipelineHeadMsg::MicrobatchExit { microbatch, at } => {
                self.on_msg_microbatch_exit(microbatch, at)
            }
            PipelineHeadMsg::ReleaseKv { req, at } => self.on_msg_release_kv(req, at),
            PipelineHeadMsg::Writeback(writeback) => self.on_msg_writeback(writeback),
        }
    }

    fn tick(&mut self, now: Time, events: &mut Vec<Self::Event>) -> Option<Time> {
        self.tick_inner(now, events)
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus {
            queued_requests: self.admission.queued_requests(),
            active_requests: (0..self.kv_store.num_partitions() as u16)
                .map(|partition| self.kv_store.status_active(partition))
                .sum(),
        }
    }

    fn retained_prefix_tokens(&self, session_input: common::SessionInput) -> u32 {
        self.kv_store.retained_prefix_tokens(session_input)
    }
}

impl<M: IterwiseUnifiedModel> PipelineHeadWorker<M> {
    fn on_msg_request(&mut self, request: RequestId) {
        self.admission
            .accept_request(&self.kv_store, request, &self.context);
        self.request_arrived = true;
    }

    fn on_msg_microbatch_exit(&mut self, microbatch: u64, at: Time) {
        self.exits.push((microbatch, at));
    }

    fn on_msg_release_kv(&mut self, request: RequestId, at: Time) {
        self.releases.push((request, at));
    }

    fn on_msg_writeback(&mut self, writeback: DecodeWriteback) {
        self.admission.lifecycle.accept_writeback(writeback);
        self.writeback_arrived = true;
    }

    fn tick_inner(&mut self, now: Time, events: &mut Vec<PipelineHeadEvent>) -> Option<Time> {
        if std::mem::take(&mut self.request_arrived) {
            self.state_changed_at = self.state_changed_at.max(now);
        }
        // A balanced-retention pull that landed by now changes what can form.
        let landing = self.admission.lifecycle.next_landing();
        if let Some(landing) = landing.filter(|&at| at <= now) {
            self.state_changed_at = self.state_changed_at.max(landing);
        }
        // Releases, then exits: both free KV the next formation may need, and
        // a release landed at an earlier tick than any exit not yet taken in,
        // so KV samples stay in time order.
        self.release_pulled_contexts();
        self.complete_exited_microbatches(events);
        // A landed read can be admitted from its landing on.
        if let Some(landed) = self.admission.lifecycle.land_reads(&mut self.kv_store, now) {
            self.state_changed_at = self.state_changed_at.max(landed);
        }
        self.advance_writebacks(now, events);
        loop {
            let mut progressed = false;
            if self
                .computing
                .as_ref()
                .is_some_and(|computing| now >= computing.compute_end)
            {
                let ComputingMicrobatch {
                    mut microbatch,
                    compute_end,
                } = self.computing.take().unwrap();
                microbatch.ready_at = compute_end;
                self.state_changed_at = self.state_changed_at.max(compute_end);
                events.push(PipelineHeadEvent::MicrobatchLaunched {
                    worker: self.context.id,
                    microbatch,
                });
                // The back unit formed with that front runs next on this GPU.
                if let Some((id, input)) = self.pending_back.take() {
                    self.computing = Some(self.launch_unit(id, input, compute_end));
                }
                progressed = true;
            }
            let start = self.state_changed_at;
            debug_assert!(start <= now, "formation state changed after now");
            if self.computing.is_none()
                && self.in_flight.len() < self.window()
                && self.admission.form_microbatch(
                    &mut self.kv_store,
                    &self.context,
                    &mut self.batch_plan,
                    start,
                )
            {
                self.computing = Some(self.launch_microbatch(start));
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
        events.append(&mut self.early_events);
        self.next_wakeup(now)
    }

    fn complete_exited_microbatches(&mut self, events: &mut Vec<PipelineHeadEvent>) {
        for (microbatch, at) in std::mem::take(&mut self.exits) {
            let (oldest, ticket) = self
                .in_flight
                .pop_front()
                .expect("microbatch exit without one in flight");
            assert_eq!(
                oldest, microbatch,
                "microbatches must leave the pipeline in formation order"
            );
            self.admission.lifecycle.complete_microbatch(
                &mut self.kv_store,
                &self.context,
                ticket,
                &mut self.completed,
                at,
            );
            self.state_changed_at = self.state_changed_at.max(at);
            events.extend(
                self.completed
                    .drain(..)
                    .map(|req| PipelineHeadEvent::RequestComplete {
                        worker: self.context.id,
                        req,
                    }),
            );
            self.admission.lifecycle.take_handoffs(&mut self.handed_off);
            events.extend(self.handed_off.drain(..).map(|handoff| {
                PipelineHeadEvent::PrefillDone {
                    worker: self.context.id,
                    req: handoff.request,
                    partition: handoff.partition,
                    kv_tokens: handoff.kv_tokens,
                    stage_bytes: handoff.stage_bytes,
                }
            }));
        }
    }

    /// `pd_early_handoff`: an `EarlyHandoff` event for each request whose
    /// last prefill chunk microbatch `id`, formed at `start`, carries, unless
    /// it completes here (one output token).
    fn note_early_handoffs(&mut self, id: u64, start: Time) {
        self.admission.lifecycle.take_early_handoffs(&mut self.early_notes);
        if self.early_notes.is_empty() {
            return;
        }
        let store = self.context.requests.borrow();
        for note in self.early_notes.drain(..) {
            let record = &store[note.request];
            if record.request.definition.target_output_tokens
                <= record.progress.output_tokens_emitted + 1
            {
                continue;
            }
            self.early_events.push(PipelineHeadEvent::EarlyHandoff {
                worker: self.context.id,
                microbatch: id,
                at: start,
                req: note.request,
                partition: note.partition,
                kv_tokens: note.kv_tokens,
                ready_stage_bytes: note.ready_stage_bytes,
            });
        }
    }

    /// PD write-back: take in the write-backs landed by `now` (each a DRAM
    /// entry the next formation may hit) and start the ones that arrived.
    fn advance_writebacks(&mut self, now: Time, events: &mut Vec<PipelineHeadEvent>) {
        let arrived = std::mem::take(&mut self.writeback_arrived);
        self.admission.lifecycle
            .advance_writebacks(&mut self.kv_store, now, &mut self.landed_writebacks);
        if arrived {
            // A foreign one is acknowledged at once.
            self.state_changed_at = self.state_changed_at.max(now);
        }
        for landed in self.landed_writebacks.drain(..) {
            self.state_changed_at = self.state_changed_at.max(landed.at);
            events.push(PipelineHeadEvent::WritebackLanded {
                worker: self.context.id,
                req: landed.request,
                decode_worker: landed.decode_worker,
                at: landed.at,
            });
        }
    }

    /// PD prefill: release the contexts whose decode pull has landed.
    fn release_pulled_contexts(&mut self) {
        for (request, at) in std::mem::take(&mut self.releases) {
            self.admission.lifecycle
                .release_handoff(&mut self.kv_store, request, at);
            self.state_changed_at = self.state_changed_at.max(at);
        }
    }

    /// Lower the scheduled chunks and decodes, commit them, and start stage 0
    /// at `start`.
    fn launch_microbatch(&mut self, start: Time) -> ComputingMicrobatch {
        let mut input = UnifiedArchInput::default();
        self.execution.build_iteration_input(
            &self.kv_store,
            &self.context.requests,
            &self.batch_plan,
            &mut input,
        );
        let id = self.next_microbatch;
        self.next_microbatch += 1;
        let mut ticket = self.admission.lifecycle.commit_microbatch(&mut self.kv_store, start);
        self.note_early_handoffs(id, start);
        let back_rows = input
            .back_pass
            .as_ref()
            .is_some_and(|groups| groups.iter().any(|g| !g.is_empty()));
        // A back-only microbatch (front empty) is already one back unit.
        let front_rows = input.groups.iter().any(|g| g.batch_tokens > 0);
        let back_ticket = (self.split_back && back_rows && front_rows)
            .then(|| self.admission.lifecycle.split_back(&mut ticket))
            .flatten();
        self.in_flight.push_back((id, ticket));
        if let Some(back_ticket) = back_ticket {
            // Front unit: this step's rows, an empty back pass (they stop at
            // the cut). Back unit: the flushed entries alone, next on this GPU.
            let back = UnifiedArchInput {
                redistributed_prefix_tokens: Vec::new(),
                groups: vec![Default::default(); input.groups.len()],
                tokens_per_source_rank: Vec::new(),
                back_pass: input.back_pass.take(),
            };
            input.back_pass = Some(vec![Vec::new(); back.back_pass.as_ref().unwrap().len()]);
            let back_id = self.next_microbatch;
            self.next_microbatch += 1;
            self.in_flight.push_back((back_id, back_ticket));
            self.pending_back = Some((back_id, back));
        }
        self.launch_unit(id, input, start)
    }

    /// Start one unit (a whole microbatch, or its front or back) on stage 0.
    fn launch_unit(
        &mut self,
        id: u64,
        input: UnifiedArchInput,
        start: Time,
    ) -> ComputingMicrobatch {
        let tokens: u64 = input
            .groups
            .iter()
            .map(|group| u64::from(group.batch_tokens))
            .sum();
        let cost = self.execution.evaluate_iteration(&input, id, start);
        let activation_bytes = self
            .execution
            .stage_send_bytes(&input)
            .unwrap_or(tokens * self.layout.activation_bytes_per_token);
        ComputingMicrobatch {
            microbatch: PipelineMicrobatch {
                id,
                input: Rc::new(input),
                activation_bytes,
                send_gid: self.send_gid,
                ready_at: start + cost,
            },
            compute_end: start + cost,
        }
    }

    fn next_wakeup(&self, now: Time) -> Option<Time> {
        let compute = match &self.computing {
            Some(computing) => Some(computing.compute_end),
            None => self.admission.lifecycle.next_landing_after(now),
        };
        [
            compute,
            self.kv_store.next_tier_landing(),
            self.admission.lifecycle.next_writeback_landing(),
        ]
        .into_iter()
        .flatten()
        .min()
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use common::{PoolId, SessionInput, SharedRequests, UnifiedStage};
    use crate::test_helpers::{shared_with, test_cluster, FakeModel};
    use crate::worker::admission::pipeline::batch_prefill_first::BatchPrefillFirst;
    use crate::worker::admission::pipeline::{MicrobatchSizing, PerRankQueues, SharedQueue};
    use crate::worker::admission::{
        Deadline, ForceSchedule, HitsFirst, LoadBalance, LoadBudget, MicrobatchBudget,
        PendingOrder, PendingOrderKind, PrefillSplit, ReadWait, ReadWaitPolicy, StartedOrder,
    };
    use crate::worker::admission::request_steps::RankPrompts;
    use crate::worker::config::PdRelease;
    use crate::worker::types::WorkerConfig;
    use crate::worker::workers::pipeline::{build_pipeline_head_worker, PipelineHeadWorker};

    const LAYOUT: PipelineLayout = PipelineLayout {
        depth: 2,
        activation_bytes_per_token: 4,
        tier_bytes: TierBytes {
            per_token: 2,
            state: 0,
        },
    };

    /// Two KV bytes per token on the most constrained stage.
    fn kv_layout() -> contract::kv_layout::KvCacheLayout {
        contract::kv_layout::KvCacheLayout::new().with_part(
            contract::kv_layout::KvCachePart::per_token(
                "kv",
                2,
                contract::kv_layout::KvPrecision::FP8_E4M3,
            ),
        )
    }

    fn head(
        store: SharedRequests,
        max_batch_tokens: u32,
        attn_kv_bytes: u64,
    ) -> PipelineHeadWorker<FakeModel> {
        head_with(
            store,
            WorkerConfig {
                max_batch_tokens: Some(max_batch_tokens),
                attn_kv_bytes,
                ..WorkerConfig::default()
            },
        )
    }

    fn head_with(store: SharedRequests, config: WorkerConfig) -> PipelineHeadWorker<FakeModel> {
        head_of(FakeModel::for_ms(1.0), store, config)
    }

    fn head_of(
        model: FakeModel,
        store: SharedRequests,
        config: WorkerConfig,
    ) -> PipelineHeadWorker<FakeModel> {
        build_pipeline_head_worker(
            WorkerId(0),
            "stage",
            Arc::new(model),
            LAYOUT,
            &kv_layout(),
            &contract::kv_layout::PipelineKvShares::without_copies(vec![kv_layout(); 2]),
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            None,
        )
    }

    fn launched(events: &[PipelineHeadEvent]) -> Vec<(u64, u64, Time)> {
        events
            .iter()
            .filter_map(|event| match event {
                PipelineHeadEvent::MicrobatchLaunched { microbatch, .. } => Some((
                    microbatch.id,
                    microbatch.input.groups[0].prefill_tokens as u64,
                    microbatch.ready_at,
                )),
                _ => None,
            })
            .collect()
    }

    fn completed(events: &[PipelineHeadEvent]) -> Vec<RequestId> {
        events
            .iter()
            .filter_map(|event| match event {
                PipelineHeadEvent::RequestComplete { req, .. } => Some(*req),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_long_prompt_is_sliced_across_consecutive_microbatches_up_to_the_depth() {
        let store = shared_with(&[(0, 10, 1)]);
        let mut worker = head(Rc::clone(&store), 4, 1_000);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        for step in 0..10 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        // Two chunks of 4 are in flight; the third waits for an exit even though
        // stage 0 is idle and the prompt has 2 tokens left.
        assert_eq!(
            launched(&events),
            vec![(1, 4, Time::from_ms(1.0)), (2, 4, Time::from_ms(2.0))]
        );
        assert_eq!(worker.in_flight.len(), 2);
        assert_eq!(worker.tick(Time::from_ms(10.0), &mut events), None);
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            0
        );

        worker.enqueue(PipelineHeadMsg::MicrobatchExit {
            microbatch: 1,
            at: Time::from_ms(9.5),
        });
        events.clear();
        for step in 10..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        // The exit at 9.5 frees the window; stage 0 starts then, off the tick
        // grid, and finishes at 10.5.
        assert_eq!(launched(&events), vec![(3, 2, Time::from_ms(10.5))]);
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            4
        );
        assert!(completed(&events).is_empty());
    }

    /// The running cap counts the requests of every microbatch in flight, not
    /// those of the one being formed.
    #[test]
    fn the_models_running_cap_counts_requests_in_flight() {
        let mut worker = head_of(
            FakeModel::with_running_cap(1.0, 1),
            shared_with(&[(0, 4, 1), (1, 4, 1)]),
            WorkerConfig {
                max_batch_tokens: Some(8),
                attn_kv_bytes: 1_000,
                ..WorkerConfig::default()
            },
        );
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        for step in 0..5 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(launched(&events), vec![(1, 4, Time::from_ms(1.0))]);
        worker.enqueue(PipelineHeadMsg::MicrobatchExit {
            microbatch: 1,
            at: Time::from_ms(5.0),
        });
        for step in 5..8 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(completed(&events), vec![RequestId(0)]);
        assert_eq!(launched(&events)[1..], [(2, 4, Time::from_ms(6.0))]);
    }

    /// With one queue for every rank, a rank at the cap is not offered a
    /// request that a free rank could start.
    #[test]
    fn a_rank_at_the_running_cap_leaves_the_shared_queue_to_the_others() {
        let model = FakeModel {
            max_running_requests: Some(1),
            ..FakeModel::with_dp_groups(1.0, 2)
        };
        let mut worker = head_of(
            model,
            shared_with(&[(0, 4, 1), (1, 4, 1)]),
            WorkerConfig {
                max_batch_tokens: Some(16),
                attn_kv_bytes: 1_000,
                dp_placement: crate::worker::config::DpPlacement::LateBinding,
                ..WorkerConfig::default()
            },
        );
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.tick(Time::ZERO, &mut events);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        for step in 1..4 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(
            launched_rank_chunks(&events),
            [[vec![4], vec![]], [vec![], vec![4]]]
        );
    }

    #[test]
    fn a_split_back_pass_runs_right_after_its_front_and_the_next_front_follows_at_once() {
        use crate::worker::shared::back_stash::{BackBatchingSpec, BackCap, BackFlush, BackRows};
        use crate::worker::workers::pipeline::build_pipeline_head_worker;
        // Five 4-token prompts, one per microbatch; every exited tail flushes.
        let store = shared_with(&[(0, 4, 1), (1, 4, 1), (2, 4, 1), (3, 4, 1), (4, 4, 1)]);
        let layout = contract::kv_layout::KvCacheLayout::new()
            .with_part(contract::kv_layout::KvCachePart::per_token(
                "kv",
                2,
                contract::kv_layout::KvPrecision::FP8_E4M3,
            ))
            .with_part(contract::kv_layout::KvCachePart::sliding_window(
                "swa",
                2,
                1,
                contract::kv_layout::KvPrecision::FP8_E4M3,
            ));
        let mut worker = build_pipeline_head_worker(
            WorkerId(0),
            "stage",
            Arc::new(FakeModel::for_ms(1.0)),
            LAYOUT,
            &layout,
            &contract::kv_layout::PipelineKvShares::without_copies(vec![layout.clone(); 2]),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(4),
                attn_kv_bytes: 1_000,
                back_batching: Some(BackBatchingSpec {
                    flush: BackFlush::EveryStep,
                    rows: BackRows::PromptTail,
                    cap: BackCap::None,
                }),
                pipeline_split_back: true,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            Some(Arc::new(|_: &[Vec<(u32, u32)>]| 1.0)),
        );
        for request in 0..5 {
            worker.enqueue(PipelineHeadMsg::Request(RequestId(request)));
        }
        let mut events = Vec::new();
        for step in 0..3 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        // Fronts 1-3 ran back to back (the window holds four units); front 1
        // leaves the last stage at 2.5, front 2 at 3.5.
        worker.enqueue(PipelineHeadMsg::MicrobatchExit {
            microbatch: 1,
            at: Time::from_ms(2.5),
        });
        events.clear();
        worker.tick(Time::from_ms(3.0), &mut events);
        worker.enqueue(PipelineHeadMsg::MicrobatchExit {
            microbatch: 2,
            at: Time::from_ms(3.5),
        });
        for step in 4..8 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        // Front 4 (request 3) takes request 0's tail along: its back unit 5
        // (no front rows) runs on stage 0 right after it, and front 6 starts
        // the moment unit 5 is done, with unit 7 (request 1's tail) behind:
        // stage 0 never waits for anything to leave the pipeline.
        assert_eq!(
            launched(&events),
            vec![
                (3, 4, Time::from_ms(3.0)),
                (4, 4, Time::from_ms(4.0)),
                (5, 0, Time::from_ms(5.0)),
                (6, 4, Time::from_ms(6.0)),
                (7, 0, Time::from_ms(7.0)),
            ]
        );
        let back_of = |id: u64| {
            events
                .iter()
                .find_map(|event| match event {
                    PipelineHeadEvent::MicrobatchLaunched { microbatch, .. }
                        if microbatch.id == id =>
                    {
                        Some(microbatch.input.back_pass.clone())
                    }
                    _ => None,
                })
                .unwrap()
        };
        // The back unit carries the tail; its front carries none.
        assert_eq!(back_of(5), Some(vec![vec![(2, 2)]]));
        assert_eq!(back_of(4), Some(vec![vec![]]));
    }

    #[test]
    fn stage0_starts_the_next_microbatch_when_it_finishes_not_on_the_tick() {
        let store = shared_with(&[(0, 8, 1)]);
        let mut worker = head(Rc::clone(&store), 4, 1_000);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        // Stage 0 finishes the first chunk at 1.0 ms; the head sees it at 1.3.
        assert_eq!(
            worker.tick(Time::from_ms(1.3), &mut events),
            Some(Time::from_ms(2.0))
        );
        assert_eq!(
            launched(&events),
            vec![(1, 4, Time::from_ms(1.0))],
            "the second chunk started at 1.0 and finishes at 2.0"
        );
    }

    #[test]
    fn first_token_is_stamped_at_last_stage_exit_and_releases_kv() {
        let store = shared_with(&[(0, 4, 1)]);
        let mut worker = head(Rc::clone(&store), 8, 1_000);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        assert_eq!(worker.status().active_requests, 1);
        worker.tick(Time::from_ms(1.0), &mut events);
        assert_eq!(launched(&events), vec![(1, 4, Time::from_ms(1.0))]);

        worker.enqueue(PipelineHeadMsg::MicrobatchExit {
            microbatch: 1,
            at: Time::from_ms(2.25),
        });
        events.clear();
        assert_eq!(worker.tick(Time::from_ms(2.3), &mut events), None);
        assert_eq!(completed(&events), vec![RequestId(0)]);
        let store = store.borrow();
        let record = &store[RequestId(0)];
        assert_eq!(
            record.telemetry.first_output_time,
            Some(Time::from_ms(2.25))
        );
        assert_eq!(record.progress.prefill_tokens_processed, 4);
        assert_eq!(
            record.lifecycle.current_stage.code,
            UnifiedStage::Done as u16
        );
        drop(store);
        assert_eq!(worker.status().active_requests, 0);
    }

    #[test]
    fn kv_capacity_counts_in_flight_requests_until_they_exit() {
        // 20 tokens of capacity: one 12-token prompt fits, a second does not
        // until the first leaves the pipeline.
        let store = shared_with(&[(0, 12, 1), (1, 12, 1)]);
        let mut worker = head(Rc::clone(&store), 16, 40);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        for step in 0..5 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(launched(&events), vec![(1, 12, Time::from_ms(1.0))]);
        assert_eq!(worker.status().queued_requests, 1);

        worker.enqueue(PipelineHeadMsg::MicrobatchExit {
            microbatch: 1,
            at: Time::from_ms(4.5),
        });
        events.clear();
        for step in 5..7 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(completed(&events), vec![RequestId(0)]);
        // The freed KV admits the second prompt at the exit, not at the tick.
        assert_eq!(launched(&events), vec![(2, 12, Time::from_ms(5.5))]);
    }

    #[test]
    fn a_pinned_prefix_is_context_for_every_chunk_but_never_computed() {
        // 2 KV bytes per token: 120 tokens of capacity. The pinned request needs
        // 100 + 10 + 1 of them, so the 12-token standalone prompt queued behind
        // it waits for its exit.
        let store = shared_with(&[(0, 10, 1), (1, 12, 1)]);
        store.borrow_mut()[RequestId(0)].request.definition.session =
            SessionInput::PinnedPrefix { prefix_tokens: 100 };
        let mut worker = head(Rc::clone(&store), 4, 240);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        let mut chunk_pairs = Vec::new();
        let collect = |events: &[PipelineHeadEvent], chunk_pairs: &mut Vec<(u32, u32)>| {
            for event in events {
                if let PipelineHeadEvent::MicrobatchLaunched { microbatch, .. } = event {
                    chunk_pairs.extend(microbatch.input.groups[0].prefill_chunk_pairs.iter());
                }
            }
        };
        for step in 0..5 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        for (microbatch, at) in [(1, 5.0), (2, 6.0)] {
            worker.enqueue(PipelineHeadMsg::MicrobatchExit {
                microbatch,
                at: Time::from_ms(at),
            });
            worker.tick(Time::from_ms(at), &mut events);
        }
        collect(&events, &mut chunk_pairs);
        assert_eq!(chunk_pairs, [(100, 4), (104, 4), (108, 2)]);
        assert!(!store.borrow()[RequestId(1)].lifecycle.admitted);

        events.clear();
        worker.enqueue(PipelineHeadMsg::MicrobatchExit {
            microbatch: 3,
            at: Time::from_ms(8.0),
        });
        worker.tick(Time::from_ms(8.0), &mut events);
        assert_eq!(completed(&events), vec![RequestId(0)]);
        assert!(store.borrow()[RequestId(1)].lifecycle.admitted);
        let requests = store.borrow();
        let record = &requests[RequestId(0)];
        assert_eq!(record.progress.prefill_tokens_processed, 10);
        assert_eq!(record.telemetry.prefix_cache_hit_tokens, Some(100));
    }

    /// A hybrid head over 2-byte tokens on 4-token blocks, with a 6-byte
    /// recurrent state per request padded to 8 units and one null block.
    fn hybrid_head(
        store: SharedRequests,
        max_batch_tokens: u32,
        attn_kv_bytes: u64,
        block_aligned_chunks: bool,
    ) -> PipelineHeadWorker<FakeModel> {
        hybrid_head_charging(
            store,
            max_batch_tokens,
            attn_kv_bytes,
            block_aligned_chunks,
            Vec::new(),
        )
    }

    /// [`hybrid_head`] with `kv_part_padding`.
    fn hybrid_head_charging(
        store: SharedRequests,
        max_batch_tokens: u32,
        attn_kv_bytes: u64,
        block_aligned_chunks: bool,
        kv_part_padding: Vec<crate::worker::kv::PartPadding>,
    ) -> PipelineHeadWorker<FakeModel> {
        use contract::kv_layout::{EngineOverhead, KvCachePart};
        use crate::worker::config::PrefillChunkAlignment;
        use crate::worker::kv::{PrefixCacheConfig, PrefixCachePolicy};
        let kv_cache_layout = kv_layout()
            .with_part(
                KvCachePart::per_request(
                    "state",
                    6,
                    contract::kv_layout::KvPrecision::FP8_E4M3,
                )
                .padded_to(16),
            )
            .with_engine(EngineOverhead {
                block_tokens: Some(4),
                fixed_device_bytes: 8,
            });
        build_pipeline_head_worker(
            WorkerId(0),
            "stage",
            Arc::new(FakeModel::for_ms(1.0)),
            PipelineLayout { depth: 3, ..LAYOUT },
            &kv_cache_layout,
            &contract::kv_layout::PipelineKvShares::without_copies(vec![
                kv_cache_layout
                    .clone();
                3
            ]),
            store,
            WorkerConfig {
                max_batch_tokens: Some(max_batch_tokens),
                attn_kv_bytes,
                prefix_cache: PrefixCacheConfig::Opportunistic {
                    policy: PrefixCachePolicy::Lru,
                    max_retained_bytes: None,
                },
                prefill_chunk_alignment: Some(if block_aligned_chunks {
                    PrefillChunkAlignment::Checkpoint
                } else {
                    PrefillChunkAlignment::Plain
                }),
                kv_part_padding,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            None,
        )
    }

    #[test]
    fn a_hybrid_head_sizes_one_pool_and_charges_the_state() {
        // (80 - 8 null-block bytes) / 2 = 36 units. A 12-token prompt holds
        // 12 tokens of KV plus its 8-unit state once (align mode's previous-step
        // copy is not held): 20 units, so one fits and two do not.
        let store = shared_with(&[(0, 12, 1), (1, 12, 1)]);
        let mut worker = hybrid_head(Rc::clone(&store), 16, 80, true);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        for step in 0..3 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(launched(&events), vec![(1, 12, Time::from_ms(1.0))]);
        assert_eq!(worker.status().queued_requests, 1);
    }

    #[test]
    fn a_hybrid_head_can_charge_state_by_its_real_bytes() {
        // (84 - 8) / 2 = 38 units. Padded, a 12-token prompt reserves at
        // least 12 + 8 and only one fits; unpadded, the state is its 6 bytes,
        // 3 units, and both fit.
        for (charge, launches) in [("state=padded", 1), ("state=unpadded", 2)] {
            let store = shared_with(&[(0, 12, 1), (1, 12, 1)]);
            let padding = vec![charge.parse().unwrap()];
            let mut worker = hybrid_head_charging(Rc::clone(&store), 16, 84, true, padding);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
            worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
            let mut events = Vec::new();
            for step in 0..3 {
                worker.tick(Time::from_ms(step as f64), &mut events);
            }
            assert_eq!(launched(&events).len(), launches, "{charge}");
        }
    }

    #[test]
    fn a_hybrid_head_ends_non_final_chunks_on_checkpoint_boundaries() {
        // Budget 6, blocks of 4: the first chunk floors to 4, the second stops
        // at the prompt's last boundary (8), the tail runs alone.
        assert_eq!(hybrid_chunks(true), [4, 4, 2]);
    }

    #[test]
    fn a_hybrid_head_decodes_and_frees_its_state_blocks_for_the_next_request() {
        // 36 units; each request reaches 15 tokens (16 in whole blocks) plus
        // two 8-unit states, so the second starts only once the first has
        // decoded and left.
        let store = shared_with(&[(0, 12, 3), (1, 12, 3)]);
        let mut worker = hybrid_head(Rc::clone(&store), 16, 80, true);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        let mut done = Vec::new();
        let mut first_launch = None;
        let mut now = 0.0;
        while done.len() < 2 && now < 100.0 {
            events.clear();
            worker.tick(Time::from_ms(now), &mut events);
            for (microbatch, prefill, _) in launched(&events) {
                if prefill == 12 && first_launch.is_some() {
                    assert_eq!(done, [RequestId(0)], "the second prompt waits for blocks");
                }
                first_launch.get_or_insert(microbatch);
                worker.enqueue(PipelineHeadMsg::MicrobatchExit {
                    microbatch,
                    at: Time::from_ms(now + 1.0),
                });
            }
            done.extend(completed(&events));
            now += 1.0;
        }
        assert_eq!(done, [RequestId(0), RequestId(1)]);
        for id in [RequestId(0), RequestId(1)] {
            assert_eq!(store.borrow()[id].progress.output_tokens_emitted, 3);
        }
        assert_eq!(worker.status().active_requests, 0);
    }

    #[test]
    fn a_hybrid_head_without_block_alignment_chunks_plainly() {
        // Same prompt and budget: each chunk is min(remaining, budget).
        assert_eq!(hybrid_chunks(false), [6, 4]);
    }

    /// Chunk sizes a hybrid head launches for one 10-token prompt at budget 6
    /// with 4-token blocks.
    fn hybrid_chunks(block_aligned_chunks: bool) -> Vec<u64> {
        let store = shared_with(&[(0, 10, 1)]);
        let mut worker = hybrid_head(Rc::clone(&store), 6, 1_000, block_aligned_chunks);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        for step in 0..6 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        launched(&events)
            .into_iter()
            .map(|(_, tokens, _)| tokens)
            .collect()
    }

    fn launched_decode_kv(events: &[PipelineHeadEvent]) -> Vec<(u64, Vec<u32>)> {
        events
            .iter()
            .filter_map(|event| match event {
                PipelineHeadEvent::MicrobatchLaunched { microbatch, .. } => Some((
                    microbatch.id,
                    microbatch.input.groups[0].decode_kv_lens.clone(),
                )),
                _ => None,
            })
            .collect()
    }

    /// Another order of the same steps is a planner of its own, over either
    /// kind of queue: the head, the lifecycle, the queues and the KV store do
    /// not change (`admission/pipeline/batch_prefill_first.rs`).
    #[test]
    fn a_planner_alone_changes_what_each_microbatch_carries() {
        // Per microbatch and rank: its prefill tokens and decode steps. The
        // planners compared differ only in the wrapper. Request 1 arrives when
        // request 0, on rank 0, can take its decode step.
        let rows = |shared: bool, prefill_first: bool| {
            let store = shared_with(&[(0, 4, 2), (1, 8, 1)]);
            let config = WorkerConfig {
                max_batch_tokens: Some(8),
                attn_kv_bytes: 1_000,
                ..WorkerConfig::default()
            };
            let queue = || Deadline::new(PendingOrder::new(PendingOrderKind::Fifo));
            let sizing = MicrobatchSizing::new(8, MicrobatchBudget::default(), 2, 0);
            let order = StartedOrder::default();
            let mut worker = dp2_head(Rc::clone(&store), 2, config);
            worker.admission.replace_planner(if shared {
                let planner = SharedQueue::new(queue(), 2, sizing, order);
                if prefill_first {
                    Box::new(BatchPrefillFirst(planner))
                } else {
                    Box::new(planner)
                }
            } else {
                let planner = PerRankQueues::new(
                    (0..2)
                        .map(|_| RankPrompts {
                            queue: queue(),
                            started: Vec::new(),
                        })
                        .collect(),
                    sizing,
                    order,
                    LoadBalance::RoundRobin { next: 0 },
                );
                if prefill_first {
                    Box::new(BatchPrefillFirst(planner))
                } else {
                    Box::new(planner)
                }
            });
            let mut events = Vec::new();
            worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
            worker.tick(Time::ZERO, &mut events);
            worker.tick(Time::from_ms(1.0), &mut events);
            let at = Time::from_ms(2.0);
            store.borrow_mut()[RequestId(1)].request.core.arrival_time = at;
            worker.enqueue(PipelineHeadMsg::MicrobatchExit { microbatch: 1, at });
            worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
            run_until(&mut worker, at, Time::from_ms(10.0), &mut events);
            assert_eq!(completed(&events).len(), 2);
            events
                .iter()
                .filter_map(|event| match event {
                    PipelineHeadEvent::MicrobatchLaunched { microbatch, .. } => {
                        let ranks = microbatch.input.groups.iter();
                        Some(
                            ranks
                                .map(|g| (g.prefill_tokens, g.decode_kv_lens.len()))
                                .collect::<Vec<_>>(),
                        )
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        const IDLE: (u32, usize) = (0, 0);
        // Per-rank queues: request 1 is on rank 1, and holds back rank 0's
        // decode step only when prefill goes first for the whole microbatch.
        assert_eq!(rows(false, false), [[(4, 0), IDLE], [(0, 1), (8, 0)]]);
        assert_eq!(
            rows(false, true),
            [[(4, 0), IDLE], [IDLE, (8, 0)], [(0, 1), IDLE]]
        );
        // Shared queue: request 1 goes to rank 0, the ranks being equal in
        // prefill work ahead.
        assert_eq!(
            rows(true, false),
            [[(4, 0), IDLE], [(7, 1), IDLE], [(1, 0), IDLE]]
        );
        assert_eq!(
            rows(true, true),
            [[(4, 0), IDLE], [(8, 0), IDLE], [(0, 1), IDLE]]
        );
    }

    #[test]
    fn a_decode_step_waits_for_the_previous_step_to_leave_the_pipeline() {
        // Prompt 4, three output tokens: the first comes with the prompt's exit,
        // each later one needs the previous token, so no two of this request's
        // steps are ever in flight together even though the depth allows two.
        let store = shared_with(&[(0, 4, 3)]);
        let mut worker = head(Rc::clone(&store), 8, 1_000);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.tick(Time::from_ms(1.0), &mut events);
        assert_eq!(launched(&events), vec![(1, 4, Time::from_ms(1.0))]);
        assert_eq!(worker.tick(Time::from_ms(1.5), &mut events), None);

        let mut decode_kv = Vec::new();
        for (microbatch, exit_ms) in [(1, 2.0), (2, 4.0), (3, 6.0)] {
            worker.enqueue(PipelineHeadMsg::MicrobatchExit {
                microbatch,
                at: Time::from_ms(exit_ms),
            });
            events.clear();
            worker.tick(Time::from_ms(exit_ms), &mut events);
            worker.tick(Time::from_ms(exit_ms + 1.0), &mut events);
            decode_kv.extend(launched_decode_kv(&events));
            assert!(
                worker.in_flight.len() <= 1,
                "one request, one step in flight"
            );
            if microbatch == 3 {
                assert_eq!(completed(&events), vec![RequestId(0)]);
            } else {
                assert!(completed(&events).is_empty());
            }
        }
        // Two decode steps, each over one more resident token than the last.
        assert_eq!(decode_kv.len(), 2);
        assert_eq!(decode_kv[1].1[0], decode_kv[0].1[0] + 1);

        let requests = store.borrow();
        let record = &requests[RequestId(0)];
        assert_eq!(record.progress.output_tokens_emitted, 3);
        assert_eq!(record.telemetry.first_output_time, Some(Time::from_ms(2.0)));
        assert_eq!(
            record.lifecycle.current_stage.code,
            UnifiedStage::Done as u16
        );
        drop(requests);
        assert_eq!(worker.status().active_requests, 0);
    }

    #[test]
    fn requests_ready_at_different_exits_decode_in_different_microbatches() {
        // A 2-token budget puts each prompt in its own microbatch, so the two
        // requests become ready at different exits and then alternate: each
        // decode microbatch carries only the request whose step returned.
        let store = shared_with(&[(0, 2, 3), (1, 2, 3)]);
        let mut worker = head(Rc::clone(&store), 2, 1_000);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.tick(Time::from_ms(1.0), &mut events);
        worker.tick(Time::from_ms(2.0), &mut events);
        assert_eq!(worker.in_flight.len(), 2);

        let mut decode_rows = Vec::new();
        let mut done = Vec::new();
        let mut now = 2.0;
        for microbatch in 1..=6 {
            now += 1.0;
            worker.enqueue(PipelineHeadMsg::MicrobatchExit {
                microbatch,
                at: Time::from_ms(now),
            });
            events.clear();
            worker.tick(Time::from_ms(now), &mut events);
            decode_rows.extend(
                launched_decode_kv(&events)
                    .into_iter()
                    .map(|(_, kv)| kv.len()),
            );
            done.extend(completed(&events));
            if microbatch < 6 {
                // Each exit is followed by the head's next launch.
                worker.tick(Time::from_ms(now + 1.0), &mut events);
                decode_rows.extend(
                    launched_decode_kv(&events)
                        .into_iter()
                        .map(|(_, kv)| kv.len()),
                );
            }
        }
        assert!(decode_rows.iter().all(|&rows| rows <= 1), "{decode_rows:?}");
        assert_eq!(done, vec![RequestId(0), RequestId(1)]);
        let requests = store.borrow();
        for request in [RequestId(0), RequestId(1)] {
            assert_eq!(requests[request].progress.output_tokens_emitted, 3);
        }
    }

    /// Run four 1-token prompts with four outputs each through a depth-2 head
    /// whose microbatches exit 2 ms after launch. Returns each decode
    /// microbatch's request count and the completion order.
    fn decode_microbatch_sizes(balance: bool) -> (Vec<usize>, Vec<RequestId>) {
        let store = shared_with(&[(0, 1, 4), (1, 1, 4), (2, 1, 4), (3, 1, 4)]);
        let mut worker = head_with(
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(8),
                attn_kv_bytes: 1_000,
                balance_decode_microbatches: balance,
                ..WorkerConfig::default()
            },
        );
        for id in 0..4 {
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        let (mut sizes, mut done, mut exits) = (Vec::new(), Vec::new(), Vec::new());
        let mut events = Vec::new();
        for step in 0..200 {
            let now = Time::from_ms(f64::from(step) * 0.5);
            exits.retain(|&(microbatch, at): &(u64, Time)| {
                if at > now {
                    return true;
                }
                worker.enqueue(PipelineHeadMsg::MicrobatchExit { microbatch, at });
                false
            });
            events.clear();
            worker.tick(now, &mut events);
            for event in &events {
                if let PipelineHeadEvent::MicrobatchLaunched { microbatch, .. } = event {
                    exits.push((microbatch.id, microbatch.ready_at + Time::from_ms(2.0)));
                    let rows = microbatch.input.groups[0].decode_kv_lens.len();
                    if rows > 0 {
                        sizes.push(rows);
                    }
                }
            }
            done.extend(completed(&events));
        }
        (sizes, done)
    }

    #[test]
    fn balanced_decodes_split_running_requests_across_the_depth() {
        // Greedy (vLLM): the four requests become ready at the same exit and
        // ride one microbatch for every step.
        let (greedy, greedy_done) = decode_microbatch_sizes(false);
        assert!(greedy.iter().all(|&rows| rows == 4), "{greedy:?}");
        // Balanced: ceil(4 / 2) = 2 per microbatch, so both in-flight slots
        // carry half the running requests and stay split until completion.
        let (balanced, balanced_done) = decode_microbatch_sizes(true);
        assert!(balanced.iter().all(|&rows| rows == 2), "{balanced:?}");
        assert_eq!(balanced.iter().sum::<usize>(), greedy.iter().sum::<usize>());
        assert_eq!(greedy_done.len(), 4);
        assert_eq!(balanced_done.len(), 4);
    }

    // ── Microbatch budget, srpt and force-schedule ───────────────────────────

    /// A four-stage head with `max_batch_tokens` 2048 over `config`.
    fn depth4_head(store: SharedRequests, config: WorkerConfig) -> PipelineHeadWorker<FakeModel> {
        build_pipeline_head_worker(
            WorkerId(0),
            "stage",
            Arc::new(FakeModel::for_ms(1.0)),
            PipelineLayout { depth: 4, ..LAYOUT },
            &kv_layout(),
            &contract::kv_layout::PipelineKvShares::without_copies(vec![kv_layout(); 2]),
            store,
            WorkerConfig {
                max_batch_tokens: Some(2048),
                attn_kv_bytes: 1_000_000,
                ..config
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            None,
        )
    }

    fn with_budget(budget: MicrobatchBudget) -> WorkerConfig {
        WorkerConfig {
            microbatch_budget: budget,
            ..WorkerConfig::default()
        }
    }

    const EVEN: MicrobatchBudget = MicrobatchBudget {
        split: PrefillSplit::Even { min_tokens: 0 },
        long_prefill_token_threshold: None,
        load: None,
        late: None,
        load_shared: false,
    };

    /// Prefill tokens of each launched microbatch, in order.
    fn launched_tokens(events: &[PipelineHeadEvent]) -> Vec<u64> {
        launched(events)
            .into_iter()
            .map(|(_, tokens, _)| tokens)
            .collect()
    }

    /// Each launched microbatch's prefill chunk lengths, sorted.
    fn launched_chunk_lengths(events: &[PipelineHeadEvent]) -> Vec<Vec<u32>> {
        events
            .iter()
            .filter_map(|event| match event {
                PipelineHeadEvent::MicrobatchLaunched { microbatch, .. } => {
                    let mut lengths: Vec<u32> = microbatch.input.groups[0]
                        .prefill_chunk_pairs
                        .iter()
                        .map(|&(_, length)| length)
                        .collect();
                    lengths.sort_unstable();
                    Some(lengths)
                }
                _ => None,
            })
            .collect()
    }

    fn run_one_prompt(prompt_tokens: u32, config: WorkerConfig, steps: u32) -> Vec<u64> {
        let store = shared_with(&[(0, prompt_tokens, 1)]);
        let mut worker = depth4_head(store, config);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        for step in 0..steps {
            worker.tick(Time::from_ms(f64::from(step)), &mut events);
        }
        launched_tokens(&events)
    }

    #[test]
    fn greedy_sizing_fills_each_microbatch_to_the_cap() {
        assert_eq!(
            run_one_prompt(3000, WorkerConfig::default(), 6),
            vec![2048, 952]
        );
    }

    #[test]
    fn even_sizing_slices_one_prompt_into_depth_equal_pieces() {
        // In-flight tokens count toward the round, so each slice stays P / 4
        // instead of shrinking as P/4, 3P/16, ...
        assert_eq!(
            run_one_prompt(3000, with_budget(EVEN), 6),
            vec![750, 750, 750, 750]
        );
    }

    #[test]
    fn even_sizing_counts_in_flight_tokens_when_new_work_arrives() {
        let store = shared_with(&[(0, 400, 1), (1, 1200, 1)]);
        let mut worker = depth4_head(Rc::clone(&store), with_budget(EVEN));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.tick(Time::from_ms(1.0), &mut events);
        // Two slices of 100 are in flight and 200 tokens pending when 1200 more
        // arrive: the round is 1600, so every later slice is 400.
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        for step in 2..8 {
            worker.tick(Time::from_ms(f64::from(step)), &mut events);
        }
        assert_eq!(launched_tokens(&events), vec![100, 100, 400, 400]);
        assert_eq!(worker.in_flight.len(), 4);
    }

    #[test]
    fn even_sizing_floor_takes_a_short_prompt_whole_and_never_waits() {
        let store = shared_with(&[(0, 100, 1), (1, 10, 1)]);
        let mut worker = depth4_head(
            Rc::clone(&store),
            with_budget(MicrobatchBudget {
                split: PrefillSplit::Even { min_tokens: 1024 },
                ..MicrobatchBudget::default()
            }),
        );
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        // A later 10-token prompt starts as soon as stage 0 is free, below the
        // floor and with work in flight: the floor sizes, it never holds.
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        worker.tick(Time::from_ms(0.5), &mut events);
        worker.tick(Time::from_ms(2.0), &mut events);
        assert_eq!(
            launched(&events),
            vec![(1, 100, Time::from_ms(1.0)), (2, 10, Time::from_ms(2.0))]
        );
    }

    #[test]
    fn long_prefill_threshold_leaves_budget_for_a_short_prompt_behind_a_long_one() {
        let store = shared_with(&[(0, 3000, 1), (1, 100, 1)]);
        let mut worker = depth4_head(
            Rc::clone(&store),
            with_budget(MicrobatchBudget {
                long_prefill_token_threshold: Some(512),
                ..MicrobatchBudget::default()
            }),
        );
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        for step in 0..6 {
            worker.tick(Time::from_ms(f64::from(step)), &mut events);
        }
        // Without the cap the long prompt takes all 2048 and the short one waits
        // for the next microbatch; with it both start in the first.
        assert_eq!(launched_tokens(&events), vec![612, 512, 512, 512]);
    }

    #[test]
    fn long_prefill_threshold_caps_the_even_target_per_request() {
        // The even target is 2000 (8000 / 4); one request may take only 1000.
        let budget = MicrobatchBudget {
            long_prefill_token_threshold: Some(1000),
            ..EVEN
        };
        assert_eq!(
            run_one_prompt(8000, with_budget(budget), 6),
            vec![1000, 1000, 1000, 1000]
        );
    }

    #[test]
    fn a_load_budget_follows_queued_and_in_flight_tokens() {
        let budget = MicrobatchBudget {
            load: Some(LoadBudget {
                low_tokens: 512,
                backlog_lo_tokens: 1000,
                backlog_hi_tokens: 5000,
            }),
            ..MicrobatchBudget::default()
        };
        // Backlog 3000 tokens (queued, then started plus in flight) is halfway
        // from 1000 to 5000: the budget sits halfway from 512 to 2048.
        assert_eq!(
            run_one_prompt(3000, with_budget(budget), 5),
            vec![1280, 1280, 440]
        );
    }

    fn srpt_config() -> WorkerConfig {
        WorkerConfig {
            pending_order: PendingOrderKind::ShortestPrefillFirst,
            started_order: StartedOrder::ShortestRemaining,
            ..WorkerConfig::default()
        }
    }

    #[test]
    fn srpt_orders_started_and_queued_prompts_by_remaining_tokens() {
        let store = shared_with(&[(0, 2156, 1), (1, 10_000, 1), (2, 500, 1)]);
        let mut worker = depth4_head(store, srpt_config());
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
        for step in 1..4 {
            worker.tick(Time::from_ms(f64::from(step)), &mut events);
        }
        // Prompt 0's 108-token tail beats the queued 500, which beats the
        // queued 10000; that one takes the rest and then runs alone.
        assert_eq!(
            launched_chunk_lengths(&events),
            vec![vec![2048], vec![108, 500, 1440], vec![2048]]
        );
    }

    /// A 10k-token prompt queued at 0 ms behind one 2048-token prompt arriving
    /// every ms, each filling a microbatch under shortest-prefill-first and
    /// srpt; returns the long prompt's prefill tokens processed by 12 ms.
    fn starved_prompt_progress(force_schedule_after: Option<Time>) -> u32 {
        let mut requests = vec![(0, 10_000, 1)];
        requests.extend((1..=12).map(|id| (id, 2048, 1)));
        let store = shared_with(&requests);
        for id in 1..=12 {
            store.borrow_mut()[RequestId(id)].request.core.arrival_time =
                Time::from_ms(f64::from(id - 1));
        }
        let mut worker = depth4_head(
            Rc::clone(&store),
            WorkerConfig {
                force_schedule: force_schedule_after.map(|after| ForceSchedule {
                    after,
                    hits_first: HitsFirst::Off,
                }),
                ..srpt_config()
            },
        );
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut exits: Vec<(u64, Time)> = Vec::new();
        for step in 0..12_u32 {
            let start = Time::from_ms(f64::from(step));
            let end = Time::from_ms(f64::from(step + 1));
            worker.enqueue(PipelineHeadMsg::Request(RequestId(step + 1)));
            let mut now = start;
            loop {
                exits.retain(|&(microbatch, at)| {
                    let due = at <= now;
                    if due {
                        worker.enqueue(PipelineHeadMsg::MicrobatchExit { microbatch, at });
                    }
                    !due
                });
                let mut events = Vec::new();
                let wakeup = worker.tick(now, &mut events);
                for (id, _, ready) in launched(&events) {
                    exits.push((id, ready + Time::from_ms(1.0)));
                }
                let next = [wakeup, exits.iter().map(|&(_, at)| at).min()]
                    .into_iter()
                    .flatten()
                    .min();
                match next {
                    Some(next) if next > now && next < end => now = next,
                    _ => break,
                }
            }
        }
        let progress = store.borrow()[RequestId(0)]
            .progress
            .prefill_tokens_processed;
        progress
    }

    #[test]
    fn a_request_waiting_past_the_force_bound_runs_before_shorter_ones() {
        // Shortest-prefill-first and srpt alone: every microbatch goes to a
        // newer, shorter prompt.
        assert_eq!(starved_prompt_progress(None), 0);
        // Overdue at 5 ms, it takes whole microbatches from then on: at least
        // three have left the pipeline by 12 ms.
        let progress = starved_prompt_progress(Some(Time::from_ms(5.0)));
        assert!(progress >= 3 * 2048, "progress {progress}");
    }

    // ── Prefix tiers ─────────────────────────────────────────────────────────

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
            prefix_source: None,
        };
        request.core.arrival_time = Time::from_ms(arrival_ms);
    }

    /// Tick at every wakeup and stage-1 exit (1 ms after stage 0) up to `until`.
    fn run_until(
        worker: &mut PipelineHeadWorker<FakeModel>,
        from: Time,
        until: Time,
        events: &mut Vec<PipelineHeadEvent>,
    ) {
        let mut exits: Vec<(u64, Time)> = Vec::new();
        let mut now = from;
        while now <= until {
            let mut fresh = Vec::new();
            let wakeup = worker.tick(now, &mut fresh);
            for (id, _, ready) in launched(&fresh) {
                exits.push((id, ready + Time::from_ms(1.0)));
            }
            events.extend(fresh);
            let next_exit = exits.iter().map(|&(_, at)| at).min();
            let next = [wakeup, next_exit].into_iter().flatten().min();
            let Some(next) = next else { break };
            if let Some(index) = exits.iter().position(|&(_, at)| at == next) {
                let (microbatch, at) = exits.remove(index);
                worker.enqueue(PipelineHeadMsg::MicrobatchExit { microbatch, at });
            }
            now = next.max(now);
        }
    }

    /// 2 B/token, 120 tokens of HBM, 64-token microbatches. DRAM: 500 tokens
    /// read at 1e5 B/s, so 50 tokens take 1 ms.
    fn tiered_config() -> WorkerConfig {
        WorkerConfig {
            max_batch_tokens: Some(64),
            attn_kv_bytes: 240,
            prefix_tiers: vec![crate::worker::kv::TierSpec {
                name: "dram",
                capacity_gb: 1e-6,
                read_gb_per_s: 1e-4,
                writes: crate::worker::kv::TierWrites::EveryContext,
                policy: crate::worker::PrefixCachePolicy::Lru,
            }],
            ..WorkerConfig::default()
        }
    }

    fn hit_tokens(store: &SharedRequests, id: u32) -> Option<u32> {
        store.borrow()[RequestId(id)]
            .telemetry
            .prefix_cache_hit_tokens
    }

    #[test]
    fn decode_elsewhere_completes_at_the_first_token_and_retains_the_outputs() {
        // Round 0 has 5 target outputs; round 1 declares all 55 tokens and
        // finds the 54 with KV in HBM (the last output's KV is round 1's to
        // compute).
        let store = shared_with(&[(0, 50, 5), (1, 4, 5)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 1, 7, 55, 10.0);
        let mut worker = head_with(
            Rc::clone(&store),
            WorkerConfig {
                external_decode: true,
                ..tiered_config()
            },
        );
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        run_until(&mut worker, Time::ZERO, Time::from_ms(9.0), &mut events);
        assert_eq!(completed(&events), vec![RequestId(0)]);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        run_until(
            &mut worker,
            Time::from_ms(10.0),
            Time::from_ms(20.0),
            &mut events,
        );
        assert_eq!(completed(&events), vec![RequestId(0), RequestId(1)]);
        assert_eq!(
            store.borrow()[RequestId(0)].progress.output_tokens_emitted,
            1
        );
        assert_eq!(hit_tokens(&store, 1), Some(54));
    }

    #[test]
    fn a_session_evicted_from_hbm_reads_its_context_back_from_dram_first() {
        // Session 7 round 0 (50 tokens), then a 100-token prompt that evicts it
        // from HBM, then round 1 declaring the 51-token context, whose first 50
        // have KV in DRAM (the output's KV is round 1's to compute).
        let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 51, 10.0);
        let mut worker = head_with(Rc::clone(&store), tiered_config());
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        run_until(&mut worker, Time::ZERO, Time::from_ms(3.0), &mut events);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        run_until(
            &mut worker,
            Time::from_ms(3.0),
            Time::from_ms(9.0),
            &mut events,
        );
        assert_eq!(completed(&events), vec![RequestId(0), RequestId(1)]);

        events.clear();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
        // The read starts at 10 ms and lands 1 ms later; nothing launches
        // before it.
        assert_eq!(
            worker.tick(Time::from_ms(10.0), &mut events),
            Some(Time::from_ms(11.0))
        );
        assert_eq!(worker.status().queued_requests, 1);
        assert!(events.is_empty());
        run_until(
            &mut worker,
            Time::from_ms(11.0),
            Time::from_ms(20.0),
            &mut events,
        );
        let pairs: Vec<(u32, u32)> = events
            .iter()
            .filter_map(|event| match event {
                PipelineHeadEvent::MicrobatchLaunched { microbatch, .. } => {
                    Some(microbatch.input.groups[0].prefill_chunk_pairs.clone())
                }
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(pairs, [(50, 5)]);
        assert_eq!(hit_tokens(&store, 2), Some(50));
        assert!(store.borrow()[RequestId(2)].lifecycle.completed);
    }

    #[test]
    fn a_context_evicted_while_queued_is_read_when_admission_reaches_it() {
        // Round 1 of session 7 arrives while HBM still holds round 0's 50
        // tokens, behind a 100-token prompt of session 8 whose admission evicts
        // them. The read starts when round 1 reaches the head, not at arrival,
        // so it still finds its context; HBM alone recomputes it.
        for (tiers, hit) in [(true, 50), (false, 0)] {
            let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
            as_session(&store, 0, 7, 0, 0.0);
            as_session(&store, 1, 8, 0, 4.0);
            as_session(&store, 2, 7, 51, 4.0);
            let config = if tiers {
                tiered_config()
            } else {
                WorkerConfig {
                    max_batch_tokens: Some(64),
                    attn_kv_bytes: 240,
                    ..WorkerConfig::default()
                }
            };
            let mut worker = head_with(Rc::clone(&store), config);
            let mut events = Vec::new();
            worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
            run_until(&mut worker, Time::ZERO, Time::from_ms(3.0), &mut events);
            let round1 = store.borrow()[RequestId(2)].request.definition.session;
            assert_eq!(worker.kv_store.resident_prefix_tokens(4, round1), 50);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
            worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
            run_until(
                &mut worker,
                Time::from_ms(4.0),
                Time::from_ms(60.0),
                &mut events,
            );
            assert_eq!(
                completed(&events),
                vec![RequestId(0), RequestId(1), RequestId(2)]
            );
            assert_eq!(hit_tokens(&store, 2), Some(hit), "tiers={tiers}");
        }
    }

    #[test]
    fn a_read_waits_until_its_request_fits_in_hbm_and_holds_it() {
        // HBM holds 120 tokens. A 60-token prompt runs while session 7 (70
        // pre-run tokens in the tier, 4 fresh) reaches the head with budget
        // left: its 74 tokens do not fit beside the prompt, so its read starts
        // only once the prompt leaves, as vLLM allocates an async load's
        // blocks before starting it.
        let store = shared_with(&[(0, 60, 1), (1, 4, 1)]);
        as_session(&store, 0, 8, 0, 0.0);
        as_session(&store, 1, 7, 70, 0.0);
        let mut worker = head_with(
            Rc::clone(&store),
            WorkerConfig {
                prefix_tier_warm_start: true,
                ..tiered_config()
            },
        );
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        run_until(&mut worker, Time::ZERO, Time::from_ms(60.0), &mut events);
        assert_eq!(completed(&events), vec![RequestId(0), RequestId(1)]);
        assert_eq!(hit_tokens(&store, 1), Some(70));
        // The prompt's microbatch leaves 1 ms after launch; the 70-token read
        // (1.4 ms) starts then, and session 7 launches once it lands.
        let launches = launched(&events);
        assert_eq!(launches.len(), 2, "{launches:?}");
        assert!(
            launches[1].2 >= launches[0].2 + Time::from_ms(2.4),
            "{launches:?}"
        );
    }

    #[test]
    fn a_landed_read_is_admitted_before_a_queue_head_that_cannot_start_its_read() {
        // Shortest prefill first, 120 tokens of HBM. Session 7 (40 pre-run
        // tokens, 4 fresh) starts its read and holds 45 tokens. Session 9 (80
        // pre-run, 2 fresh) then ranks first but cannot start its read beside
        // that hold. Session 7's landed read goes first, as vLLM schedules
        // loaded requests before its waiting queue; otherwise neither moves.
        let store = shared_with(&[(0, 4, 1), (1, 2, 1)]);
        as_session(&store, 0, 7, 40, 0.0);
        as_session(&store, 1, 9, 80, 0.1);
        let mut worker = head_with(
            Rc::clone(&store),
            WorkerConfig {
                pending_order: PendingOrderKind::ShortestPrefillFirst,
                prefix_tier_warm_start: true,
                ..tiered_config()
            },
        );
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        run_until(&mut worker, Time::ZERO, Time::from_ms(0.1), &mut events);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        run_until(
            &mut worker,
            Time::from_ms(0.1),
            Time::from_ms(60.0),
            &mut events,
        );
        assert_eq!(completed(&events), vec![RequestId(0), RequestId(1)]);
        assert_eq!(hit_tokens(&store, 0), Some(40));
        assert_eq!(hit_tokens(&store, 1), Some(80));
    }

    /// Session 7's 40-token pre-run read keeps the DRAM channel busy until
    /// 0.8 ms; session 9 (20 pre-run tokens) reaches the head at 0.1 ms with
    /// `behind` (a 8-token prompt needing no read) queued after it.
    fn read_wait_head(
        read_wait: Option<ReadWait>,
        behind: bool,
    ) -> (
        SharedRequests,
        PipelineHeadWorker<FakeModel>,
        Vec<PipelineHeadEvent>,
    ) {
        let store = shared_with(&[(0, 4, 1), (1, 2, 1), (2, 8, 1)]);
        as_session(&store, 0, 7, 40, 0.0);
        as_session(&store, 1, 9, 20, 0.1);
        let mut worker = head_with(
            Rc::clone(&store),
            WorkerConfig {
                prefix_tier_warm_start: true,
                prefix_tier_read_wait: read_wait,
                ..tiered_config()
            },
        );
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        run_until(&mut worker, Time::ZERO, Time::from_ms(0.1), &mut events);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        if behind {
            worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
        }
        (store, worker, events)
    }

    fn bound(ms: f64, policy: ReadWaitPolicy) -> Option<ReadWait> {
        (ms > 0.0).then(|| ReadWait {
            max: Time::from_ms(ms),
            policy,
        })
    }

    #[test]
    fn a_read_waits_in_its_queue_while_its_tier_is_past_the_read_wait_bound() {
        // Unbounded, session 9's read queues behind session 7's (and holds
        // HBM); with a 0.5 ms bound it waits in its queue until the channel
        // drains. Both land the same: the channel is FIFO.
        for (bound_ms, reading_at_0_2) in [(0.0, 2), (0.5, 1)] {
            let (store, mut worker, mut events) =
                read_wait_head(bound(bound_ms, ReadWaitPolicy::PassOver), false);
            run_until(
                &mut worker,
                Time::from_ms(0.1),
                Time::from_ms(0.2),
                &mut events,
            );
            assert_eq!(
                worker.admission.reading_requests(),
                reading_at_0_2,
                "bound {bound_ms}"
            );
            run_until(
                &mut worker,
                Time::from_ms(0.2),
                Time::from_ms(60.0),
                &mut events,
            );
            assert_eq!(completed(&events), vec![RequestId(0), RequestId(1)]);
            assert_eq!(hit_tokens(&store, 0), Some(40), "bound {bound_ms}");
            assert_eq!(hit_tokens(&store, 1), Some(20), "bound {bound_ms}");
        }
    }

    #[test]
    fn a_request_past_the_read_wait_bound_is_passed_over_for_the_ones_behind() {
        // Unbounded, session 9's read queues and request 2 follows it; with a
        // 0.5 ms bound session 9 is passed over rather than stopping admission.
        // Either way request 2 launches at 0.1 ms (1 ms stage), before the
        // channel drains.
        for bound_ms in [0.0, 0.5] {
            let (store, mut worker, mut events) =
                read_wait_head(bound(bound_ms, ReadWaitPolicy::PassOver), true);
            run_until(
                &mut worker,
                Time::from_ms(0.1),
                Time::from_ms(60.0),
                &mut events,
            );
            assert_eq!(
                launched(&events)[0],
                (1, 8, Time::from_ms(1.1)),
                "bound {bound_ms}"
            );
            assert_eq!(
                completed(&events),
                vec![RequestId(2), RequestId(0), RequestId(1)],
                "bound {bound_ms}"
            );
            assert_eq!(hit_tokens(&store, 1), Some(20), "bound {bound_ms}");
        }
    }

    #[test]
    fn the_block_policy_stops_admission_at_a_request_past_the_read_wait_bound() {
        // With a 0.5 ms bound: passed over, request 2 runs at 0.1 ms; blocked,
        // it waits behind session 9 until the channel drains and session 7's
        // read lands at 0.8 ms.
        let first_token_of_request_2 = |policy| {
            let (store, mut worker, mut events) = read_wait_head(bound(0.5, policy), true);
            run_until(
                &mut worker,
                Time::from_ms(0.1),
                Time::from_ms(60.0),
                &mut events,
            );
            assert_eq!(completed(&events).len(), 3, "{policy:?}");
            assert_eq!(hit_tokens(&store, 1), Some(20), "{policy:?}");
            let first_token = store.borrow()[RequestId(2)].telemetry.first_output_time;
            first_token.expect("request 2 finishes")
        };
        assert_eq!(
            first_token_of_request_2(ReadWaitPolicy::PassOver),
            Time::from_ms(2.1)
        );
        assert_eq!(
            first_token_of_request_2(ReadWaitPolicy::Block),
            Time::from_ms(2.8)
        );
    }

    #[test]
    fn warm_start_reads_a_pre_run_context_from_the_slowest_tier() {
        // A session's first request in the run declares 40 tokens: with warm
        // start they come from the tier (0.8 ms), without it they are computed.
        for (warm_start, hit, read_ms) in [(true, 40, 0.8), (false, 0, 0.0)] {
            let store = shared_with(&[(0, 4, 1)]);
            as_session(&store, 0, 7, 40, 0.0);
            let mut worker = head_with(
                Rc::clone(&store),
                WorkerConfig {
                    prefix_tier_warm_start: warm_start,
                    ..tiered_config()
                },
            );
            let mut events = Vec::new();
            worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
            run_until(&mut worker, Time::ZERO, Time::from_ms(20.0), &mut events);
            assert_eq!(completed(&events), vec![RequestId(0)]);
            assert_eq!(hit_tokens(&store, 0), Some(hit));
            // Stage 0 starts once the read lands.
            let launches = launched(&events);
            assert!(
                launches[0].2 > Time::from_ms(read_ms),
                "warm_start={warm_start}: {launches:?}"
            );
        }
    }

    /// A head whose tiers store a recurrent state of 2 bytes (one tier
    /// token) per context, as a loading area needs.
    fn staged_head(store: SharedRequests, config: WorkerConfig) -> PipelineHeadWorker<FakeModel> {
        build_pipeline_head_worker(
            WorkerId(0),
            "stage",
            Arc::new(FakeModel::for_ms(1.0)),
            PipelineLayout {
                tier_bytes: TierBytes {
                    per_token: 2,
                    state: 2,
                },
                ..LAYOUT
            },
            &kv_layout(),
            &contract::kv_layout::PipelineKvShares::without_copies(vec![kv_layout(); 2]),
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            None,
        )
    }

    /// 40% of HBM's 120 tokens is the loading area: 48 tokens.
    fn staged_config(prefix_tiers: Vec<crate::worker::kv::TierSpec>) -> WorkerConfig {
        WorkerConfig {
            prefix_tiers,
            prefix_tier_warm_start: true,
            prefix_tier_loading_area: 0.4,
            ..tiered_config()
        }
    }

    #[test]
    fn staged_reads_start_in_order_and_a_later_one_never_jumps_the_head() {
        // Pre-run contexts of 40, 30 and 5 tokens in DRAM, each with its
        // state's one tier token. Session 7's read takes 41 of the 48-token
        // area; session 8's 31 do not fit beside it, and session 9's 6 would
        // but may not jump it. Both wait in the queue,
        // passed over: the plain prompt behind them runs at once.
        let store = shared_with(&[(0, 4, 1), (1, 4, 1), (2, 4, 1), (3, 8, 1)]);
        as_session(&store, 0, 7, 40, 0.0);
        as_session(&store, 1, 8, 30, 0.0);
        as_session(&store, 2, 9, 5, 0.0);
        let mut worker = staged_head(
            Rc::clone(&store),
            staged_config(tiered_config().prefix_tiers),
        );
        for id in 0..4 {
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        assert_eq!(worker.admission.reading_requests(), 1);
        run_until(&mut worker, Time::ZERO, Time::from_ms(60.0), &mut events);
        assert_eq!(launched(&events)[0], (1, 8, Time::from_ms(1.0)));
        assert_eq!(completed(&events).len(), 4);
        for (id, hit) in [(0, 40), (1, 30), (2, 5)] {
            assert_eq!(hit_tokens(&store, id), Some(hit));
        }
    }

    #[test]
    fn a_staged_ssd_read_lands_in_dram_and_hops_on_to_hbm() {
        // Session 7's 40 pre-run tokens and its state's one tier token are in
        // SSD (5 tokens per ms): they reach DRAM's loading area at 8.2 ms and
        // hop on to HBM on DRAM's channel (50 tokens per ms) by 9.02 ms; then
        // the request launches.
        let store = shared_with(&[(0, 4, 1)]);
        as_session(&store, 0, 7, 40, 0.0);
        let mut tiers = tiered_config().prefix_tiers;
        tiers.push(crate::worker::kv::TierSpec {
            name: "ssd",
            capacity_gb: 1e-5,
            read_gb_per_s: 1e-5,
            writes: crate::worker::kv::TierWrites::EveryContext,
            policy: crate::worker::PrefixCachePolicy::Lru,
        });
        let mut worker = staged_head(Rc::clone(&store), staged_config(tiers));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        assert_eq!(
            worker.tick(Time::ZERO, &mut events),
            Some(Time::from_us(8_200))
        );
        assert_eq!(
            worker.tick(Time::from_us(8_200), &mut events),
            Some(Time::from_us(9_020))
        );
        assert!(events.is_empty());
        run_until(
            &mut worker,
            Time::from_us(9_020),
            Time::from_ms(60.0),
            &mut events,
        );
        assert_eq!(launched(&events), [(1, 4, Time::from_us(10_020))]);
        assert_eq!(hit_tokens(&store, 0), Some(40));
    }

    // ── Force-schedule cost classes ──────────────────────────────────────────

    fn hits_first(hits_first: HitsFirst, after_ms: f64) -> Option<ForceSchedule> {
        Some(ForceSchedule {
            after: Time::from_ms(after_ms),
            hits_first,
        })
    }

    #[test]
    fn hits_first_admits_an_overdue_hit_before_an_older_overdue_miss() {
        // HBM holds 120 tokens and session 7's 50. A 100-token prompt of
        // session 8 (arrived 4 ms) and session 7's round 1 (5 ms) are both
        // overdue when the head first looks at 10 ms. Oldest first admits the
        // prompt, whose footprint evicts session 7, so round 1 recomputes;
        // hits first admits round 1 on its context first. Gated on an at-risk
        // tier context, hits first stays off without tiers: oldest first.
        for (order, hit) in [
            (HitsFirst::Off, 0),
            (HitsFirst::Always, 50),
            (HitsFirst::WhenAtRisk, 0),
        ] {
            let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
            as_session(&store, 0, 7, 0, 0.0);
            as_session(&store, 1, 8, 0, 4.0);
            as_session(&store, 2, 7, 51, 5.0);
            let mut worker = head_with(
                Rc::clone(&store),
                WorkerConfig {
                    max_batch_tokens: Some(64),
                    attn_kv_bytes: 240,
                    force_schedule: hits_first(order, 2.0),
                    ..srpt_config()
                },
            );
            let mut events = Vec::new();
            worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
            run_until(&mut worker, Time::ZERO, Time::from_ms(3.0), &mut events);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
            worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
            run_until(
                &mut worker,
                Time::from_ms(10.0),
                Time::from_ms(80.0),
                &mut events,
            );
            assert_eq!(completed(&events).len(), 3, "{order:?}");
            assert_eq!(hit_tokens(&store, 2), Some(hit), "{order:?}");
        }
    }

    #[test]
    fn hits_first_when_at_risk_splits_only_while_the_overdue_misses_would_evict_a_held_context() {
        // Session 7's 50 tokens and session 8's 100 are in DRAM; HBM (120
        // tokens) holds only session 8's. At 10 ms a 100-token prompt of
        // session 9 (arrived 4 ms) is overdue and session 7's round 1 (9 ms)
        // is not. Oldest first runs the prompt, whose footprint leaves no room
        // for round 1's read; its context is then written through DRAM. In a
        // 150-token DRAM that write evicts session 7, so round 1 recomputes:
        // the context is at risk and the gated split reads it first. In a
        // 500-token DRAM it is not at risk: the gate keeps oldest first and
        // round 1 still finds its context after the prompt.
        for (dram_tokens, order, hit, round1_first) in [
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
            let mut config = tiered_config();
            config.prefix_tiers[0].capacity_gb = f64::from(2 * dram_tokens) * 1e-9;
            let mut worker = head_with(
                Rc::clone(&store),
                WorkerConfig {
                    force_schedule: hits_first(order, 5.0),
                    ..WorkerConfig {
                        pending_order: PendingOrderKind::ShortestPrefillFirst,
                        started_order: StartedOrder::ShortestRemaining,
                        ..config
                    }
                },
            );
            let mut events = Vec::new();
            worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
            run_until(&mut worker, Time::ZERO, Time::from_ms(2.0), &mut events);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
            run_until(
                &mut worker,
                Time::from_ms(3.0),
                Time::from_ms(9.0),
                &mut events,
            );
            assert_eq!(completed(&events), vec![RequestId(0), RequestId(1)]);
            let round1 = store.borrow()[RequestId(3)].request.definition.session;
            assert_eq!(worker.kv_store.resident_prefix_tokens(4, round1), 0);
            assert_eq!(worker.kv_store.reusable_prefix_tokens(0, 4, round1), 50);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
            worker.enqueue(PipelineHeadMsg::Request(RequestId(3)));
            run_until(
                &mut worker,
                Time::from_ms(10.0),
                Time::from_ms(80.0),
                &mut events,
            );
            let label = format!("DRAM {dram_tokens}, {order:?}");
            let done = completed(&events);
            assert_eq!(done.len(), 4, "{label}");
            assert_eq!(hit_tokens(&store, 3), Some(hit), "{label}");
            let position = |id| done.iter().position(|&request| request == RequestId(id));
            assert_eq!(position(3) < position(2), round1_first, "{label}: {done:?}");
        }
    }

    /// The 4-token prompt of a session's second request, whose 8-token prefix
    /// the first left in the cache: its ready time, the hit, and what the
    /// tick that admitted it asked to be woken at.
    fn second_round(balanced: bool) -> (Time, u32, Option<Time>) {
        use common::SessionInput;
        use contract::kv_layout::{KvCacheLayout, KvCachePart, PipelineKvShares};
        use crate::worker::kv::BalancedRetentionSpec;
        let store = shared_with(&[(0, 8, 1), (1, 4, 1)]);
        {
            let mut requests = store.borrow_mut();
            for (request, declared) in [(RequestId(0), 0), (RequestId(1), 8)] {
                requests[request].request.definition.session = SessionInput::Session {
                    session_id: 7,
                    session_start_time: Time::ZERO,
                    declared_prefix_tokens: declared,
                    prefix_source: None,
                };
            }
        }
        // Each stage reads 4 B/token; the model stores 6 B/token once, so a
        // retained token costs 3 B per stage and a hit pulls 1 B/token back.
        let per_token = |bytes| {
            KvCacheLayout::new().with_part(KvCachePart::per_token(
                "kv",
                bytes,
                contract::kv_layout::KvPrecision::FP8_E4M3,
            ))
        };
        let mut worker = build_pipeline_head_worker(
            WorkerId(0),
            "stage",
            Arc::new(FakeModel::for_ms(1.0)),
            LAYOUT,
            &per_token(4),
            &PipelineKvShares {
                stages: vec![per_token(4), per_token(4)],
                unique: per_token(6),
            },
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(16),
                attn_kv_bytes: 1_000,
                balanced_retention: balanced.then(|| BalancedRetentionSpec {
                    copy: crate::worker::shared::copy_engine::CopyEngine::linear(
                        Time::from_ms(1.0),
                        0.0,
                        1e12,
                    ),
                    pieces_per_block: 1,
                }),
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            None,
        );
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.tick(Time::ZERO, &mut events);
        worker.tick(Time::from_ms(1.0), &mut events);
        worker.enqueue(PipelineHeadMsg::MicrobatchExit {
            microbatch: 1,
            at: Time::from_ms(2.0),
        });
        worker.tick(Time::from_ms(2.0), &mut events);
        assert_eq!(completed(&events), vec![RequestId(0)]);
        events.clear();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let wake = worker.tick(Time::from_ms(3.0), &mut events);
        for ms in [4.0, 5.0] {
            worker.tick(Time::from_ms(ms), &mut events);
        }
        let launches = launched(&events);
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].1, 4);
        let hit = store.borrow()[RequestId(1)]
            .telemetry
            .prefix_cache_hit_tokens
            .unwrap_or(0);
        (launches[0].2, hit, wake)
    }

    #[test]
    fn a_balanced_hit_waits_for_its_pull_before_the_first_chunk() {
        // Copies kept: the prompt forms at its arrival (3 ms), ready at 4 ms.
        let (ready, hit, wake) = second_round(false);
        assert_eq!((ready, hit), (Time::from_ms(4.0), 8));
        assert_eq!(wake, Some(Time::from_ms(4.0)));
        // Balanced: the 1 ms pull lands at 4 ms, the idle head wakes then and
        // the chunk is ready a microbatch later.
        let (ready, hit, wake) = second_round(true);
        assert_eq!((ready, hit), (Time::from_ms(5.0), 8));
        assert_eq!(wake, Some(Time::from_ms(4.0)));
    }

    // ── PD hand-off ──────────────────────────────────────────────────────────

    fn handed_off(events: &[PipelineHeadEvent]) -> Vec<(RequestId, u64, Vec<u64>)> {
        events
            .iter()
            .filter_map(|event| match event {
                PipelineHeadEvent::PrefillDone {
                    req,
                    kv_tokens,
                    stage_bytes,
                    ..
                } => Some((*req, *kv_tokens, stage_bytes.to_vec())),
                _ => None,
            })
            .collect()
    }

    /// A PD prefill head with 120 tokens of HBM (2 B/token), 64-token
    /// microbatches and `release`.
    fn pd_head(store: SharedRequests, release: PdRelease) -> PipelineHeadWorker<FakeModel> {
        head_with(
            store,
            WorkerConfig {
                max_batch_tokens: Some(64),
                attn_kv_bytes: 240,
                pd_handoff: Some(release),
                ..WorkerConfig::default()
            },
        )
    }

    #[test]
    fn a_handed_off_context_blocks_capacity_until_its_pull_releases_it() {
        for release in [PdRelease::Retain, PdRelease::Drop] {
            // A 100-token prompt, then a 50-token one: 150 tokens do not fit
            // 120 while the first is held.
            let store = shared_with(&[(0, 100, 5), (1, 50, 5)]);
            let mut worker = pd_head(Rc::clone(&store), release);
            let mut events = Vec::new();
            worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
            worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
            run_until(&mut worker, Time::ZERO, Time::from_ms(30.0), &mut events);
            // Request 0 leaves with its first token and its whole prompt,
            // each stage's 2 B/token slice; it does not complete here.
            assert_eq!(
                handed_off(&events),
                vec![(RequestId(0), 100, vec![200, 200])]
            );
            assert!(completed(&events).is_empty());
            assert_eq!(
                store.borrow()[RequestId(0)].progress.output_tokens_emitted,
                1
            );
            // Request 1 never starts while request 0 is held.
            let prompts_launched = launched(&events).len();
            assert_eq!(prompts_launched, 2, "only request 0's two chunks ran");

            worker.enqueue(PipelineHeadMsg::ReleaseKv {
                req: RequestId(0),
                at: Time::from_ms(40.0),
            });
            run_until(
                &mut worker,
                Time::from_ms(40.0),
                Time::from_ms(80.0),
                &mut events,
            );
            assert_eq!(
                handed_off(&events).last().map(|(req, ..)| *req),
                Some(RequestId(1)),
                "{release:?}: the release made room for request 1"
            );
        }
    }

    #[test]
    fn a_released_context_is_retained_under_retain_and_freed_under_drop() {
        let hit = |release| {
            // Session 7: a 50-token prompt with 5 outputs, then a round
            // declaring its 55 tokens. Only the prompt's KV lives here: the
            // outputs were decoded elsewhere.
            let store = shared_with(&[(0, 50, 5), (1, 4, 5)]);
            as_session(&store, 0, 7, 0, 0.0);
            as_session(&store, 1, 7, 55, 50.0);
            let mut worker = pd_head(Rc::clone(&store), release);
            let mut events = Vec::new();
            worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
            run_until(&mut worker, Time::ZERO, Time::from_ms(20.0), &mut events);
            assert_eq!(
                handed_off(&events),
                vec![(RequestId(0), 50, vec![100, 100])]
            );
            worker.enqueue(PipelineHeadMsg::ReleaseKv {
                req: RequestId(0),
                at: Time::from_ms(30.0),
            });
            run_until(
                &mut worker,
                Time::from_ms(30.0),
                Time::from_ms(40.0),
                &mut events,
            );
            worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
            run_until(
                &mut worker,
                Time::from_ms(50.0),
                Time::from_ms(80.0),
                &mut events,
            );
            assert_eq!(handed_off(&events).len(), 2);
            hit_tokens(&store, 1)
        };
        assert_eq!(hit(PdRelease::Retain), Some(50));
        assert_eq!(hit(PdRelease::Drop).unwrap_or(0), 0);
    }

    // ── PD write-back ────────────────────────────────────────────────────────

    /// A PD prefill head taking write-backs into its DRAM tier, on a cluster
    /// moving 100 B per ms, with stage 1's and a decode rank's groups beside
    /// it: returns the head and `(stage groups, decode group)`.
    fn writeback_head(
        store: SharedRequests,
        config: WorkerConfig,
    ) -> (PipelineHeadWorker<FakeModel>, Rc<[u16]>, u16) {
        let cluster: crate::worker::gpu_cluster::SharedGpuCluster =
            Rc::new(std::cell::RefCell::new(crate::worker::GpuCluster::new(
                crate::worker::CostSource::analytic(1e-4),
            )));
        let config = WorkerConfig {
            pd_handoff: Some(PdRelease::Retain),
            pd_writeback: true,
            ..config
        };
        let layout = PipelineLayout {
            tier_bytes: TierBytes {
                per_token: 2,
                state: 0,
            },
            ..LAYOUT
        };
        let head = build_pipeline_head_worker(
            WorkerId(0),
            "stage",
            Arc::new(FakeModel::for_ms(1.0)),
            layout,
            &kv_layout(),
            &contract::kv_layout::PipelineKvShares::without_copies(vec![kv_layout(); 2]),
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            Rc::clone(&cluster),
            None,
        );
        let mut cluster = cluster.borrow_mut();
        let stage1 = cluster.allocate(0, 1, 1, "test-gpu", "stage");
        let stage1 = cluster.register_comm_group(stage1, 1, "stage", 1);
        let decode = cluster.allocate(1, 0, 1, "test-gpu", "decode");
        let decode = cluster.register_comm_group(decode, 1, "decode", 0);
        let groups: Rc<[u16]> = Rc::from(vec![head.send_gid(), stage1]);
        (head, groups, decode)
    }

    fn writeback(
        req: u32,
        kv_tokens: u64,
        groups: &Rc<[u16]>,
        decode: u16,
        at_ms: f64,
    ) -> PipelineHeadMsg {
        PipelineHeadMsg::Writeback(crate::worker::types::DecodeWriteback {
            req: RequestId(req),
            kv_tokens,
            source_gid: decode,
            stage_groups: Rc::clone(groups),
            decode_worker: WorkerId(9),
            at: Time::from_ms(at_ms),
        })
    }

    fn writebacks_landed(events: &[PipelineHeadEvent]) -> Vec<(RequestId, Time)> {
        events
            .iter()
            .filter_map(|event| match event {
                PipelineHeadEvent::WritebackLanded {
                    req,
                    decode_worker,
                    at,
                    ..
                } => {
                    assert_eq!(*decode_worker, WorkerId(9));
                    Some((*req, *at))
                }
                _ => None,
            })
            .collect()
    }

    /// Session 7's round 0 (a 50-token prompt, 5 outputs) is handed off at
    /// about 2 ms and pulled at 30 ms.
    fn first_round_pulled(
        worker: &mut PipelineHeadWorker<FakeModel>,
        events: &mut Vec<PipelineHeadEvent>,
    ) {
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        run_until(worker, Time::ZERO, Time::from_ms(20.0), events);
        assert_eq!(handed_off(events), vec![(RequestId(0), 50, vec![100, 100])]);
        worker.enqueue(PipelineHeadMsg::ReleaseKv {
            req: RequestId(0),
            at: Time::from_ms(30.0),
        });
        run_until(worker, Time::from_ms(30.0), Time::from_ms(31.0), events);
    }

    #[test]
    fn a_written_back_round_is_the_next_rounds_prefix() {
        // Round 1 declares round 0's 55 tokens. Without a write-back the
        // head retained only the 50-token prompt
        // (`a_released_context_is_retained_under_retain_and_freed_under_drop`);
        // the decode's write-back of the prompt and 4 outputs makes it 54.
        let store = shared_with(&[(0, 50, 5), (1, 4, 5)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 1, 7, 55, 60.0);
        let (mut worker, groups, decode) = writeback_head(Rc::clone(&store), tiered_config());
        let mut events = Vec::new();
        first_round_pulled(&mut worker, &mut events);
        worker.enqueue(writeback(0, 54, &groups, decode, 40.0));
        // The head wakes at the landing by itself.
        run_until(
            &mut worker,
            Time::from_ms(40.0),
            Time::from_ms(59.0),
            &mut events,
        );
        let landed = writebacks_landed(&events);
        assert_eq!(landed.len(), 1);
        assert!(landed[0].1 > Time::from_ms(40.0), "{landed:?}");
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        run_until(
            &mut worker,
            Time::from_ms(60.0),
            Time::from_ms(90.0),
            &mut events,
        );
        assert_eq!(handed_off(&events).len(), 2);
        assert_eq!(hit_tokens(&store, 1), Some(54));
    }

    #[test]
    fn a_delta_writeback_sends_only_the_tokens_the_head_lacks() {
        // `a_written_back_round_is_the_next_rounds_prefix` with a full and a
        // delta payload. The head retained the 50-token prompt, so the delta
        // sends 4 of the 54 tokens (8 B per stage, not 108) and lands sooner;
        // either way round 1 hits all 54.
        let run = |payload| {
            let store = shared_with(&[(0, 50, 5), (1, 4, 5)]);
            as_session(&store, 0, 7, 0, 0.0);
            as_session(&store, 1, 7, 55, 60.0);
            let config = WorkerConfig {
                pd_writeback_payload: payload,
                ..tiered_config()
            };
            let (mut worker, groups, decode) = writeback_head(Rc::clone(&store), config);
            let mut events = Vec::new();
            first_round_pulled(&mut worker, &mut events);
            worker.enqueue(writeback(0, 54, &groups, decode, 40.0));
            run_until(
                &mut worker,
                Time::from_ms(40.0),
                Time::from_ms(59.0),
                &mut events,
            );
            let landed = writebacks_landed(&events);
            assert_eq!(landed.len(), 1);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
            run_until(
                &mut worker,
                Time::from_ms(60.0),
                Time::from_ms(90.0),
                &mut events,
            );
            assert_eq!(hit_tokens(&store, 1), Some(54));
            landed[0].1 - Time::from_ms(40.0)
        };
        let full = run(crate::worker::config::WritebackPayload::Full);
        let delta = run(crate::worker::config::WritebackPayload::Delta);
        let ratio = delta.as_ms() / full.as_ms();
        assert!((ratio - 8.0 / 108.0).abs() < 0.02, "{delta:?} vs {full:?}");
    }

    #[test]
    fn a_writeback_starts_at_its_arrival_while_held_hand_offs_fill_hbm() {
        // Round 0 retained, then a 100-token prompt pushes it out of HBM and
        // stays held until 70 ms. The 54-token write-back lands in DRAM
        // meanwhile (it holds no HBM), and round 2 hits it.
        let store = shared_with(&[(0, 50, 5), (1, 100, 5), (2, 4, 5)]);
        as_session(&store, 0, 7, 0, 0.0);
        as_session(&store, 2, 7, 55, 100.0);
        let (mut worker, groups, decode) = writeback_head(Rc::clone(&store), tiered_config());
        let mut events = Vec::new();
        first_round_pulled(&mut worker, &mut events);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        run_until(
            &mut worker,
            Time::from_ms(31.0),
            Time::from_ms(39.0),
            &mut events,
        );
        assert_eq!(handed_off(&events).len(), 2);
        worker.enqueue(writeback(0, 54, &groups, decode, 40.0));
        run_until(
            &mut worker,
            Time::from_ms(40.0),
            Time::from_ms(69.0),
            &mut events,
        );
        let landed = writebacks_landed(&events);
        assert_eq!(landed.len(), 1);
        assert!(landed[0].1 < Time::from_ms(70.0), "{landed:?}");
        worker.enqueue(PipelineHeadMsg::ReleaseKv {
            req: RequestId(1),
            at: Time::from_ms(70.0),
        });
        worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
        run_until(
            &mut worker,
            Time::from_ms(100.0),
            Time::from_ms(160.0),
            &mut events,
        );
        assert_eq!(hit_tokens(&store, 2), Some(54));
    }

    #[test]
    fn a_foreign_writeback_is_acknowledged_at_its_arrival() {
        // Request 5 was never handed off here: nothing to take back.
        let store = shared_with(&[(0, 50, 5)]);
        let (mut worker, groups, decode) = writeback_head(Rc::clone(&store), tiered_config());
        let mut events = Vec::new();
        worker.enqueue(writeback(0, 54, &groups, decode, 40.0));
        run_until(
            &mut worker,
            Time::from_ms(40.0),
            Time::from_ms(41.0),
            &mut events,
        );
        assert_eq!(
            writebacks_landed(&events),
            vec![(RequestId(0), Time::from_ms(40.0))]
        );
    }

    // ── Attention-DP ranks ───────────────────────────────────────────────────

    /// A head whose stage spans two attention-DP ranks (one KV partition,
    /// queue and budget each), `depth` stages deep.
    fn dp2_head(
        store: SharedRequests,
        depth: u16,
        config: WorkerConfig,
    ) -> PipelineHeadWorker<FakeModel> {
        build_pipeline_head_worker(
            WorkerId(0),
            "stage",
            Arc::new(FakeModel::with_dp_groups(1.0, 2)),
            PipelineLayout { depth, ..LAYOUT },
            &kv_layout(),
            &contract::kv_layout::PipelineKvShares::without_copies(vec![
                kv_layout();
                usize::from(depth)
            ]),
            store,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
            None,
        )
    }

    /// Each launched microbatch's chunk lengths per rank.
    fn launched_rank_chunks(events: &[PipelineHeadEvent]) -> Vec<Vec<Vec<u32>>> {
        events
            .iter()
            .filter_map(|event| match event {
                PipelineHeadEvent::MicrobatchLaunched { microbatch, .. } => Some(
                    microbatch
                        .input
                        .groups
                        .iter()
                        .map(|group| {
                            group
                                .prefill_chunk_pairs
                                .iter()
                                .map(|&(_, length)| length)
                                .collect()
                        })
                        .collect(),
                ),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn each_attention_dp_rank_fills_its_own_token_budget() {
        // Round robin: prompts 0 and 2 on rank 0, prompt 1 on rank 1. Each
        // rank fills its own 2048 tokens, so the microbatch carries 3048.
        let store = shared_with(&[(0, 3000, 1), (1, 1000, 1), (2, 1000, 1)]);
        let mut worker = dp2_head(
            store,
            4,
            WorkerConfig {
                max_batch_tokens: Some(2048),
                attn_kv_bytes: 1_000_000,
                ..WorkerConfig::default()
            },
        );
        for id in 0..3 {
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        assert_eq!(worker.status().queued_requests, 1);
        worker.tick(Time::from_ms(1.0), &mut events);
        worker.tick(Time::from_ms(2.0), &mut events);
        assert_eq!(
            launched_rank_chunks(&events)[0],
            vec![vec![2048], vec![1000]]
        );
        // Rank 0 finishes its long prompt before it reaches prompt 2.
        assert_eq!(
            launched_rank_chunks(&events)[1],
            vec![vec![952, 1000], vec![]]
        );
    }

    #[test]
    fn an_external_decode_hands_the_context_back_to_the_rank_that_released_it() {
        // Request 0 (standalone) lands on rank 0, session 7's round 0 on rank
        // 1. Its hand-back extends rank 1's retained prefix, so round 1 goes
        // there and hits all but the last output.
        let store = shared_with(&[(0, 30, 1), (1, 50, 5), (2, 4, 5)]);
        as_session(&store, 1, 7, 0, 0.0);
        as_session(&store, 2, 7, 55, 10.0);
        let mut worker = dp2_head(
            Rc::clone(&store),
            2,
            WorkerConfig {
                external_decode: true,
                ..tiered_config()
            },
        );
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        run_until(&mut worker, Time::ZERO, Time::from_ms(9.0), &mut events);
        assert_eq!(completed(&events), vec![RequestId(0), RequestId(1)]);
        let round_1 = store.borrow()[RequestId(2)].request.definition.session;
        assert_eq!(worker.kv_store.retained_prefix_partition(round_1), Some(1));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
        run_until(
            &mut worker,
            Time::from_ms(10.0),
            Time::from_ms(20.0),
            &mut events,
        );
        assert_eq!(hit_tokens(&store, 2), Some(54));
    }

    #[test]
    fn a_pd_hold_takes_the_capacity_of_the_rank_that_prefilled_the_request() {
        // 120 tokens per rank. Requests 0 and 2 go to rank 0, request 1 to
        // rank 1: 0 and 1 are held at once, each on its own rank, and 2 waits
        // for rank 0's hold, not rank 1's.
        let store = shared_with(&[(0, 100, 5), (1, 100, 5), (2, 50, 5)]);
        let mut worker = dp2_head(
            Rc::clone(&store),
            2,
            WorkerConfig {
                max_batch_tokens: Some(64),
                attn_kv_bytes: 240,
                pd_handoff: Some(PdRelease::Retain),
                ..WorkerConfig::default()
            },
        );
        let mut events = Vec::new();
        for id in 0..3 {
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        run_until(&mut worker, Time::ZERO, Time::from_ms(30.0), &mut events);
        let handed: Vec<RequestId> = handed_off(&events).iter().map(|(req, ..)| *req).collect();
        assert_eq!(handed, vec![RequestId(0), RequestId(1)]);
        worker.enqueue(PipelineHeadMsg::ReleaseKv {
            req: RequestId(1),
            at: Time::from_ms(40.0),
        });
        run_until(
            &mut worker,
            Time::from_ms(40.0),
            Time::from_ms(60.0),
            &mut events,
        );
        assert_eq!(
            handed_off(&events).len(),
            2,
            "rank 1's release frees rank 1"
        );
        worker.enqueue(PipelineHeadMsg::ReleaseKv {
            req: RequestId(0),
            at: Time::from_ms(70.0),
        });
        run_until(
            &mut worker,
            Time::from_ms(70.0),
            Time::from_ms(100.0),
            &mut events,
        );
        assert_eq!(
            handed_off(&events).last().map(|(req, ..)| *req),
            Some(RequestId(2))
        );
    }

    // ── Late binding across the attention-DP ranks ─────────────────────────

    fn late(config: WorkerConfig) -> WorkerConfig {
        WorkerConfig {
            dp_placement: crate::worker::config::DpPlacement::LateBinding,
            ..config
        }
    }

    /// 2048 tokens per rank and ample KV.
    fn wide(config: WorkerConfig) -> WorkerConfig {
        WorkerConfig {
            max_batch_tokens: Some(2048),
            attn_kv_bytes: 1_000_000,
            ..config
        }
    }

    /// The first microbatch's chunks per rank, and what stayed queued.
    fn first_microbatch(prompts: &[u32], config: WorkerConfig) -> (Vec<Vec<u32>>, usize) {
        let requests: Vec<(u32, u32, u32)> = prompts
            .iter()
            .enumerate()
            .map(|(id, &tokens)| (id as u32, tokens, 1))
            .collect();
        let mut worker = dp2_head(shared_with(&requests), 4, wide(config));
        for id in 0..prompts.len() as u32 {
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        let queued = worker.status().queued_requests as usize;
        worker.tick(Time::from_ms(1.0), &mut events);
        (launched_rank_chunks(&events)[0].clone(), queued)
    }

    #[test]
    fn late_binding_offers_each_request_to_the_rank_with_the_least_work_ahead() {
        // Round robin pins the third prompt behind the 3000-token one; late
        // binding sends it to the rank whose fill reaches it this step.
        let (chunks, _) = first_microbatch(&[3000, 1000, 1000], WorkerConfig::default());
        assert_eq!(chunks, vec![vec![2048], vec![1000]]);
        let (chunks, _) = first_microbatch(&[3000, 1000, 1000], late(WorkerConfig::default()));
        assert_eq!(chunks, vec![vec![2048], vec![1000, 1000]]);
    }

    #[test]
    fn late_binding_keeps_requests_no_rank_reaches_in_the_shared_queue() {
        let (chunks, queued) = first_microbatch(&[3000, 3000, 500], late(WorkerConfig::default()));
        assert_eq!(chunks, vec![vec![2048], vec![2048]]);
        assert_eq!(queued, 1, "the third prompt waits unbound");
    }

    #[test]
    fn late_binding_with_srpt_offers_short_prompts_first_to_both_ranks() {
        let (chunks, _) = first_microbatch(&[5000, 700, 600, 500, 400], late(srpt_config()));
        // Shortest first, each to the rank with less work ahead; the
        // 5000-token prompt fills what its rank has left.
        assert_eq!(chunks, vec![vec![400, 600, 1048], vec![500, 700]]);
    }

    /// A per-request cap leaves room beside a long prompt. Catches late
    /// binding counting the whole prompt as this step's work, which keeps a
    /// request waiting that a rank could take now.
    #[test]
    fn late_binding_counts_a_long_prompt_by_what_it_takes_this_step() {
        let config = WorkerConfig {
            microbatch_budget: MicrobatchBudget {
                long_prefill_token_threshold: Some(1000),
                ..MicrobatchBudget::default()
            },
            ..late(WorkerConfig::default())
        };
        // Both long prompts are queued, then offered.
        let (chunks, queued) = first_microbatch(&[3000, 3000, 500], config.clone());
        assert_eq!(chunks, vec![vec![1000, 500], vec![1000]]);
        assert_eq!(queued, 0);
        // Both have started when the short one arrives.
        let store = shared_with(&[(0, 3000, 1), (1, 3000, 1), (2, 500, 1)]);
        let mut worker = dp2_head(store, 4, wide(config));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        worker.tick(Time::ZERO, &mut events);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(2)));
        worker.tick(Time::from_ms(1.0), &mut events);
        worker.tick(Time::from_ms(2.0), &mut events);
        assert_eq!(
            launched_rank_chunks(&events),
            vec![
                vec![vec![1000], vec![1000]],
                vec![vec![1000, 500], vec![1000]],
            ]
        );
    }

    #[test]
    fn even_rank_split_cuts_every_rank_to_the_least_loaded_one() {
        let config = WorkerConfig {
            microbatch_budget: MicrobatchBudget {
                split: PrefillSplit::Even { min_tokens: 256 },
                ..EVEN
            },
            dp_even_rank_split: true,
            ..late(WorkerConfig::default())
        };
        // The even split alone would put 750 of the 3000-token prompt in;
        // the rank split cuts it to the other rank's 300.
        let (chunks, _) = first_microbatch(&[3000, 300], config.clone());
        assert_eq!(chunks, vec![vec![300], vec![300]]);
        // Floored at min_microbatch_tokens.
        let (chunks, _) = first_microbatch(&[3000, 100], config);
        assert_eq!(chunks, vec![vec![256], vec![100]]);
    }

    /// Order `id` by its own arrival in a first-come order, not its
    /// session's start.
    fn starts_session_at(store: &SharedRequests, id: u32, ms: f64) {
        if let SessionInput::Session {
            session_start_time, ..
        } = &mut store.borrow_mut()[RequestId(id)].request.definition.session
        {
            *session_start_time = Time::from_ms(ms);
        }
    }

    /// Two ranks of 120 tokens, 64-token microbatches, a DRAM tier, decode
    /// elsewhere. Round 0 of session 7 (50 tokens, 5 outputs) beside a
    /// 30-token prompt: the prompt takes rank 0, the session rank 1, whose
    /// hand-back retains 55 tokens there.
    fn late_session_on_rank_1(store: &SharedRequests) -> PipelineHeadWorker<FakeModel> {
        as_session(store, 1, 7, 0, 0.0);
        let mut worker = dp2_head(
            Rc::clone(store),
            2,
            late(WorkerConfig {
                external_decode: true,
                ..tiered_config()
            }),
        );
        let mut events = Vec::new();
        worker.enqueue(PipelineHeadMsg::Request(RequestId(0)));
        worker.enqueue(PipelineHeadMsg::Request(RequestId(1)));
        run_until(&mut worker, Time::ZERO, Time::from_ms(9.0), &mut events);
        assert_eq!(completed(&events), vec![RequestId(0), RequestId(1)]);
        let round_1 = store.borrow()[RequestId(4)].request.definition.session;
        assert_eq!(worker.kv_store.retained_prefix_partition(round_1), Some(1));
        worker
    }

    #[test]
    fn late_binding_keeps_a_session_on_its_home_rank_while_its_fill_reaches_it() {
        // Two prompts arrive before round 1: 20 tokens take rank 0, 30 rank 1.
        // Round 1 then has more work ahead on rank 1, but its context is
        // there and rank 1 still reaches it: it stays and hits 54.
        let store = shared_with(&[(0, 30, 1), (1, 50, 5), (2, 20, 1), (3, 30, 1), (4, 4, 5)]);
        as_session(&store, 4, 7, 55, 10.0);
        starts_session_at(&store, 4, 10.0);
        let mut worker = late_session_on_rank_1(&store);
        let mut events = Vec::new();
        for id in 2..5 {
            store.borrow_mut()[RequestId(id)].request.core.arrival_time = Time::from_ms(10.0);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        run_until(
            &mut worker,
            Time::from_ms(10.0),
            Time::from_ms(11.0),
            &mut events,
        );
        assert_eq!(
            launched_rank_chunks(&events)[0],
            vec![vec![20], vec![30, 5]]
        );
        assert_eq!(hit_tokens(&store, 4), Some(54));
    }

    #[test]
    fn late_binding_moves_a_session_whose_home_rank_cannot_reach_it() {
        // A 64-token prompt fills rank 1: round 1 goes to rank 0, its context
        // moving along, and still hits 54.
        let store = shared_with(&[(0, 30, 1), (1, 50, 5), (2, 20, 1), (3, 64, 1), (4, 4, 5)]);
        as_session(&store, 4, 7, 55, 10.0);
        starts_session_at(&store, 4, 10.0);
        let mut worker = late_session_on_rank_1(&store);
        let mut events = Vec::new();
        for id in 2..5 {
            store.borrow_mut()[RequestId(id)].request.core.arrival_time = Time::from_ms(10.0);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        run_until(
            &mut worker,
            Time::from_ms(10.0),
            Time::from_ms(11.0),
            &mut events,
        );
        assert_eq!(
            launched_rank_chunks(&events)[0],
            vec![vec![20, 5], vec![64]]
        );
        assert_eq!(hit_tokens(&store, 4), Some(54));
    }

    #[test]
    fn a_landed_read_is_admitted_on_its_rank_with_what_it_restored_after_one_read() {
        // Session 7's 55 tokens leave HBM for DRAM when two 64-token prompts
        // fill both ranks; round 1 reads them back once, on whichever rank
        // has room, and is admitted there with the read's 54-token hit: no
        // second read of a restored context.
        let store = shared_with(&[(0, 30, 1), (1, 50, 5), (2, 100, 1), (3, 100, 1), (4, 4, 5)]);
        as_session(&store, 4, 7, 55, 30.0);
        let mut worker = late_session_on_rank_1(&store);
        let mut events = Vec::new();
        for id in 2..4 {
            store.borrow_mut()[RequestId(id)].request.core.arrival_time = Time::from_ms(10.0);
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        run_until(
            &mut worker,
            Time::from_ms(10.0),
            Time::from_ms(29.0),
            &mut events,
        );
        let round_1 = store.borrow()[RequestId(4)].request.definition.session;
        assert_eq!(worker.kv_store.retained_prefix_partition(round_1), None);
        worker.enqueue(PipelineHeadMsg::Request(RequestId(4)));
        run_until(
            &mut worker,
            Time::from_ms(30.0),
            Time::from_ms(60.0),
            &mut events,
        );
        assert!(store.borrow()[RequestId(4)].lifecycle.completed);
        assert_eq!(hit_tokens(&store, 4), Some(54));
        let loads: u64 = worker
            .kv_store
            .tiers_report()
            .iter()
            .map(|report| report.tiers[0].counters.loads)
            .sum();
        assert_eq!(loads, 1);
    }

    #[test]
    fn late_binding_holds_a_pd_hand_off_on_the_rank_that_prefilled_it() {
        // 120 tokens per rank: two 100-token prompts take one rank each and
        // are held there after their hand-off; a 50-token prompt fits on
        // neither until a hold is released, and then on that rank.
        let store = shared_with(&[(0, 100, 5), (1, 100, 5), (2, 50, 5)]);
        let mut worker = dp2_head(
            Rc::clone(&store),
            2,
            late(WorkerConfig {
                max_batch_tokens: Some(64),
                attn_kv_bytes: 240,
                pd_handoff: Some(PdRelease::Retain),
                ..WorkerConfig::default()
            }),
        );
        let mut events = Vec::new();
        for id in 0..3 {
            worker.enqueue(PipelineHeadMsg::Request(RequestId(id)));
        }
        run_until(&mut worker, Time::ZERO, Time::from_ms(30.0), &mut events);
        let handed: Vec<RequestId> = handed_off(&events).iter().map(|(req, ..)| *req).collect();
        assert_eq!(handed, vec![RequestId(0), RequestId(1)]);
        worker.enqueue(PipelineHeadMsg::ReleaseKv {
            req: RequestId(1),
            at: Time::from_ms(40.0),
        });
        events.clear();
        run_until(
            &mut worker,
            Time::from_ms(40.0),
            Time::from_ms(60.0),
            &mut events,
        );
        assert_eq!(
            handed_off(&events).last().map(|(req, ..)| *req),
            Some(RequestId(2))
        );
        // It ran on rank 1, whose hold was released.
        assert!(launched_rank_chunks(&events)
            .iter()
            .all(|ranks| ranks[0].is_empty()));
    }
}
