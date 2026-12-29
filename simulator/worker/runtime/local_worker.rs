//! A worker that serves requests from their first token to their last.

use std::sync::Arc;

use common::{RequestId, SessionInput, Time, UnifiedStage, WorkerId};
use contract::IterwiseUnifiedModel;
use ledger::{Arrival, Batch, Ledger, Reserve};

use crate::worker::cost_buffers::CostBuffers;
use crate::worker::iter_worker::IterWorker;
use crate::worker::schedule::{Rules, Schedule};
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{WorkerEventCommon, WorkerMsgCommon, WorkerStatus};

use super::place::Place;
use super::{exec, record};

pub struct LocalWorker<M> {
    pub(super) context: WorkerContext,
    pub(super) model: Arc<M>,
    pub(super) cost: CostBuffers,
    pub(super) ledger: Ledger,
    pub(super) schedule: Schedule,
    pub(super) rules: Rules,
    pub(super) reserve: Box<dyn Reserve>,
    pub(super) place: Place,
    /// Requests that came at the moment the batch ends, to place once it is
    /// settled.
    pub(super) inbox: Vec<RequestId>,
    /// The batch on the GPU and when it ends.
    pub(super) computing: Option<(Batch, Time)>,
    pub(super) steps: u64,
}

impl<M: IterwiseUnifiedModel> LocalWorker<M> {
    fn step(&mut self, now: Time, events: &mut Vec<WorkerEventCommon>) -> Option<Time> {
        if let Some((batch, end)) = self.computing.take() {
            if now < end {
                self.computing = Some((batch, end));
                return Some(end);
            }
            self.settle(batch, now, events);
        }
        for id in std::mem::take(&mut self.inbox) {
            self.take_in(id);
        }
        self.start(now)
    }

    fn settle(&mut self, batch: Batch, now: Time, events: &mut Vec<WorkerEventCommon>) {
        let progress = self.ledger.settle(batch);
        record::record_progress(&self.context, &progress, now);
        let finished = progress.iter().filter(|step| step.finished);
        events.extend(finished.map(|step| WorkerEventCommon::RequestComplete {
            worker: self.context.id,
            req: step.request,
        }));
    }

    /// Place a request and let it wait.
    fn take_in(&mut self, id: RequestId) {
        let store = self.context.requests.borrow();
        let core = &store[id].request.core;
        let definition = &store[id].request.definition;
        self.ledger.arrive(Arrival {
            id,
            rank: Some(self.place.choose(&self.ledger, definition.session)),
            at: core.arrival_time,
            session: definition.session,
            prompt_tokens: definition.prompt_tokens,
            target_output: definition.target_output_tokens,
        });
    }

    fn start(&mut self, now: Time) -> Option<Time> {
        let rows = self.rules.budget.rows_per_rank;
        let plan = self.ledger.plan(&*self.reserve, now, rows, |draft| {
            (self.schedule)(draft, &self.rules)
        });
        record::record_plan(&self.context, &plan, now);
        let wake_at = plan.wake_at;
        let batch = self.ledger.commit(plan, &mut *self.reserve);
        if batch.is_empty() {
            let idle = self.ledger.waiting() + self.ledger.active() == 0;
            return wake_at.or((!idle).then_some(now));
        }
        self.steps += 1;
        let input = exec::model_input(&batch, self.ledger.ranks().count());
        let end = now + self.cost.run_iter(&*self.model, &input, self.steps, now);
        self.computing = Some((batch, end));
        Some(end)
    }
}

impl<M: IterwiseUnifiedModel> IterWorker for LocalWorker<M> {
    type Msg = WorkerMsgCommon;
    type Event = WorkerEventCommon;

    fn id(&self) -> WorkerId {
        self.context.id
    }

    fn enqueue(&mut self, WorkerMsgCommon::Request(id): WorkerMsgCommon) {
        let mut store = self.context.requests.borrow_mut();
        let record = &mut store[id];
        let arrived = record.request.core.arrival_time;
        self.context
            .stamp_stage(record, arrived, UnifiedStage::Pending as u16);
        drop(store);
        // One that comes as a batch ends is placed by the load after it.
        if self
            .computing
            .as_ref()
            .is_some_and(|&(_, end)| end <= arrived)
        {
            self.inbox.push(id);
        } else {
            self.take_in(id);
        }
    }

    fn tick(&mut self, now: Time, events: &mut Vec<WorkerEventCommon>) -> Option<Time> {
        self.step(now, events)
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus {
            queued_requests: (self.inbox.len() + self.ledger.waiting()) as u32,
            active_requests: self.ledger.active() as u32,
        }
    }

    fn retained_prefix_tokens(&self, session: SessionInput) -> u32 {
        let Some(id) = session.session_id() else {
            return 0;
        };
        let shared = session.declared_prefix_tokens();
        let ranks = 0..self.ledger.ranks().count();
        ranks
            .map(|rank| self.ledger.retained(rank, id, shared))
            .max()
            .unwrap_or(0)
    }
}
