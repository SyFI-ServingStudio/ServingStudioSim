//! Admission of a pipeline-parallel head stage, in two parts.
//!
//! - [`PipelineLifecycle`] (`lifecycle.rs`) keeps the books: what is in flight,
//!   tickets, completion, PD, reads and copies. There is one, because getting
//!   it wrong makes the simulated result wrong.
//! - A [`MicrobatchPlanner`] decides: it holds the waiting and started prompts
//!   and forms each microbatch as a whole, in whatever order it likes. There
//!   is one per way of scheduling, and it is chosen when the head is built.
//!
//! | Planner | A new request |
//! | --- | --- |
//! | [`PerRankQueues`] (`per_rank_queues.rs`, vLLM) | goes to one attention-DP rank's queue and stays there |
//! | [`SharedQueue`] (`shared_queue.rs`, `dp_placement: late-binding`) | waits in one queue until a rank can run it |
//!
//! Both form a microbatch in the same steps: bring the queue up to now, schedule
//! the decodes, schedule every rank's prefill (`refresh`,
//! [`MicrobatchSizing::schedule_decodes`], `schedule_prefill`). Another order of
//! the steps is another planner over the same queue (`batch_prefill_first.rs`, a
//! test); it does not copy how the queue places and admits.
//!
//! To add a planner, implement [`MicrobatchPlanner`] in its own file and choose
//! it in `build_pipeline_head_worker`. The parts a planner may reuse are
//! ordinary values and functions: [`MicrobatchSizing`] (budgets, decode cap,
//! chunk length), `Deadline` (a queue), and
//! `started_order::FillPrefillBudget::fill_prefill` (fill one rank's budget
//! with started and queued prompts).

#[cfg(test)]
pub(crate) mod batch_prefill_first;
mod lifecycle;
mod per_rank_queues;
mod shared_queue;
mod sizing;

use crate::worker::kv::{ChunkedPrefillKv, HandoffKv, TieredPrefixKv};
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{DecodeWriteback, IterBatchPlan};
use common::{RequestId, SessionInput, Time};

pub use lifecycle::MicrobatchTicket;
pub(crate) use lifecycle::PipelineLifecycle;
pub(crate) use per_rank_queues::PerRankQueues;
pub(crate) use shared_queue::SharedQueue;
pub(crate) use sizing::MicrobatchSizing;

use super::pd_handoff::{EarlyHandoffNote, LandedWriteback, PrefillHandoff};
use super::{AdmissionCandidate, MicrobatchAdmission};

/// The prefill tokens `prompts`, all admitted, have left to schedule.
fn remaining_tokens<'a, K: ChunkedPrefillKv>(
    kv_store: &K,
    prompts: impl IntoIterator<Item = &'a AdmissionCandidate>,
) -> u64 {
    prompts
        .into_iter()
        .map(|prompt| {
            let resolved = kv_store.resolved_prefill_context(prompt.request_id);
            u64::from(resolved.remaining_prefill_tokens())
        })
        .sum()
}

/// A request entering the head, as a planner queues it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Arrival {
    pub(crate) request: RequestId,
    pub(crate) arrival_time: Time,
    pub(crate) fresh_prompt_tokens: u32,
    /// The output tokens this pipeline computes.
    pub(crate) output_tokens: u32,
    pub(crate) session_input: SessionInput,
    pub(crate) conversation_start_time: Time,
}

/// Chooses what each microbatch carries. It owns every request that waits or
/// has unscheduled prefill tokens, except one whose read or copy
/// [`PipelineLifecycle`] is waiting for; one whose last chunk is scheduled is
/// in neither.
pub(crate) trait MicrobatchPlanner<K> {
    fn accept(&mut self, kv_store: &K, arrival: Arrival);
    /// Form one microbatch: schedule prefill chunks into `kv_store` and
    /// decodes into `lifecycle`. Scheduling nothing leaves stage 0 idle until
    /// something changes.
    fn form(
        &mut self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &mut K,
        context: &WorkerContext,
        now: Time,
    );
    /// Requests in its queues.
    fn queued(&self) -> usize;
    /// Whether any prompt it holds, queued or started, has prefill to
    /// schedule.
    fn prefill_waiting(&self) -> bool;
}

/// The admission of a pipeline head: the books, and the planner chosen for it.
pub struct PipelineAdmission<K> {
    lifecycle: PipelineLifecycle,
    planner: Box<dyn MicrobatchPlanner<K>>,
}

impl<K> PipelineAdmission<K> {
    pub(crate) fn new(
        lifecycle: PipelineLifecycle,
        planner: Box<dyn MicrobatchPlanner<K>>,
    ) -> Self {
        Self { lifecycle, planner }
    }

    #[cfg(test)]
    pub(crate) fn replace_planner(&mut self, planner: Box<dyn MicrobatchPlanner<K>>) {
        self.planner = planner;
    }

    #[cfg(test)]
    pub(crate) fn reading_requests(&self) -> usize {
        self.lifecycle.reads.reading()
    }
}

impl<K: TieredPrefixKv + HandoffKv> MicrobatchAdmission<K> for PipelineAdmission<K> {
    type Ticket = MicrobatchTicket;

    fn accept_request(&mut self, kv_store: &mut K, request: RequestId, context: &WorkerContext) {
        let arrival = self.lifecycle.arrive(request, context);
        self.planner.accept(kv_store, arrival);
    }

    fn form_microbatch(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        batch_plan: &mut IterBatchPlan,
        now: Time,
    ) -> bool {
        self.lifecycle.begin_microbatch(kv_store, now);
        self.planner
            .form(&mut self.lifecycle, kv_store, context, now);
        self.lifecycle
            .finish_microbatch(kv_store, batch_plan, self.planner.prefill_waiting())
    }

    fn commit_microbatch(&mut self, kv_store: &mut K, now: Time) -> MicrobatchTicket {
        self.lifecycle.commit_microbatch(kv_store, now)
    }

    fn split_back(&mut self, ticket: &mut MicrobatchTicket) -> Option<MicrobatchTicket> {
        self.lifecycle.split_back(ticket)
    }

    fn complete_microbatch(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        ticket: MicrobatchTicket,
        completed: &mut Vec<RequestId>,
        at: Time,
    ) {
        self.lifecycle
            .complete_microbatch(kv_store, context, ticket, completed, at);
    }

    fn take_handoffs(&mut self, handed_off: &mut Vec<PrefillHandoff>) {
        self.lifecycle.take_handoffs(handed_off);
    }

    fn take_early_handoffs(&mut self, out: &mut Vec<EarlyHandoffNote>) {
        self.lifecycle.take_early_handoffs(out);
    }

    fn release_handoff(&mut self, kv_store: &mut K, request: RequestId, at: Time) {
        self.lifecycle.release_handoff(kv_store, request, at);
    }

    fn accept_writeback(&mut self, writeback: DecodeWriteback) {
        self.lifecycle.accept_writeback(writeback);
    }

    fn advance_writebacks(&mut self, kv_store: &mut K, now: Time, done: &mut Vec<LandedWriteback>) {
        self.lifecycle.advance_writebacks(kv_store, now, done);
    }

    fn next_writeback_landing(&self) -> Option<Time> {
        self.lifecycle.next_writeback_landing()
    }

    fn queued_requests(&self) -> u32 {
        (self.planner.queued() + self.lifecycle.reads.len()) as u32
    }

    fn land_reads(&mut self, kv_store: &mut K, now: Time) -> Option<Time> {
        self.lifecycle.reads.land(kv_store, now)
    }

    fn next_read_landing(&self, kv_store: &K) -> Option<Time> {
        kv_store.next_tier_landing()
    }

    fn next_landing(&self) -> Option<Time> {
        self.lifecycle.next_landing()
    }

    fn next_landing_after(&self, now: Time) -> Option<Time> {
        self.lifecycle.next_landing_after(now)
    }
}
