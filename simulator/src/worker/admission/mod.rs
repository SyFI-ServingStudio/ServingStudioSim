//! Request lifecycle and selection axis.

use crate::common::{RequestId, Time};
use crate::worker::kv::KvStore;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{DecodeWriteback, IterBatchPlan};

mod chunked_prefill_admission;
mod decode_completion;
mod dsa_placement;
mod external_decode;
mod fresh_reads;
mod fresh_request_slot_admission;
mod local_prefill_decode_admission;
mod microbatch_budget;
mod pd_handoff;
mod pd_prefill_ingress;
mod phase_switch;
mod pipelined_chunked_prefill_admission;
mod placement;
mod policy;
mod prefill_delayer;
mod prefill_handoff_admission;
mod prefill_rank;
mod read_wait;
mod request_ingress;
mod started_order;
mod token_budget;

pub(crate) use chunked_prefill_admission::ChunkEndAlignment;
pub use chunked_prefill_admission::ChunkedPrefillAdmission;
pub(crate) use decode_completion::speculative_accepted_length;
pub use decode_completion::{
    DecodeCompletion, SingleTokenDecodeCompletion, SpeculativeDecodeCompletion,
};
pub use dsa_placement::{DsaCpBroadcast, DsaCpConfig, DsaCpDecode, DsaCpSmall, DsaCpSplit};
pub use fresh_request_slot_admission::FreshRequestSlotAdmission;
pub use local_prefill_decode_admission::LocalPrefillDecodeAdmission;
pub use microbatch_budget::{LateBudget, LoadBudget, MicrobatchBudget, PrefillSplit};
pub(crate) use pd_handoff::PdHandoff;
pub use pd_handoff::{LandedWriteback, PrefillHandoff};
pub use pd_prefill_ingress::PdPrefillIngress;
pub use phase_switch::PhaseSwitchConfig;
pub use pipelined_chunked_prefill_admission::PipelinedChunkedPrefillAdmission;
pub use placement::LoadBalance;
pub(crate) use placement::PartitionLoad;
pub(crate) use policy::EnqueueSequence;
pub use policy::{
    AdmissionCandidate, Deadline, FifoOrder, ForceSchedule, HitsFirst, LongestPrefixMatch,
    PendingOrder, PendingOrderKind, PendingOrderPolicy, SessionStartOrder, ShortestJobFirst,
};
pub(crate) use prefill_delayer::PrefillDelayer;
pub use prefill_delayer::PrefillDelayerConfig;
pub use prefill_handoff_admission::PrefillHandoffAdmission;
pub use prefill_rank::{PrefillRank, SquareCost};
pub use read_wait::{ReadWait, ReadWaitPolicy};
pub use request_ingress::HandoffIngress;
pub use started_order::StartedOrder;
pub(crate) use token_budget::prefill_fits_budget;

pub trait IterAdmission<K: KvStore> {
    type Msg;
    type Event;

    fn accept_message(&mut self, kv_store: &mut K, msg: Self::Msg, context: &WorkerContext);
    /// Plan the next iteration into `batch_plan`; `false` when nothing runs.
    /// Formation is a step boundary, so it may emit protocol events too (a
    /// hand-off ingress acknowledges the pulls that landed).
    fn form_batch(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        batch_plan: &mut IterBatchPlan,
        events: &mut Vec<Self::Event>,
        now: Time,
    ) -> bool;
    fn complete_iteration(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        batch_plan: &IterBatchPlan,
        events: &mut Vec<Self::Event>,
        now: Time,
    );
    /// Queued requests, those out of their queue for a host-tier read included.
    fn queued_requests(&self) -> u32;
    fn cancel_pending(&mut self, request: RequestId) -> bool;
    /// Queued requests whose host-tier read has not landed: nothing can run
    /// for them before [`Self::next_read_landing`].
    fn reading_requests(&self) -> u32 {
        0
    }
    /// When the next host-tier read lands.
    fn next_read_landing(&self, _kv_store: &K) -> Option<Time> {
        None
    }
    /// The earliest time an idle worker may form its next batch, when a gate
    /// spaces its passes (a delayed prefill delayer pass that ran nothing);
    /// `None`: whenever there is work.
    fn next_pass_not_before(&self) -> Option<Time> {
        None
    }
}

/// Admission surface of the pipeline-head family.
///
/// Several microbatches are in flight at once, so a request's prefill progress
/// is committed when its chunk is scheduled (`commit_microbatch`), and its
/// token and completion wait until that microbatch leaves the last stage
/// (`complete_microbatch`). A running request has at most one microbatch in
/// flight. The shell keeps one ticket per in-flight microbatch.
pub trait MicrobatchAdmission<K: KvStore> {
    /// What completion needs to know about one formed microbatch.
    type Ticket;

    fn accept_request(&mut self, kv_store: &mut K, request: RequestId, context: &WorkerContext);
    /// Schedule the next microbatch's prefill chunks into KV and its decodes
    /// into `batch_plan`. `false` when nothing can run.
    fn form_microbatch(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        batch_plan: &mut IterBatchPlan,
        now: Time,
    ) -> bool;
    /// Called after execution lowered the microbatch: commit its prefill
    /// progress so the next microbatch can carry each request's following chunk.
    fn commit_microbatch(&mut self, kv_store: &mut K, now: Time) -> Self::Ticket;
    /// Virtual-stage back dispatch: move the back pass's completion out of
    /// `ticket` into its own ticket, so the back pass runs as its own work
    /// unit behind the front (the caller splits only a microbatch whose back
    /// pass has rows). `None` when the microbatch carries decodes (a
    /// decode's back layers need its own front, so it stays one unit).
    fn split_back(&mut self, _ticket: &mut Self::Ticket) -> Option<Self::Ticket> {
        None
    }
    /// The microbatch left the last stage at `at`; push the requests it finished.
    fn complete_microbatch(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        ticket: Self::Ticket,
        completed: &mut Vec<RequestId>,
        at: Time,
    );
    /// PD prefill: move the requests handed off since the last call (their
    /// prompt done, their context held for the decode side's pull) into
    /// `handed_off`. A lifecycle that completes every request here hands
    /// nothing off.
    fn take_handoffs(&mut self, handed_off: &mut Vec<PrefillHandoff>);
    /// PD prefill: the decode side's pull of `request` landed at `at`;
    /// release the context held for it.
    fn release_handoff(&mut self, kv_store: &mut K, request: RequestId, at: Time);
    /// PD prefill with a write-back: queue a decode's return of a finished
    /// round's context (`pd_handoff.rs`).
    fn accept_writeback(&mut self, _writeback: DecodeWriteback) {
        unreachable!("only a PD prefill head with a write-back takes a decode's context back")
    }
    /// PD prefill with a write-back: put back the write-backs landed by `now`
    /// (pushing each done one to `done`), then start the waiting ones the
    /// store has room for.
    fn advance_writebacks(
        &mut self,
        _kv_store: &mut K,
        _now: Time,
        _done: &mut Vec<LandedWriteback>,
    ) {
    }
    /// When the next write-back lands.
    fn next_writeback_landing(&self, _kv_store: &K) -> Option<Time> {
        None
    }
    /// PD prefill sharing a DRAM pool: another head's pool write-back made
    /// `tokens` context tokens the session's current context; drop the
    /// shorter copies of it here (`HandoffKv::invalidate_older_copies`).
    fn invalidate_session(
        &mut self,
        _kv_store: &mut K,
        _request: RequestId,
        _session_id: u32,
        _tokens: u64,
        _now: Time,
    ) {
        unreachable!("only a PD prefill head in a shared DRAM pool drops superseded copies")
    }
    fn queued_requests(&self) -> u32;
    /// Take in the host-tier reads landed by `now`; returns the latest
    /// landing, if any landed.
    fn land_reads(&mut self, _kv_store: &mut K, _now: Time) -> Option<Time> {
        None
    }
    /// When the next host-tier read lands.
    fn next_read_landing(&self, _kv_store: &K) -> Option<Time> {
        None
    }
    /// The earliest time something admitted becomes schedulable on its own
    /// (a balanced-retention pull landing); `None`: nothing waits on time.
    fn next_landing(&self) -> Option<Time> {
        None
    }
    /// The first such time after `now`: when an idle head must wake.
    fn next_landing_after(&self, _now: Time) -> Option<Time> {
        None
    }
}

pub trait SlotPipelineAdmission<K: KvStore> {
    fn enqueue_fresh_request(&mut self, kv_store: &K, request: RequestId, context: &WorkerContext);
    fn reserve_fitting_requests<'a>(
        &'a mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        now: Time,
    ) -> &'a [RequestId];
    fn cancel_pending(&mut self, request: RequestId) -> bool;
    fn queued_kv_tokens(&self) -> u64;
    fn queued_requests(&self) -> u32;
}
