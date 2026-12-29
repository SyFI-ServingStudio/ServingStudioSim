//! Request lifecycle and selection axis.

use crate::worker::kv::KvCacheStore;
use common::{RequestId, Time};
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::IterBatchPlan;

pub(in crate::worker) mod back_batching;
pub(in crate::worker) mod bounded_future;
mod chunked_prefill_admission;
mod decode_completion;
mod dsa_placement;
pub(in crate::worker) mod external_decode;
pub(in crate::worker) mod fresh_reads;
mod fresh_request_slot_admission;
mod local_prefill_decode_admission;
mod microbatch_budget;
mod pd_handoff;
pub(crate) mod pipeline;
pub(in crate::worker) mod placement;
mod policy;
mod prefill_handoff_admission;
pub(in crate::worker) mod prefill_rank;
mod read_wait;
mod request_ingress;
pub(in crate::worker) mod request_steps;
pub(in crate::worker) mod started_order;
mod token_budget;

pub(crate) use chunked_prefill_admission::ChunkEndAlignment;
pub use chunked_prefill_admission::ChunkedPrefillAdmission;
pub use decode_completion::SpeculativeDecodeCompletion;
pub(crate) use decode_completion::{advance_one_token, speculative_accepted_length};
pub use dsa_placement::DsaCpConfig;
pub use fresh_request_slot_admission::FreshRequestSlotAdmission;
pub use local_prefill_decode_admission::LocalPrefillDecodeAdmission;
pub use microbatch_budget::{LateBudget, LoadBudget, MicrobatchBudget, PrefillSplit};
pub use pd_handoff::{EarlyHandoffNote, LandedWriteback, PrefillHandoff};
pub use pipeline::PipelineAdmission;
pub use placement::LoadBalance;
pub(crate) use microbatch_budget::BudgetTally;
pub(crate) use policy::{EnqueueSequence, Queued};
pub(crate) use request_ingress::LifecycleStages;
pub use policy::{
    AdmissionCandidate, Deadline, FifoOrder, ForceSchedule, HitsFirst, LongestPrefixMatch,
    PendingOrder, PendingOrderKind, PendingOrderPolicy, SessionStartOrder, ShortestJobFirst,
};
pub use prefill_handoff_admission::PrefillHandoffAdmission;
pub use prefill_rank::{PrefillRank, SquareCost};
pub use read_wait::{ReadWait, ReadWaitPolicy};
pub use request_ingress::{HandoffIngress, HandoffQueue, HANDOFF_QUEUE_CHOICES};
pub use started_order::StartedOrder;
pub(crate) use token_budget::prefill_fits_budget;

pub trait IterAdmission {
    type Msg;
    type Event;

    fn accept_message(
        &mut self,
        kv_store: &mut KvCacheStore,
        msg: Self::Msg,
        context: &WorkerContext,
    );
    /// Plan the next iteration into `batch_plan`; `false` when nothing runs.
    /// Formation is a step boundary, so it may emit protocol events too (a
    /// hand-off ingress acknowledges the pulls that landed).
    fn form_batch(
        &mut self,
        kv_store: &mut KvCacheStore,
        context: &WorkerContext,
        batch_plan: &mut IterBatchPlan,
        events: &mut Vec<Self::Event>,
        now: Time,
    ) -> bool;
    fn complete_iteration(
        &mut self,
        kv_store: &mut KvCacheStore,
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
    fn next_read_landing(&self, _kv_store: &KvCacheStore) -> Option<Time> {
        None
    }
}

pub trait SlotPipelineAdmission {
    fn enqueue_fresh_request(
        &mut self,
        kv_store: &KvCacheStore,
        request: RequestId,
        context: &WorkerContext,
    );
    fn reserve_fitting_requests<'a>(
        &'a mut self,
        kv_store: &mut KvCacheStore,
        context: &WorkerContext,
        now: Time,
    ) -> &'a [RequestId];
    fn cancel_pending(&mut self, request: RequestId) -> bool;
    fn queued_kv_tokens(&self) -> u64;
    fn queued_requests(&self) -> u32;
}
