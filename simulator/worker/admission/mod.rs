//! Request lifecycle and selection axis.

pub(in crate::worker) mod back_batching;
pub(in crate::worker) mod bounded_future;
mod chunk_end;
mod decode_completion;
pub(in crate::worker) mod dsa_placement;
pub(in crate::worker) mod external_decode;
pub(in crate::worker) mod fresh_reads;
pub(in crate::worker) mod handoffs;
mod microbatch_budget;
mod pd_handoff;
pub(crate) mod pipeline;
pub(in crate::worker) mod placement;
mod policy;
pub(in crate::worker) mod prefill_rank;
mod read_wait;
pub(in crate::worker) mod request_steps;
pub(in crate::worker) mod started_order;
mod token_budget;

pub(crate) use chunk_end::ChunkEndAlignment;
pub use decode_completion::SpeculativeDecodeCompletion;
pub(crate) use decode_completion::{advance_one_token, speculative_accepted_length};
pub use dsa_placement::DsaCpConfig;
pub use microbatch_budget::{LateBudget, LoadBudget, MicrobatchBudget, PrefillSplit};
pub use pd_handoff::{EarlyHandoffNote, LandedWriteback, PrefillHandoff};
pub use pipeline::PipelineAdmission;
pub use placement::LoadBalance;
pub(crate) use microbatch_budget::BudgetTally;
pub(crate) use policy::{EnqueueSequence, Queued};
pub use policy::{
    AdmissionCandidate, Deadline, FifoOrder, ForceSchedule, HitsFirst, LongestPrefixMatch,
    PendingOrder, PendingOrderKind, PendingOrderPolicy, SessionStartOrder, ShortestJobFirst,
};
pub use prefill_rank::{PrefillRank, SquareCost};
pub use read_wait::{ReadWait, ReadWaitPolicy};
pub use handoffs::{HandoffQueue, HANDOFF_QUEUE_CHOICES};
pub use started_order::StartedOrder;
pub(crate) use token_budget::prefill_fits_budget;
