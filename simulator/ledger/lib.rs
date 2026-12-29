//! The state of one worker's requests: how far each has run and the KV each
//! rank holds. Every other module of L5 reads it; only this crate changes it.
//!
//! One step goes through four calls:
//!
//! 1. [`Ledger::arrive`] takes in a new request.
//! 2. [`Ledger::plan`] lets a schedule try actions on a [`Draft`] and returns a
//!    [`StepPlan`]. Nothing in the ledger changes.
//! 3. [`Ledger::commit`] applies the plan and returns the [`Batch`] to compute.
//! 4. [`Ledger::settle`] consumes that batch when it has been computed.
//!
//! A schedule therefore cannot leave a half-made decision behind, and a batch
//! cannot be settled twice.

pub mod kv_accounting;
pub mod state_retention;

mod draft;
mod future;
#[allow(clippy::module_inception)]
mod ledger;
mod plan;
mod prefix;
mod queue;
mod rank;
mod request;

pub use draft::{Blocked, Draft};
pub use ledger::{Arrival, Ledger, Progress};
pub use plan::{Batch, Chunk, DecodeRow, Evicted, Start, StepPlan};
pub use prefix::{Prefix, Score};
pub use queue::{InOrder, Order};
pub use rank::{RankView, Reserve, Running};
pub use request::{Facts, ReqView};

/// One attention data-parallel rank: its own KV memory and row budget.
pub type Rank = usize;

/// A sort key; the smallest goes first.
pub type Key = (u64, u64, u64);
