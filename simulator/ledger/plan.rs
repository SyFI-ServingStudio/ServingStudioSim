//! What one step does: plain data, decided on a draft and applied by a commit.

use common::{RequestId, Time};

use crate::Rank;

/// Prompt tokens `from..from + rows` of one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub request: RequestId,
    pub rank: Rank,
    /// Context tokens already in KV.
    pub from: u32,
    pub rows: u32,
    /// Set on the request's first chunk.
    pub start: Option<Start>,
}

/// What a request receives when it starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Start {
    /// Context tokens it takes from the prefix cache (or finds pinned).
    pub cached: u32,
    /// KV units set aside until its prompt is done.
    pub units: u64,
}

/// One output token of one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeRow {
    pub request: RequestId,
    pub rank: Rank,
    /// Context tokens already in KV.
    pub context: u32,
    /// Units its context will hold with this row.
    pub(crate) held: u64,
}

/// A retained prefix dropped for room.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evicted {
    pub rank: Rank,
    pub session: u32,
}

/// The decision of one step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepPlan {
    pub prefill: Vec<Chunk>,
    pub decode: Vec<DecodeRow>,
    /// Running requests that give up their KV and wait again.
    pub retract: Vec<RequestId>,
    pub evict: Vec<Evicted>,
    /// Decide again at this time even if nothing else happens.
    pub wake_at: Option<Time>,
    /// The ledger state it was decided on; a commit on any other is a bug.
    pub(crate) revision: u64,
}

/// Work a commit confirmed. It can only be read, and settling consumes it.
#[derive(Debug, PartialEq, Eq)]
pub struct Batch {
    pub(crate) prefill: Vec<Chunk>,
    pub(crate) decode: Vec<DecodeRow>,
}

impl Batch {
    pub fn prefill(&self) -> &[Chunk] {
        &self.prefill
    }

    pub fn decode(&self) -> &[DecodeRow] {
        &self.decode
    }

    pub fn is_empty(&self) -> bool {
        self.prefill.is_empty() && self.decode.is_empty()
    }
}
