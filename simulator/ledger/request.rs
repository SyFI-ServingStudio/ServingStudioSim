//! One request's progress.

use common::{RequestId, SessionInput, Time};

use crate::{Draft, Key, Rank};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Waiting,
    /// Prompt tokens computed since it last started, after the cached ones.
    Prefilling {
        cached: u32,
        computed: u32,
        units: u64,
    },
    Decoding,
}

#[derive(Clone, Debug)]
pub(crate) struct Request {
    pub(crate) phase: Phase,
    /// Where it runs; a request without one may start on any rank.
    pub(crate) rank: Option<Rank>,
    pub(crate) arrived: Time,
    pub(crate) arrived_seq: u64,
    /// Renewed each time the request joins the waiting set.
    pub(crate) queued_seq: u64,
    /// Renewed each time it starts.
    pub(crate) started_seq: u64,
    /// Renewed each time it enters decode.
    pub(crate) decoding_seq: u64,
    pub(crate) session: SessionInput,
    pub(crate) prompt_tokens: u32,
    pub(crate) target_output: u32,
    pub(crate) emitted: u32,
    /// Output tokens a restarted request computes again as prompt.
    pub(crate) recomputed_output: u32,
    /// Part of a batch that has not settled.
    pub(crate) in_flight: bool,
    /// Its best key in the queue it waits in.
    pub(crate) queued_by: Key,
    /// Of the cache entry it took: when it was first stored, and its hits.
    pub(crate) taken_entry: Option<(u64, u64)>,
    // While decoding: context in KV, and the units that context holds.
    pub(crate) context: u32,
    pub(crate) held: u64,
    pub(crate) checkpoints: u64,
}

impl Request {
    /// Context tokens when its prompt is done.
    pub(crate) fn prompt_end(&self) -> u32 {
        self.session.declared_prefix_tokens() + self.prompt_tokens + self.recomputed_output
    }

    pub(crate) fn output_left(&self) -> u32 {
        self.target_output.saturating_sub(self.emitted)
    }
}

/// What a policy may know of a request that stays the same while it waits.
/// The remaining output length is deliberately absent: an engine does not
/// know it.
#[derive(Clone, Copy)]
pub struct Facts<'a> {
    pub(crate) request: &'a Request,
}

impl Facts<'_> {
    pub fn arrived(&self) -> Time {
        self.request.arrived
    }

    /// Position in arrival order; a retraction does not change it.
    pub fn arrived_seq(&self) -> u64 {
        self.request.arrived_seq
    }

    /// Position in the order requests joined the waiting set; a retracted
    /// request joins again, behind the rest.
    pub fn queued_seq(&self) -> u64 {
        self.request.queued_seq
    }

    pub fn started_seq(&self) -> u64 {
        self.request.started_seq
    }

    pub fn decoding_seq(&self) -> u64 {
        self.request.decoding_seq
    }

    /// When its conversation started; its own arrival if it has none.
    pub fn conversation_start(&self) -> Time {
        self.request.session.session_start_or(self.request.arrived)
    }

    /// Input tokens as sent, with the declared prefix.
    pub fn input_tokens(&self) -> u32 {
        self.request.session.declared_prefix_tokens() + self.request.prompt_tokens
    }

    pub fn emitted(&self) -> u32 {
        self.request.emitted
    }

    /// Context tokens when its prompt is done.
    pub fn prompt_end(&self) -> u32 {
        self.request.prompt_end()
    }

    /// The most context tokens it could ever find in memory.
    pub fn most_cached(&self) -> u32 {
        let declared = self.request.session.declared_prefix_tokens();
        declared.min(self.request.prompt_end() - 1)
    }
}

/// [`Facts`], and how the request stands on one rank now.
#[derive(Clone, Copy)]
pub struct ReqView<'a> {
    pub(crate) facts: Facts<'a>,
    pub(crate) draft: &'a Draft<'a>,
    pub(crate) id: RequestId,
    pub(crate) rank: Rank,
}

impl<'a> std::ops::Deref for ReqView<'a> {
    type Target = Facts<'a>;

    fn deref(&self) -> &Facts<'a> {
        &self.facts
    }
}

impl ReqView<'_> {
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// Context tokens it would not compute if it ran on this rank now.
    pub fn resume_at(&self) -> u32 {
        match self.request.phase {
            Phase::Waiting => self.draft.prefix_hit(self.id, self.rank),
            Phase::Prefilling {
                cached, computed, ..
            } => cached + computed,
            Phase::Decoding => self.request.context,
        }
    }

    /// Prompt tokens left to compute.
    pub fn prefill_left(&self) -> u32 {
        match self.request.phase {
            Phase::Decoding => 0,
            _ => self.request.prompt_end() - self.resume_at(),
        }
    }
}
