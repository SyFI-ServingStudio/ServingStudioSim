//! Pending-request selection policy.
//!
//! A policy owns queue membership and ordering. Admission lifecycles freeze the
//! ranking facts once, at enqueue time, then use `peek` to test the selected
//! request against token/KV gates. A rejected head stays queued.
//!
//! One fact — `resident_prefix_tokens` — decays while a request waits. Rather
//! than re-measure the whole pending set (O(n) on the per-iteration hot path),
//! the lifecycle offers `refresh_head`, and a policy that ranks on it keeps the
//! frozen value as an upper bound and reconciles only its head. See
//! [`LongestPrefixMatch`].

use serde::Deserialize;

use crate::common::{RequestId, SessionInput, Time};

mod deadline;
mod fifo;
mod longest_prefix_match;
mod session_start;
mod shortest_job_first;

pub use deadline::{Deadline, ForceSchedule, HitsFirst, QueueAccess, Queued};
pub use fifo::FifoOrder;
pub use longest_prefix_match::LongestPrefixMatch;
pub use session_start::SessionStartOrder;
pub use shortest_job_first::{JobSize, ShortestJobFirst};

/// Preset-facing queue discipline selector. Carries no state — it names which
/// of the existing policies a worker should instantiate.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum PendingOrderKind {
    /// Oldest conversation first (the historical hardcoded behavior).
    #[default]
    SessionStart,
    /// Plain request arrival order.
    Fifo,
    /// Smallest remaining work first.
    ShortestJobFirst,
    /// Fewest prefill tokens to compute first: shortest time to first token.
    ShortestPrefillFirst,
    /// Most already-resident prefix KV first, so a batch recomputes as few
    /// evicted tokens as possible.
    LongestPrefixMatch,
}

/// Runtime-selectable pending order, so the queue discipline is a preset knob
/// rather than a constant baked into a worker recipe.
///
/// This defines no ordering of its own: every method forwards to the policy the
/// variant holds. A single concrete type keeps the worker aliases
/// (`BareboneWorker<M>` and friends) monomorphic — making them generic over the
/// policy would fan every downstream alias and factory out by three. The cost is
/// one branch per queue operation, against a heap push or a deque rotation.
pub enum PendingOrder {
    /// Oldest conversation first. Favours long-lived sessions, which are also
    /// the ones holding the largest prefixes.
    SessionStart(SessionStartOrder),
    /// Plain arrival order over requests, ignoring which conversation they
    /// belong to.
    Fifo(FifoOrder),
    /// Smallest remaining work first.
    ShortestJobFirst(ShortestJobFirst),
    /// Most already-resident prefix KV first.
    LongestPrefixMatch(LongestPrefixMatch),
}

impl PendingOrder {
    /// `kind`, with SGLang's shortest-prefill aging when it is
    /// shortest-prefill-first and `aging > 0`.
    pub fn new_aged(kind: PendingOrderKind, aging: f64) -> Self {
        match kind {
            PendingOrderKind::ShortestPrefillFirst if aging > 0.0 => {
                Self::ShortestJobFirst(ShortestJobFirst::by_aged(JobSize::PrefillTokens, aging))
            }
            _ => Self::new(kind),
        }
    }

    pub fn new(kind: PendingOrderKind) -> Self {
        match kind {
            PendingOrderKind::SessionStart => Self::SessionStart(SessionStartOrder::new()),
            PendingOrderKind::Fifo => Self::Fifo(FifoOrder::new()),
            PendingOrderKind::ShortestJobFirst => Self::ShortestJobFirst(ShortestJobFirst::new()),
            PendingOrderKind::ShortestPrefillFirst => {
                Self::ShortestJobFirst(ShortestJobFirst::by(JobSize::PrefillTokens))
            }
            PendingOrderKind::LongestPrefixMatch => {
                Self::LongestPrefixMatch(LongestPrefixMatch::new())
            }
        }
    }
}

/// Forward one `&self` / `&mut self` method to whichever variant is live.
macro_rules! dispatch {
    ($self:ident, $inner:ident => $call:expr) => {
        match $self {
            PendingOrder::SessionStart($inner) => $call,
            PendingOrder::Fifo($inner) => $call,
            PendingOrder::ShortestJobFirst($inner) => $call,
            PendingOrder::LongestPrefixMatch($inner) => $call,
        }
    };
}

impl PendingOrderPolicy for PendingOrder {
    /// Every variant carries `Context = ()`, so the enum can too. A variant that
    /// needed real context would have to widen this to a matching enum.
    type Context = ();

    #[inline]
    fn push(&mut self, candidate: AdmissionCandidate, context: &mut Self::Context) {
        dispatch!(self, inner => inner.push(candidate, context))
    }

    #[inline]
    fn push_front(&mut self, candidate: AdmissionCandidate, context: &mut Self::Context) {
        dispatch!(self, inner => inner.push_front(candidate, context))
    }

    #[inline]
    fn refresh_head(&mut self, resident_prefix_tokens: &mut dyn FnMut(AdmissionCandidate) -> u32) {
        dispatch!(self, inner => inner.refresh_head(resident_prefix_tokens))
    }

    #[inline]
    fn on_prefill_scheduled(&mut self, tokens: u64) {
        dispatch!(self, inner => inner.on_prefill_scheduled(tokens))
    }

    #[inline]
    fn peek(&self) -> Option<AdmissionCandidate> {
        dispatch!(self, inner => inner.peek())
    }

    #[inline]
    fn pop(&mut self, context: &mut Self::Context) -> Option<AdmissionCandidate> {
        dispatch!(self, inner => inner.pop(context))
    }

    fn remove(&mut self, request: RequestId) -> Option<AdmissionCandidate> {
        dispatch!(self, inner => inner.remove(request))
    }

    #[inline]
    fn contains(&self, request: RequestId) -> bool {
        dispatch!(self, inner => inner.contains(request))
    }

    #[inline]
    fn len(&self) -> usize {
        dispatch!(self, inner => inner.len())
    }

    #[inline]
    fn queued_kv_tokens(&self) -> u64 {
        dispatch!(self, inner => inner.queued_kv_tokens())
    }

    #[inline]
    fn queued_prompt_tokens(&self) -> u64 {
        dispatch!(self, inner => inner.queued_prompt_tokens())
    }
}

/// Immutable facts available to a pending-order policy.
///
/// `enqueue_sequence` is generated by the admission instance, rather than copied
/// from simulated time: multiple requests may arrive at the same timestamp and
/// still require a deterministic FIFO tie-break.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionCandidate {
    pub request_id: RequestId,
    pub enqueue_sequence: u64,
    pub fresh_prompt_tokens: u32,
    pub remaining_output_tokens: u32,
    pub session_input: SessionInput,
    /// Trace-declared session start, or actual arrival when this request is a
    /// standalone one-request conversation.
    pub conversation_start_time: Time,
    /// How much of the declared prefix was resident in KV at enqueue — the real
    /// reuse this request would get, not the `declared_prefix_tokens` it claims.
    ///
    /// Frozen like every other field here, but unlike them it can go out of date:
    /// the prefix may be evicted while the request waits. It only ever shrinks
    /// (the session's own predecessor returned its KV before this request was
    /// enqueued), so it stays an upper bound, which is what lets
    /// [`PendingOrderPolicy::refresh_head`] reconcile just the head.
    pub resident_prefix_tokens: u32,
    /// True when this queue entry came from decode retraction and must
    /// re-prefill its emitted-output context without resetting TTFT.
    pub retracted: bool,
}

impl AdmissionCandidate {
    #[inline]
    pub fn queued_kv_tokens(self) -> u64 {
        u64::from(self.fresh_prompt_tokens)
            + u64::from(self.session_input.declared_prefix_tokens())
            + u64::from(self.remaining_output_tokens)
    }
}

/// Per-admission monotonic sequence used for stable policy tie-breaking.
#[derive(Default)]
pub(crate) struct EnqueueSequence {
    next: u64,
}

impl EnqueueSequence {
    pub(crate) fn freeze(
        &mut self,
        request_id: RequestId,
        fresh_prompt_tokens: u32,
        remaining_output_tokens: u32,
        session_input: SessionInput,
        conversation_start_time: Time,
        resident_prefix_tokens: u32,
    ) -> AdmissionCandidate {
        let enqueue_sequence = self.next;
        self.next = self
            .next
            .checked_add(1)
            .expect("admission enqueue sequence overflow");
        AdmissionCandidate {
            request_id,
            enqueue_sequence,
            fresh_prompt_tokens,
            remaining_output_tokens,
            session_input,
            conversation_start_time,
            resident_prefix_tokens,
            retracted: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn freeze_retracted(
        &mut self,
        request_id: RequestId,
        fresh_prompt_tokens: u32,
        remaining_output_tokens: u32,
        session_input: SessionInput,
        conversation_start_time: Time,
        resident_prefix_tokens: u32,
    ) -> AdmissionCandidate {
        let mut candidate = self.freeze(
            request_id,
            fresh_prompt_tokens,
            remaining_output_tokens,
            session_input,
            conversation_start_time,
            resident_prefix_tokens,
        );
        candidate.retracted = true;
        candidate
    }
}

/// Owns the pending set and selects one stable head for the lifecycle to gate.
pub trait PendingOrderPolicy {
    type Context;

    fn push(&mut self, candidate: AdmissionCandidate, context: &mut Self::Context);

    /// Return a preempted request ahead of every waiting one. Default: a
    /// policy that ranks on its own key has no front, so this is `push`.
    fn push_front(&mut self, candidate: AdmissionCandidate, context: &mut Self::Context) {
        self.push(candidate, context);
    }

    /// Reconcile the head with live KV state before the lifecycle reads it.
    /// `resident_prefix_tokens` re-answers what `AdmissionCandidate` froze at
    /// enqueue, which decays as the prefix cache evicts.
    ///
    /// Default no-op: a policy ranking on facts that cannot go stale pays
    /// nothing, and the lifecycle calls this unconditionally.
    fn refresh_head(&mut self, _resident_prefix_tokens: &mut dyn FnMut(AdmissionCandidate) -> u32) {
    }

    /// `tokens` of prefill ran in this policy's partition in one step: every
    /// scheduled chunk, a started prompt's continuation chunks included (SGLang
    /// `Scheduler.run_batch` adds `batch.extend_num_tokens` to
    /// `processed_tokens_counter`). Default no-op: only an aged order reads it.
    fn on_prefill_scheduled(&mut self, _tokens: u64) {}

    fn peek(&self) -> Option<AdmissionCandidate>;
    fn pop(&mut self, context: &mut Self::Context) -> Option<AdmissionCandidate>;
    fn remove(&mut self, request: RequestId) -> Option<AdmissionCandidate>;
    fn contains(&self, request: RequestId) -> bool;
    fn len(&self) -> usize;
    fn queued_kv_tokens(&self) -> u64;
    /// Sum of the queued candidates' `fresh_prompt_tokens`: the prefill work
    /// waiting to start, before any prefix-cache hit, so a lifecycle can size a
    /// batch to the backlog without walking the queue.
    fn queued_prompt_tokens(&self) -> u64;

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
