//! KV resource axis.
//!
//! [`KvCacheStore`] is the only KV store; workers and admissions use it
//! directly.

use common::{RequestId, SessionInput, Time};

use self::shared::prefix_cache::PrefixCacheReturnMetadata;

mod active_kv;
mod kv_cache_store;
mod retained_kv;
mod shared;

pub use active_kv::KvFootprint;
pub use kv_cache_store::KvCacheStore;
pub(crate) use shared::balanced_retention::RetainedScale;
pub use shared::balanced_retention::{BalancedRetention, BalancedRetentionSpec};
pub use shared::handoff_bytes::{check_handoff_layouts, StageHandoffBytes};
pub use shared::host_tier::HostKvTier;
pub(crate) use shared::kv_accounting::{KvAccounting, KvAccountingOptions, SharedKvAccounting};
pub use shared::kv_accounting::{KvOverhead, PartCharge, PartPadding, PrefixResumePoints};
pub(crate) use shared::kv_cache_report::kv_cache_report;
pub use shared::kv_cache_report::KvCacheReport;
pub use shared::loading_area::{LoadingQueue, StagedCharge};
pub use shared::prefix_cache::{PrefixCacheConfig, PrefixCacheMode, PrefixCachePolicy};
pub use shared::state_retention::StateRetention;
pub use shared::tier_spec::{TierBytes, TierSpec, TierStateOptions, TierWrites, DRAM_TIER};
pub use shared::tier_reads::{SharedTiersReports, TiersReport};

/// KV-owned runtime facts for one request's prefill on one partition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolvedPrefillContext {
    session_id: Option<u32>,
    /// A cross-stream prefix's source session ([`SessionInput::prefix_source`]).
    prefix_source: Option<u32>,
    /// What of the declared prefix the session's own context serves
    /// ([`SessionInput::own_prefix_tokens`]).
    own_prefix_tokens: u32,
    declared_prefix_tokens: u32,
    resident_prefix_tokens: u32,
    /// Of the resident prefix, what this request read from a host tier.
    tier_read_tokens: u32,
    prefill_tokens_to_compute: u32,
    post_prefill_context_tokens: u32,
    processed_prefill_tokens: u32,
    active_chunk_tokens: u32,
    cache_return_metadata: Option<PrefixCacheReturnMetadata>,
}

impl ResolvedPrefillContext {
    pub(crate) fn new(
        session_input: SessionInput,
        resident_prefix_tokens: u32,
        fresh_prompt_tokens: u32,
    ) -> Self {
        let declared_prefix_tokens = session_input.declared_prefix_tokens();
        debug_assert!(resident_prefix_tokens <= declared_prefix_tokens);
        let mut missing_prefix_tokens = declared_prefix_tokens - resident_prefix_tokens;
        let mut resident_prefix_tokens = resident_prefix_tokens;
        // A prompt whose prefix is entirely resident still has to run one token
        // through the model: the last position is what produces the first output
        // logits, and no engine can emit a token it never computed. Real serving
        // stacks recompute that last token rather than serving a zero-length
        // prefill, and the coding-agent trace does contain such rounds (a
        // resumed turn that adds nothing new). Borrow the token from the
        // resident prefix instead of adding one on top, so
        // `hit + computed == fresh + declared` still holds exactly.
        if fresh_prompt_tokens == 0 && missing_prefix_tokens == 0 && resident_prefix_tokens > 0 {
            resident_prefix_tokens -= 1;
            missing_prefix_tokens = 1;
        }
        let prefill_tokens_to_compute = fresh_prompt_tokens
            .checked_add(missing_prefix_tokens)
            .expect("resolved prefill token count overflow");
        // Cache hit/miss changes compute, never the logical context after
        // prefill: the model sees the full declared prefix plus fresh prompt.
        let post_prefill_context_tokens = fresh_prompt_tokens
            .checked_add(declared_prefix_tokens)
            .expect("post-prefill context token count overflow");
        Self {
            session_id: session_input.session_id(),
            prefix_source: session_input.prefix_source(),
            own_prefix_tokens: session_input.own_prefix_tokens(),
            declared_prefix_tokens,
            resident_prefix_tokens,
            tier_read_tokens: 0,
            prefill_tokens_to_compute,
            post_prefill_context_tokens,
            processed_prefill_tokens: 0,
            active_chunk_tokens: prefill_tokens_to_compute,
            cache_return_metadata: None,
        }
    }

    /// `None` for a standalone request — nothing to look up or retain.
    pub(crate) fn session_id(self) -> Option<u32> {
        self.session_id
    }

    pub(crate) fn prefix_source(self) -> Option<u32> {
        self.prefix_source
    }

    /// The tokens the round shares with its session's own previous context:
    /// the declared prefix, or under a cross-stream prefix only its own part.
    pub(crate) fn own_prefix_tokens(self) -> u32 {
        self.own_prefix_tokens
    }

    pub fn resident_prefix_tokens(self) -> u32 {
        self.resident_prefix_tokens
    }

    /// The part of [`Self::resident_prefix_tokens`] this request's own read
    /// brought back from a host tier.
    pub fn tier_read_tokens(self) -> u32 {
        self.tier_read_tokens
    }

    pub fn declared_prefix_tokens(self) -> u32 {
        self.declared_prefix_tokens
    }

    pub fn prefill_tokens_to_compute(self) -> u32 {
        self.prefill_tokens_to_compute
    }

    pub fn post_prefill_context_tokens(self) -> u32 {
        self.post_prefill_context_tokens
    }

    /// Context and append length exposed to the model in this iteration.
    pub fn active_chunk(self) -> (u32, u32) {
        (
            self.resident_prefix_tokens + self.processed_prefill_tokens,
            self.active_chunk_tokens,
        )
    }

    pub fn remaining_prefill_tokens(self) -> u32 {
        self.prefill_tokens_to_compute
            .saturating_sub(self.processed_prefill_tokens)
    }

    fn schedule_chunk(&mut self, chunk_tokens: u32) {
        debug_assert!(chunk_tokens <= self.remaining_prefill_tokens());
        self.active_chunk_tokens = chunk_tokens;
    }

    fn complete_chunk(&mut self) {
        self.processed_prefill_tokens = self
            .processed_prefill_tokens
            .checked_add(self.active_chunk_tokens)
            .expect("processed prefill token count overflow");
        self.active_chunk_tokens = 0;
    }

    fn with_tier_read_tokens(mut self, tokens: u32) -> Self {
        self.tier_read_tokens = tokens;
        self
    }

    fn with_cache_return_metadata(
        mut self,
        cache_return_metadata: Option<PrefixCacheReturnMetadata>,
    ) -> Self {
        self.cache_return_metadata = cache_return_metadata;
        self
    }

    fn cache_return_metadata(self) -> Option<PrefixCacheReturnMetadata> {
        self.cache_return_metadata
    }
}

/// A session request whose decode runs elsewhere, from its release until its
/// context comes back ([`KvCacheStore::hand_back_context`], or a PD decode's
/// write-back, [`KvCacheStore::start_writeback`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandBack {
    request: RequestId,
    session_id: u32,
    /// Where its prompt ended.
    prompt_end: u64,
    /// Tokens it shared with the session's previous context.
    shared: u64,
}

impl HandBack {
    pub(crate) fn session_id(&self) -> u32 {
        self.session_id
    }
}

/// A read a host tier would serve before a queued request's admission.
pub struct TierReadPlan {
    /// Fastest first.
    pub tier: usize,
    /// How long the tier's channel would make the read wait now.
    pub queue_wait: Time,
    /// Tokens the read resumes from, and of them what HBM already holds.
    pub hit_tokens: u64,
    pub resident_tokens: u64,
    /// What the read holds in HBM until its context is put back: unstaged,
    /// from its start, the request's whole footprint; staged, from when it
    /// lands in HBM's loading area, the KV it lands. Both with every earlier
    /// state it moves.
    pub(crate) hold: KvFootprint,
    /// Staged loading: what it holds in the loading areas; `None` unstaged.
    pub staged: Option<StagedCharge>,
}
