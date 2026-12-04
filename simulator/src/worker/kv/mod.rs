//! KV resource axis.
//!
//! `KvStore` is the common resource lifecycle. `IterWorkerKv` is the narrow
//! capability required by the whole-iteration worker family. Membership is
//! exposed through generic visitors, not owned snapshots, so abstraction does
//! not add hot-path allocation or leak partition state.

use crate::common::{RequestId, SessionInput, Time};
use crate::worker::shared::advance_scope::{AdvanceScope, PartitionId};

use self::shared::prefix_cache::PrefixCacheReturnMetadata;

mod kv_cache_store;
mod shared;

pub use kv_cache_store::KvCacheStore;
pub(crate) use shared::balanced_retention::RetainedScale;
pub use shared::balanced_retention::{BalancedRetention, BalancedRetentionSpec};
pub use shared::handoff_bytes::{check_handoff_layouts, StageHandoffBytes};
pub use shared::host_tier::HostKvTier;
pub(crate) use shared::kv_accounting::{KvAccounting, KvAccountingOptions, SharedKvAccounting};
pub use shared::kv_accounting::{KvOverhead, PartCharge, PartPadding, PrefixResumePoints};
pub use shared::kv_cache_report::KvCacheReport;
pub use shared::phase_switch_kv::{PhaseSwitchKvConfig, RetainRebalance, RETAIN_REBALANCE_CHOICES};
pub use shared::prefix_cache::{PrefixCacheConfig, PrefixCacheMode, PrefixCachePolicy};
pub use shared::shared_pool::{SharedDramPool, SharedTierPool};
pub use shared::state_retention::StateRetention;
pub use shared::tier_chain::{
    LoadingQueue, StagedCharge, TierBytes, TierSpec, TierStateOptions, TierWrites, DRAM_TIER,
};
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

pub trait KvStore {
    type Footprint;

    fn num_partitions(&self) -> usize;
    fn footprint(
        &self,
        request: RequestId,
        post_prefill_context_tokens: u32,
        remaining_output_tokens: u32,
    ) -> Self::Footprint;
    fn fits(&self, partition: PartitionId, footprint: &Self::Footprint) -> bool;
    fn reserve(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        footprint: Self::Footprint,
        now: Time,
    );
    fn commit_resident(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        post_prefill_context_tokens: u64,
        remaining_output_tokens: u32,
    );
    fn advance(&mut self, scope: AdvanceScope<'_>, steps: u32);
    fn release(&mut self, request: RequestId, partition: PartitionId);
    fn sample_submit(&mut self, partition: PartitionId, now: Time);
}

/// A session request whose decode runs elsewhere, from its release until its
/// context comes back ([`PrefixKv::hand_back_context`], or a PD decode's
/// write-back, [`HandoffKv::start_writeback`]).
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

/// Prefix-aware refinement of the same KV owner.
///
/// Admission first obtains a pure plan, applies its token/KV gates, then reserves
/// that exact plan. The simulator is single-threaded, so no cache mutation can
/// occur between those two calls. Runtime hit/miss facts remain in this store.
pub trait PrefixKv: KvStore {
    /// Locate reusable retained prefix KV before admission applies its fallback
    /// placement policy. Active requests are deliberately excluded because a
    /// destructive cache ownership transfer does not permit inter-request sharing.
    fn retained_prefix_partition(&self, session_input: SessionInput) -> Option<PartitionId>;
    fn preview_prefill_context(
        &self,
        partition: PartitionId,
        fresh_prompt_tokens: u32,
        session_input: SessionInput,
    ) -> ResolvedPrefillContext;
    fn reserve_prefill_context(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        resolved_prefill: ResolvedPrefillContext,
        footprint: Self::Footprint,
        now: Time,
    );
    fn resolved_prefill_context(&self, request: RequestId) -> ResolvedPrefillContext;
    fn release_retaining_prefix(&mut self, request: RequestId, partition: PartitionId, now: Time);
    /// [`Self::release_retaining_prefix`] of a request whose decode runs
    /// elsewhere: HBM retains its prompt's context, and what comes back is
    /// for [`Self::hand_back_context`]; `None` for a standalone request.
    fn release_handing_back(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        now: Time,
    ) -> Option<HandBack>;
    /// The decode run elsewhere hands the context back after `output_tokens`
    /// outputs: every output but the last, whose KV the next round computes,
    /// extends the prompt's context in HBM, and host tiers are written the
    /// whole round.
    fn hand_back_context(
        &mut self,
        partition: PartitionId,
        hand_back: HandBack,
        output_tokens: u32,
        now: Time,
    );

    /// How much of `session_input`'s declared prefix is resident *right now*,
    /// wherever it lives. This is what a cache-aware pending order ranks by;
    /// `declared_prefix_tokens` is only its upper bound. A session with no
    /// retained partition has nothing to reuse and scores zero; a pinned prefix
    /// is resident on every partition.
    ///
    /// Two hash lookups, no mutation — cheap enough for the admission hot path.
    fn resident_prefix_tokens(&self, fresh_prompt_tokens: u32, session_input: SessionInput) -> u32 {
        let partition = match session_input {
            SessionInput::Standalone => return 0,
            SessionInput::PinnedPrefix { .. } => 0,
            SessionInput::Session { .. } => {
                let Some(partition) = self.retained_prefix_partition(session_input) else {
                    return 0;
                };
                partition
            }
        };
        self.preview_prefill_context(partition, fresh_prompt_tokens, session_input)
            .resident_prefix_tokens()
    }

    fn prefill_tokens_to_compute(&self, request: RequestId) -> u32 {
        self.resolved_prefill_context(request)
            .prefill_tokens_to_compute()
    }

    fn post_prefill_context_tokens(&self, request: RequestId) -> u64 {
        u64::from(
            self.resolved_prefill_context(request)
                .post_prefill_context_tokens(),
        )
    }
}

/// Partial-prefill refinement for the whole-iteration worker family.
///
/// Admission reserves one policy-defined waiting-request footprint, while it
/// exposes one hard-capped chunk at a time to execution. Historical workers use
/// the full request footprint. A bounded-future scheduler instead reserves the
/// source-defined waiting-request estimate and checks physical allocation again
/// immediately before every decode step.
pub trait ChunkedPrefillKv: PrefixKv + IterWorkerKv {
    fn bounded_future_footprint(
        &self,
        request: RequestId,
        post_prefill_context_tokens: u32,
        remaining_output_tokens: u32,
        max_future_tokens: u32,
        page_size: u32,
    ) -> Self::Footprint;
    /// `decode_step_tokens` is how far each running decode advances in the
    /// same step as this prefill, 0 when prefill steps run no decode; the
    /// admission then also leaves room for that step.
    fn fits_bounded_future(
        &self,
        partition: PartitionId,
        footprint: &Self::Footprint,
        max_future_tokens: u32,
        new_token_ratio: f64,
        decode_step_tokens: u32,
    ) -> bool;
    /// Shortfall, in KV units, for the next decode step, after shrinking the
    /// prefix cache. `step_tokens` is how far one decode can advance per step:
    /// 1 for autoregressive decode, the verify width for a speculating engine.
    fn prepare_next_decode(
        &mut self,
        partition: PartitionId,
        page_size: u32,
        step_tokens: u32,
        now: Time,
    ) -> u64;
    fn visit_decode_states(&self, partition: PartitionId, visitor: impl FnMut(RequestId, u64, u32));
    fn reserve_chunked_prefill_context(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        resolved_prefill: ResolvedPrefillContext,
        footprint: Self::Footprint,
        now: Time,
    );
    fn schedule_prefill_chunk(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        chunk_tokens: u32,
    );
    fn complete_prefill_chunk(&mut self, request: RequestId);
    /// Take back a chunk scheduled this formation: the request keeps its
    /// reservation and runs no tokens this iteration.
    fn unschedule_prefill_chunk(&mut self, request: RequestId, partition: PartitionId);
    fn finish_chunked_prefill(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        remaining_output_tokens: u32,
    );

    // ── DSA context-parallel prefix copies (`kv_cache_store/dsa_cp.rs`) ──────
    // A chunk run context-parallel over every rank leaves a copy of the
    // request's DSA KV on each rank but its owner. Inert by default.

    /// Whether every rank but `owner` takes a DSA copy of `context_tokens`
    /// for `request`, counting the copy it already holds.
    fn dsa_cp_copy_fits(
        &self,
        _request: RequestId,
        _owner: PartitionId,
        _context_tokens: u32,
    ) -> bool {
        unreachable!("dsa_cp_copy_fits needs a store with DSA copy accounting")
    }
    /// Charge every rank but `owner` a DSA copy of `context_tokens` for
    /// `request` (replacing its earlier copy), trimming what the copy pushes
    /// out of each rank's prefix cache.
    fn set_dsa_cp_copy(
        &mut self,
        _request: RequestId,
        _owner: PartitionId,
        _context_tokens: u32,
        _now: Time,
    ) {
        unreachable!("set_dsa_cp_copy needs a store with DSA copy accounting")
    }
    /// Drop `request`'s DSA copies.
    fn clear_dsa_cp_copy(&mut self, _request: RequestId) {}

    // ── phase-switched TP prefill (`shared::phase_switch_kv`) ────────────────
    // Every prompt prefills under TP over all partitions: it holds a replica
    // on each until its final chunk binds it to an owner, then the owner's
    // KDA-TP group gathers the KDA state before decode. Inert by default.

    /// Whether prompts prefill under TP over every partition.
    fn tp_prefill(&self) -> bool {
        false
    }
    /// Whether a prompt reaching `post_prefill_context_tokens` can start: its
    /// replica fits on every partition and `footprint` on some owner.
    fn tp_admit_fits(
        &self,
        _post_prefill_context_tokens: u32,
        _footprint: &Self::Footprint,
    ) -> bool {
        unreachable!("tp_admit_fits needs a phase-switched store")
    }
    /// Turn a just-reserved prompt's lane charge into a replica on every
    /// partition; when it hit a retained prefix, the landing time of the
    /// hit's all-gather, which its first chunk waits for.
    fn begin_tp_prefill(&mut self, _request: RequestId, _now: Time) -> Option<Time> {
        unreachable!("begin_tp_prefill needs a phase-switched store")
    }
    /// Whether `owner` takes `footprint` once the prompt's replica there goes.
    fn tp_owner_fits(
        &self,
        _request: RequestId,
        _owner: PartitionId,
        _footprint: &Self::Footprint,
    ) -> bool {
        unreachable!("tp_owner_fits needs a phase-switched store")
    }
    /// Charge `owner` the decode `footprint` in place of its replica.
    fn bind_tp_owner(
        &mut self,
        _request: RequestId,
        _owner: PartitionId,
        _footprint: Self::Footprint,
        _now: Time,
    ) {
        unreachable!("bind_tp_owner needs a phase-switched store")
    }
    /// Prefill ended on `owner`: drop the replicas but what the owner's group
    /// gathers and what retention keeps. `true` when the request (which
    /// `decodes`) waits for its KDA gather: the store commits it resident
    /// for decode when the gather lands, in [`Self::land_tp_copies`];
    /// otherwise the caller finishes the prefill now.
    fn finish_tp_prefill(
        &mut self,
        _request: RequestId,
        _owner: PartitionId,
        _remaining_output_tokens: u32,
        _decodes: bool,
        _now: Time,
    ) -> bool {
        unreachable!("finish_tp_prefill needs a phase-switched store")
    }
    /// Apply the copy engine's moves landed by `now`.
    fn land_tp_copies(&mut self, _now: Time) {}
    /// When the copy engine's next move lands.
    fn next_tp_landing(&self) -> Option<Time> {
        None
    }
    /// Whether `session_input`'s latest context is still on the copy engine:
    /// its round finished, but the scatter that retains it in the group
    /// prefix cache has not landed, so a take now would miss what its owner
    /// still holds. Admission waits for that landing.
    fn session_context_scattering(&self, _session_input: SessionInput) -> bool {
        false
    }
}

pub trait IterWorkerKv: KvStore {
    fn drain_ready(&mut self);
    fn clear_prefill_admits(&mut self, partition: PartitionId);
    fn has_live_decode(&self, partition: PartitionId) -> bool;
    fn live_decode_count(&self, partition: PartitionId) -> u32;
    fn has_prefill_admit(&self, partition: PartitionId) -> bool;
    fn status_active(&self, partition: PartitionId) -> u32;
    /// Fraction of the partition's KV capacity that running requests hold or
    /// have reserved (retained prefix KV is reclaimable, so it does not count),
    /// the analogue of vLLM's per-engine `kv_cache_usage`.
    fn kv_usage(&self, partition: PartitionId) -> f64;
    fn release_external(&mut self, request: RequestId, current_kv: u64) -> Option<PartitionId>;
    /// Retained tokens of `session_input`'s prefix on this store's best
    /// partition (0 when none): what pool-level session-affine placement reads.
    fn retained_prefix_tokens(&self, session_input: SessionInput) -> u32;

    /// Static-dispatch iteration over this iteration's fresh prefills.
    fn visit_prefill_admits(&self, partition: PartitionId, visitor: impl FnMut(RequestId));

    /// Static-dispatch iteration over live `(request, current_kv)` pairs.
    fn visit_decode_members(&self, partition: PartitionId, visitor: impl FnMut(RequestId, u64));
}

/// KV observations required by the layer-wise AFD attention pipeline.
pub trait SlotPipelineKv: KvStore {
    fn current_kv(&self, partition: PartitionId, request: RequestId) -> Option<u64>;
    fn estimated_peak(&self, partition: PartitionId) -> u64;
    fn has_reservation(&self, request: RequestId) -> bool;
    fn request_kv_weight(&self, request: RequestId) -> u64;
}

/// A read a host tier would serve before a queued request's admission.
pub struct TierReadPlan<F> {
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
    pub hold: F,
    /// Staged loading: what it holds in the loading areas; `None` unstaged.
    pub staged: Option<StagedCharge>,
}

/// Prefix refinement with host DRAM/SSD tiers behind HBM, read when admission
/// reaches a request, as vLLM's KV connector does (`WAITING_FOR_REMOTE_KVS`).
/// The store decides what a read moves and how long it takes; admission only
/// decides when to start one and when to admit its request. Without tiers no
/// request needs a read. With a loading area (staged loading, not vLLM) reads
/// go through loading areas the store keeps free, each landing queue in
/// order: admission starts a read only while its area has room.
pub trait TieredPrefixKv: ChunkedPrefillKv {
    /// Whether `footprint` fits on `partition` once `request`'s tier-read
    /// hold is released, as [`Self::restore_landed_read`] releases it: a
    /// read-only probe of the [`KvStore::fits`] admission runs after
    /// putting a landed read back.
    fn fits_releasing_read(
        &self,
        partition: PartitionId,
        request: RequestId,
        footprint: &Self::Footprint,
    ) -> bool;
    /// [`ChunkedPrefillKv::fits_bounded_future`] once `request`'s tier-read
    /// hold is released (see [`Self::fits_releasing_read`]).
    fn fits_bounded_future_releasing_read(
        &self,
        partition: PartitionId,
        request: RequestId,
        footprint: &Self::Footprint,
        max_future_tokens: u32,
        new_token_ratio: f64,
        decode_step_tokens: u32,
    ) -> bool;
    /// The longer of HBM's resident prefix and what `partition`'s tiers would
    /// read back: what a cache-aware order of that partition ranks a request
    /// by.
    fn reusable_prefix_tokens(
        &self,
        partition: PartitionId,
        fresh_prompt_tokens: u32,
        session_input: SessionInput,
    ) -> u32;
    /// The read the request needs before admission: a tier holds more of its
    /// declared prefix than `partition`'s HBM. `None`: admit it from HBM.
    #[allow(clippy::too_many_arguments)]
    fn plan_tier_read(
        &self,
        partition: PartitionId,
        request: RequestId,
        fresh_prompt_tokens: u32,
        remaining_output_tokens: u32,
        session_input: SessionInput,
        now: Time,
    ) -> Option<TierReadPlan<Self::Footprint>>;
    /// Whether reads stage through loading areas.
    fn stages_tier_reads(&self) -> bool;
    /// A cheap necessary condition for [`Self::plan_tier_read`] to plan a
    /// staged read on the DRAM loading queue (an SSD read that hops on):
    /// `false` means it plans none, or one on HBM's queue. Lets a loading
    /// pass whose HBM queue has stopped skip the full plan. The default
    /// always says it may.
    fn may_plan_dram_read(&self, _partition: PartitionId, _session_input: SessionInput) -> bool {
        true
    }
    /// Staged loading: whether the planned read may start, in an area it
    /// fits in or an empty one.
    fn has_loading_room(
        &self,
        partition: PartitionId,
        plan: &TierReadPlan<Self::Footprint>,
    ) -> bool;
    /// Start the planned read, holding its footprint until the context is
    /// put back. A staged read takes its share of the loading area it lands
    /// in first; one landing in DRAM holds nothing in HBM until it hops on,
    /// in landing order, once HBM's area has room.
    fn start_tier_read(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        session_input: SessionInput,
        plan: TierReadPlan<Self::Footprint>,
        now: Time,
    );
    /// When the next read lands.
    fn next_tier_landing(&self) -> Option<Time>;
    /// The requests whose reads landed in HBM by `now`, in landing order,
    /// each with its landing time; then the hops that now fit start.
    fn take_landed_reads(&mut self, now: Time) -> Vec<(RequestId, Time)>;
    /// Put a landed request's context back into HBM, ending its hold and
    /// giving its share of HBM's loading area back, just before admission
    /// resolves its prefix.
    fn restore_landed_read(&mut self, partition: PartitionId, request: RequestId, now: Time);
    /// Sessions whose context `horizon` more tokens written into
    /// `partition`'s tiers would evict from every tier holding it, the next
    /// victims first (an LRU tier's stack distance to eviction). Empty
    /// without tiers.
    fn tier_sessions_at_risk(&self, partition: PartitionId, horizon: u64) -> Vec<u32>;
    /// Whether HBM's evictions go to `partition`'s fastest tier (a victim
    /// tier), so a context HBM holds survives HBM's own evictions.
    fn tiers_take_hbm_evictions(&self, partition: PartitionId) -> bool;
}

/// Whether a PD decode's write-back may start on a prefill
/// ([`HandoffKv::has_writeback_room`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WritebackRoom {
    Start,
    /// Not now: the decode keeps the context until there is room.
    Wait,
    /// Its hold exceeds the partition: it can never land.
    Never,
}

/// Additional KV lifecycle of a PD worker that holds a context for a
/// transfer: the prefill for the decode side's pull, and, with a write-back
/// (`writeback_target: sticky-prefill`), the decode for its write-back, which
/// the prefill takes in.
pub trait HandoffKv: IterWorkerKv {
    /// Move a request's context into the held ledger: counted in capacity, no
    /// longer placed, until the other side's transfer lands.
    fn hold(&mut self, partition: PartitionId, request: RequestId, kv_tokens: u64);
    /// Release the hold and retain the context as the session's prefix.
    fn complete_handoff(&mut self, request: RequestId, now: Time);
    /// Release the hold and retain nothing.
    fn drop_handoff(&mut self, request: RequestId, now: Time);

    /// The round a held session request's decode will write back: where its
    /// prompt ended and what it shared with the session's previous context.
    /// Read at the hand-off, while the store still knows its prefill; `None`
    /// for a standalone request.
    fn writeback_round(&self, request: RequestId) -> Option<HandBack>;
    /// Whether a write-back of `tokens` context tokens may start now: staged,
    /// when HBM's loading area has room for it or is empty (as a staged tier
    /// read); unstaged, when its hold fits, never when it exceeds the
    /// partition.
    fn has_writeback_room(&self, partition: PartitionId, tokens: u64) -> WritebackRoom;
    /// Context tokens of `session_id`'s longest copy resident on
    /// `partition` (HBM's retained prefix or a host tier's entry), at most
    /// `limit`: what a delta write-back need not send.
    fn session_resident_tokens(&self, partition: PartitionId, session_id: u32, limit: u64) -> u64;
    /// The KV a PD prefill has committed to requests it has not released to
    /// the decode: its residents, its reservations (running prefills), its
    /// held hand-offs and its tier reads' holds. Not write-backs' holds,
    /// which land without waiting on anything; retained prefixes are
    /// evictable.
    fn committed_kv_units(&self, partition: PartitionId) -> u64;
    /// The units `request` holds (a hand-off, a tier read or a write-back);
    /// 0 when it holds nothing.
    fn held_units(&self, request: RequestId) -> u64;
    /// The units `footprint` reserves.
    fn footprint_units(&self, footprint: &Self::Footprint) -> u64;
    /// Start `request`'s write-back of `round`, `tokens` context tokens
    /// landing at `ready`: take its share of HBM's loading area and hold its
    /// footprint, evicting retained prefixes through the victim chain.
    fn start_writeback(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: HandBack,
        tokens: u64,
        ready: Time,
        now: Time,
    );
    /// `writeback_landing: dram`: start `request`'s write-back of `round`,
    /// `tokens` context tokens landing at `ready` in the DRAM tier. It holds
    /// nothing meanwhile (no HBM, no loading area), so it never waits; at
    /// [`Self::restore_writeback`] DRAM makes room by evicting down the tier
    /// chain.
    fn start_dram_writeback(
        &mut self,
        partition: PartitionId,
        request: RequestId,
        round: HandBack,
        tokens: u64,
        ready: Time,
    );
    /// When the next write-back lands.
    fn next_writeback_landing(&self) -> Option<Time>;
    /// The write-backs landed by `now`, in landing order, with their landing
    /// times; each still holds HBM until [`Self::restore_writeback`].
    fn take_landed_writebacks(&mut self, now: Time) -> Vec<(RequestId, Time)>;
    /// End a landed write-back's hold and loading-area share. If it is the
    /// session's `current` round, its context supersedes every older copy of
    /// the session (HBM's retained prefix and each host tier's entry are
    /// invalidated) and becomes the retained prefix, written through to the
    /// tiers as the finished round; landing in DRAM, it becomes the DRAM
    /// tier's entry instead, superseding the shorter copies once a tier
    /// keeps it. Otherwise (a later round has already left) it is dropped.
    fn restore_writeback(&mut self, request: RequestId, current: bool, now: Time);

    /// `writeback_target: shared-pool`: put `request`'s finished `round`,
    /// `tokens` context tokens, into the shared DRAM pool this store's
    /// partition is a member of, written from the decode rank's comm group
    /// `writer_gid` at `now` (`TierChain::put_round`): placed and priced by
    /// the pool, with no hold on this store's HBM. Returns when it lands
    /// (it is tracked as a write-back, [`Self::take_landed_writebacks`]);
    /// `None` when it is larger than every segment (nothing is written).
    fn start_pool_writeback(
        &mut self,
        _partition: PartitionId,
        _request: RequestId,
        _round: HandBack,
        _tokens: u64,
        _writer_gid: u16,
        _now: Time,
    ) -> Option<Time> {
        unreachable!("only a shared DRAM pool member takes a pool write-back")
    }
    /// A round of the session of `tokens` context tokens landed in the shared
    /// pool: drop every shorter copy of the session here (HBM's retained
    /// prefix) and in the pool and every member's SSD, on behalf of
    /// `request` at `now`.
    fn invalidate_older_copies(
        &mut self,
        _partition: PartitionId,
        _request: RequestId,
        _session_id: u32,
        _tokens: u64,
        _now: Time,
    ) {
        unreachable!("only a shared DRAM pool member drops copies a pool write-back superseded")
    }
}
