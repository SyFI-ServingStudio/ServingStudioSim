//! Hard-capped chunked-prefill lifecycle for the whole-iteration shell.
//!
//! Pending policies own fresh and retracted requests. Once a prompt starts, its
//! continuation stays in a partition-local started list, in start order, and
//! never rotates through the policy again. Without a chunk-end quantum a partial
//! chunk always spends the rest of the budget, so that list holds at most one
//! request. A chunk-end quantum (vLLM's Mamba `align` cache mode) clips chunks
//! to recurrent-state checkpoint boundaries; the leftover budget then admits
//! further prompts and several may be partial at once. KV ownership is policy-defined:
//! historical deployments reserve the complete request footprint, whereas a
//! bounded-future deployment pairs a waiting-request estimate with decode-time
//! physical allocation checks and retraction. Under `Mix` the decode check runs
//! before admission and a retracting step admits nothing (vLLM); under
//! `SeparatePrefillPriority` it runs on decode-only iterations (SGLang).
//!
//! Batch composition is independent of KV membership. `Mix` lets resident
//! decode share the remaining chunk budget. `SeparatePrefillPriority` emits a
//! prefill-only iteration whenever a prompt chunk can run, leaving decode
//! resident and unadvanced until a later decode-only iteration. This is the
//! mechanism selected by SGLang when `enable_mixed_chunk` is false; admission
//! capacity estimation and decode retraction are separate policies.
//!
//! Each attention DP rank is one engine with its own scheduler, so the
//! scheduling options act per partition: the force-schedule bound of its
//! `Deadline`, the started-prompt order (`started_order.rs`, shared with the
//! pipeline head), and the prefill budget (`microbatch_budget.rs`), whose
//! backlog is the partition's queued and started prompts' tokens.
//!
//! Host tiers sit behind each rank's HBM, one set per rank (`TieredPrefixKv`):
//! a fresh request whose context its rank's tiers hold beyond HBM is read back
//! before admission, through the lifecycle the pipeline head uses
//! (`fresh_reads.rs`), and every queue ranks by what HBM or the rank's tiers
//! hold. With tiers or `external_decode` a session stays on the rank it last
//! ran on, as a router that knows where its host copy lives would. With
//! `external_decode` a request completes at its first token and its decode
//! elsewhere hands the context back (`external_decode.rs`). Not vLLM.
//!
//! Requests enter through a `RequestIngress` sub-axis (`request_ingress.rs`):
//! `LocalIngress` prefills every request here (colocated serving);
//! `HandoffIngress` takes PD hand-offs, places each on a rank like a fresh
//! request, pulls its prompt KV into that rank and puts it straight into
//! decode. Placement, decode, retraction and completion are this lifecycle's
//! either way, so a request decodes the same whichever way it arrived; the
//! ingress also fixes the message protocol and the stage vocabulary.
//! `PdPrefillIngress` makes the worker a PD prefill instance: requests
//! reserve KV for their prompt and first token, and a prompt that finishes
//! with outputs left is held on its rank and handed off instead of entering
//! decode (`RequestIngress::HANDS_OFF_PREFILLS`), so every batch is prefill
//! only; the ingress lands the decode's write-backs on the rank that
//! prefilled each round.
//!
//! An optional SGLang prefill delayer (`prefill_delayer.rs`) negotiates, once
//! per formation, whether fresh prompts may be admitted on any rank this
//! iteration; started chunks and decodes run regardless. An optional
//! `prefill_max_requests` caps the fresh prompts each rank admits per
//! iteration (SGLang's `add_one_req`). A hand-off ingress never prefills, so
//! the PD decode recipe sets neither.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

use crate::common::{IdMap, RequestId, SessionInput, Time};
use crate::worker::config::{
    BatchPolicy, BoundedFutureKvAdmissionConfig, DecodeRetractionPolicy, KvAdmissionConfig,
};
use crate::worker::kv::{ChunkedPrefillKv, HandoffKv, ResolvedPrefillContext, TieredPrefixKv};
use crate::worker::shared::back_stash::{BackEntry, BackStash};
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::IterBatchPlan;

use super::dsa_placement::{DsaCpConfig, DsaPlacement};
use super::external_decode::ExternalDecode;
use super::fresh_reads::{AtHead, FreshReads, FreshSource};
use super::microbatch_budget::{BudgetTally, MicrobatchBudget, PrefillSplit};
use super::phase_switch::{DecodeStarvation, PhaseSwitchConfig, TpPrefill};
use super::policy::{ForceSchedule, QueueAccess, Queued};
use super::prefill_delayer::{
    FreshStop, PrefillDelayer, PrefillableWhy, RankDiag, RankFacts, RankOutcome, Unprefillable,
};
use super::prefill_rank::{PrefillRank, Rank};
use super::read_wait::ReadWait;
use super::request_ingress::{Inbound, LocalIngress, RequestIngress};
use super::started_order::{Admitted, FillPrefillBudget, FreshGate, StartedOrder};
use super::{
    AdmissionCandidate, Deadline, DecodeCompletion, EnqueueSequence, IterAdmission, LoadBalance,
    PartitionLoad, PendingOrderPolicy, SingleTokenDecodeCompletion,
};

/// Where a hybrid engine lets a prefill chunk end when it can checkpoint
/// recurrent state only on block boundaries (vLLM's Mamba `align` cache mode
/// under prefix caching).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkEndAlignment {
    /// Checkpoint interval, in context tokens, that every non-final chunk ends
    /// on: the layout's engine block.
    pub(crate) quantum: u32,
    /// The prompt's last checkpoint sits one block below its last whole block.
    /// vLLM sets this with a drafter that reads target hidden states
    /// (`SpeculativeConfig.use_eagle_block_drop`: EAGLE, MTP, DFlash): its
    /// prefix lookup prunes the last matching block, so the scheduler stops the
    /// prefill one block earlier to cache the state that lookup can reach.
    pub(crate) last_checkpoint_one_block_early: bool,
}

impl ChunkEndAlignment {
    /// Alignment on `quantum` with the last checkpoint on the prompt's last
    /// whole block.
    pub(crate) const fn on_blocks(quantum: u32) -> Self {
        Self {
            quantum,
            last_checkpoint_one_block_early: false,
        }
    }
}

pub struct ChunkedPrefillAdmission<
    P: PendingOrderPolicy,
    D = SingleTokenDecodeCompletion,
    I = LocalIngress,
> {
    partition_policies: Vec<(Deadline<P>, P::Context)>,
    enqueue_sequence: EnqueueSequence,
    max_batch_tokens: u32,
    /// How much prefill each partition's share of an iteration takes.
    budget: MicrobatchBudget,
    /// Per-minute share of full-cap budgets over every partition's decisions,
    /// kept when the budget varies.
    tally: Option<BudgetTally>,
    /// Order of started prompts against queued ones, per partition.
    started_order: StartedOrder,
    batch_policy: BatchPolicy,
    kv_admission: KvAdmissionConfig,
    current_new_token_ratio: f64,
    balance: LoadBalance,
    /// Per partition: prompts that have started and still have prefill tokens
    /// left to schedule, in start order.
    started_prefills: Vec<Vec<AdmissionCandidate>>,
    /// Where chunks may end, when the engine can only checkpoint recurrent
    /// state on block boundaries.
    chunk_end_alignment: Option<ChunkEndAlignment>,
    prefill_episodes: IdMap<RequestId, bool>,
    /// Order in which each running request was last admitted from the waiting
    /// queue; FCFS retraction evicts the most recent one.
    admission_order: IdMap<RequestId, u64>,
    next_admission: u64,
    /// How far one resident decode moves per iteration. Ordinary decode retires
    /// one token; speculative decode retires up to the verify width.
    decode_completion: D,
    /// Budget tokens charged to every scheduled request on top of its own rows
    /// (see `SpeculativeUnifiedModel::drafting_slots_per_request`). Zero for
    /// ordinary decode and sequential drafters.
    drafting_slots: u32,
    /// Fresh requests out of their rank's queue for a host-tier read.
    reads: FreshReads,
    /// The partition each session last ran on, when sessions are sticky.
    session_partitions: Option<HashMap<u32, usize>>,
    /// Soft affinity of cross-stream heads ([`Self::with_soft_cross_affinity`]);
    /// `None`: hard, as a session's own retained context.
    cross_affinity_slack: Option<u64>,
    /// The decode runs elsewhere: a request completes at its first token.
    external_decode: Option<ExternalDecode>,
    /// Back-pass batching; `None` runs every step's rows through every layer.
    back: Option<BackBatching>,
    /// Where requests come from: prefilled here, or handed off with their KV.
    ingress: I,
    /// SGLang's prefill delayer; `None`: fresh admission is never delayed.
    delayer: Option<PrefillDelayer>,
    /// Per partition and iteration, at most this many fresh prompts.
    prefill_max_requests: Option<u32>,
    /// Per partition: fresh prompts admitted in the iteration being formed.
    fresh_admits: Vec<u32>,
    /// Iterations formed so far (the delayer log's `iteration`).
    formed_iterations: u64,
    /// Per partition: the delayer's per-rank diagnostics for the formation
    /// in progress; empty unless the delayer logs. Written only, never read
    /// back into a decision.
    rank_diag: Vec<RankDiag>,
    /// Shared prefill budget and decode-starvation bound.
    phase_switch: PhaseSwitchConfig,
    /// Prefill iterations live decode has waited through.
    starvation: DecodeStarvation,
    /// TP prefill over every partition with late owner binding and KDA
    /// gathers (a phase-switched store); `None`: each prompt prefills on its
    /// partition.
    tp: Option<TpPrefill>,
    /// DSA context-parallel placement; `None`: every chunk runs on its owner.
    dsa_cp: Option<DsaPlacement>,
}

/// What gates one partition's fresh-prompt admission in the iteration being
/// formed, beyond its budget and KV.
pub(super) struct FreshAdmissionStep {
    /// `false` after a retracting decode step (vLLM admits nothing then).
    admits: bool,
    /// Future verify-window slots left (speculative decode only).
    future_decode_slots: Option<u32>,
}

/// A chunked-prefill lifecycle's back-pass batching state (see
/// [`crate::worker::shared::back_stash`]). A request whose final chunk has
/// run waits here, out of the prefill and decode sets, until the step whose
/// back pass carries its tail completes; that step emits its first token.
struct BackBatching {
    stash: BackStash,
    /// Front steps formed so far.
    step: u64,
    /// Requests whose tail this step's back pass carries.
    flushing: HashSet<RequestId>,
    /// Finished prompts waiting for their back pass: partition and whether
    /// the episode reprocessed a retracted request.
    waiting: IdMap<RequestId, (u16, bool)>,
}

impl<P: PendingOrderPolicy> ChunkedPrefillAdmission<P, SingleTokenDecodeCompletion> {
    pub(crate) fn new(
        partition_policies: Vec<(P, P::Context)>,
        max_batch_tokens: u32,
        batch_policy: BatchPolicy,
        kv_admission: KvAdmissionConfig,
        balance: LoadBalance,
    ) -> Self {
        Self::with_decode_completion(
            partition_policies,
            max_batch_tokens,
            batch_policy,
            kv_admission,
            balance,
            SingleTokenDecodeCompletion,
            0,
        )
    }
}

impl<P: PendingOrderPolicy, D> ChunkedPrefillAdmission<P, D, LocalIngress> {
    pub(crate) fn with_decode_completion(
        partition_policies: Vec<(P, P::Context)>,
        max_batch_tokens: u32,
        batch_policy: BatchPolicy,
        kv_admission: KvAdmissionConfig,
        balance: LoadBalance,
        decode_completion: D,
        drafting_slots: u32,
    ) -> Self {
        assert!(max_batch_tokens > 0, "chunked prefill cap must be positive");
        assert!(
            !partition_policies.is_empty(),
            "chunked prefill requires at least one partition"
        );
        assert!(
            !matches!(kv_admission, KvAdmissionConfig::BoundedFuture(_))
                || partition_policies.len() == 1,
            "bounded-future KV admission is validated only for one attention partition"
        );
        assert!(
            !matches!(
                kv_admission,
                KvAdmissionConfig::BoundedFuture(config) if config.page_size != 1
            ),
            "bounded-future currently requires page_size=1; larger pages need allocated-length state"
        );
        let current_new_token_ratio = match kv_admission {
            KvAdmissionConfig::FullFootprint => 1.0,
            KvAdmissionConfig::BoundedFuture(config) => config.initial_new_token_ratio,
        };
        let reads = FreshReads::new(partition_policies.len());
        Self {
            partition_policies: partition_policies
                .into_iter()
                .map(|(policy, context)| (Deadline::new(policy), context))
                .collect(),
            enqueue_sequence: EnqueueSequence::default(),
            max_batch_tokens,
            budget: MicrobatchBudget::default(),
            tally: None,
            started_order: StartedOrder::default(),
            batch_policy,
            kv_admission,
            current_new_token_ratio,
            balance,
            started_prefills: Vec::new(),
            chunk_end_alignment: None,
            prefill_episodes: IdMap::default(),
            admission_order: IdMap::default(),
            next_admission: 0,
            decode_completion,
            drafting_slots,
            reads,
            session_partitions: None,
            cross_affinity_slack: None,
            external_decode: None,
            back: None,
            ingress: LocalIngress,
            delayer: None,
            prefill_max_requests: None,
            fresh_admits: Vec::new(),
            formed_iterations: 0,
            rank_diag: Vec::new(),
            phase_switch: PhaseSwitchConfig::default(),
            starvation: DecodeStarvation::default(),
            tp: None,
            dsa_cp: None,
        }
    }

    /// Take requests through `ingress` instead of prefilling every one here.
    pub(crate) fn with_ingress<I: RequestIngress>(
        self,
        ingress: I,
    ) -> ChunkedPrefillAdmission<P, D, I> {
        ChunkedPrefillAdmission {
            partition_policies: self.partition_policies,
            enqueue_sequence: self.enqueue_sequence,
            max_batch_tokens: self.max_batch_tokens,
            budget: self.budget,
            tally: self.tally,
            started_order: self.started_order,
            batch_policy: self.batch_policy,
            kv_admission: self.kv_admission,
            current_new_token_ratio: self.current_new_token_ratio,
            balance: self.balance,
            started_prefills: self.started_prefills,
            chunk_end_alignment: self.chunk_end_alignment,
            prefill_episodes: self.prefill_episodes,
            admission_order: self.admission_order,
            next_admission: self.next_admission,
            decode_completion: self.decode_completion,
            drafting_slots: self.drafting_slots,
            reads: self.reads,
            session_partitions: self.session_partitions,
            cross_affinity_slack: self.cross_affinity_slack,
            external_decode: self.external_decode,
            back: self.back,
            ingress,
            delayer: self.delayer,
            prefill_max_requests: self.prefill_max_requests,
            fresh_admits: self.fresh_admits,
            formed_iterations: self.formed_iterations,
            rank_diag: self.rank_diag,
            phase_switch: self.phase_switch,
            starvation: self.starvation,
            tp: self.tp,
            dsa_cp: self.dsa_cp,
        }
    }
}

impl<P: PendingOrderPolicy, D, I: RequestIngress> ChunkedPrefillAdmission<P, D, I> {
    /// Run the DSA layers of long prefill chunks context-parallel over every
    /// partition ([`DsaPlacement`]).
    pub(crate) fn with_dsa_cp(mut self, config: DsaCpConfig) -> Self {
        assert!(
            self.tp.is_none(),
            "DSA context parallel and TP prefill exclude each other"
        );
        self.dsa_cp = Some(DsaPlacement::new(config));
        self
    }

    /// Batch the back pass of a bounded-replay arch through `stash`.
    pub(crate) fn with_back_stash(mut self, stash: BackStash) -> Self {
        self.back = Some(BackBatching {
            stash,
            step: 0,
            flushing: HashSet::new(),
            waiting: IdMap::default(),
        });
        self
    }

    /// Decide this step's back pass: stash this step's tails or flush them
    /// with the stash. Returns whether a back pass runs.
    /// `front_runs`: this step schedules front work. A front that cannot run
    /// (e.g. every waiting prompt blocked on KV the stash's own requests hold)
    /// counts as not pending, so the stash flushes instead of waiting for a
    /// step that never comes.
    fn plan_back_pass<K: ChunkedPrefillKv>(
        &mut self,
        kv_store: &K,
        batch_plan: &mut IterBatchPlan,
        front_runs: bool,
    ) -> bool {
        let front_pending = front_runs
            && (self.started_prefills.iter().any(|s| !s.is_empty())
                || self.partition_policies.iter().any(|(p, _)| p.len() > 0));
        let Some(back) = self.back.as_mut() else {
            batch_plan.back_pass = None;
            return false;
        };
        let step = back.step + 1;
        let mut current = Vec::new();
        for partition in 0..kv_store.num_partitions() as u16 {
            kv_store.visit_prefill_admits(partition, |request| {
                let resolved = kv_store.resolved_prefill_context(request);
                let (prefix, chunk) = resolved.active_chunk();
                let finishes = chunk == resolved.remaining_prefill_tokens();
                if let Some((prefix, rows)) = back.stash.chunk_entry(
                    prefix,
                    chunk,
                    resolved.resident_prefix_tokens(),
                    prefix + resolved.remaining_prefill_tokens(),
                ) {
                    current.push(BackEntry {
                        group: usize::from(partition),
                        prefix,
                        rows,
                        request: finishes.then_some(request),
                        step,
                    });
                }
            });
        }
        back.flushing.clear();
        if back.stash.should_flush(&current, front_pending, step) {
            let batch = back.stash.take(&current);
            back.flushing.extend(batch.requests);
            batch_plan.back_pass = Some(batch.groups);
            true
        } else {
            for entry in current {
                back.stash.push(entry);
            }
            batch_plan.back_pass = Some(back.stash.empty_pass());
            false
        }
    }

    /// Emit a finished prompt's first token and hand it to decode (or
    /// complete it). With an ingress that hands prefills off, a request with
    /// outputs left is held for the decode side's pull instead and pushed to
    /// `handed_off`.
    #[allow(clippy::too_many_arguments)]
    fn finish_prefill<K: ChunkedPrefillKv + HandoffKv>(
        kv_store: &mut K,
        context: &WorkerContext,
        ingress: &mut I,
        request: RequestId,
        partition: u16,
        reprocessed: bool,
        completed: &mut Vec<RequestId>,
        handed_off: &mut Vec<RequestId>,
        tp: Option<&TpPrefill>,
        now: Time,
    ) {
        {
            let mut store = context.requests.borrow_mut();
            let record = &mut store[request];
            if reprocessed {
                record.complete_reprocessed_prefill();
                record.record_token(now, context.log_tokens());
            } else {
                record.record_first_token(now, context.log_tokens());
            }
            context.stamp_stage(
                record,
                now,
                if record.is_complete() {
                    I::STAGES.done
                } else {
                    I::STAGES.decode
                },
            );
        }
        let remaining_output_tokens = {
            let store = context.requests.borrow();
            let record = &store[request];
            record
                .request
                .definition
                .target_output_tokens
                .saturating_sub(record.progress.output_tokens_emitted)
        };
        let complete = context.requests.borrow()[request].is_complete();
        if I::HANDS_OFF_PREFILLS && !complete {
            let kv_tokens = u64::from(
                kv_store
                    .resolved_prefill_context(request)
                    .post_prefill_context_tokens(),
            );
            ingress.hand_off_prefilled(kv_store, request, partition, kv_tokens);
            handed_off.push(request);
            return;
        }
        // A TP prefill's replicas go; a decoding request waits for its KDA
        // gather, and the store commits it for decode when that lands.
        if tp.is_some()
            && kv_store.finish_tp_prefill(
                request,
                partition,
                remaining_output_tokens,
                !complete,
                now,
            )
        {
            return;
        }
        kv_store.finish_chunked_prefill(request, partition, remaining_output_tokens);
        if complete {
            completed.push(request);
        }
    }

    /// Gate fresh admission with SGLang's prefill delayer.
    /// Prefill every prompt under TP over all partitions: a prompt binds to
    /// its decode owner (chosen by `owner_balance` among the ranks that fit)
    /// at its final chunk and enters decode once its KDA gather lands. Needs
    /// a phase-switched store and full-footprint admission.
    pub(crate) fn with_tp_prefill(mut self, owner_balance: LoadBalance) -> Self {
        assert!(
            self.bounded_config().is_none(),
            "TP prefill reserves full footprints"
        );
        self.tp = Some(TpPrefill::new(owner_balance));
        self
    }

    /// Bind `request`'s final chunk to an owner that fits its decode
    /// footprint; `None` when no rank fits yet.
    fn bind_tp_owner<K: ChunkedPrefillKv>(
        tp: &mut TpPrefill,
        kv_store: &mut K,
        request: RequestId,
        post_prefill_context_tokens: u32,
        remaining_output_tokens: u32,
        now: Time,
    ) -> Option<u16> {
        let footprint = kv_store.footprint(
            request,
            post_prefill_context_tokens,
            remaining_output_tokens,
        );
        let partitions = kv_store.num_partitions() as u16;
        let fits: Vec<bool> = (0..partitions)
            .map(|partition| kv_store.tp_owner_fits(request, partition, &footprint))
            .collect();
        let loads: Vec<PartitionLoad> = (0..partitions)
            .map(|partition| PartitionLoad {
                waiting: 0,
                running: kv_store.status_active(partition),
                kv_usage: kv_store.kv_usage(partition),
                kv_tokens: 0,
            })
            .collect();
        let owner = tp.choose_owner(&loads, &fits)?;
        kv_store.bind_tp_owner(request, owner, footprint, now);
        Some(owner)
    }

    pub(crate) fn with_prefill_delayer(mut self, delayer: PrefillDelayer) -> Self {
        self.delayer = Some(delayer);
        self
    }

    /// Share one prefill budget over the partitions and/or bound decode
    /// starvation; see `phase_switch.rs`. A shared budget fills started
    /// prompts in global start order, so it needs the start-order policy and
    /// a fixed per-rank budget.
    pub(crate) fn with_phase_switch(mut self, config: PhaseSwitchConfig) -> Self {
        if config.shared_prefill_tokens.is_some() {
            assert!(
                self.started_order == StartedOrder::StartOrder && !self.budget.varies(),
                "a shared prefill budget needs started_order start-order and a fixed budget"
            );
        }
        self.phase_switch = config;
        self
    }

    /// Admit at most `cap` fresh prompts per partition per iteration.
    pub(crate) fn with_prefill_max_requests(mut self, cap: u32) -> Self {
        assert!(cap > 0, "prefill_max_requests must be positive");
        self.prefill_max_requests = Some(cap);
        self
    }

    /// The delayer's per-rank facts for this formation. A partition is
    /// prefillable only when it will get prefill tokens this formation
    /// ([`Self::prefillable_now`]): a started prompt whose next chunk runs
    /// (whatever the verdict), or a fresh head admission would take. A head
    /// only pending behind a tier read, or still loading, does not count; a
    /// rank whose fresh head is refused only for KV is neutral.
    fn delayer_facts<K: TieredPrefixKv>(
        &mut self,
        kv_store: &K,
        budgets: &[u32],
        admits: bool,
        future_decode_slots: Option<&[u32]>,
    ) -> Vec<RankFacts>
    where
        D: DecodeCompletion<K>,
    {
        (0..budgets.len())
            .map(|partition| {
                let probe = self.prefillable_now(
                    kv_store,
                    partition as u16,
                    budgets[partition],
                    admits,
                    future_decode_slots.map(|slots| slots[partition]),
                );
                let waiting = u32::try_from(self.partition_policies[partition].0.len())
                    .expect("pending queue exceeds u32")
                    + self.reads.landed_len(partition as u16) as u32;
                let why = probe.ok();
                let kv_blocked = probe == Err(Unprefillable::KvBlocked);
                let facts = RankFacts {
                    prefillable: why.is_some(),
                    neutral: kv_blocked,
                    token_usage: kv_store.kv_usage(partition as u16),
                    running: kv_store.live_decode_count(partition as u16),
                    max_prefill_bs: self
                        .delayer
                        .as_ref()
                        .expect("facts for a delayer")
                        .max_prefill_bs(partition),
                    waiting,
                };
                if let Some(diag) = self.rank_diag.get_mut(partition) {
                    diag.why = why;
                    diag.kv_blocked = kv_blocked;
                    diag.waiting = facts.waiting;
                    diag.running = facts.running;
                }
                facts
            })
            .collect()
    }

    /// Whether `partition` gets prefill tokens this formation, and by which
    /// check (`Err`: it gets none, and why): a read-only probe of what
    /// `fill_prefill` will do. A started prompt counts when its next chunk
    /// is non-empty within the budget (`schedule_started_chunk`); otherwise
    /// the fresh head counts when `admit_fresh_prompts` would admit it. A
    /// rank with a started prompt that cannot run is never `KvBlocked`.
    fn prefillable_now<K: TieredPrefixKv>(
        &mut self,
        kv_store: &K,
        partition: u16,
        budget: u32,
        admits: bool,
        future_decode_slots: Option<u32>,
    ) -> Result<PrefillableWhy, Unprefillable>
    where
        D: DecodeCompletion<K>,
    {
        let started_runs = self.started_prefills[usize::from(partition)]
            .iter()
            .any(|candidate| {
                self.tp
                    .as_ref()
                    .is_none_or(|tp| tp.has_pulled(candidate.request_id))
                    && self.started_chunk_tokens(kv_store, candidate, budget) > 0
            });
        if started_runs {
            return Ok(PrefillableWhy::Started);
        }
        let fresh =
            self.fresh_head_admissible(kv_store, partition, budget, admits, future_decode_slots);
        if fresh.is_err() && !self.started_prefills[usize::from(partition)].is_empty() {
            return Err(Unprefillable::NotReady);
        }
        fresh
    }

    /// Test hook: [`Self::prefillable_now`] on an admitting step with no
    /// verify-window limit, as the delayer log names its reason (`kv_blocked`
    /// for a neutral rank).
    #[cfg(test)]
    pub(crate) fn probe_prefillable<K: TieredPrefixKv>(
        &mut self,
        kv_store: &K,
        partition: u16,
        budget: u32,
    ) -> Option<&'static str>
    where
        D: DecodeCompletion<K>,
    {
        match self.prefillable_now(kv_store, partition, budget, true, None) {
            Ok(why) => Some(why.as_str()),
            Err(Unprefillable::KvBlocked) => Some("kv_blocked"),
            Err(Unprefillable::NotReady) => None,
        }
    }

    /// Whether `partition`'s fresh-admission pass would admit its head now,
    /// and by which check (`Err`: it would not; `KvBlocked` when only its
    /// KV check refuses it): a read-only probe of
    /// `admit_fresh_prompts`' checks, in order, through the same footprint
    /// and fit helpers. A landed read not yet put back is judged as
    /// `restore_landed_read` would leave it: its read hold released, its
    /// whole footprint to fit (a staged read holds only what it lands). A
    /// head that needs a tier read, or whose session is still scattering,
    /// gets no token this pass however soon its read could start, and the
    /// probe does not look past it. The read-wait bound and a TP prompt's
    /// final-chunk owner binding are not probed.
    fn fresh_head_admissible<K: TieredPrefixKv>(
        &mut self,
        kv_store: &K,
        partition: u16,
        budget: u32,
        admits: bool,
        future_decode_slots: Option<u32>,
    ) -> Result<PrefillableWhy, Unprefillable>
    where
        D: DecodeCompletion<K>,
    {
        use Unprefillable::NotReady;
        if !admits || budget <= self.drafting_slots {
            return Err(NotReady);
        }
        let (policy, policy_context) = &mut self.partition_policies[usize::from(partition)];
        let (source, candidate) = self
            .reads
            .peek(
                partition,
                policy,
                policy_context,
                kv_store,
                QueueAccess::All,
            )
            .ok_or(NotReady)?;
        // `at_head`: a landed read not yet restored is admitted after its
        // restore; any other head goes on only if its context is in HBM.
        let release_read =
            source == FreshSource::Landed && !self.reads.landed_head_restored(partition);
        if !release_read
            && (kv_store.session_context_scattering(candidate.session_input)
                || kv_store
                    .plan_tier_read(
                        partition,
                        candidate.request_id,
                        candidate.fresh_prompt_tokens,
                        candidate.remaining_output_tokens,
                        candidate.session_input,
                        Time::ZERO,
                    )
                    .is_some())
        {
            return Err(NotReady);
        }
        if candidate.remaining_output_tokens > 1 && future_decode_slots == Some(0) {
            return Err(NotReady);
        }
        let resolved_prefill = kv_store.preview_prefill_context(
            partition,
            candidate.fresh_prompt_tokens,
            candidate.session_input,
        );
        if self.budget.chunk_tokens(
            resolved_prefill,
            budget - self.drafting_slots,
            self.chunk_end_alignment,
            self.max_batch_tokens,
        ) == 0
        {
            return Err(NotReady);
        }
        let footprint = self.admission_footprint(kv_store, &candidate, resolved_prefill);
        if !self.admission_fits(
            kv_store,
            partition,
            &candidate,
            resolved_prefill,
            &footprint,
            release_read,
        ) {
            return Err(Unprefillable::KvBlocked);
        }
        Ok(match source {
            FreshSource::Landed => PrefillableWhy::Landed,
            FreshSource::Queued(_) => PrefillableWhy::FreshFits,
        })
    }

    /// The KV footprint fresh admission reserves for `candidate`.
    fn admission_footprint<K: TieredPrefixKv>(
        &self,
        kv_store: &K,
        candidate: &AdmissionCandidate,
        resolved_prefill: ResolvedPrefillContext,
    ) -> K::Footprint {
        match self.bounded_config() {
            None => kv_store.footprint(
                candidate.request_id,
                resolved_prefill.post_prefill_context_tokens(),
                candidate.remaining_output_tokens,
            ),
            Some(config) => kv_store.bounded_future_footprint(
                candidate.request_id,
                resolved_prefill.post_prefill_context_tokens(),
                candidate.remaining_output_tokens,
                config.max_future_tokens,
                config.page_size,
            ),
        }
    }

    /// Fresh admission's KV check of `footprint` on `partition`.
    /// `release_read`: judge it as if `candidate`'s landed read hold were
    /// already released (the delayer's probe, before `restore_landed_read`).
    fn admission_fits<K: TieredPrefixKv>(
        &self,
        kv_store: &K,
        partition: u16,
        candidate: &AdmissionCandidate,
        resolved_prefill: ResolvedPrefillContext,
        footprint: &K::Footprint,
        release_read: bool,
    ) -> bool
    where
        D: DecodeCompletion<K>,
    {
        let request = candidate.request_id;
        match self.bounded_config() {
            None if self.tp.is_some() => {
                kv_store.tp_admit_fits(resolved_prefill.post_prefill_context_tokens(), footprint)
            }
            None if release_read => kv_store.fits_releasing_read(partition, request, footprint),
            None => kv_store.fits(partition, footprint),
            Some(config) => {
                let decode_step_tokens = if self.batch_policy.mixes() {
                    self.decode_completion.query_tokens_per_request()
                } else {
                    0
                };
                if release_read {
                    kv_store.fits_bounded_future_releasing_read(
                        partition,
                        request,
                        footprint,
                        config.max_future_tokens,
                        self.current_new_token_ratio,
                        decode_step_tokens,
                    )
                } else {
                    kv_store.fits_bounded_future(
                        partition,
                        footprint,
                        config.max_future_tokens,
                        self.current_new_token_ratio,
                        decode_step_tokens,
                    )
                }
            }
        }
    }

    /// The tokens of `candidate`'s next chunk within `budget`, a started
    /// prompt's chunk as `schedule_started_chunk` sizes it.
    fn started_chunk_tokens<K: ChunkedPrefillKv>(
        &self,
        kv_store: &K,
        candidate: &AdmissionCandidate,
        budget: u32,
    ) -> u32 {
        self.budget.chunk_tokens(
            kv_store.resolved_prefill_context(candidate.request_id),
            budget.saturating_sub(self.drafting_slots),
            self.chunk_end_alignment,
            self.max_batch_tokens,
        )
    }

    /// Keep each session on the partition of its last request, as a router
    /// that knows where the session's host-tier copy lives would.
    pub(crate) fn with_sticky_sessions(mut self) -> Self {
        self.session_partitions = Some(HashMap::new());
        self
    }

    /// A cross-stream head (a session's first request sharing a prefix with
    /// another session's context, `SessionInput::Session::prefix_source`)
    /// goes to the rank holding its source unless that rank's prefill backlog
    /// exceeds the least-backlogged rank's by more than the shared prefix
    /// plus `slack_tokens`; it then goes there and recomputes the prefix
    /// (each rank's tiers are its own). Not vLLM.
    pub(crate) fn with_soft_cross_affinity(mut self, slack_tokens: u64) -> Self {
        self.cross_affinity_slack = Some(slack_tokens);
        self
    }

    /// Start a host-tier read only within `read_wait` of its tier's channel.
    /// Not vLLM.
    pub(crate) fn with_read_wait(mut self, read_wait: ReadWait) -> Self {
        self.reads.set_read_wait(read_wait);
        self
    }

    /// Run each request to its first token and take its context back from a
    /// decode elsewhere. Not vLLM.
    pub(crate) fn with_external_decode(mut self) -> Self {
        self.external_decode = Some(ExternalDecode::default());
        self
    }

    /// End every non-final chunk on a checkpoint boundary of `alignment`.
    pub(crate) fn with_chunk_end_alignment(mut self, alignment: ChunkEndAlignment) -> Self {
        assert!(alignment.quantum > 0, "chunk-end quantum must be positive");
        self.chunk_end_alignment = Some(alignment);
        self
    }

    /// Size each partition's prefill by `budget`. There is no pipeline to split
    /// an even share over.
    pub(crate) fn with_microbatch_budget(mut self, budget: MicrobatchBudget) -> Self {
        assert_eq!(
            budget.split,
            PrefillSplit::Greedy,
            "an even split needs a pipeline"
        );
        self.budget = budget;
        self
    }

    /// Log the per-minute share of full-cap budgets (one decision per
    /// partition per iteration) as worker `worker`'s, when the budget varies.
    pub(crate) fn with_budget_tally(mut self, worker: u16) -> Self {
        self.tally = self.budget.varies().then(|| BudgetTally::new(worker));
        self
    }

    /// Order each partition's started prompts against its queued ones by `order`.
    pub(crate) fn with_started_order(mut self, order: StartedOrder) -> Self {
        self.started_order = order;
        self
    }

    /// Serve a queued request that has waited `after` since arrival before the
    /// rest of its partition's queue, in the cost classes `schedule` names.
    /// Not vLLM.
    pub(crate) fn with_force_schedule(mut self, schedule: ForceSchedule) -> Self {
        self.partition_policies = std::mem::take(&mut self.partition_policies)
            .into_iter()
            .map(|(policy, context)| (policy.with_force_schedule(schedule), context))
            .collect();
        self
    }

    /// Order every partition's started and queued prompts by `rank`. Not vLLM.
    pub(crate) fn with_prefill_rank(mut self, rank: PrefillRank) -> Self {
        self.partition_policies = std::mem::take(&mut self.partition_policies)
            .into_iter()
            .map(|(policy, context)| (policy.with_rank(rank), context))
            .collect();
        self.started_order = StartedOrder::Ranked;
        self
    }

    /// `partition`'s prefill backlog: its started prompts' unscheduled tokens
    /// plus its queued prompts' tokens, before any prefix hit.
    fn partition_backlog_tokens<K: ChunkedPrefillKv>(&self, kv_store: &K, partition: usize) -> u64 {
        let started: u64 = self.started_prefills[partition]
            .iter()
            .map(|candidate| {
                u64::from(
                    kv_store
                        .resolved_prefill_context(candidate.request_id)
                        .remaining_prefill_tokens(),
                )
            })
            .sum();
        started + self.partition_policies[partition].0.queued_prompt_tokens()
    }

    /// Retained KV has hard affinity, then a sticky session's last partition;
    /// cold requests use the generic balance policy.
    fn choose_partition<K: ChunkedPrefillKv>(
        &mut self,
        kv_store: &K,
        session_input: SessionInput,
    ) -> usize {
        let partition = self.place(kv_store, session_input);
        if let (Some(sessions), Some(session_id)) =
            (&mut self.session_partitions, session_input.session_id())
        {
            sessions.insert(session_id, partition);
        }
        partition
    }

    /// Retained KV's hard affinity, then a sticky session's last partition.
    fn affine_partition<K: ChunkedPrefillKv>(
        &self,
        kv_store: &K,
        session_input: SessionInput,
    ) -> Option<usize> {
        if let Some(partition) = kv_store.retained_prefix_partition(session_input) {
            return Some(usize::from(partition));
        }
        // A session's first request with a cross-stream prefix follows its
        // source session, whose host-tier copy lives there.
        let sessions = self.session_partitions.as_ref()?;
        [session_input.session_id(), session_input.prefix_source()]
            .into_iter()
            .flatten()
            .find_map(|session_id| sessions.get(&session_id).copied())
    }

    /// `affine`, or under soft cross affinity, for a cross-stream head whose
    /// affinity comes from its source alone, the least-backlogged rank when
    /// `affine`'s backlog exceeds it by more than the shared prefix plus the
    /// slack (ties to the lower rank).
    fn soften_cross_affinity<K: ChunkedPrefillKv>(
        &self,
        kv_store: &K,
        session_input: SessionInput,
        affine: usize,
    ) -> usize {
        let Some(slack) = self.cross_affinity_slack else {
            return affine;
        };
        if session_input.prefix_source().is_none()
            || self
                .affine_partition(kv_store, session_input.without_prefix_source())
                .is_some()
        {
            return affine;
        }
        let backlogs: Vec<u64> = (0..self.partition_policies.len())
            .map(|partition| self.partition_backlog_tokens(kv_store, partition))
            .collect();
        let (least, &min) = backlogs
            .iter()
            .enumerate()
            .min_by_key(|&(partition, backlog)| (*backlog, partition))
            .expect("at least one partition");
        let shared = u64::from(session_input.declared_prefix_tokens());
        if backlogs[affine] > min + shared + slack {
            least
        } else {
            affine
        }
    }

    fn place<K: ChunkedPrefillKv>(&mut self, kv_store: &K, session_input: SessionInput) -> usize {
        // Under TP prefill every rank prefills every prompt and the owner is
        // bound by load at the final chunk: the lane has no affinity.
        if self.tp.is_none() {
            if let Some(partition) = self.affine_partition(kv_store, session_input) {
                return self.soften_cross_affinity(kv_store, session_input, partition);
            }
        }
        if !self.balance.needs_load() {
            return self.balance.choose(self.partition_policies.len());
        }
        let loads: Vec<PartitionLoad> = self
            .partition_policies
            .iter()
            .enumerate()
            .map(|(partition, (policy, _))| PartitionLoad {
                waiting: u32::try_from(policy.len()).expect("pending queue exceeds u32")
                    + self.ingress.waiting_handoffs(partition),
                running: kv_store.status_active(partition as u16),
                kv_usage: kv_store.kv_usage(partition as u16),
                kv_tokens: if self.balance.needs_kv_tokens() {
                    let mut tokens = self.ingress.pending_handoff_tokens(partition);
                    kv_store.visit_decode_members(partition as u16, |_, kv| tokens += kv);
                    tokens
                } else {
                    0
                },
            })
            .collect();
        self.balance.choose_by_load(&loads)
    }

    /// Put the hand-offs whose pulls landed into decode, where they join the
    /// running set in the order FCFS retraction reads, then start the pulls
    /// that fit. Nothing for a local ingress.
    fn advance_handoffs<K: ChunkedPrefillKv + HandoffKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        events: &mut Vec<I::Event>,
        now: Time,
    ) {
        let mut entered_decode = Vec::new();
        self.ingress
            .advance_handoffs(kv_store, context, events, &mut entered_decode, now);
        for request in entered_decode {
            self.admission_order.insert(request, self.next_admission);
            self.next_admission += 1;
        }
    }

    fn bounded_config(&self) -> Option<BoundedFutureKvAdmissionConfig> {
        match self.kv_admission {
            KvAdmissionConfig::FullFootprint => None,
            KvAdmissionConfig::BoundedFuture(config) => Some(config),
        }
    }

    fn decay_new_token_ratio(&mut self, config: BoundedFutureKvAdmissionConfig) {
        let decay = (config.initial_new_token_ratio - config.minimum_new_token_ratio)
            / f64::from(config.new_token_ratio_decay_steps);
        self.current_new_token_ratio =
            (self.current_new_token_ratio - decay).max(config.minimum_new_token_ratio);
    }

    fn update_ratio_after_retraction<K: ChunkedPrefillKv>(
        &mut self,
        kv_store: &K,
        context: &WorkerContext,
        config: BoundedFutureKvAdmissionConfig,
    ) {
        let store = context.requests.borrow();
        let mut decoded_tokens = 0u64;
        let mut max_new_tokens = 0u64;
        let mut requests = 0u64;
        for partition in 0..kv_store.num_partitions() as u16 {
            kv_store.visit_decode_states(partition, |request, _, _| {
                let record = &store[request];
                decoded_tokens += u64::from(record.progress.output_tokens_emitted);
                max_new_tokens += u64::from(record.request.definition.target_output_tokens);
                requests += 1;
            });
        }
        let numerator = decoded_tokens
            .checked_add(u64::from(config.retract_decode_steps) * requests)
            .expect("post-retraction ratio numerator overflow");
        self.current_new_token_ratio = (numerator as f64 / (max_new_tokens + 1) as f64).min(1.0);
    }

    fn select_length_retraction<K: ChunkedPrefillKv>(
        &self,
        kv_store: &K,
        context: &WorkerContext,
        partition: u16,
    ) -> Option<RequestId> {
        let mut candidates = Vec::new();
        kv_store.visit_decode_states(partition, |request, _, _| candidates.push(request));
        let store = context.requests.borrow();
        candidates
            .into_iter()
            .enumerate()
            .min_by_key(|(index, request)| {
                let record = &store[*request];
                let input_tokens = record
                    .request
                    .definition
                    .prompt_tokens
                    .checked_add(record.request.definition.session.declared_prefix_tokens())
                    .expect("retraction input length overflow");
                (
                    record.progress.output_tokens_emitted,
                    Reverse(input_tokens),
                    Reverse(*index),
                )
            })
            .map(|(_, request)| request)
    }

    /// vLLM's FCFS preemption: the request that most recently entered the
    /// running set goes first.
    fn select_fcfs_retraction<K: ChunkedPrefillKv>(
        &self,
        kv_store: &K,
        partition: u16,
    ) -> Option<RequestId> {
        let mut victim = None;
        kv_store.visit_decode_states(partition, |request, _, _| {
            let order = self.admission_order[&request];
            if victim.is_none_or(|(best, _)| order > best) {
                victim = Some((order, request));
            }
        });
        victim.map(|(_, request)| request)
    }

    fn requeue_retracted<K: ChunkedPrefillKv>(
        &mut self,
        kv_store: &K,
        context: &WorkerContext,
        partition: u16,
        request: RequestId,
        retraction_policy: DecodeRetractionPolicy,
        now: Time,
    ) {
        let (
            reprocessed_input_tokens,
            remaining_output_tokens,
            session_input,
            conversation_start_time,
        ) = {
            let mut store = context.requests.borrow_mut();
            let record = &mut store[request];
            record.record_retraction();
            context.stamp_stage(record, now, I::STAGES.pending);
            (
                record
                    .request
                    .definition
                    .prompt_tokens
                    .checked_add(record.progress.output_tokens_emitted)
                    .expect("reprocessed input length overflow"),
                record
                    .request
                    .definition
                    .target_output_tokens
                    .saturating_sub(record.progress.output_tokens_emitted),
                record.request.definition.session,
                record
                    .request
                    .definition
                    .session
                    .session_start_or(record.request.core.arrival_time),
            )
        };
        let resident_prefix_tokens =
            kv_store.resident_prefix_tokens(reprocessed_input_tokens, session_input);
        let candidate = self.enqueue_sequence.freeze_retracted(
            request,
            reprocessed_input_tokens,
            remaining_output_tokens,
            session_input,
            conversation_start_time,
            resident_prefix_tokens,
        );
        self.admission_order.remove(&request);
        if let Some(delayer) = self.delayer.as_mut() {
            delayer.on_queued(request);
        }
        let (policy, policy_context) = &mut self.partition_policies[partition as usize];
        match retraction_policy {
            DecodeRetractionPolicy::Length => policy.push(candidate, policy_context),
            DecodeRetractionPolicy::Fcfs => policy.push_front(candidate, policy_context),
        }
    }

    /// Retract decodes until every partition fits its next decode step, each
    /// request advancing up to `step_tokens`. Returns whether it retracted.
    fn prepare_decode<K: ChunkedPrefillKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        now: Time,
        config: BoundedFutureKvAdmissionConfig,
        step_tokens: u32,
    ) -> bool {
        let mut retracted_any = false;
        for partition in 0..kv_store.num_partitions() as u16 {
            while kv_store.has_live_decode(partition)
                && kv_store.prepare_next_decode(partition, config.page_size, step_tokens, now) > 0
            {
                let live_count = kv_store.live_decode_count(partition);
                assert!(
                    live_count > 1,
                    "bounded-future decode cannot fit its last request; abort lifecycle is required"
                );
                let request = match config.retraction_policy {
                    DecodeRetractionPolicy::Length => {
                        self.select_length_retraction(kv_store, context, partition)
                    }
                    DecodeRetractionPolicy::Fcfs => {
                        self.select_fcfs_retraction(kv_store, partition)
                    }
                }
                .expect("decode shortfall requires a retraction candidate");
                kv_store.release(request, partition);
                self.requeue_retracted(
                    kv_store,
                    context,
                    partition,
                    request,
                    config.retraction_policy,
                    now,
                );
                retracted_any = true;
            }
        }
        if retracted_any {
            self.update_ratio_after_retraction(kv_store, context, config);
        } else {
            self.decay_new_token_ratio(config);
        }
        retracted_any
    }

    #[cfg(test)]
    pub(crate) fn current_new_token_ratio(&self) -> f64 {
        self.current_new_token_ratio
    }
}

impl<P, D, I, K> FillPrefillBudget<K> for ChunkedPrefillAdmission<P, D, I>
where
    P: PendingOrderPolicy,
    D: DecodeCompletion<K>,
    I: RequestIngress,
    K: TieredPrefixKv,
{
    type Step = FreshAdmissionStep;

    fn is_overdue(&self, partition: u16, arrival: Time, now: Time) -> bool {
        self.partition_policies[usize::from(partition)]
            .0
            .is_overdue(arrival, now)
    }

    fn splits_by_class(&self, partition: u16) -> bool {
        self.partition_policies[usize::from(partition)]
            .0
            .splits_by_class()
    }

    fn rank_of(
        &self,
        partition: u16,
        request: RequestId,
        remaining: u32,
        now: Time,
    ) -> Option<Rank> {
        self.partition_policies[usize::from(partition)]
            .0
            .rank_of(request, remaining, now)
    }

    fn pads(&self, partition: u16) -> bool {
        self.partition_policies[usize::from(partition)].0.pads()
    }

    fn started_prefills_mut(&mut self, partition: u16) -> &mut Vec<AdmissionCandidate> {
        &mut self.started_prefills[usize::from(partition)]
    }

    /// Every admitted prompt also spends the drafter's slots.
    fn admit_fresh_prompts(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        partition: u16,
        step: &mut FreshAdmissionStep,
        budget: u32,
        now: Time,
        gate: FreshGate,
    ) -> Admitted {
        let mut finished = 0;
        let drafting_slots = self.drafting_slots;
        let partition_index = usize::from(partition);
        let mut remaining_budget = budget;
        let mut passed_over = Vec::new();
        // Diagnostics only (the delayer's per-rank log): reads started, heads
        // passed over, and the check that ends the loop.
        let reading_before = self.reads.reading();
        let mut stop = None;
        // A delayed pass starts no staged read either.
        if kv_store.stages_tier_reads()
            && gate.queues.takes_pending()
            && (self.delayer.is_none() || step.admits)
        {
            let (policy, policy_context) = &mut self.partition_policies[partition_index];
            self.reads.start_staged_reads(
                partition,
                policy,
                policy_context,
                kv_store,
                &mut |_, _| true,
                now,
            );
        }
        let mut admitted_prompts = 0;
        // Set when an overdue head stops on KV that landed reads hold: the
        // landed reads go next (see `FreshReads::peek_landed_if`).
        let mut landed_unblock = false;
        while step.admits && remaining_budget > drafting_slots {
            if gate
                .max_prompts
                .is_some_and(|prompts| admitted_prompts >= prompts)
            {
                stop = Some(FreshStop::MaxPrompts);
                break;
            }
            if self
                .prefill_max_requests
                .is_some_and(|cap| self.fresh_admits[partition_index] >= cap)
            {
                stop = Some(FreshStop::MaxPrompts);
                break;
            }
            let (policy, policy_context) = &mut self.partition_policies[partition_index];
            let Some((source, candidate)) = self.reads.peek_landed_if(
                partition,
                policy,
                policy_context,
                kv_store,
                gate.queues,
                landed_unblock,
            ) else {
                stop = Some(FreshStop::QueueEmpty);
                break;
            };
            match self.reads.at_head(
                partition,
                policy,
                policy_context,
                kv_store,
                source,
                candidate,
                &mut passed_over,
                &mut |_, _| true,
                now,
            ) {
                AtHead::Admit => {}
                AtHead::Moved => continue,
                AtHead::Stop
                    if !gate.queues.takes_pending()
                        && !landed_unblock
                        && self.reads.has_landed(partition) =>
                {
                    landed_unblock = true;
                    continue;
                }
                AtHead::Stop => {
                    stop = Some(FreshStop::ReadBlocked);
                    break;
                }
            }
            if candidate.remaining_output_tokens > 1 && step.future_decode_slots == Some(0) {
                stop = Some(FreshStop::DecodeSlots);
                break;
            }
            let resolved_prefill = kv_store.preview_prefill_context(
                partition,
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            );
            // A landed read goes first, whatever the rank.
            let head_rank = match source {
                FreshSource::Landed => None,
                FreshSource::Queued(_) => policy.head_rank(),
            };
            if !gate.admits(
                source == FreshSource::Queued(Queued::Pending),
                resolved_prefill.remaining_prefill_tokens(),
                head_rank,
            ) {
                stop = Some(FreshStop::OrderGate);
                break;
            }
            // A fresh prompt whose first chunk cannot end on a checkpoint
            // boundary within the budget stops admission (vLLM breaks its
            // waiting loop here rather than skipping ahead).
            let chunk_tokens = self.budget.chunk_tokens(
                resolved_prefill,
                remaining_budget - drafting_slots,
                self.chunk_end_alignment,
                self.max_batch_tokens,
            );
            if chunk_tokens == 0
                || gate.pads_out(
                    finished,
                    chunk_tokens,
                    resolved_prefill.remaining_prefill_tokens(),
                    head_rank,
                )
            {
                stop = Some(FreshStop::ChunkZero);
                break;
            }
            let footprint = self.admission_footprint(kv_store, &candidate, resolved_prefill);
            let fits = self.admission_fits(
                kv_store,
                partition,
                &candidate,
                resolved_prefill,
                &footprint,
                false,
            );
            if !fits {
                stop = Some(FreshStop::KvFit);
                break;
            }
            let (policy, policy_context) = &mut self.partition_policies[partition_index];
            self.reads
                .take(partition, policy, policy_context, source, candidate);
            if let Some(count) = self.fresh_admits.get_mut(partition_index) {
                *count += 1;
            }
            if let Some(delayer) = self.delayer.as_mut() {
                delayer.on_admitted(candidate.request_id, partition, now);
            }
            self.admission_order
                .insert(candidate.request_id, self.next_admission);
            self.next_admission += 1;
            if candidate.remaining_output_tokens > 1 {
                if let Some(slots) = step.future_decode_slots.as_mut() {
                    *slots -= 1;
                }
            }
            kv_store.reserve_chunked_prefill_context(
                candidate.request_id,
                partition,
                resolved_prefill,
                footprint,
                now,
            );
            {
                let mut store = context.requests.borrow_mut();
                store.mark_admitted(candidate.request_id);
                let record = &mut store[candidate.request_id];
                if candidate.retracted {
                    record.begin_reprocessed_prefill(resolved_prefill.resident_prefix_tokens());
                } else {
                    record
                        .record_prefix_cache_hit_tokens(resolved_prefill.resident_prefix_tokens());
                }
                context.stamp_stage(record, now, I::STAGES.prefill);
            }
            assert!(
                self.prefill_episodes
                    .insert(candidate.request_id, candidate.retracted)
                    .is_none(),
                "request entered two simultaneous prefill episodes"
            );
            // Under TP prefill the replica replaces the lane's charge. A
            // prefix hit's all-gather holds the first chunk until it lands; a
            // final first chunk binds the owner now.
            let mut chunk_partition = partition;
            if let Some(tp) = self.tp.as_mut() {
                if let Some(lands) = kv_store.begin_tp_prefill(candidate.request_id, now) {
                    tp.wait_for_pull(candidate.request_id, lands);
                    admitted_prompts += 1;
                    self.started_prefills[partition_index].push(candidate);
                    continue;
                }
                if chunk_tokens >= resolved_prefill.remaining_prefill_tokens() {
                    chunk_partition = Self::bind_tp_owner(
                        tp,
                        kv_store,
                        candidate.request_id,
                        resolved_prefill.post_prefill_context_tokens(),
                        candidate.remaining_output_tokens,
                        now,
                    )
                    .expect("tp_admit_fits found an owner for the footprint");
                }
            }
            kv_store.schedule_prefill_chunk(candidate.request_id, chunk_partition, chunk_tokens);
            if let Some(dsa_cp) = self.dsa_cp.as_mut() {
                dsa_cp.note_scheduled(chunk_partition, candidate);
            }
            remaining_budget -= self
                .budget
                .chunk_charge(resolved_prefill, chunk_tokens)
                .min(remaining_budget - drafting_slots)
                + drafting_slots;
            admitted_prompts += 1;
            if chunk_tokens < resolved_prefill.remaining_prefill_tokens() {
                self.started_prefills[partition_index].push(candidate);
            } else {
                finished += 1;
            }
        }
        if let Some(diag) = self.rank_diag.get_mut(partition_index) {
            // The reads in flight only grow within one pass (landing happens
            // before formation), so the growth is the reads started.
            let started_reads = self.reads.reading().saturating_sub(reading_before);
            diag.fresh_passes += 1;
            diag.fresh_stop = Some(stop.unwrap_or(if step.admits {
                FreshStop::Budget
            } else {
                FreshStop::Gated
            }));
            diag.reads_started += started_reads as u32;
            diag.passed_over += passed_over.len() as u32;
            diag.admitted += admitted_prompts;
        }
        let (policy, policy_context) = &mut self.partition_policies[partition_index];
        FreshReads::return_passed_over(policy, policy_context, passed_over);
        Admitted {
            taken: budget - remaining_budget,
            finished,
            prompts: admitted_prompts,
        }
    }

    fn schedule_started_chunk(
        &mut self,
        kv_store: &mut K,
        partition: u16,
        candidate: AdmissionCandidate,
        budget: u32,
    ) -> (u32, u32) {
        let chunk_tokens = self.started_chunk_tokens(kv_store, &candidate, budget);
        if chunk_tokens == 0 {
            if let Some(diag) = self.rank_diag.get_mut(usize::from(partition)) {
                diag.started_unscheduled += 1;
            }
            return (0, 0);
        }
        let mut chunk_partition = partition;
        if let Some(tp) = self.tp.as_mut() {
            if !tp.pulled(candidate.request_id) {
                // Its prefix hit's all-gather has not landed.
                return (0, 0);
            }
            let now = tp.now();
            let resolved = kv_store.resolved_prefill_context(candidate.request_id);
            if chunk_tokens >= resolved.remaining_prefill_tokens() {
                // The final chunk waits for a rank that fits its decode.
                let Some(owner) = Self::bind_tp_owner(
                    tp,
                    kv_store,
                    candidate.request_id,
                    resolved.post_prefill_context_tokens(),
                    candidate.remaining_output_tokens,
                    now,
                ) else {
                    return (0, 0);
                };
                chunk_partition = owner;
            }
        }
        let charge = self.budget.chunk_charge(
            kv_store.resolved_prefill_context(candidate.request_id),
            chunk_tokens,
        );
        kv_store.schedule_prefill_chunk(candidate.request_id, chunk_partition, chunk_tokens);
        if let Some(dsa_cp) = self.dsa_cp.as_mut() {
            dsa_cp.note_scheduled(chunk_partition, candidate);
        }
        (
            chunk_tokens,
            charge.min(budget.saturating_sub(self.drafting_slots)) + self.drafting_slots,
        )
    }
}

impl<P, D, I> ChunkedPrefillAdmission<P, D, I>
where
    P: PendingOrderPolicy,
    I: RequestIngress,
{
    /// One prefill budget over every partition: started prompts first in
    /// global start order, then fresh prompts one at a time from the partition
    /// whose queue head arrived first, until the budget or every queue stops.
    fn fill_prefill_shared<K: TieredPrefixKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        steps: &mut [FreshAdmissionStep],
        mut budget: u32,
        now: Time,
    ) where
        D: DecodeCompletion<K>,
    {
        let mut started: Vec<(u64, u16, AdmissionCandidate)> = Vec::new();
        for (partition, prompts) in self.started_prefills.iter_mut().enumerate() {
            for candidate in std::mem::take(prompts) {
                let order = self
                    .admission_order
                    .get(&candidate.request_id)
                    .copied()
                    .unwrap_or(u64::MAX);
                started.push((order, partition as u16, candidate));
            }
        }
        started.sort_by_key(|&(order, partition, _)| (order, partition));
        for (_, partition, candidate) in started {
            let remaining = kv_store
                .resolved_prefill_context(candidate.request_id)
                .remaining_prefill_tokens();
            let (chunk_tokens, charged) =
                self.schedule_started_chunk(kv_store, partition, candidate, budget);
            budget -= charged;
            if chunk_tokens < remaining {
                self.started_prefills[usize::from(partition)].push(candidate);
            }
        }
        let mut open: Vec<bool> = steps.iter().map(|step| step.admits).collect();
        while budget > self.drafting_slots {
            let head = {
                let store = context.requests.borrow();
                (0..steps.len())
                    .filter(|&partition| open[partition])
                    .filter_map(|partition| {
                        let (policy, policy_context) = &mut self.partition_policies[partition];
                        self.reads
                            .peek(
                                partition as u16,
                                policy,
                                policy_context,
                                kv_store,
                                QueueAccess::All,
                            )
                            .map(|(_, candidate)| {
                                (
                                    store[candidate.request_id].request.core.arrival_time,
                                    partition,
                                )
                            })
                    })
                    .min()
            };
            let Some((_, partition)) = head else {
                break;
            };
            let admitted = self.admit_fresh_prompts(
                kv_store,
                context,
                partition as u16,
                &mut steps[partition],
                budget,
                now,
                FreshGate::ANY.at_most(1),
            );
            if admitted.taken == 0 && admitted.prompts == 0 {
                open[partition] = false;
            } else {
                budget -= admitted.taken;
            }
        }
    }
}

impl<P, D, I, K> IterAdmission<K> for ChunkedPrefillAdmission<P, D, I>
where
    P: PendingOrderPolicy,
    D: DecodeCompletion<K>,
    I: RequestIngress,
    K: TieredPrefixKv + HandoffKv,
{
    type Msg = I::Msg;
    type Event = I::Event;

    fn accept_message(&mut self, kv_store: &mut K, msg: Self::Msg, context: &WorkerContext) {
        debug_assert_eq!(self.partition_policies.len(), kv_store.num_partitions());
        let request = match I::route(msg) {
            Inbound::Request(request) => request,
            Inbound::Handoff(handoff) => {
                // Placed now, as a fresh request would be: the rank whose
                // GPUs receive the pull.
                let session_input = context.requests.borrow()[I::handoff_request(&handoff)]
                    .request
                    .definition
                    .session;
                let partition = self.choose_partition(kv_store, session_input);
                self.ingress
                    .queue_handoff(partition as u16, handoff, context);
                return;
            }
            Inbound::WritebackLanded(request, at) => {
                self.ingress.writeback_landed(kv_store, request, at);
                return;
            }
            Inbound::ReleaseKv(request, at) => {
                self.ingress.release_handoff(kv_store, request, at);
                return;
            }
            Inbound::Writeback(writeback) => {
                self.ingress.accept_writeback(writeback);
                return;
            }
        };
        let (
            arrival_time,
            fresh_prompt_tokens,
            remaining_output_tokens,
            session_input,
            conversation_start_time,
        ) = {
            let mut store = context.requests.borrow_mut();
            let record = &mut store[request];
            let arrival_time = record.request.core.arrival_time;
            context.stamp_stage(record, arrival_time, I::STAGES.pending);
            if let Some(external_decode) = &mut self.external_decode {
                external_decode.accept(request, &mut record.request.definition);
            }
            (
                arrival_time,
                record.request.definition.prompt_tokens,
                I::reserved_output_tokens(record.request.definition.target_output_tokens),
                record.request.definition.session,
                record
                    .request
                    .definition
                    .session
                    .session_start_or(arrival_time),
            )
        };
        // Placement is frozen when the request enters the worker.
        let partition = self.choose_partition(kv_store, session_input);
        let candidate = self.enqueue_sequence.freeze(
            request,
            fresh_prompt_tokens,
            remaining_output_tokens,
            session_input,
            conversation_start_time,
            kv_store.reusable_prefix_tokens(partition as u16, fresh_prompt_tokens, session_input),
        );
        let (policy, policy_context) = &mut self.partition_policies[partition];
        debug_assert!(!policy.contains(request));
        policy.push_arrived(candidate, arrival_time, policy_context);
        if let Some(delayer) = self.delayer.as_mut() {
            delayer.on_queued(request);
        }
    }

    fn form_batch(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        batch_plan: &mut IterBatchPlan,
        events: &mut Vec<Self::Event>,
        now: Time,
    ) -> bool {
        if self
            .delayer
            .as_ref()
            .and_then(PrefillDelayer::idle_until)
            .is_some_and(|until| now < until)
        {
            // The last pass was delayed and ran nothing; the next one is not due.
            return false;
        }
        self.reads.land(kv_store, now);
        if let Some(tp) = self.tp.as_mut() {
            tp.start_pass(now);
            kv_store.land_tp_copies(now);
        }
        self.advance_handoffs(kv_store, context, events, now);
        let num_partitions = kv_store.num_partitions();
        debug_assert_eq!(self.partition_policies.len(), num_partitions);
        // A hit computes only its new tokens: its context is in HBM or the
        // rank's tiers.
        for (partition, (policy, _)) in self.partition_policies.iter_mut().enumerate() {
            let partition = partition as u16;
            policy.promote(now, |candidate| {
                kv_store.reusable_prefix_tokens(
                    partition,
                    candidate.fresh_prompt_tokens,
                    candidate.session_input,
                )
            });
            if let Some(horizon) = policy.at_risk_horizon() {
                let at_risk = horizon > 0
                    && FreshReads::held_context_at_risk(partition, policy, kv_store, horizon);
                policy.set_hits_first(at_risk);
            }
        }
        self.started_prefills.resize_with(num_partitions, Vec::new);
        batch_plan.reset_decode_participation(num_partitions, true);
        if let Some(dsa_cp) = self.dsa_cp.as_mut() {
            dsa_cp.begin_formation(batch_plan);
        }
        let has_live_decode = |kv_store: &K| {
            (0..num_partitions as u16).any(|partition| kv_store.has_live_decode(partition))
        };
        let mixes_prefill_with_decode = self.batch_policy.mixes();
        let bounded_config = self.bounded_config();
        let query_width = self.decode_completion.query_tokens_per_request();
        // A mixed engine (vLLM) schedules its running decodes first, each
        // claiming KV for its next step, and admits no waiting request in a step
        // that had to preempt. A separate-prefill engine (SGLang) checks decode
        // headroom only on the decode-only steps it runs, below.
        let retracted_before_admission = match bounded_config {
            Some(config) if mixes_prefill_with_decode && has_live_decode(kv_store) => {
                self.prepare_decode(kv_store, context, now, config, query_width)
            }
            _ => false,
        };
        let had_decode = has_live_decode(kv_store);
        // Every scheduled request, decode or prefill chunk, also spends the
        // drafter's slots.
        let decode_budget = query_width + self.drafting_slots;
        // One short prompt can create a whole verify window next iteration.
        // Reserve those future query slots before admitting its prefill; an
        // unfinished started prompt keeps its reservation across iterations.
        let future_decode_slots = (query_width > 1).then(|| {
            (0..num_partitions)
                .map(|partition| {
                    let started = self.started_prefills[partition]
                        .iter()
                        .filter(|candidate| candidate.remaining_output_tokens > 1)
                        .count() as u32;
                    (self.max_batch_tokens / decode_budget)
                        .saturating_sub(kv_store.live_decode_count(partition as u16))
                        .saturating_sub(started)
                })
                .collect::<Vec<_>>()
        });
        let mut remaining_budgets: Vec<u32> = (0..num_partitions as u16)
            .map(|partition| {
                if mixes_prefill_with_decode {
                    // Decode spends the shared cap in query rows, not requests:
                    // a speculating engine submits a whole verify window per
                    // resident request, so a mixed iteration must leave room
                    // for all of it.
                    self.max_batch_tokens.saturating_sub(
                        kv_store
                            .live_decode_count(partition)
                            .saturating_mul(decode_budget),
                    )
                } else {
                    self.max_batch_tokens
                }
            })
            .collect();

        if self.budget.varies() {
            // Each partition follows its own late tier, or any partition's.
            let any_late = self.budget.late.is_some_and(|rule| rule.any_rank)
                && self
                    .partition_policies
                    .iter()
                    .any(|(policy, _)| policy.has_late());
            let shared_backlog =
                (self.budget.load_shared && self.budget.reads_round()).then(|| {
                    (0..num_partitions)
                        .map(|partition| self.partition_backlog_tokens(kv_store, partition))
                        .sum::<u64>()
                        / num_partitions.max(1) as u64
                });
            for (partition, budget) in remaining_budgets.iter_mut().enumerate() {
                let backlog = match shared_backlog {
                    Some(backlog) => backlog,
                    None if self.budget.reads_round() => {
                        self.partition_backlog_tokens(kv_store, partition)
                    }
                    None => 0,
                };
                let late = any_late || self.partition_policies[partition].0.has_late();
                let rule = self
                    .budget
                    .rule_budget(backlog, 1, late, self.max_batch_tokens);
                if let Some(tally) = self.tally.as_mut() {
                    tally.record(now, rule >= self.max_batch_tokens);
                }
                *budget = (*budget).min(rule);
            }
        }
        // The prefill delayer's verdict for every rank, negotiated before any
        // rank admits.
        self.fresh_admits.clear();
        self.fresh_admits.resize(num_partitions, 0);
        self.rank_diag.clear();
        if self.delayer.as_ref().is_some_and(PrefillDelayer::logs) {
            self.rank_diag = (0..num_partitions)
                .map(|partition| RankDiag {
                    started: self.started_prefills[partition].len() as u32,
                    budget: remaining_budgets[partition],
                    ..RankDiag::default()
                })
                .collect();
        }
        // A starvation bound that tripped makes this pass decode-only:
        // neither started chunks nor fresh prompts run.
        let prefill_held = self.phase_switch.bounds_starvation()
            && has_live_decode(kv_store)
            && self.starvation.due(&self.phase_switch, now);
        let delayer_allows = if prefill_held {
            false
        } else if self.delayer.is_some() {
            let facts = self.delayer_facts(
                kv_store,
                &remaining_budgets,
                !retracted_before_admission,
                future_decode_slots.as_deref(),
            );
            self.delayer.as_mut().unwrap().negotiate(facts, now)
        } else {
            true
        };
        // Started prompts keep partition-local priority, in start order, until
        // their prompt is complete unless the started order is shortest-remaining,
        // matching one EngineCore scheduler queue per DP partition.
        let mut steps: Vec<FreshAdmissionStep> = (0..num_partitions)
            .map(|partition| FreshAdmissionStep {
                admits: !retracted_before_admission && delayer_allows,
                future_decode_slots: future_decode_slots.as_ref().map(|slots| slots[partition]),
            })
            .collect();
        if prefill_held {
        } else if let Some(shared) = self.phase_switch.shared_prefill_tokens {
            self.fill_prefill_shared(kv_store, context, &mut steps, shared, now);
        } else {
            for (partition, (budget, step)) in
                remaining_budgets.into_iter().zip(&mut steps).enumerate()
            {
                self.fill_prefill(
                    self.started_order,
                    kv_store,
                    context,
                    partition as u16,
                    step,
                    budget,
                    now,
                );
            }
        }

        if let Some(dsa_cp) = self.dsa_cp.as_mut() {
            dsa_cp.place(kv_store, batch_plan, &mut self.started_prefills, now);
        }

        let mut had_prefill = false;
        for partition in 0..num_partitions as u16 {
            let partition_has_prefill = kv_store.has_prefill_admit(partition);
            had_prefill |= partition_has_prefill;
            if !mixes_prefill_with_decode && partition_has_prefill {
                batch_plan.set_partition_runs_decode(partition, false);
            }
        }
        if had_prefill && self.batch_policy == BatchPolicy::SeparatePrefillGlobal {
            // One phase per iteration: no partition decodes beside a prefill.
            for partition in 0..num_partitions as u16 {
                batch_plan.set_partition_runs_decode(partition, false);
            }
        }
        let decode_starved = (0..num_partitions as u16).any(|partition| {
            kv_store.has_live_decode(partition) && !batch_plan.partition_runs_decode(partition)
        });

        let had_decode = match bounded_config {
            Some(config) if !mixes_prefill_with_decode && !had_prefill && had_decode => {
                self.prepare_decode(kv_store, context, now, config, query_width);
                has_live_decode(kv_store)
            }
            _ => had_decode,
        };

        let has_batch = had_decode || had_prefill;
        if !has_batch
            && self
                .partition_policies
                .iter()
                .all(|(policy, _)| policy.len() == 0)
            && self.started_prefills.iter().all(Vec::is_empty)
        {
            // SGLang resets its tracker only after running, chunked, and
            // waiting queues are all empty (`Scheduler::on_idle`). A blocked
            // waiting request is therefore deliberately not a reset boundary.
            if let Some(config) = bounded_config {
                self.current_new_token_ratio = config.initial_new_token_ratio;
            }
        }
        let has_batch = if self.back.is_some() {
            let flushes = self.plan_back_pass(kv_store, batch_plan, has_batch);
            let runs = has_batch || flushes;
            if runs {
                self.back.as_mut().unwrap().step += 1;
            }
            runs
        } else {
            has_batch
        };
        if has_batch && self.phase_switch.bounds_starvation() {
            self.starvation.record(decode_starved, now);
        }
        if let Some(tp) = self.tp.as_mut().filter(|_| !has_batch) {
            tp.idle_until_landing(kv_store.next_tp_landing());
        }
        if self.delayer.is_some() && !prefill_held {
            let outcomes: Vec<RankOutcome> = (0..num_partitions as u16)
                .map(|partition| {
                    let mut prefill_requests = 0;
                    let mut prefill_tokens = 0;
                    let mut diag = RankDiag::default();
                    if let Some(logged) = self.rank_diag.get(usize::from(partition)) {
                        kv_store.visit_prefill_admits(partition, |request| {
                            prefill_requests += 1;
                            prefill_tokens +=
                                kv_store.resolved_prefill_context(request).active_chunk().1;
                        });
                        diag = RankDiag {
                            reading: self
                                .reads
                                .candidates(partition)
                                .count()
                                .saturating_sub(self.reads.landed_len(partition))
                                as u32,
                            ..*logged
                        };
                    } else {
                        kv_store.visit_prefill_admits(partition, |_| prefill_requests += 1);
                    }
                    RankOutcome {
                        prefill_requests,
                        prefill_tokens,
                        diag,
                    }
                })
                .collect();
            let iteration = self.formed_iterations + u64::from(has_batch);
            self.delayer
                .as_mut()
                .unwrap()
                .finish_pass(&outcomes, has_batch, iteration, now);
        }
        self.formed_iterations += u64::from(has_batch);
        if has_batch && query_width > 1 {
            let decode_completion = &self.decode_completion;
            let mut store = context.requests.borrow_mut();
            for partition in 0..kv_store.num_partitions() as u16 {
                kv_store.visit_prefill_admits(partition, |request| {
                    let observation = store[request]
                        .telemetry
                        .speculative
                        .get_or_insert_with(Default::default);
                    observation.query_width = query_width;
                    observation.pending_prefill =
                        Some(kv_store.resolved_prefill_context(request).active_chunk());
                });
                if batch_plan.partition_runs_decode(partition) {
                    kv_store.visit_decode_members(partition, |request, resident| {
                        let observation = store[request]
                            .telemetry
                            .speculative
                            .get_or_insert_with(Default::default);
                        observation.query_width = query_width;
                        observation.pending_decode =
                            Some((resident, decode_completion.query_tokens_at(resident)));
                    });
                }
            }
        }
        has_batch
    }

    fn complete_iteration(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        batch_plan: &IterBatchPlan,
        events: &mut Vec<Self::Event>,
        now: Time,
    ) {
        for partition in 0..kv_store.num_partitions() as u16 {
            let mut completed = Vec::new();
            let mut handed_off = Vec::new();
            if batch_plan.partition_runs_decode(partition) {
                self.decode_completion.complete_decodes(
                    kv_store,
                    partition,
                    context,
                    &mut completed,
                    I::STAGES.done,
                    now,
                );
            }

            if let Some(back) = self.back.as_mut() {
                let ready: Vec<(RequestId, bool)> = back
                    .waiting
                    .iter()
                    .filter(|(request, &(p, _))| p == partition && back.flushing.contains(request))
                    .map(|(&request, &(_, reprocessed))| (request, reprocessed))
                    .collect();
                for (request, reprocessed) in ready {
                    back.waiting.remove(&request);
                    Self::finish_prefill(
                        kv_store,
                        context,
                        &mut self.ingress,
                        request,
                        partition,
                        reprocessed,
                        &mut completed,
                        &mut handed_off,
                        self.tp.as_ref(),
                        now,
                    );
                }
            }
            let mut prefills = Vec::new();
            kv_store.visit_prefill_admits(partition, |request| prefills.push(request));
            for request in prefills {
                let reprocessed = *self
                    .prefill_episodes
                    .get(&request)
                    .expect("scheduled prefill requires episode metadata");
                let chunk_tokens = kv_store.resolved_prefill_context(request).active_chunk().1;
                kv_store.complete_prefill_chunk(request);
                let finished = kv_store
                    .resolved_prefill_context(request)
                    .remaining_prefill_tokens()
                    == 0;
                if let Some(dsa_cp) = self.dsa_cp.as_mut() {
                    let ran_context_parallel = batch_plan
                        .dsa_cp
                        .iter()
                        .any(|planned| planned.request == request);
                    dsa_cp.complete_chunk(kv_store, request, ran_context_parallel, finished);
                }
                {
                    let mut store = context.requests.borrow_mut();
                    let record = &mut store[request];
                    if reprocessed {
                        record.record_reprocessed_prefill_tokens(chunk_tokens);
                    } else {
                        record.progress.prefill_tokens_processed = record
                            .progress
                            .prefill_tokens_processed
                            .checked_add(chunk_tokens)
                            .expect("prefill progress overflows u32");
                    }
                    let query_width = self.decode_completion.query_tokens_per_request();
                    if query_width > 1 {
                        let observation = record
                            .telemetry
                            .speculative
                            .get_or_insert_with(Default::default);
                        observation.query_width = query_width;
                        observation.prefill_chunks += 1;
                        observation.pending_prefill = None;
                    }
                }
                if finished {
                    self.prefill_episodes.remove(&request);
                    match self.back.as_mut() {
                        Some(back) if !back.flushing.contains(&request) => {
                            back.waiting.insert(request, (partition, reprocessed));
                        }
                        _ => Self::finish_prefill(
                            kv_store,
                            context,
                            &mut self.ingress,
                            request,
                            partition,
                            reprocessed,
                            &mut completed,
                            &mut handed_off,
                            self.tp.as_ref(),
                            now,
                        ),
                    }
                }
            }
            kv_store.clear_prefill_admits(partition);

            for request in handed_off {
                self.admission_order.remove(&request);
            }
            self.ingress.emit_handed_off(context.id, events);
            for request in completed {
                self.admission_order.remove(&request);
                match &mut self.external_decode {
                    Some(external_decode) => {
                        external_decode.release(kv_store, request, partition, now);
                    }
                    None => self
                        .ingress
                        .release_completed(kv_store, context, request, partition, events, now),
                }
                events.push(I::request_complete(context.id, request));
            }
            kv_store.sample_submit(partition, now);
            if let Some(external_decode) = &mut self.external_decode {
                external_decode.hand_back(kv_store, partition, now);
            }
        }
    }

    fn queued_requests(&self) -> u32 {
        self.partition_policies
            .iter()
            .map(|(policy, _)| policy.len() as u32)
            .sum::<u32>()
            + self.reads.len() as u32
            + self.ingress.queued_handoffs()
    }

    fn reading_requests(&self) -> u32 {
        self.reads.reading() as u32
    }

    fn next_read_landing(&self, kv_store: &K) -> Option<Time> {
        let gather = kv_store.next_tp_landing();
        let landing = match (kv_store.next_tier_landing(), gather) {
            (Some(read), Some(gather)) => Some(read.min(gather)),
            (read, gather) => read.or(gather),
        };
        match (landing, self.ingress.next_landing(kv_store)) {
            (Some(landing), Some(writeback)) => Some(landing.min(writeback)),
            (landing, writeback) => landing.or(writeback),
        }
    }

    fn next_pass_not_before(&self) -> Option<Time> {
        let delayer = self.delayer.as_ref().and_then(PrefillDelayer::idle_until);
        let gathers = self.tp.as_ref().and_then(TpPrefill::idle_until);
        match (delayer, gathers) {
            (Some(delayer), Some(gathers)) => Some(delayer.min(gathers)),
            (delayer, gathers) => delayer.or(gathers),
        }
    }

    fn cancel_pending(&mut self, request: RequestId) -> bool {
        if self.ingress.cancel_handoff(request) {
            return true;
        }
        if let Some(delayer) = self.delayer.as_mut() {
            delayer.on_cancelled(request);
        }
        if let Some(tp) = self.tp.as_mut() {
            tp.cancel(request);
        }
        if let Some(dsa_cp) = self.dsa_cp.as_mut() {
            dsa_cp.forget(request);
        }
        for (policy, _) in &mut self.partition_policies {
            if policy.remove(request).is_some() {
                return true;
            }
        }
        for started_prefills in &mut self.started_prefills {
            let started_count = started_prefills.len();
            started_prefills.retain(|candidate| candidate.request_id != request);
            if started_prefills.len() != started_count {
                self.prefill_episodes.remove(&request);
            }
        }
        false
    }
}

/// The next chunk of `resolved_prefill` that `budget` tokens can carry, ending
/// on a checkpoint boundary when `chunk_end_alignment` is set. `0` means the
/// request cannot run this iteration.
pub(super) fn next_chunk_tokens(
    resolved_prefill: ResolvedPrefillContext,
    budget: u32,
    chunk_end_alignment: Option<ChunkEndAlignment>,
    max_chunk_tokens: u32,
) -> u32 {
    let remaining = resolved_prefill.remaining_prefill_tokens();
    let chunk_tokens = remaining.min(budget);
    match chunk_end_alignment {
        None => chunk_tokens,
        Some(alignment) => {
            let start = resolved_prefill.active_chunk().0;
            checkpoint_aligned_chunk_tokens(
                start,
                start + remaining,
                chunk_tokens,
                alignment,
                max_chunk_tokens,
            )
        }
    }
}

/// vLLM's `Scheduler._mamba_block_aligned_split` for a prompt whose next
/// unprocessed context position is `start` and whose prefill ends at
/// `prefill_end`: clip a `chunk_tokens`-long chunk so the recurrent state it
/// leaves behind sits on a `quantum` boundary and can be checkpointed.
///
/// - A non-final chunk ends on the last boundary it reaches. When `quantum`
///   exceeds the chunk cap no boundary may fit, so the chunk runs sub-block
///   instead and re-aligns at the next boundary.
/// - A chunk starting mid-block stops at the next boundary.
/// - No chunk runs past the prompt's last checkpoint, so its state is cached
///   before the unaligned tail. That checkpoint is the last whole block, or the
///   one before it under `last_checkpoint_one_block_early`.
///
/// The fork's partial-tail hash stop, shared-prefix junction stop, and in-chunk
/// prefill checkpoints are not modeled.
fn checkpoint_aligned_chunk_tokens(
    start: u32,
    prefill_end: u32,
    chunk_tokens: u32,
    alignment: ChunkEndAlignment,
    max_chunk_tokens: u32,
) -> u32 {
    let quantum = alignment.quantum;
    if chunk_tokens == 0 || start >= prefill_end {
        return chunk_tokens;
    }
    let mut end = start + chunk_tokens;
    if end < prefill_end {
        let aligned_end = end / quantum * quantum;
        if aligned_end > start || quantum <= max_chunk_tokens {
            end = aligned_end;
        }
    }
    let next_boundary = (start / quantum + 1) * quantum;
    let last_boundary = (prefill_end / quantum * quantum).saturating_sub(
        if alignment.last_checkpoint_one_block_early {
            quantum
        } else {
            0
        },
    );
    let stops = [
        (start % quantum != 0).then_some(next_boundary),
        Some(last_boundary),
    ];
    let end = stops
        .into_iter()
        .flatten()
        .filter(|&stop| start < stop && stop < end)
        .min()
        .unwrap_or(end);
    end.saturating_sub(start)
}

#[cfg(test)]
mod tests {
    use super::{checkpoint_aligned_chunk_tokens, ChunkEndAlignment};

    const BLOCK: u32 = 2_176;
    /// GLM-5.3-Flash: a 2176-token engine block, no pruning drafter.
    const ALIGNED: ChunkEndAlignment = ChunkEndAlignment::on_blocks(BLOCK);

    #[test]
    fn a_non_final_chunk_ends_on_the_last_checkpoint_boundary_it_reaches() {
        // GLM-5.3-Flash at an 8192-token cap: 3 x 2176, as the trace shows.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 40_000, 8_192, ALIGNED, 8_192),
            6_528
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(6_528, 40_000, 8_192, ALIGNED, 8_192),
            6_528
        );
        // Budget shared with decode still floors to a boundary.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 40_000, 3_837, ALIGNED, 8_192),
            2_176
        );
    }

    #[test]
    fn a_budget_below_one_block_cannot_start_an_aligned_chunk() {
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 40_000, 1_664, ALIGNED, 8_192),
            0
        );
    }

    #[test]
    fn no_chunk_runs_past_the_prompt_last_boundary() {
        // The last 4532 tokens cross 43520 = 20 x 2176; the tail runs separately.
        let prefill_end = 43_700;
        assert_eq!(
            checkpoint_aligned_chunk_tokens(39_168, prefill_end, 4_532, ALIGNED, 8_192),
            4_352
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(43_520, prefill_end, 180, ALIGNED, 8_192),
            180
        );
    }

    #[test]
    fn a_final_chunk_that_crosses_no_boundary_is_not_clipped() {
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 1_801, 1_801, ALIGNED, 8_192),
            1_801
        );
    }

    #[test]
    fn a_block_wider_than_the_cap_runs_sub_block_then_realigns() {
        // GLM-5.3-Flash at a 2048-token cap: 0 -> 2034 -> 2176, as the trace shows.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 5_000, 2_034, ALIGNED, 2_048),
            2_034
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(2_034, 5_000, 2_048, ALIGNED, 2_048),
            142
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(2_176, 5_000, 2_048, ALIGNED, 2_048),
            2_048
        );
    }

    /// Qwen3.8-Flash-Next with MTP: a 3200-token engine block, and the drafter's
    /// prefix lookup prunes the last matching block.
    const MTP_BLOCK: ChunkEndAlignment = ChunkEndAlignment {
        quantum: 3_200,
        last_checkpoint_one_block_early: true,
    };

    #[test]
    fn a_pruning_drafter_moves_the_last_checkpoint_one_block_earlier() {
        // An 8128-token prompt under an 8192 cap runs 3200 + 4928, as the
        // capture shows; without the pruning drafter it would stop at 6400.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 8_128, 8_128, MTP_BLOCK, 8_192),
            3_200
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(3_200, 8_128, 4_928, MTP_BLOCK, 8_192),
            4_928
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(
                0,
                8_128,
                8_128,
                ChunkEndAlignment::on_blocks(3_200),
                8_192
            ),
            6_400
        );
        // A whole-block prompt also stops one block short: 6400 runs 3200 + 3200.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 6_400, 6_400, MTP_BLOCK, 8_192),
            3_200
        );
    }

    #[test]
    fn a_prompt_under_two_blocks_has_no_checkpoint_to_stop_at() {
        // 4096 tokens: the last checkpoint would be 0, so the prompt runs whole.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 4_096, 4_096, MTP_BLOCK, 4_096),
            4_096
        );
    }

    #[test]
    fn non_final_chunks_still_end_on_blocks_with_a_pruning_drafter() {
        // 24576 tokens at an 8192 cap: 9600 -> 16000 -> 19200 (the last
        // checkpoint, 24576 floored to 22400 minus one block) -> 24576.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(3_200, 24_576, 8_176, MTP_BLOCK, 8_192),
            6_400
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(16_000, 24_576, 8_176, MTP_BLOCK, 8_192),
            3_200
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(19_200, 24_576, 5_376, MTP_BLOCK, 8_192),
            5_376
        );
        // A 2048 cap below the block runs sub-block, then realigns: 2048, 1152.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 16_384, 2_048, MTP_BLOCK, 2_048),
            2_048
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(2_048, 16_384, 2_048, MTP_BLOCK, 2_048),
            1_152
        );
    }
}
