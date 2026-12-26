//! Chunked prefill and decode lifecycle for a pipeline-parallel head stage.
//!
//! This follows vLLM V1 under pipeline parallelism. The scheduler advances a
//! request's computed-token count when it schedules a chunk, not when the
//! chunk's outputs return, so the next microbatch can carry the same prompt's
//! following chunk while the previous one is still on a later stage. A token is
//! emitted only when the microbatch holding it leaves the last stage.
//!
//! Decode needs that token as its next input, so a running request has at most
//! one step in flight: vLLM finds no new tokens to schedule for it until the
//! output returns (`num_new_tokens == 0`), or with async scheduling holds it
//! `pp_size` steps (`next_decode_eligible_step`). A microbatch therefore takes
//! the ready decodes, one query row each, then started prompts, then fresh
//! prompts, under one token budget. By default scheduling is greedy, as in
//! vLLM: nothing balances decodes across the in-flight microbatches, so
//! requests that become ready together stay in one microbatch and the other
//! stages idle. `with_balanced_decodes(depth)` caps each microbatch at
//! `ceil(resident decodes / depth)` decodes instead, so the running requests
//! split across the `depth` microbatches the pipeline holds and each returns
//! to the next round on its own.
//!
//! Prefill takes as much pending work as the budget allows by default (vLLM).
//! `with_microbatch_budget` can size it instead (`microbatch_budget.rs`): an
//! even split over the pipeline depth, a budget that follows the backlog, and a
//! per-request cap. Their round is the prefill the pipeline holds: started
//! prompts' unscheduled tokens, queued prompts' tokens (before any prefix hit,
//! whether or not KV admits them yet), and the prefill tokens of microbatches
//! formed and not yet exited. Counting the in-flight tokens keeps an even size
//! steady through a round: one `P`-token prompt into an empty pipeline runs as
//! `depth` slices of `P / depth`, not a shrinking `P/depth, 3P/depth^2, ...`
//! series.
//!
//! The pending policy owns fresh requests, behind a force-schedule `Deadline`
//! that is a pass-through unless a bound is set. Under hits-first-when-at-risk
//! the lifecycle turns the deadline's cost-class split on at each formation
//! while serving the overdue misses oldest first would evict a queued
//! request's held tier context ([`TieredPrefixKv::tier_sessions_at_risk`]). A prompt that has started and
//! still has unscheduled prefill tokens stays in `started_prefills`, in start
//! order, and keeps priority over fresh prompts unless the started order is
//! shortest-remaining (`started_order.rs`). A request whose last chunk is in flight
//! is in neither list; its ticket is in the shell's in-flight queue. It joins KV's
//! decode membership when that chunk exits, and a decode step's request is in
//! `in_flight_decodes` until its microbatch exits.
//!
//! With host tiers behind HBM (`TieredPrefixKv`), a fresh request whose
//! context a tier holds beyond HBM is read back before admission, as under
//! vLLM's KV connector, or through loading areas under staged loading; the
//! reading -> landed lifecycle is shared with the whole-iteration chunked
//! prefill (`fresh_reads.rs`).
//!
//! KV reserves the full request footprint once at admission and releases it at
//! completion. A hybrid recurrent model with prefix caching ends every non-final
//! chunk on a state-checkpoint boundary (vLLM's `_mamba_block_aligned_split`,
//! which does not change under PP), via the same rule as unified chunked
//! prefill.
//!
//! A stage that spans several attention-DP ranks keeps one KV partition per
//! rank, as the whole-iteration chunked prefill does for DP attention: a
//! request is placed on one rank when it arrives (a retained prefix or a sticky
//! session first, then the `LoadBalance` policy) and its KV stays there. Each
//! rank has its own queue, started prompts and decodes, and its own
//! `max_batch_tokens` budget and microbatch-budget rule in every microbatch, so
//! a microbatch carries one group per rank and the stage's ranks run them side
//! by side. Balanced retention and back-pass batching are one-partition only.
//!
//! As the prefill side of a PD deployment (`with_pd_handoff`) a request runs
//! to its first token and is handed off: the pipeline holds its context on the
//! request's partition until the decode side's pull lands, then retains or
//! drops it (`pd_handoff.rs`). Its stages are logged in the PD vocabulary.
//! With a write-back (`with_pd_writeback`) the decode returns each finished
//! session round's whole context, which lands on the partition that held it
//! as the session's retained prefix.
//!
//! Under balanced retention (`with_balanced_retention`, not vLLM) a retained
//! context lies once over the stages, and a hit first pulls each stage's
//! copies back with the copy engine (`worker::kv::BalancedRetention`). The
//! request is admitted as any other, its KV reserved and its prefix taken from
//! the cache, but its first chunk waits in `copying` until the pull lands.
//! Pulls run one after another on the pipeline's copy queue and overlap the
//! stages' compute; a landed request joins the started prompts.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::worker::shared::back_stash::{BackEntry, BackStash};

use crate::common::{PdStage, RequestId, SessionInput, Time};
use crate::worker::config::{PdRelease, WritebackPayload};
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::{
    BalancedRetention, ChunkedPrefillKv, HandoffKv, SessionMigrationKv, StageHandoffBytes,
};
use crate::worker::shared::advance_scope::AdvanceScope;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{DecodeWriteback, IterBatchPlan};

use super::chunked_prefill_admission::ChunkEndAlignment;
use super::external_decode::ExternalDecode;
use super::fresh_reads::{AtHead, FreshQueue, FreshReads, FreshSource, PolicyQueue};
use super::late_binding::{most_reusable_prefix_tokens, LateBinding};
use super::microbatch_budget::{BudgetTally, MicrobatchBudget, PrefillSplit};
use super::pd_handoff::{EarlyHandoffNote, LandedWriteback, PdHandoff, PrefillHandoff};
use super::placement::{affine_partition, PartitionLoad};
use super::policy::{ForceSchedule, Queued};
use super::prefill_rank::{PrefillRank, Rank};
use super::read_wait::ReadWait;
use super::request_ingress::{HandoffIngress, LifecycleStages, LocalIngress, RequestIngress};
use super::started_order::{Admitted, FillPrefillBudget, FreshGate, StartedOrder, WorkAhead};
use super::{
    AdmissionCandidate, Deadline, EnqueueSequence, LoadBalance, MicrobatchAdmission,
    PendingOrderPolicy,
};

/// The partition of a one-partition head (balanced retention, back batching).
const PARTITION: u16 = 0;

pub struct PipelinedChunkedPrefillAdmission<P: PendingOrderPolicy> {
    /// Per attention partition (rank): its queue of fresh requests.
    partition_policies: Vec<(Deadline<P>, P::Context)>,
    /// Where a new request goes when no retained prefix or session pins it.
    balance: LoadBalance,
    /// The partition each session last ran on, when sessions are sticky.
    session_partitions: Option<HashMap<u32, usize>>,
    /// Late binding (not vLLM, `late_binding.rs`): one shared queue instead
    /// of a queue per rank, whose requests each formation offers to the
    /// ranks; the per-rank queues stay empty.
    late: Option<LateBinding<P>>,
    /// Under late binding: cut every rank's prefill in a microbatch to the
    /// least work any rank with work has, floored at the even split's minimum
    /// (not vLLM).
    even_rank_split: bool,
    enqueue_sequence: EnqueueSequence,
    max_batch_tokens: u32,
    /// How much prefill each microbatch takes.
    budget: MicrobatchBudget,
    /// Microbatches the pipeline holds, which an even split divides the round by.
    depth: u16,
    /// Per-minute share of full-cap budgets, kept when the budget varies.
    tally: Option<BudgetTally>,
    /// Order of started prompts against queued ones.
    started_order: StartedOrder,
    /// Where chunks may end, when the engine can only checkpoint recurrent
    /// state on block boundaries.
    chunk_end_alignment: Option<ChunkEndAlignment>,
    /// Per partition: prompts that have started and still have prefill tokens
    /// to schedule, in start order.
    started_prefills: Vec<Vec<AdmissionCandidate>>,
    /// Running requests whose decode step is in a microbatch still in flight.
    in_flight_decodes: HashSet<RequestId>,
    /// Per partition: the decodes the microbatch being formed carries, until
    /// it is committed.
    scheduled_decodes: Vec<Vec<RequestId>>,
    /// Pipeline depth when decodes are balanced across microbatches; `None`
    /// schedules every ready decode (vLLM).
    balanced_depth: Option<u16>,
    /// Per partition: prefill tokens of the committed microbatches that have
    /// not exited.
    in_flight_prefill_tokens: Vec<u64>,
    /// Fresh requests out of their queue for a host-tier read.
    reads: FreshReads,
    /// The decode runs elsewhere: a request completes at its first token.
    external_decode: Option<ExternalDecode>,
    /// The prefill side of a PD deployment: a request is handed off at its
    /// first token and its context held until the decode side's pull lands.
    pd_handoff: Option<PdHandoff>,
    /// The stage codes stamped: the unified vocabulary, or PD's as a PD
    /// prefill.
    stages: LifecycleStages,
    /// Back-pass batching (see [`crate::worker::shared::back_stash`]): a
    /// microbatch's tails enter the stash when it exits, and a later
    /// microbatch's back pass carries them; the request's first token is
    /// emitted when that microbatch exits.
    back: Option<PipelineBack>,
    /// Balanced retention: hits whose copy-engine pull has not landed.
    copies: Option<PrefixCopies>,
}

/// Hits waiting on their pull, and the pipeline's copy queue.
struct PrefixCopies {
    balanced: BalancedRetention,
    /// When the copy queue is free again.
    free_at: Time,
    /// Admitted hits in landing order (the queue is FIFO), with when they land.
    copying: VecDeque<(Time, AdmissionCandidate)>,
    tally: CopyTally,
}

/// Per-minute log of the pulls ("prefix copy tally"): count, bytes, and how
/// long each request waited from admission to the landing.
#[derive(Default)]
struct CopyTally {
    worker: u16,
    minute: u64,
    copies: u64,
    bytes: u64,
    wait_us_sum: u64,
    wait_us_max: u64,
    /// Waits by upper edge [`COPY_WAIT_EDGES_US`], the last bucket open.
    buckets: [u64; COPY_WAIT_EDGES_US.len() + 1],
}

const COPY_WAIT_EDGES_US: [u64; 12] = [
    50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 1_000_000,
];

impl CopyTally {
    fn record(&mut self, now: Time, bytes: u64, wait: Time) {
        let minute = (now.as_ms() / 60_000.0) as u64;
        if minute != self.minute {
            self.flush();
            self.minute = minute;
        }
        let wait_us = wait.as_ns() / 1_000;
        self.copies += 1;
        self.bytes += bytes;
        self.wait_us_sum += wait_us;
        self.wait_us_max = self.wait_us_max.max(wait_us);
        let bucket = COPY_WAIT_EDGES_US
            .iter()
            .position(|&edge| wait_us <= edge)
            .unwrap_or(COPY_WAIT_EDGES_US.len());
        self.buckets[bucket] += 1;
    }

    fn flush(&mut self) {
        if self.copies > 0 {
            tracing::info!(
                worker = self.worker,
                minute = self.minute,
                copies = self.copies,
                bytes = self.bytes,
                wait_us_sum = self.wait_us_sum,
                wait_us_max = self.wait_us_max,
                buckets = ?self.buckets,
                "prefix copy tally"
            );
        }
        // Field by field: assigning a fresh tally would drop (and flush) this one.
        self.copies = 0;
        self.bytes = 0;
        self.wait_us_sum = 0;
        self.wait_us_max = 0;
        self.buckets = [0; COPY_WAIT_EDGES_US.len() + 1];
    }
}

impl Drop for CopyTally {
    fn drop(&mut self) {
        self.flush();
    }
}

struct PipelineBack {
    stash: BackStash,
    /// Microbatches formed so far.
    step: u64,
    /// The requests the microbatch being formed flushes.
    flushing: Vec<RequestId>,
}

/// One request's chunk in one microbatch, snapshotted when it was committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillChunk {
    partition: u16,
    request: RequestId,
    chunk_tokens: u32,
    /// This chunk carried the prompt's last prefill tokens.
    finishes_prefill: bool,
}

/// Every prefill chunk and decode step one microbatch carries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MicrobatchTicket {
    chunks: Vec<PrefillChunk>,
    /// Per partition: the decode steps.
    decodes: Vec<Vec<RequestId>>,
    /// Back batching: the entries this microbatch's chunks leave, stashed
    /// when it exits.
    back_entries: Vec<BackEntry>,
    /// Back batching: the requests whose tails this microbatch's back pass
    /// carries, completed when it exits.
    back_requests: Vec<RequestId>,
}

impl MicrobatchTicket {
    /// Prefill tokens the microbatch carries.
    pub fn tokens(&self) -> u64 {
        self.chunks
            .iter()
            .map(|chunk| u64::from(chunk.chunk_tokens))
            .sum()
    }

    fn has_decodes(&self) -> bool {
        self.decodes.iter().any(|decodes| !decodes.is_empty())
    }
}

impl<P: PendingOrderPolicy> PipelinedChunkedPrefillAdmission<P> {
    /// One queue per attention partition (`partition_policies`), each with its
    /// own `max_batch_tokens` per microbatch; `balance` places new requests.
    pub(crate) fn new(
        partition_policies: Vec<(P, P::Context)>,
        max_batch_tokens: u32,
        balance: LoadBalance,
    ) -> Self {
        assert!(
            max_batch_tokens > 0,
            "pipelined prefill cap must be positive"
        );
        let partitions = partition_policies.len();
        assert!(partitions > 0, "a pipeline head needs a partition");
        Self {
            partition_policies: partition_policies
                .into_iter()
                .map(|(policy, context)| (Deadline::new(policy), context))
                .collect(),
            balance,
            session_partitions: None,
            late: None,
            even_rank_split: false,
            enqueue_sequence: EnqueueSequence::default(),
            max_batch_tokens,
            budget: MicrobatchBudget::default(),
            depth: 1,
            tally: None,
            started_order: StartedOrder::default(),
            chunk_end_alignment: None,
            started_prefills: vec![Vec::new(); partitions],
            in_flight_decodes: HashSet::new(),
            scheduled_decodes: vec![Vec::new(); partitions],
            balanced_depth: None,
            in_flight_prefill_tokens: vec![0; partitions],
            reads: FreshReads::new(partitions),
            external_decode: None,
            pd_handoff: None,
            stages: LocalIngress::STAGES,
            back: None,
            copies: None,
        }
    }

    /// Store retained contexts once over the stages and pull each hit's
    /// copies back before its first chunk (`balanced`). Not vLLM.
    pub(crate) fn with_balanced_retention(
        mut self,
        balanced: BalancedRetention,
        worker: u16,
    ) -> Self {
        assert_eq!(
            self.partition_policies.len(),
            1,
            "balanced retention is one-partition only"
        );
        self.copies = Some(PrefixCopies {
            balanced,
            free_at: Time::ZERO,
            copying: VecDeque::new(),
            tally: CopyTally {
                worker,
                ..CopyTally::default()
            },
        });
        self
    }

    /// Move the hits whose pull has landed by `now` to the started prompts.
    fn land_copies(&mut self, now: Time) {
        let Some(copies) = self.copies.as_mut() else {
            return;
        };
        while copies
            .copying
            .front()
            .is_some_and(|&(ready, _)| ready <= now)
        {
            let (_, candidate) = copies.copying.pop_front().unwrap();
            self.started_prefills[usize::from(PARTITION)].push(candidate);
        }
    }

    #[cfg(test)]
    pub(crate) fn reading_requests(&self) -> usize {
        self.reads.reading()
    }

    /// Run each request to its first token and take its context back from a
    /// decode elsewhere. Not vLLM.
    pub(crate) fn with_external_decode(mut self) -> Self {
        assert!(
            self.pd_handoff.is_none(),
            "a PD prefill hands its requests off; it cannot also take an external decode's \
             context back"
        );
        self.external_decode = Some(ExternalDecode::default());
        self
    }

    /// Note each request's last prefill chunk for an early hand-off
    /// (`pd_early_handoff`); needs `with_pd_handoff` first.
    pub(crate) fn with_pd_early_handoff(mut self) -> Self {
        let pd_handoff = self
            .pd_handoff
            .take()
            .expect("an early hand-off is a PD prefill head's");
        self.pd_handoff = Some(pd_handoff.with_early());
        self
    }

    /// Hand each request off to a PD decode pool at its first token, each
    /// stage sending its slice of the context (`stage_bytes`), and once the
    /// pull lands keep (`release`) the prompt's context or free it. Stages
    /// are stamped in the PD vocabulary.
    pub(crate) fn with_pd_handoff(
        mut self,
        release: PdRelease,
        stage_bytes: StageHandoffBytes,
    ) -> Self {
        assert!(
            self.external_decode.is_none(),
            "a PD prefill hands its requests off; it cannot also take an external decode's \
             context back"
        );
        self.pd_handoff = Some(PdHandoff::new(release, stage_bytes));
        // The vocabulary a PD decode pool's lifecycle stamps too.
        self.stages = HandoffIngress::STAGES;
        self
    }

    /// Take each finished session round's context back from the PD decode
    /// (`writeback_target: sticky-prefill`), scattered over `cluster` to the
    /// stages, sending `payload` (`pd_handoff.rs`).
    pub(crate) fn with_pd_writeback(
        mut self,
        cluster: SharedGpuCluster,
        payload: WritebackPayload,
    ) -> Self {
        let pd_handoff = self
            .pd_handoff
            .take()
            .expect("a write-back returns a context this head handed off");
        self.pd_handoff = Some(pd_handoff.with_writeback(cluster, payload));
        self
    }

    /// Start a host-tier read only within `read_wait` of its tier's channel.
    /// Not vLLM.
    pub(crate) fn with_read_wait(mut self, read_wait: ReadWait) -> Self {
        self.reads.set_read_wait(read_wait);
        self
    }

    /// Size each microbatch's prefill by `budget` over a `depth`-deep pipeline.
    pub(crate) fn with_microbatch_budget(mut self, budget: MicrobatchBudget, depth: u16) -> Self {
        assert!(depth > 0, "pipeline depth must be positive");
        self.budget = budget;
        self.depth = depth;
        self
    }

    /// Log the per-minute share of full-cap budgets as worker `worker`'s,
    /// when the budget varies.
    pub(crate) fn with_budget_tally(mut self, worker: u16) -> Self {
        self.tally = self.budget.varies().then(|| BudgetTally::new(worker));
        self
    }

    /// Order started prompts against queued ones by `order`.
    pub(crate) fn with_started_order(mut self, order: StartedOrder) -> Self {
        self.started_order = order;
        self
    }

    /// Serve a request that has waited `after` since arrival before every
    /// other one, queued or started, in the cost classes `schedule` names.
    /// Not vLLM.
    pub(crate) fn with_force_schedule(mut self, schedule: ForceSchedule) -> Self {
        self.partition_policies = std::mem::take(&mut self.partition_policies)
            .into_iter()
            .map(|(policy, context)| (policy.with_force_schedule(schedule), context))
            .collect();
        self.late = self
            .late
            .take()
            .map(|late| late.with_force_schedule(schedule));
        self
    }

    /// Bind no request to a rank when it arrives: one shared queue in
    /// `policy`'s order, offered to the ranks each formation, a session's
    /// context moving to the rank that reads or admits its request at no
    /// cost (`late_binding.rs`). Not vLLM. Call before the queue options.
    pub(crate) fn with_late_binding(mut self, policy: P, policy_context: P::Context) -> Self {
        let ranks = self.partition_policies.len();
        assert!(
            ranks > 1,
            "late binding needs more than one attention DP rank"
        );
        assert!(
            self.back.is_none() && self.copies.is_none(),
            "late binding does not combine with back batching or balanced retention"
        );
        self.late = Some(LateBinding::new(
            Deadline::new(policy),
            policy_context,
            ranks,
        ));
        self
    }

    /// Under late binding, cut every rank's prefill in a microbatch to the
    /// least work any rank with work has, floored at the even split's
    /// minimum. Not vLLM.
    pub(crate) fn with_even_rank_split(mut self) -> Self {
        assert!(
            self.late.is_some(),
            "the even rank split needs late binding"
        );
        assert!(
            matches!(self.budget.split, PrefillSplit::Even { .. }),
            "the even rank split takes its floor from the even pipeline split"
        );
        self.even_rank_split = true;
        self
    }

    /// Keep each session on the partition of its last request, as a router
    /// that knows where the session's host-tier copy lives would.
    pub(crate) fn with_sticky_sessions(mut self) -> Self {
        self.session_partitions = Some(HashMap::new());
        self
    }

    /// Batch the back pass of a bounded-replay arch through `stash`.
    pub(crate) fn with_back_stash(mut self, stash: BackStash) -> Self {
        assert_eq!(
            self.partition_policies.len(),
            1,
            "pipeline back batching is one-partition only"
        );
        self.back = Some(PipelineBack {
            stash,
            step: 0,
            flushing: Vec::new(),
        });
        self
    }

    /// Order started and queued prompts by `rank`. Not vLLM.
    pub(crate) fn with_prefill_rank(mut self, rank: PrefillRank) -> Self {
        assert!(
            self.late.is_none(),
            "late binding does not support a prefill rank"
        );
        self.partition_policies = std::mem::take(&mut self.partition_policies)
            .into_iter()
            .map(|(policy, context)| (policy.with_rank(rank), context))
            .collect();
        self.started_order = StartedOrder::Ranked;
        self
    }

    /// End every non-final chunk on a checkpoint boundary of `alignment`.
    pub(crate) fn with_chunk_end_alignment(mut self, alignment: ChunkEndAlignment) -> Self {
        assert!(alignment.quantum > 0, "chunk-end quantum must be positive");
        self.chunk_end_alignment = Some(alignment);
        self
    }

    /// Cap each microbatch's decodes at `ceil(resident decodes / depth)`.
    pub(crate) fn with_balanced_decodes(mut self, depth: u16) -> Self {
        assert!(depth > 0, "pipeline depth must be positive");
        self.balanced_depth = Some(depth);
        self
    }

    /// The prefill `partition` holds in the pipeline: its started prompts'
    /// unscheduled tokens, queued prompts' tokens and prefill tokens in flight.
    fn prefill_round_tokens<K: ChunkedPrefillKv>(&self, kv_store: &K, partition: usize) -> u64 {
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
        // Balanced retention is one-partition only.
        let copying: u64 = self.copies.as_ref().map_or(0, |copies| {
            copies
                .copying
                .iter()
                .map(|(_, candidate)| {
                    u64::from(
                        kv_store
                            .resolved_prefill_context(candidate.request_id)
                            .remaining_prefill_tokens(),
                    )
                })
                .sum()
        });
        started
            + copying
            + self.partition_policies[partition].0.queued_prompt_tokens()
            + self.late_queued_share()
            + self.in_flight_prefill_tokens[partition]
    }

    /// Under late binding, each rank's share of the shared queue's prompt
    /// tokens: the queue serves every rank.
    fn late_queued_share(&self) -> u64 {
        self.late.as_ref().map_or(0, |late| {
            late.queue
                .queued_prompt_tokens()
                .div_ceil(self.partition_policies.len() as u64)
        })
    }

    /// The partition a new request goes to: its retained prefix's or sticky
    /// session's ([`affine_partition`]), else the balance policy's.
    fn choose_partition<K: ChunkedPrefillKv>(
        &mut self,
        kv_store: &K,
        session_input: SessionInput,
    ) -> usize {
        let partition =
            match affine_partition(kv_store, self.session_partitions.as_ref(), session_input) {
                Some(partition) => partition,
                None if !self.balance.needs_load() => {
                    self.balance.choose(self.partition_policies.len())
                }
                None => {
                    let loads: Vec<PartitionLoad> = self
                        .partition_policies
                        .iter()
                        .enumerate()
                        .map(|(partition, (policy, _))| PartitionLoad {
                            waiting: u32::try_from(policy.len())
                                .expect("pending queue exceeds u32"),
                            running: kv_store.status_active(partition as u16),
                            kv_usage: kv_store.kv_usage(partition as u16),
                        })
                        .collect();
                    self.balance.choose_by_load(&loads)
                }
            };
        if let (Some(sessions), Some(session_id)) =
            (&mut self.session_partitions, session_input.session_id())
        {
            sessions.insert(session_id, partition);
        }
        partition
    }
}

impl<P: PendingOrderPolicy> PipelinedChunkedPrefillAdmission<P> {
    /// Late binding: offer the shared queue's requests to the ranks within
    /// `budgets` (`late_binding.rs`), then, with the even rank split, cut
    /// every rank's budget to the least work a rank with work holds.
    fn offer_late<K: SessionMigrationKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        budgets: &mut [u32],
        now: Time,
    ) {
        let late = self.late.as_mut().expect("late binding");
        late.absorb_landed(&mut self.reads, &context.requests, now);
        let mut ranks = self.work_ahead(kv_store, context, now);
        let late = self.late.as_mut().expect("late binding");
        late.offer(kv_store, &mut ranks, budgets, self.started_order, now);
        if !self.even_rank_split {
            return;
        }
        let PrefillSplit::Even { min_tokens } = self.budget.split else {
            unreachable!("the even rank split needs the even pipeline split");
        };
        let level = ranks
            .iter()
            .zip(budgets.iter())
            .map(|(work, &budget)| work.total().min(u64::from(budget)))
            .filter(|&work| work > 0)
            .min();
        if let Some(level) = level {
            let level = u32::try_from(level).unwrap_or(u32::MAX).max(min_tokens);
            for budget in budgets.iter_mut() {
                *budget = (*budget).min(level);
            }
        }
    }

    /// Each rank's work its fill schedules ahead of a fresh request
    /// ([`WorkAhead`]): its started prompts, split by the force-schedule
    /// bound. Landed reads are back in the shared queue by now.
    fn work_ahead<K: SessionMigrationKv>(
        &self,
        kv_store: &K,
        context: &WorkerContext,
        now: Time,
    ) -> Vec<WorkAhead> {
        let late = self.late.as_ref().expect("late binding");
        let requests = context.requests.borrow();
        self.started_prefills
            .iter()
            .map(|started| {
                let mut work = WorkAhead::default();
                for candidate in started {
                    let remaining = kv_store
                        .resolved_prefill_context(candidate.request_id)
                        .remaining_prefill_tokens();
                    let arrival = requests[candidate.request_id].request.core.arrival_time;
                    if late.queue.is_overdue(arrival, now) {
                        work.overdue_started += u64::from(remaining);
                    } else {
                        work.started.push(remaining);
                    }
                }
                work
            })
            .collect()
    }

    /// Admit fresh prompts of `partition` from `queue` into `budget` as
    /// `gate` allows ([`FillPrefillBudget::admit_fresh_prompts`]). `offered`:
    /// `queue` holds what late binding offered the rank this formation; such
    /// a request's session context moves here once it is sure to fit, and
    /// only then does its host-tier read, if any, get planned.
    #[allow(clippy::too_many_arguments)]
    fn admit_from<Q: FreshQueue, K: SessionMigrationKv + HandoffKv>(
        &mut self,
        queue: &mut Q,
        offered: bool,
        kv_store: &mut K,
        context: &WorkerContext,
        partition: u16,
        budget: u32,
        now: Time,
        gate: FreshGate,
    ) -> Admitted {
        let mut finished = 0;
        let mut remaining_budget = budget;
        let mut passed_over = Vec::new();
        // Set once an overdue-only pass goes on with the landed reads.
        let mut unblocking = false;
        while remaining_budget > 0 {
            let Some((source, candidate)) =
                self.reads
                    .peek(partition, queue, kv_store, gate.queues, unblocking)
            else {
                break;
            };
            // A landed read the walk offered its own rank: its blocks become
            // its context here, as a landed read's do at the head of a rank,
            // and it is admitted with what HBM took of it (no second read for
            // what did not fit, which could otherwise be planned with no
            // length and never land).
            let restored_here = offered
                && self
                    .late
                    .as_mut()
                    .and_then(|late| late.unpin(candidate.request_id))
                    .inspect(|&rank| debug_assert_eq!(rank, partition))
                    .is_some();
            if restored_here {
                kv_store.restore_landed_read(partition, candidate.request_id, now);
            }
            let moves_here = offered && !restored_here && source != FreshSource::Landed;
            if !moves_here && !restored_here {
                match self.reads.at_head(
                    partition,
                    queue,
                    kv_store,
                    source,
                    candidate,
                    &mut passed_over,
                    now,
                ) {
                    AtHead::Admit => {}
                    AtHead::Moved => continue,
                    AtHead::Stop
                        if self.reads.unblock_with_landed(
                            partition,
                            gate.queues,
                            &mut unblocking,
                        ) =>
                    {
                        continue
                    }
                    AtHead::Stop => break,
                }
            }
            // An offered request is judged where its context is now; it
            // moves here at no cost.
            let judged_on = if moves_here {
                kv_store
                    .retained_prefix_partition(candidate.session_input)
                    .unwrap_or(partition)
            } else {
                partition
            };
            let mut resolved_prefill = kv_store.preview_prefill_context(
                judged_on,
                candidate.fresh_prompt_tokens,
                candidate.session_input,
            );
            // A landed read goes first, whatever the rank.
            let head_rank = match source {
                FreshSource::Landed => None,
                FreshSource::Queued(_) => queue.head_rank(),
            };
            if !gate.admits(
                source == FreshSource::Queued(Queued::Pending),
                resolved_prefill.remaining_prefill_tokens(),
                head_rank,
            ) {
                break;
            }
            let mut chunk_tokens = self.budget.chunk_tokens(
                resolved_prefill,
                remaining_budget,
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
                break;
            }
            let footprint = kv_store.footprint(
                candidate.request_id,
                resolved_prefill.post_prefill_context_tokens(),
                candidate.remaining_output_tokens,
            );
            if !kv_store.fits(partition, &footprint) {
                break;
            }
            if moves_here {
                kv_store.migrate_session(
                    candidate.request_id,
                    candidate.session_input,
                    partition,
                    now,
                );
                // Something admitted this formation may have pushed its
                // context out of HBM into a tier: then it reads here first.
                match self.reads.at_head(
                    partition,
                    queue,
                    kv_store,
                    source,
                    candidate,
                    &mut passed_over,
                    now,
                ) {
                    AtHead::Admit => {}
                    AtHead::Moved => continue,
                    AtHead::Stop => break,
                }
                resolved_prefill = kv_store.preview_prefill_context(
                    partition,
                    candidate.fresh_prompt_tokens,
                    candidate.session_input,
                );
                chunk_tokens = self.budget.chunk_tokens(
                    resolved_prefill,
                    remaining_budget,
                    self.chunk_end_alignment,
                    self.max_batch_tokens,
                );
                if chunk_tokens == 0 {
                    break;
                }
            }
            self.reads.take(partition, queue, source, candidate);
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
                record.record_prefix_cache_hit_tokens(resolved_prefill.resident_prefix_tokens());
                context.stamp_stage(record, now, self.stages.prefill);
            }
            // A retained hit's copies come back first; it takes no budget.
            let pull = self.copies.as_ref().and_then(|copies| {
                resolved_prefill.session_id().and_then(|_| {
                    copies
                        .balanced
                        .copy(resolved_prefill.resident_prefix_tokens())
                })
            });
            if let (Some(pull), Some(copies)) = (pull, self.copies.as_mut()) {
                let ready = copies.free_at.max(now) + pull.duration;
                copies.free_at = ready;
                copies.copying.push_back((ready, candidate));
                copies.tally.record(now, pull.bytes, ready - now);
                continue;
            }
            kv_store.schedule_prefill_chunk(candidate.request_id, partition, chunk_tokens);
            remaining_budget -= chunk_tokens;
            if chunk_tokens < resolved_prefill.remaining_prefill_tokens() {
                self.started_prefills[usize::from(partition)].push(candidate);
            } else {
                finished += 1;
            }
        }
        FreshReads::return_passed_over(queue, passed_over);
        Admitted {
            taken: budget - remaining_budget,
            finished,
        }
    }
}

impl<P, K> FillPrefillBudget<K> for PipelinedChunkedPrefillAdmission<P>
where
    P: PendingOrderPolicy,
    K: SessionMigrationKv + HandoffKv,
{
    type Step = ();

    fn is_overdue(&self, partition: u16, arrival: Time, now: Time) -> bool {
        match &self.late {
            Some(late) => late.queue.is_overdue(arrival, now),
            None => self.partition_policies[usize::from(partition)]
                .0
                .is_overdue(arrival, now),
        }
    }

    fn splits_by_class(&self, partition: u16) -> bool {
        match &self.late {
            Some(late) => late.queue.splits_by_class(),
            None => self.partition_policies[usize::from(partition)]
                .0
                .splits_by_class(),
        }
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

    fn admit_fresh_prompts(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        partition: u16,
        _step: &mut (),
        budget: u32,
        now: Time,
        gate: FreshGate,
    ) -> Admitted {
        if let Some(late) = self.late.as_mut() {
            // Late binding: the requests this formation offered the rank.
            let mut offers = late.take_offers(usize::from(partition));
            let admitted = self.admit_from(
                &mut offers,
                true,
                kv_store,
                context,
                partition,
                budget,
                now,
                gate,
            );
            self.late
                .as_mut()
                .expect("late binding")
                .put_offers(usize::from(partition), offers);
            return admitted;
        }
        // The rank's own queue, out of the list while the pass borrows `self`.
        let mut policies = std::mem::take(&mut self.partition_policies);
        let (policy, policy_context) = &mut policies[usize::from(partition)];
        if kv_store.stages_tier_reads() && gate.queues.takes_pending() {
            self.reads
                .start_staged_reads(partition, policy, policy_context, kv_store, now);
        }
        let admitted = self.admit_from(
            &mut PolicyQueue::new(policy, policy_context),
            false,
            kv_store,
            context,
            partition,
            budget,
            now,
            gate,
        );
        self.partition_policies = policies;
        admitted
    }

    fn schedule_started_chunk(
        &mut self,
        kv_store: &mut K,
        partition: u16,
        candidate: AdmissionCandidate,
        budget: u32,
    ) -> (u32, u32) {
        let chunk_tokens = self.budget.chunk_tokens(
            kv_store.resolved_prefill_context(candidate.request_id),
            budget,
            self.chunk_end_alignment,
            self.max_batch_tokens,
        );
        if chunk_tokens > 0 {
            kv_store.schedule_prefill_chunk(candidate.request_id, partition, chunk_tokens);
        }
        (chunk_tokens, chunk_tokens)
    }
}

impl<P, K> MicrobatchAdmission<K> for PipelinedChunkedPrefillAdmission<P>
where
    P: PendingOrderPolicy,
    K: SessionMigrationKv + HandoffKv,
{
    type Ticket = MicrobatchTicket;

    fn accept_request(&mut self, kv_store: &mut K, request: RequestId, context: &WorkerContext) {
        debug_assert_eq!(kv_store.num_partitions(), self.partition_policies.len());
        let (
            arrival_time,
            fresh_prompt_tokens,
            target_output_tokens,
            session_input,
            conversation_start_time,
        ) = {
            let mut store = context.requests.borrow_mut();
            let record = &mut store[request];
            let arrival_time = record.request.core.arrival_time;
            context.stamp_stage(record, arrival_time, self.stages.pending);
            if let Some(external_decode) = &mut self.external_decode {
                external_decode.accept(request, &mut record.request.definition);
            }
            let target_output_tokens = record.request.definition.target_output_tokens;
            (
                arrival_time,
                record.request.definition.prompt_tokens,
                // A handed-off request computes its first token here; the
                // decode side reserves the rest.
                match self.pd_handoff {
                    Some(_) => target_output_tokens.min(1),
                    None => target_output_tokens,
                },
                record.request.definition.session,
                record
                    .request
                    .definition
                    .session
                    .session_start_or(arrival_time),
            )
        };
        if let Some(late) = self.late.as_mut() {
            // Late binding: no rank yet; the shared queue ranks it by the most
            // any rank could reuse, its context moving at no cost.
            let candidate = self.enqueue_sequence.freeze(
                request,
                fresh_prompt_tokens,
                target_output_tokens,
                session_input,
                conversation_start_time,
                most_reusable_prefix_tokens(kv_store, fresh_prompt_tokens, session_input),
            );
            debug_assert!(!late.queue.contains(request));
            late.queue
                .push_arrived(candidate, arrival_time, &mut late.context);
            return;
        }
        // Placement is frozen when the request enters the head.
        let partition = self.choose_partition(kv_store, session_input);
        let candidate = self.enqueue_sequence.freeze(
            request,
            fresh_prompt_tokens,
            target_output_tokens,
            session_input,
            conversation_start_time,
            kv_store.reusable_prefix_tokens(partition as u16, fresh_prompt_tokens, session_input),
        );
        let (policy, policy_context) = &mut self.partition_policies[partition];
        debug_assert!(!policy.contains(request));
        policy.push_arrived(candidate, arrival_time, policy_context);
    }

    fn form_microbatch(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        batch_plan: &mut IterBatchPlan,
        now: Time,
    ) -> bool {
        self.reads.land(kv_store, now);
        let num_partitions = self.partition_policies.len();
        // A hit computes only its new tokens: its context is in HBM or a tier.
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
        if let Some(late) = self.late.as_mut() {
            late.queue.promote(now, |candidate| {
                most_reusable_prefix_tokens(
                    kv_store,
                    candidate.fresh_prompt_tokens,
                    candidate.session_input,
                )
            });
        }
        self.land_copies(now);
        batch_plan.reset_decode_participation(num_partitions, false);
        // Each rank's running decodes first, as vLLM schedules its running
        // queue before waiting prompts, out of that rank's own budget. One
        // whose previous step has not returned sits out.
        let mut remaining_budgets = vec![self.max_batch_tokens; num_partitions];
        for (partition, remaining_budget) in remaining_budgets.iter_mut().enumerate() {
            let partition = partition as u16;
            let decode_cap = match self.balanced_depth {
                None => usize::MAX,
                Some(depth) => {
                    let mut resident_decodes = 0_usize;
                    kv_store.visit_decode_members(partition, |_, _| resident_decodes += 1);
                    resident_decodes.div_ceil(usize::from(depth))
                }
            };
            let in_flight_decodes = &self.in_flight_decodes;
            let scheduled_decodes = &mut self.scheduled_decodes[usize::from(partition)];
            scheduled_decodes.clear();
            kv_store.visit_decode_members(partition, |request, _| {
                if *remaining_budget > 0
                    && scheduled_decodes.len() < decode_cap
                    && !in_flight_decodes.contains(&request)
                {
                    scheduled_decodes.push(request);
                    *remaining_budget -= 1;
                }
            });
            batch_plan.select_partition_decodes(partition, scheduled_decodes.clone());
        }
        if self.budget.varies() {
            for (partition, remaining_budget) in remaining_budgets.iter_mut().enumerate() {
                let round = if self.budget.reads_round() {
                    self.prefill_round_tokens(kv_store, partition)
                } else {
                    0
                };
                // `late_budget_any_rank` is not a pipeline option: each rank
                // follows its own late tier, under late binding the shared
                // queue's, which serves every rank.
                let has_late = match &self.late {
                    Some(late) => late.queue.has_late(),
                    None => self.partition_policies[partition].0.has_late(),
                };
                let rule =
                    self.budget
                        .rule_budget(round, self.depth, has_late, self.max_batch_tokens);
                if let Some(tally) = self.tally.as_mut() {
                    tally.record(now, rule >= self.max_batch_tokens);
                }
                *remaining_budget = (*remaining_budget).min(rule);
            }
        }
        if self.late.is_some() {
            self.offer_late(kv_store, context, &mut remaining_budgets, now);
        }
        for (partition, &remaining_budget) in remaining_budgets.iter().enumerate() {
            self.fill_prefill(
                self.started_order,
                kv_store,
                context,
                partition as u16,
                &mut (),
                remaining_budget,
                now,
            );
        }
        if let Some(late) = self.late.as_mut() {
            late.return_unadmitted();
            // Staged loading does not combine with late binding (config).
            debug_assert!(!kv_store.stages_tier_reads());
            late.prefetch_reads(kv_store, &mut self.reads, num_partitions, now);
        }
        let has_front = (0..num_partitions as u16)
            .any(|partition| kv_store.has_prefill_admit(partition))
            || self
                .scheduled_decodes
                .iter()
                .any(|decodes| !decodes.is_empty());
        // A front that cannot run this formation (every waiting prompt blocked,
        // e.g. on KV the stash's own requests hold) counts as not pending: the
        // stash flushes rather than wait for a formation that never comes.
        let front_pending = has_front
            && (self
                .started_prefills
                .iter()
                .any(|started| !started.is_empty())
                || self.reads.len() > self.reads.reading()
                || self
                    .partition_policies
                    .iter()
                    .any(|(policy, _)| policy.len() > 0)
                || self.late.as_ref().is_some_and(|late| late.queued() > 0));
        let Some(back) = self.back.as_mut() else {
            return has_front;
        };
        // Only exited microbatches' tails are in the stash.
        let flushes = back.stash.should_flush(&[], front_pending, back.step + 1);
        back.flushing.clear();
        if flushes {
            let batch = back.stash.take(&[]);
            back.flushing = batch.requests;
            batch_plan.back_pass = Some(batch.groups);
        } else {
            batch_plan.back_pass = Some(back.stash.empty_pass());
        }
        has_front || flushes
    }

    fn commit_microbatch(&mut self, kv_store: &mut K, now: Time) -> MicrobatchTicket {
        let num_partitions = self.partition_policies.len() as u16;
        let mut ticket = MicrobatchTicket {
            decodes: self
                .scheduled_decodes
                .iter_mut()
                .map(std::mem::take)
                .collect(),
            ..MicrobatchTicket::default()
        };
        if let Some(back) = self.back.as_mut() {
            back.step += 1;
            ticket.back_requests = std::mem::take(&mut back.flushing);
            let (stash, step) = (&back.stash, back.step);
            kv_store.visit_prefill_admits(PARTITION, |request| {
                let resolved = kv_store.resolved_prefill_context(request);
                let (prefix, chunk) = resolved.active_chunk();
                let finishes = chunk == resolved.remaining_prefill_tokens();
                if let Some((prefix, rows)) = stash.chunk_entry(
                    prefix,
                    chunk,
                    resolved.resident_prefix_tokens(),
                    prefix + resolved.remaining_prefill_tokens(),
                ) {
                    ticket.back_entries.push(BackEntry {
                        group: 0,
                        prefix,
                        rows,
                        request: finishes.then_some(request),
                        step,
                    });
                }
            });
        }
        self.in_flight_decodes
            .extend(ticket.decodes.iter().flatten().copied());
        for partition in 0..num_partitions {
            kv_store.visit_prefill_admits(partition, |request| {
                ticket.chunks.push(PrefillChunk {
                    partition,
                    request,
                    chunk_tokens: 0,
                    finishes_prefill: false,
                });
            });
        }
        for chunk in &mut ticket.chunks {
            chunk.chunk_tokens = kv_store
                .resolved_prefill_context(chunk.request)
                .active_chunk()
                .1;
            kv_store.complete_prefill_chunk(chunk.request);
            let resolved = kv_store.resolved_prefill_context(chunk.request);
            chunk.finishes_prefill = resolved.remaining_prefill_tokens() == 0;
            if chunk.finishes_prefill {
                if let Some(pd_handoff) = &mut self.pd_handoff {
                    let kv_tokens = u64::from(resolved.post_prefill_context_tokens());
                    let ready = kv_tokens.saturating_sub(u64::from(chunk.chunk_tokens));
                    pd_handoff.note_last_chunk(chunk.request, chunk.partition, kv_tokens, ready);
                }
            }
        }
        for partition in 0..num_partitions {
            kv_store.clear_prefill_admits(partition);
            kv_store.sample_submit(partition, now);
        }
        for chunk in &ticket.chunks {
            self.in_flight_prefill_tokens[usize::from(chunk.partition)] +=
                u64::from(chunk.chunk_tokens);
        }
        ticket
    }

    fn split_back(&mut self, ticket: &mut MicrobatchTicket) -> Option<MicrobatchTicket> {
        if self.back.is_none() || ticket.has_decodes() {
            return None;
        }
        Some(MicrobatchTicket {
            back_requests: std::mem::take(&mut ticket.back_requests),
            ..MicrobatchTicket::default()
        })
    }

    fn complete_microbatch(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        ticket: MicrobatchTicket,
        completed: &mut Vec<RequestId>,
        at: Time,
    ) {
        for chunk in &ticket.chunks {
            self.in_flight_prefill_tokens[usize::from(chunk.partition)] -=
                u64::from(chunk.chunk_tokens);
        }
        let MicrobatchTicket {
            chunks,
            decodes,
            back_entries,
            back_requests,
        } = ticket;
        let deferred = self.back.is_some();
        let stages = self.stages;
        for (partition, decodes) in decodes.iter().enumerate() {
            let partition = partition as u16;
            let mut finished_decodes = Vec::new();
            {
                let mut store = context.requests.borrow_mut();
                for &request in decodes {
                    let record = &mut store[request];
                    record.record_token(at, context.log_tokens());
                    if record.is_complete() {
                        context.stamp_stage(record, at, stages.done);
                        finished_decodes.push(request);
                    }
                }
            }
            if !decodes.is_empty() {
                kv_store.advance(
                    AdvanceScope::RequestSubset {
                        partition,
                        request_ids: decodes,
                    },
                    1,
                );
            }
            for request in decodes {
                self.in_flight_decodes.remove(request);
            }
            for request in finished_decodes {
                kv_store.release_retaining_prefix(request, partition, at);
                completed.push(request);
            }
        }

        for chunk in chunks {
            let remaining_output_tokens = {
                let mut store = context.requests.borrow_mut();
                let record = &mut store[chunk.request];
                record.progress.prefill_tokens_processed = record
                    .progress
                    .prefill_tokens_processed
                    .checked_add(chunk.chunk_tokens)
                    .expect("prefill progress overflows u32");
                if !chunk.finishes_prefill || deferred {
                    continue;
                }
                record.record_first_token(at, context.log_tokens());
                let stage = if record.is_complete() {
                    stages.done
                } else if self.pd_handoff.is_some() {
                    PdStage::PrefillDoneAwaitPull as u16
                } else {
                    stages.decode
                };
                context.stamp_stage(record, at, stage);
                record
                    .request
                    .definition
                    .target_output_tokens
                    .saturating_sub(record.progress.output_tokens_emitted)
            };
            if let (Some(pd_handoff), true) = (&mut self.pd_handoff, remaining_output_tokens > 0) {
                let kv_tokens = u64::from(
                    kv_store
                        .resolved_prefill_context(chunk.request)
                        .post_prefill_context_tokens(),
                );
                pd_handoff.hand_off(kv_store, chunk.request, chunk.partition, kv_tokens);
                continue;
            }
            kv_store.finish_chunked_prefill(
                chunk.request,
                chunk.partition,
                remaining_output_tokens,
            );
            if remaining_output_tokens == 0 {
                match &mut self.external_decode {
                    Some(external_decode) => {
                        external_decode.release(kv_store, chunk.request, chunk.partition, at);
                    }
                    None => kv_store.release_retaining_prefix(chunk.request, chunk.partition, at),
                }
                completed.push(chunk.request);
            }
        }
        if let Some(back) = self.back.as_mut() {
            for entry in back_entries {
                back.stash.push(entry);
            }
        }
        // The requests whose back pass this microbatch carried.
        for request in back_requests {
            let remaining_output_tokens = {
                let mut store = context.requests.borrow_mut();
                let record = &mut store[request];
                record.record_first_token(at, context.log_tokens());
                let stage = if record.is_complete() {
                    stages.done
                } else {
                    stages.decode
                };
                context.stamp_stage(record, at, stage);
                record
                    .request
                    .definition
                    .target_output_tokens
                    .saturating_sub(record.progress.output_tokens_emitted)
            };
            kv_store.finish_chunked_prefill(request, PARTITION, remaining_output_tokens);
            if remaining_output_tokens == 0 {
                kv_store.release_retaining_prefix(request, PARTITION, at);
                completed.push(request);
            }
        }
        for partition in 0..self.partition_policies.len() as u16 {
            kv_store.sample_submit(partition, at);
            if let Some(external_decode) = &mut self.external_decode {
                external_decode.hand_back(kv_store, partition, at);
            }
        }
    }

    fn take_handoffs(&mut self, handed_off: &mut Vec<PrefillHandoff>) {
        if let Some(pd_handoff) = &mut self.pd_handoff {
            handed_off.extend(pd_handoff.take_handed_off());
        }
    }

    fn take_early_handoffs(&mut self, out: &mut Vec<EarlyHandoffNote>) {
        if let Some(pd_handoff) = &mut self.pd_handoff {
            pd_handoff.take_early(out);
        }
    }

    fn release_handoff(&mut self, kv_store: &mut K, request: RequestId, at: Time) {
        self.pd_handoff
            .as_ref()
            .expect("only a PD prefill head holds a context for a decode pull")
            .release(kv_store, request, at);
    }

    fn accept_writeback(&mut self, writeback: DecodeWriteback) {
        self.pd_handoff
            .as_mut()
            .expect("only a PD prefill head takes a decode's context back")
            .accept_writeback(writeback);
    }

    fn advance_writebacks(&mut self, kv_store: &mut K, now: Time, done: &mut Vec<LandedWriteback>) {
        if let Some(pd_handoff) = &mut self.pd_handoff {
            pd_handoff.advance_writebacks(kv_store, now, done);
        }
    }

    fn next_writeback_landing(&self, kv_store: &K) -> Option<Time> {
        self.pd_handoff.as_ref()?.next_writeback_landing(kv_store)
    }

    fn queued_requests(&self) -> u32 {
        let queued: usize = self
            .partition_policies
            .iter()
            .map(|(policy, _)| policy.len())
            .sum();
        let shared = self.late.as_ref().map_or(0, LateBinding::queued);
        (queued + shared + self.reads.len()) as u32
    }

    fn land_reads(&mut self, kv_store: &mut K, now: Time) -> Option<Time> {
        self.reads.land(kv_store, now)
    }

    fn next_read_landing(&self, kv_store: &K) -> Option<Time> {
        kv_store.next_tier_landing()
    }

    fn next_landing(&self) -> Option<Time> {
        self.copies
            .as_ref()
            .and_then(|copies| copies.copying.front().map(|&(ready, _)| ready))
    }

    fn next_landing_after(&self, now: Time) -> Option<Time> {
        let copying = &self.copies.as_ref()?.copying;
        let first = copying.partition_point(|&(ready, _)| ready <= now);
        copying.get(first).map(|&(ready, _)| ready)
    }
}
