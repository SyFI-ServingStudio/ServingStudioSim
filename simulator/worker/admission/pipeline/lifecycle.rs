//! What a pipeline-parallel head keeps about its requests, whatever chooses
//! the microbatches.
//!
//! The scheduler of a pipeline advances a request's computed-token count when
//! it schedules a chunk, not when the chunk's outputs return (vLLM V1), so the
//! next microbatch can carry the same prompt's following chunk while the
//! previous one is still on a later stage. A token is emitted only when the
//! microbatch holding it leaves the last stage. Decode needs that token as its
//! next input, so a running request has at most one step in flight: vLLM finds
//! no new tokens to schedule for it until the output returns
//! (`num_new_tokens == 0`), or with async scheduling holds it `pp_size` steps
//! (`next_decode_eligible_step`).
//!
//! [`PipelineLifecycle`] therefore owns everything between a request's
//! admission and its completion: the host-tier reads and copy-engine pulls
//! under way, the prefill tokens and decode steps in flight, each microbatch's
//! ticket, the PD hand-off and write-back, the external decode's hand-back and
//! the back-pass stash. Getting any of it wrong makes the simulated result
//! wrong. Which requests to run is not here: a [`super::MicrobatchPlanner`]
//! chooses, through [`PipelineLifecycle::admit`],
//! [`PipelineLifecycle::schedule_ready_decodes`] and the KV store's
//! `schedule_prefill_chunk`, and keeps the prompts that wait or have started.
//!
//! KV reserves the full request footprint once at admission and releases it at
//! completion.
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
//! the cache, but its first chunk waits until the pull lands. Pulls run one
//! after another on the pipeline's copy queue and overlap the stages' compute.
//! Balanced retention and back-pass batching are one-partition only.

use std::collections::{HashSet, VecDeque};

use crate::worker::admission::external_decode::ExternalDecode;
use crate::worker::admission::fresh_reads::FreshReads;
use crate::worker::admission::pd_handoff::{
    EarlyHandoffNote, LandedWriteback, PdHandoff, PrefillHandoff,
};
use crate::worker::admission::read_wait::ReadWait;
use crate::worker::admission::request_steps::{starts_left, LifecycleStages};
use crate::worker::admission::AdmissionCandidate;
use crate::worker::config::{PdRelease, WritebackPayload};
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::{
    BalancedRetention, KvCacheStore, KvFootprint, ResolvedPrefillContext, StageHandoffBytes,
};
use crate::worker::shared::advance_scope::{AdvanceScope, PartitionId};
use crate::worker::shared::back_stash::{BackEntry, BackStash};
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{DecodeWriteback, IterBatchPlan};
use common::{PdStage, RequestId, Time};

use super::{remaining_tokens, Arrival};

/// The partition of a one-partition head (balanced retention, back batching).
const PARTITION: PartitionId = 0;

pub(crate) struct PipelineLifecycle {
    /// Running requests whose decode step is in a microbatch still in flight.
    in_flight_decodes: HashSet<RequestId>,
    /// Per partition: the decodes the microbatch being formed carries, until
    /// it is committed.
    scheduled_decodes: Vec<Vec<RequestId>>,
    /// Per partition: prefill tokens of the committed microbatches that have
    /// not exited.
    in_flight_prefill_tokens: Vec<u64>,
    /// Fresh requests out of their queue for a host-tier read.
    pub(super) reads: FreshReads,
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
    /// The most requests one rank runs at once, over every microbatch
    /// (`IterwiseUnifiedModel::max_running_requests`).
    max_running_requests: Option<u32>,
}

/// Hits waiting on their pull, and the pipeline's copy queue.
pub(super) struct PrefixCopies {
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

pub(super) struct PipelineBack {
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
    fn has_decodes(&self) -> bool {
        self.decodes.iter().any(|decodes| !decodes.is_empty())
    }
}

impl PipelineLifecycle {
    pub(crate) fn new(partitions: usize) -> Self {
        assert!(partitions > 0, "a pipeline head needs a partition");
        Self {
            in_flight_decodes: HashSet::new(),
            scheduled_decodes: vec![Vec::new(); partitions],
            in_flight_prefill_tokens: vec![0; partitions],
            reads: FreshReads::new(partitions),
            external_decode: None,
            pd_handoff: None,
            stages: LifecycleStages::UNIFIED,
            back: None,
            copies: None,
            max_running_requests: None,
        }
    }

    pub(crate) fn with_max_running_requests(mut self, most: Option<u32>) -> Self {
        self.max_running_requests = most;
        self
    }

    pub(super) fn starts_left(&self, kv_store: &KvCacheStore, rank: PartitionId) -> u32 {
        starts_left(self.max_running_requests, kv_store, rank)
    }

    /// Store retained contexts once over the stages and pull each hit's
    /// copies back before its first chunk (`balanced`). Not vLLM.
    pub(crate) fn with_balanced_retention(
        mut self,
        balanced: BalancedRetention,
        worker: u16,
    ) -> Self {
        assert_eq!(
            self.partitions(),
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

    /// Batch the back pass of a bounded-replay arch through `stash`.
    pub(crate) fn with_back_stash(mut self, stash: BackStash) -> Self {
        assert_eq!(
            self.partitions(),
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
        self.stages = LifecycleStages::PD;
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

    fn partitions(&self) -> usize {
        self.scheduled_decodes.len()
    }

    // What a planner reads and does.

    /// Put a decode step of each of `partition`'s running requests that can
    /// take one now and that `choose` picks into the microbatch being formed;
    /// returns how many. One whose previous step has not returned sits out.
    pub(super) fn schedule_ready_decodes(
        &mut self,
        kv_store: &KvCacheStore,
        partition: PartitionId,
        mut choose: impl FnMut(RequestId) -> bool,
    ) -> u32 {
        let in_flight = &self.in_flight_decodes;
        let scheduled = &mut self.scheduled_decodes[usize::from(partition)];
        let before = scheduled.len();
        for (request, _) in kv_store.decode_members(partition) {
            if !in_flight.contains(&request) && choose(request) {
                scheduled.push(request);
            }
        }
        (scheduled.len() - before) as u32
    }

    /// `partition`'s prefill tokens formed into microbatches and not yet
    /// exited.
    pub(super) fn in_flight_prefill_tokens(&self, partition: PartitionId) -> u64 {
        self.in_flight_prefill_tokens[usize::from(partition)]
    }

    /// Admit `candidate` on `partition` with the prefix `resolved` found:
    /// reserve its KV and stamp its records. Its chunks are the planner's to
    /// schedule.
    /// `false` when its copies are being pulled first: it can run once
    /// [`Self::land_copies`] returns it, and until then has no chunk to schedule.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn admit(
        &mut self,
        kv_store: &mut KvCacheStore,
        context: &WorkerContext,
        partition: PartitionId,
        candidate: AdmissionCandidate,
        resolved: ResolvedPrefillContext,
        footprint: KvFootprint,
        now: Time,
    ) -> bool {
        kv_store.reserve_chunked_prefill_context(
            candidate.request_id,
            partition,
            resolved,
            footprint,
            now,
        );
        let mut store = context.requests.borrow_mut();
        store.mark_admitted(candidate.request_id);
        let record = &mut store[candidate.request_id];
        record.record_prefix_cache_hit_tokens(resolved.resident_prefix_tokens());
        context.stamp_stage(record, now, self.stages.prefill);
        !self.pull_copies(candidate, resolved, now)
    }

    /// Balanced retention: start pulling the copies an admitted hit
    /// (`resolved`) needs; `false` when it needs none and can run now. It
    /// comes back from [`Self::land_copies`].
    fn pull_copies(
        &mut self,
        candidate: AdmissionCandidate,
        resolved: ResolvedPrefillContext,
        now: Time,
    ) -> bool {
        let Some(copies) = self.copies.as_mut() else {
            return false;
        };
        let Some(pull) = resolved
            .session_id()
            .and_then(|_| copies.balanced.copy(resolved.resident_prefix_tokens()))
        else {
            return false;
        };
        let ready = copies.free_at.max(now) + pull.duration;
        copies.free_at = ready;
        copies.copying.push_back((ready, candidate));
        copies.tally.record(now, pull.bytes, ready - now);
        true
    }

    /// The admitted hits whose pull has landed by `now`, in landing order,
    /// with their partition: they can run.
    pub(super) fn land_copies(&mut self, now: Time) -> Vec<(PartitionId, AdmissionCandidate)> {
        let Some(copies) = self.copies.as_mut() else {
            return Vec::new();
        };
        let landed = copies.copying.partition_point(|&(ready, _)| ready <= now);
        copies
            .copying
            .drain(..landed)
            .map(|(_, candidate)| (PARTITION, candidate))
            .collect()
    }

    /// The prefill tokens of the hits whose pull has not landed.
    pub(super) fn copying_tokens(&self, kv_store: &KvCacheStore) -> u64 {
        self.copies.as_ref().map_or(0, |copies| {
            remaining_tokens(
                kv_store,
                copies.copying.iter().map(|(_, candidate)| candidate),
            )
        })
    }

    // What the pipeline head drives.

    /// `request` arrived: stamp it and take what a planner queues it by.
    pub(super) fn arrive(&mut self, request: RequestId, context: &WorkerContext) -> Arrival {
        let mut store = context.requests.borrow_mut();
        let record = &mut store[request];
        let arrival_time = record.request.core.arrival_time;
        context.stamp_stage(record, arrival_time, self.stages.pending);
        if let Some(external_decode) = &mut self.external_decode {
            external_decode.accept(request, &mut record.request.definition);
        }
        let definition = &record.request.definition;
        Arrival {
            request,
            arrival_time,
            fresh_prompt_tokens: definition.prompt_tokens,
            // A handed-off request computes its first token here; the
            // decode side reserves the rest.
            output_tokens: match self.pd_handoff {
                Some(_) => definition.target_output_tokens.min(1),
                None => definition.target_output_tokens,
            },
            session_input: definition.session,
            conversation_start_time: definition.session.session_start_or(arrival_time),
        }
    }

    /// Take in the host-tier reads landed by `now`; returns the latest landing,
    /// if any landed.
    pub(crate) fn land_reads(&mut self, kv_store: &mut KvCacheStore, now: Time) -> Option<Time> {
        self.reads.land(kv_store, now)
    }

    /// Start forming a microbatch at `now`: land the reads, forget the last
    /// one's decodes.
    pub(super) fn begin_microbatch(&mut self, kv_store: &mut KvCacheStore, now: Time) {
        self.land_reads(kv_store, now);
        for decodes in &mut self.scheduled_decodes {
            decodes.clear();
        }
    }

    /// The planner is done: write the decodes and the back pass into
    /// `batch_plan`. `prefill_waiting`: the planner holds prompts it could
    /// still schedule. `false` when the microbatch carries nothing.
    pub(super) fn finish_microbatch(
        &mut self,
        kv_store: &KvCacheStore,
        batch_plan: &mut IterBatchPlan,
        prefill_waiting: bool,
    ) -> bool {
        batch_plan.reset_decode_participation(self.partitions(), false);
        let mut has_front = false;
        for (partition, decodes) in self.scheduled_decodes.iter().enumerate() {
            let partition = partition as PartitionId;
            batch_plan.select_partition_decodes(partition, decodes.clone());
            has_front |= !decodes.is_empty() || kv_store.has_prefill_admit(partition);
        }
        let Some(back) = self.back.as_mut() else {
            return has_front;
        };
        // A front that cannot run this formation (every waiting prompt blocked,
        // e.g. on KV the stash's own requests hold) counts as not pending: the
        // stash flushes rather than wait for a formation that never comes.
        let front_pending =
            has_front && (prefill_waiting || self.reads.len() > self.reads.reading());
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

    pub(crate) fn commit_microbatch(
        &mut self,
        kv_store: &mut KvCacheStore,
        now: Time,
    ) -> MicrobatchTicket {
        let num_partitions = kv_store.num_partitions() as u16;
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
            for request in kv_store.prefill_admits(PARTITION) {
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
            }
        }
        for &request in ticket.decodes.iter().flatten() {
            assert!(
                self.in_flight_decodes.insert(request),
                "request {request:?} already has a decode step in flight"
            );
        }
        for partition in 0..num_partitions {
            for request in kv_store.prefill_admits(partition) {
                ticket.chunks.push(PrefillChunk {
                    partition,
                    request,
                    chunk_tokens: 0,
                    finishes_prefill: false,
                });
            }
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

    pub(crate) fn split_back(&mut self, ticket: &mut MicrobatchTicket) -> Option<MicrobatchTicket> {
        if self.back.is_none() || ticket.has_decodes() {
            return None;
        }
        Some(MicrobatchTicket {
            back_requests: std::mem::take(&mut ticket.back_requests),
            ..MicrobatchTicket::default()
        })
    }

    pub(crate) fn complete_microbatch(
        &mut self,
        kv_store: &mut KvCacheStore,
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
        for partition in 0..kv_store.num_partitions() as u16 {
            kv_store.sample_submit(partition, at);
            if let Some(external_decode) = &mut self.external_decode {
                external_decode.hand_back(kv_store, partition, at);
            }
        }
    }

    pub(crate) fn take_handoffs(&mut self, handed_off: &mut Vec<PrefillHandoff>) {
        if let Some(pd_handoff) = &mut self.pd_handoff {
            handed_off.extend(pd_handoff.take_handed_off());
        }
    }

    pub(crate) fn take_early_handoffs(&mut self, out: &mut Vec<EarlyHandoffNote>) {
        if let Some(pd_handoff) = &mut self.pd_handoff {
            pd_handoff.take_early(out);
        }
    }

    pub(crate) fn release_handoff(
        &mut self,
        kv_store: &mut KvCacheStore,
        request: RequestId,
        at: Time,
    ) {
        self.pd_handoff
            .as_ref()
            .expect("only a PD prefill head holds a context for a decode pull")
            .release(kv_store, request, at);
    }

    pub(crate) fn accept_writeback(&mut self, writeback: DecodeWriteback) {
        self.pd_handoff
            .as_mut()
            .expect("only a PD prefill head takes a decode's context back")
            .accept_writeback(writeback);
    }

    pub(crate) fn advance_writebacks(
        &mut self,
        kv_store: &mut KvCacheStore,
        now: Time,
        done: &mut Vec<LandedWriteback>,
    ) {
        if let Some(pd_handoff) = &mut self.pd_handoff {
            pd_handoff.advance_writebacks(kv_store, now, done);
        }
    }

    pub(crate) fn next_writeback_landing(&self) -> Option<Time> {
        self.pd_handoff.as_ref()?.next_writeback_landing()
    }

    pub(crate) fn next_landing(&self) -> Option<Time> {
        self.copies
            .as_ref()
            .and_then(|copies| copies.copying.front().map(|&(ready, _)| ready))
    }

    pub(crate) fn next_landing_after(&self, now: Time) -> Option<Time> {
        let copying = &self.copies.as_ref()?.copying;
        let first = copying.partition_point(|&(ready, _)| ready <= now);
        copying.get(first).map(|&(ready, _)| ready)
    }
}
