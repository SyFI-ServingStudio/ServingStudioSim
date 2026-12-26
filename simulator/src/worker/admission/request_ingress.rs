//! How requests enter a chunked-prefill lifecycle: arriving fresh and
//! prefilled here, or handed off by a prefill instance with their prompt KV.
//!
//! An ingress is a sub-axis of [`ChunkedPrefillAdmission`](super::ChunkedPrefillAdmission),
//! like its `DecodeCompletion`: the lifecycle keeps placement (retained-prefix
//! affinity, sticky sessions, the `dp_placement` balancer), the per-rank
//! queues, decode membership, retraction and completion, so a request decodes
//! the same way whichever way it arrived. The ingress owns only what depends on
//! where requests come from:
//!
//! - the L6 message/event protocol and the stage vocabulary it is logged in;
//! - for a hand-off, the KV transfer from the prefill instance.
//!
//! [`LocalIngress`] — every request is prefilled here (colocated serving). It
//! never holds a hand-off: its `Handoff` type is uninhabited.
//!
//! [`HandoffIngress`] — PD decode. The lifecycle places a handed-off request on
//! a rank when it arrives (the same placement a fresh request gets); it waits
//! in that rank's FIFO until its whole footprint fits, reserves it there, and
//! pulls its prompt KV into the rank's own receive comm group: from a prefill
//! instance's send group, every part of this layout, recurrent state included
//! (`KvAccounting::transfer_bytes`); or, from a prefill pipeline, one gather
//! of the slices its stages hold, sized by the sender
//! (`KvSource::Slices`, `kv/shared/handoff_bytes.rs`). A head that does not fit stops only its
//! own rank. At the first formation at or after the pull lands it enters
//! decode with the prefill's first token already emitted, which the client
//! sees only now (`record_decode_takeover`), and the prefill
//! instance is told (`PullComplete`) that it may release the source KV. As with
//! vLLM's KV connector, pulls start and land on scheduling steps: the shell
//! forms a batch at each step boundary, and only then does this run. Several
//! pulls may be in flight; the cluster serializes those sharing a link.
//!
//! With a write-back (`writeback_target: sticky-prefill`,
//! [`HandoffIngress::with_writeback`]) the hand-off ingress also owns the
//! reverse transfer. A session request that came through a pull and finishes
//! decoding is not freed: its whole context (the prompt and every output but
//! the last, with the round-end state) moves into the held ledger
//! (`HandoffKv::hold`, still counted in the rank's capacity) and
//! `PdDecodeEvent::WritebackReady` asks the prefill that prefilled it to take
//! it back. The rank writes it into the prefill's DRAM at once; until its
//! `PdDecodeMsg::WritebackLanded` the context stays charged here, as the
//! source of the transfer. The request itself completes
//! at its last token, as without a write-back.
//!
//! Reading order: stage vocabulary → trait → local ingress → hand-off ingress.

use std::collections::{HashMap, VecDeque};

use crate::common::{PdStage, RequestId, Time, UnifiedStage, WorkerId};
use crate::worker::gpu_cluster::{KvSource, SharedGpuCluster, TransferId};
use crate::worker::kv::{HandoffKv, IterWorkerKv, KvStore, PrefixKv, SharedKvAccounting};
use crate::worker::shared::advance_scope::PartitionId;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{PdDecodeEvent, PdDecodeMsg, WorkerEventCommon, WorkerMsgCommon};

/// The stage codes a lifecycle stamps, in its deployment's vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LifecycleStages {
    pub pending: u16,
    pub prefill: u16,
    pub decode: u16,
    pub done: u16,
}

/// A message as the lifecycle sees it.
pub enum Inbound<H> {
    /// A request to queue and prefill here.
    Request(RequestId),
    /// A request whose prompt KV a prefill instance holds.
    Handoff(H),
    /// The prefill took in a finished request's write-back at the given time.
    WritebackLanded(RequestId, Time),
}

/// Where a chunked-prefill lifecycle's requests come from.
pub trait RequestIngress {
    type Msg;
    type Event;
    /// A hand-off not yet placed on a rank.
    type Handoff;
    const STAGES: LifecycleStages;

    fn route(msg: Self::Msg) -> Inbound<Self::Handoff>;
    fn handoff_request(handoff: &Self::Handoff) -> RequestId;
    /// Queue `handoff` on the rank the lifecycle placed it on.
    fn queue_handoff(&mut self, partition: u16, handoff: Self::Handoff, context: &WorkerContext);
    /// Hand-offs placed on `partition` whose pull has not started: they wait,
    /// as queued requests do, in the balancer's load.
    fn waiting_handoffs(&self, partition: usize) -> u32;
    /// Hand-offs whose pull has not started, on every rank.
    fn queued_handoffs(&self) -> u32;
    fn cancel_handoff(&mut self, request: RequestId) -> bool;
    /// At a formation: put the landed pulls' requests into decode (pushed to
    /// `entered_decode`), then start the pulls whose footprint fits.
    fn advance_handoffs<K: IterWorkerKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        events: &mut Vec<Self::Event>,
        entered_decode: &mut Vec<RequestId>,
        now: Time,
    );
    fn request_complete(worker: WorkerId, request: RequestId) -> Self::Event;
    /// Release a request that finished decoding on `partition`: retain its
    /// context here as its session's prefix, or, with a write-back, hold it
    /// for the prefill to take back.
    fn release_completed<K: PrefixKv + HandoffKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        request: RequestId,
        partition: PartitionId,
        events: &mut Vec<Self::Event>,
        now: Time,
    ) {
        let _ = (context, events);
        kv_store.release_retaining_prefix(request, partition, now);
    }
    /// The prefill took `request`'s write-back in at `at`: free the context
    /// held for it.
    fn writeback_landed<K: HandoffKv>(&mut self, kv_store: &mut K, request: RequestId, at: Time) {
        let _ = (kv_store, request, at);
        unreachable!("only a hand-off ingress with a write-back holds a context for one")
    }
}

/// Every request is prefilled here.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalIngress;

impl RequestIngress for LocalIngress {
    type Msg = WorkerMsgCommon;
    type Event = WorkerEventCommon;
    type Handoff = std::convert::Infallible;
    const STAGES: LifecycleStages = LifecycleStages {
        pending: UnifiedStage::Pending as u16,
        prefill: UnifiedStage::Prefill as u16,
        decode: UnifiedStage::Decode as u16,
        done: UnifiedStage::Done as u16,
    };

    fn route(msg: Self::Msg) -> Inbound<Self::Handoff> {
        let WorkerMsgCommon::Request(request) = msg;
        Inbound::Request(request)
    }

    fn handoff_request(handoff: &Self::Handoff) -> RequestId {
        match *handoff {}
    }

    fn queue_handoff(&mut self, _partition: u16, handoff: Self::Handoff, _context: &WorkerContext) {
        match handoff {}
    }

    fn waiting_handoffs(&self, _partition: usize) -> u32 {
        0
    }

    fn queued_handoffs(&self) -> u32 {
        0
    }

    fn cancel_handoff(&mut self, _request: RequestId) -> bool {
        false
    }

    fn advance_handoffs<K: IterWorkerKv>(
        &mut self,
        _kv_store: &mut K,
        _context: &WorkerContext,
        _events: &mut Vec<Self::Event>,
        _entered_decode: &mut Vec<RequestId>,
        _now: Time,
    ) {
    }

    fn request_complete(worker: WorkerId, request: RequestId) -> Self::Event {
        WorkerEventCommon::RequestComplete {
            worker,
            req: request,
        }
    }
}

/// One request handed off by a prefill instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handoff {
    request: RequestId,
    /// Where the prefill instance holds the context; `None`: an early
    /// hand-off before the prefill holds any of it.
    source: Option<KvSource>,
    /// Context tokens the prefill computed (or, early, will have): the
    /// decode's resident KV.
    context_tokens: u64,
    /// The prefill worker holding the source KV until the pull lands.
    prefill_worker: WorkerId,
    /// An early hand-off (`pd_early_handoff`): the prefill is still running
    /// and `source` holds all but its last chunk. `false`: the hand-off at
    /// the prefill's end.
    early: bool,
    /// The reservation may be made (an early hand-off before its trigger
    /// waits in the queue without reserving).
    reservable: bool,
}

#[derive(Clone, Debug)]
struct InFlightPull {
    handoff: Handoff,
    partition: u16,
    /// Its transfers not landed yet.
    transfers: Vec<TransferId>,
    /// The latest landing so far.
    landed_at: Time,
    /// An early reservation still waiting for the prefill's end, which
    /// brings the rest of the context; it cannot land before.
    awaiting_final: bool,
    /// What an early reservation has pulled; `None`: nothing yet.
    pulled: Option<KvSource>,
    /// The final hand-off's remainder is already on its way.
    rest_sent: bool,
}

/// The per-stage bytes `full` holds beyond `part`, each stage's remainder on
/// its own group; a single-group source has no parts, so its remainder is
/// `full` itself.
fn remainder_source(full: &KvSource, part: &KvSource) -> KvSource {
    match (full, part) {
        (KvSource::Slices(full), KvSource::Slices(part)) => {
            assert_eq!(
                full.len(),
                part.len(),
                "early and final hand-offs list the same stages"
            );
            KvSource::Slices(
                full.iter()
                    .zip(part.iter())
                    .map(|(&(group, all), &(part_group, some))| {
                        debug_assert_eq!(group, part_group, "a stage's slice keeps its group");
                        (group, all.saturating_sub(some))
                    })
                    .collect(),
            )
        }
        _ => full.clone(),
    }
}

/// How a PD decode worker queues hand-offs before their pull
/// (`pd_handoff_queue`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HandoffQueue {
    /// Placed on a rank on arrival (by the worker's DP placement); that
    /// rank's FIFO: a head that does not fit blocks the rank.
    #[default]
    RankFifo,
    /// Placed on a rank on arrival; any hand-off in the rank's queue that
    /// fits starts, in arrival order (a head that does not fit is skipped).
    RankBackfill,
    /// One queue per worker; the head starts on the least-active open rank
    /// it fits (rank cap and KV), else waits and blocks the queue.
    NodeFifo,
    /// One queue per worker; each hand-off in arrival order starts on the
    /// least-active open rank it fits, skipping those that fit nowhere yet.
    NodeBackfill,
}

pub const HANDOFF_QUEUE_CHOICES: [&str; 4] =
    ["rank-fifo", "rank-backfill", "node-fifo", "node-backfill"];

impl HandoffQueue {
    fn per_worker(self) -> bool {
        matches!(self, Self::NodeFifo | Self::NodeBackfill)
    }

    fn backfill(self) -> bool {
        matches!(self, Self::RankBackfill | Self::NodeBackfill)
    }
}

/// PD decode: requests arrive with their prompt KV on a prefill instance.
pub struct HandoffIngress {
    /// Per rank: placed hand-offs whose pull has not started, in arrival order.
    waiting: Vec<VecDeque<Handoff>>,
    /// Started pulls, in start order; each holds its footprint on its rank.
    in_flight: Vec<InFlightPull>,
    cluster: SharedGpuCluster,
    /// Per rank: the comm group over the rank's GPUs that receives its pulls.
    receive_group_ids: Vec<u16>,
    /// Sizes a pull: every part of the layout for the context.
    kv_accounting: SharedKvAccounting,
    /// Scratch for the pulls landing at one formation.
    landed: Vec<InFlightPull>,
    /// With a write-back: each request that entered decode through a pull,
    /// with the prefill worker that prefilled it and the context it pulled,
    /// until it finishes decoding.
    pulled: Option<HashMap<RequestId, (WorkerId, u64)>>,
    /// `pd_decode_rank_cap`: the most requests a rank decodes or pulls at
    /// once; a pull does not start on a rank at the cap.
    rank_cap: Option<u32>,
    /// `pd_handoff_queue`.
    queue: HandoffQueue,
    /// With a per-worker queue: hand-offs not yet bound to a rank, in
    /// arrival order.
    shared: VecDeque<Handoff>,
    /// Hand-offs for reserved early requests, applied at the next formation.
    updates: Vec<Handoff>,
    /// An early hand-off came: later hand-offs may update a queued or
    /// reserved one.
    has_early: bool,
}

impl HandoffIngress {
    pub(crate) fn new(
        cluster: SharedGpuCluster,
        receive_group_ids: Vec<u16>,
        kv_accounting: SharedKvAccounting,
    ) -> Self {
        assert!(
            !receive_group_ids.is_empty(),
            "a hand-off ingress needs one receive group per rank"
        );
        Self {
            waiting: vec![VecDeque::new(); receive_group_ids.len()],
            in_flight: Vec::new(),
            cluster,
            receive_group_ids,
            kv_accounting,
            landed: Vec::new(),
            pulled: None,
            rank_cap: None,
            queue: HandoffQueue::RankFifo,
            shared: VecDeque::new(),
            updates: Vec::new(),
            has_early: false,
        }
    }

    /// Queue hand-offs as `queue` (`pd_handoff_queue`).
    pub(crate) fn with_handoff_queue(mut self, queue: HandoffQueue) -> Self {
        self.queue = queue;
        self
    }

    /// Start no pull on a rank already decoding or pulling `cap` requests
    /// (`pd_decode_rank_cap`); the hand-off waits in the rank's queue.
    pub(crate) fn with_rank_cap(mut self, cap: Option<u32>) -> Self {
        self.rank_cap = cap;
        self
    }

    /// Write each finished session round's whole context back to the
    /// prefill that prefilled it (`writeback_target: sticky-prefill`).
    pub(crate) fn with_writeback(mut self) -> Self {
        self.pulled = Some(HashMap::new());
        self
    }

    fn land_pulls<K: KvStore>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        events: &mut Vec<PdDecodeEvent>,
        entered_decode: &mut Vec<RequestId>,
        now: Time,
    ) {
        self.landed.clear();
        let landed = &mut self.landed;
        let mut cluster = self.cluster.borrow_mut();
        self.in_flight.retain_mut(|pull| {
            if pull.awaiting_final {
                return true;
            }
            let landed_at = &mut pull.landed_at;
            pull.transfers.retain(|&id| match cluster.landed(id, now) {
                Some(at) => {
                    *landed_at = (*landed_at).max(at);
                    false
                }
                None => true,
            });
            let due = pull.transfers.is_empty();
            if due {
                landed.push(pull.clone());
            }
            !due
        });
        drop(cluster);
        // Landing order, then start order.
        self.landed.sort_by_key(|pull| pull.landed_at);
        for pull in &self.landed {
            let request = pull.handoff.request;
            let remaining = {
                let mut store = context.requests.borrow_mut();
                let record = &mut store[request];
                context.stamp_stage(record, pull.landed_at, PdStage::PendingDecode as u16);
                context.stamp_stage(record, now, PdStage::Decode as u16);
                record.record_decode_takeover(now);
                record
                    .request
                    .definition
                    .target_output_tokens
                    .saturating_sub(record.progress.output_tokens_emitted)
            };
            kv_store.commit_resident(
                request,
                pull.partition,
                pull.handoff.context_tokens,
                remaining,
            );
            events.push(PdDecodeEvent::PullComplete {
                worker: context.id,
                req: request,
                prefill_worker: pull.handoff.prefill_worker,
            });
            if let Some(pulled) = &mut self.pulled {
                pulled.insert(
                    request,
                    (pull.handoff.prefill_worker, pull.handoff.context_tokens),
                );
            }
            entered_decode.push(request);
        }
    }

    /// The KV `handoff` needs on a rank: its context and its outputs left.
    fn footprint_of<K: IterWorkerKv>(
        kv_store: &K,
        context: &WorkerContext,
        handoff: &Handoff,
    ) -> K::Footprint {
        let remaining = {
            let store = context.requests.borrow();
            let record = &store[handoff.request];
            record
                .request
                .definition
                .target_output_tokens
                .saturating_sub(record.progress.output_tokens_emitted)
        };
        let context_tokens =
            u32::try_from(handoff.context_tokens).expect("handed-off context exceeds u32 tokens");
        kv_store.footprint(handoff.request, context_tokens, remaining)
    }

    /// Whether `partition` is below the rank cap (`pd_decode_rank_cap`).
    fn rank_open<K: IterWorkerKv>(&self, kv_store: &K, partition: u16) -> bool {
        !self
            .rank_cap
            .is_some_and(|cap| kv_store.status_active(partition) >= cap)
    }

    /// Reserve `handoff`'s footprint on `partition` and start its pull.
    fn begin_pull<K: IterWorkerKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        handoff: Handoff,
        partition: u16,
        footprint: K::Footprint,
        now: Time,
    ) {
        kv_store.reserve(handoff.request, partition, footprint, now);
        // Reserved before the prefill holds anything: nothing to pull yet.
        let transfers = match &handoff.source {
            Some(source) => vec![self.pull(now, source, partition, handoff.context_tokens, "")],
            None => Vec::new(),
        };
        let request = handoff.request;
        self.in_flight.push(InFlightPull {
            awaiting_final: handoff.early,
            pulled: handoff.source.clone().filter(|_| handoff.early),
            rest_sent: false,
            handoff,
            partition,
            transfers,
            landed_at: now,
        });
        // An early reservation is stamped `transfer` too, at the reservation.
        let mut store = context.requests.borrow_mut();
        context.stamp_stage(&mut store[request], now, PdStage::Transfer as u16);
    }

    /// Pull `source` into `partition`'s receive group from `at`.
    fn pull(
        &self,
        at: Time,
        source: &KvSource,
        partition: u16,
        context_tokens: u64,
        tag: &str,
    ) -> TransferId {
        self.cluster.borrow_mut().submit_kv_pull(
            at,
            source,
            self.receive_group_ids[usize::from(partition)],
            || self.kv_accounting.transfer_bytes(context_tokens),
            "pd_kv_pull",
            tag,
        )
    }

    /// The final hand-off of a reserved request that has pulled a part: the
    /// prefill pushes the rest (each stage its own layers) as its last chunk
    /// leaves the pipeline, at the first token, not at this worker's next step.
    fn send_rest(&mut self, handoff: &Handoff, context: &WorkerContext) {
        let first_token = context.requests.borrow()[handoff.request]
            .telemetry
            .first_output_time;
        let position = self.in_flight.iter().position(|pull| {
            pull.awaiting_final && pull.handoff.request == handoff.request && pull.pulled.is_some()
        });
        let (Some(position), Some(at), Some(source)) = (position, first_token, &handoff.source)
        else {
            return;
        };
        let pull = &self.in_flight[position];
        let rest = remainder_source(source, pull.pulled.as_ref().unwrap());
        let transfer = self.pull(at, &rest, pull.partition, handoff.context_tokens, "final");
        let pull = &mut self.in_flight[position];
        pull.transfers.push(transfer);
        pull.rest_sent = true;
    }

    /// At a formation, a hand-off for a reserved early request: an early one
    /// bringing what the prefill now holds starts that pull if none has; the
    /// final one lets the pull land, and starts it if nothing is on its way.
    fn update_reserved(&mut self, handoff: Handoff, context: &WorkerContext, now: Time) {
        let position = self
            .in_flight
            .iter()
            .position(|pull| pull.handoff.request == handoff.request && pull.awaiting_final)
            .expect("an update for a reserved early hand-off");
        let partition = self.in_flight[position].partition;
        if handoff.early {
            if let Some(source) = handoff
                .source
                .filter(|_| self.in_flight[position].pulled.is_none())
            {
                let transfer = self.pull(now, &source, partition, handoff.context_tokens, "");
                let pull = &mut self.in_flight[position];
                pull.transfers.push(transfer);
                pull.pulled = Some(source);
            }
            return;
        }
        if !self.in_flight[position].rest_sent {
            let source = handoff
                .source
                .as_ref()
                .expect("the hand-off at the prefill's end names the context");
            let (source, tag) = match &self.in_flight[position].pulled {
                Some(part) => (remainder_source(source, part), "final"),
                None => (source.clone(), ""),
            };
            let transfer = self.pull(now, &source, partition, handoff.context_tokens, tag);
            self.in_flight[position].transfers.push(transfer);
        }
        let request = handoff.request;
        let pull = &mut self.in_flight[position];
        pull.awaiting_final = false;
        pull.handoff = handoff;
        // The prefill side stamped `pending:kv_pull` at its end, after the
        // reservation's `transfer`: the rest is in transfer again.
        let mut store = context.requests.borrow_mut();
        context.stamp_stage(&mut store[request], now, PdStage::Transfer as u16);
    }

    fn start_pulls<K: IterWorkerKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        now: Time,
    ) {
        if self.queue.per_worker() {
            return self.start_worker_pulls(kv_store, context, now);
        }
        let backfill = self.queue.backfill();
        for partition in 0..self.waiting.len() {
            let p = partition as u16;
            let mut i = 0;
            while i < self.waiting[partition].len() && self.rank_open(kv_store, p) {
                if !self.waiting[partition][i].reservable {
                    i += 1;
                    continue;
                }
                let footprint = Self::footprint_of(kv_store, context, &self.waiting[partition][i]);
                if !kv_store.fits(p, &footprint) {
                    if !backfill {
                        break;
                    }
                    i += 1;
                    continue;
                }
                let handoff = self.waiting[partition].remove(i).unwrap();
                self.begin_pull(kv_store, context, handoff, p, footprint, now);
            }
        }
    }

    /// The per-worker queue: each hand-off, in arrival order, starts on the
    /// least-active open rank it fits (lowest rank on a tie).
    fn start_worker_pulls<K: IterWorkerKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        now: Time,
    ) {
        let backfill = self.queue.backfill();
        let mut i = 0;
        while i < self.shared.len() {
            if !self.shared[i].reservable {
                i += 1;
                continue;
            }
            let footprint = Self::footprint_of(kv_store, context, &self.shared[i]);
            let best = (0..self.waiting.len() as u16)
                .filter(|&p| self.rank_open(kv_store, p) && kv_store.fits(p, &footprint))
                .min_by_key(|&p| (kv_store.status_active(p), p));
            match best {
                Some(p) => {
                    let handoff = self.shared.remove(i).unwrap();
                    self.begin_pull(kv_store, context, handoff, p, footprint, now);
                }
                None if backfill => i += 1,
                None => break,
            }
        }
    }
}

impl RequestIngress for HandoffIngress {
    type Msg = PdDecodeMsg;
    type Event = PdDecodeEvent;
    type Handoff = Handoff;
    /// A request sent here directly, or retracted from decode, is prefilled
    /// here, in the PD vocabulary.
    const STAGES: LifecycleStages = LifecycleStages {
        pending: PdStage::PendingPrefill as u16,
        prefill: PdStage::Prefill as u16,
        decode: PdStage::Decode as u16,
        done: PdStage::Done as u16,
    };

    fn route(msg: Self::Msg) -> Inbound<Self::Handoff> {
        match msg {
            PdDecodeMsg::Request(request) => Inbound::Request(request),
            PdDecodeMsg::Handoff {
                req,
                source,
                tokens,
                prefill_worker,
            } => Inbound::Handoff(Handoff {
                request: req,
                source: Some(source),
                context_tokens: tokens,
                prefill_worker,
                early: false,
                reservable: true,
            }),
            PdDecodeMsg::EarlyHandoff {
                req,
                source,
                tokens,
                prefill_worker,
                reservable,
            } => Inbound::Handoff(Handoff {
                request: req,
                source,
                context_tokens: tokens,
                prefill_worker,
                early: true,
                reservable,
            }),
            PdDecodeMsg::WritebackLanded { req, at } => Inbound::WritebackLanded(req, at),
        }
    }

    fn handoff_request(handoff: &Self::Handoff) -> RequestId {
        handoff.request
    }

    fn queue_handoff(&mut self, partition: u16, handoff: Self::Handoff, context: &WorkerContext) {
        let store = context.requests.borrow();
        let record = &store[handoff.request];
        assert!(
            record.request.definition.target_output_tokens > record.progress.output_tokens_emitted,
            "request {} was handed off with no output left to decode",
            handoff.request.0
        );
        drop(store);
        // A later hand-off of an early request: merged into its queued entry
        // (the final one replaces it, pulled whole when it starts), or, once
        // reserved, applied at the next formation.
        self.has_early |= handoff.early;
        if !self.has_early {
            // No early hand-offs: every hand-off is a new request.
        } else if let Some(queued) = self
            .shared
            .iter_mut()
            .chain(self.waiting.iter_mut().flatten())
            .find(|queued| queued.request == handoff.request)
        {
            debug_assert!(
                queued.early,
                "only an early hand-off is followed by another"
            );
            if handoff.early {
                queued.source = handoff.source.or(queued.source.take());
                queued.reservable |= handoff.reservable;
                queued.context_tokens = handoff.context_tokens;
            } else {
                *queued = handoff;
            }
            return;
        }
        if self.has_early
            && self
                .in_flight
                .iter()
                .any(|pull| pull.handoff.request == handoff.request && pull.awaiting_final)
        {
            if !handoff.early {
                self.send_rest(&handoff, context);
            }
            self.updates.push(handoff);
            return;
        }
        if self.queue.per_worker() {
            self.shared.push_back(handoff);
        } else {
            self.waiting[usize::from(partition)].push_back(handoff);
        }
    }

    fn waiting_handoffs(&self, partition: usize) -> u32 {
        u32::try_from(self.waiting[partition].len()).expect("hand-off queue exceeds u32")
    }

    fn queued_handoffs(&self) -> u32 {
        self.waiting
            .iter()
            .map(|waiting| waiting.len() as u32)
            .sum::<u32>()
            + self.shared.len() as u32
    }

    fn cancel_handoff(&mut self, request: RequestId) -> bool {
        if let Some(position) = self.shared.iter().position(|h| h.request == request) {
            self.shared.remove(position);
            return true;
        }
        for waiting in &mut self.waiting {
            if let Some(position) = waiting
                .iter()
                .position(|handoff| handoff.request == request)
            {
                waiting.remove(position);
                return true;
            }
        }
        false
    }

    fn advance_handoffs<K: IterWorkerKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        events: &mut Vec<Self::Event>,
        entered_decode: &mut Vec<RequestId>,
        now: Time,
    ) {
        for handoff in std::mem::take(&mut self.updates) {
            self.update_reserved(handoff, context, now);
        }
        self.land_pulls(kv_store, context, events, entered_decode, now);
        self.start_pulls(kv_store, context, now);
    }

    fn request_complete(worker: WorkerId, request: RequestId) -> Self::Event {
        PdDecodeEvent::RequestComplete {
            worker,
            req: request,
        }
    }

    /// With a write-back, a session request that came through a pull keeps
    /// its context held (the prompt and every output but the last, whose KV
    /// was never computed) and asks its prefill to take it back; any other
    /// request is released as without one.
    fn release_completed<K: PrefixKv + HandoffKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        request: RequestId,
        partition: PartitionId,
        events: &mut Vec<Self::Event>,
        now: Time,
    ) {
        let pulled = self
            .pulled
            .as_mut()
            .and_then(|pulled| pulled.remove(&request));
        let (session, emitted) = {
            let store = context.requests.borrow();
            let record = &store[request];
            (
                record.request.definition.session.session_id(),
                record.progress.output_tokens_emitted,
            )
        };
        let Some((prefill_worker, pulled_tokens)) = pulled.filter(|_| session.is_some()) else {
            kv_store.release_retaining_prefix(request, partition, now);
            return;
        };
        let kv_tokens = pulled_tokens + u64::from(emitted.saturating_sub(1));
        kv_store.release(request, partition);
        kv_store.hold(partition, request, kv_tokens);
        events.push(PdDecodeEvent::WritebackReady {
            worker: context.id,
            req: request,
            prefill_worker,
            kv_tokens,
            source_gid: self.receive_group_ids[usize::from(partition)],
            at: now,
        });
    }

    fn writeback_landed<K: HandoffKv>(&mut self, kv_store: &mut K, request: RequestId, at: Time) {
        kv_store.drop_handoff(request, at);
    }
}
