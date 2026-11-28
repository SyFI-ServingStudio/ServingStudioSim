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
//! it back. The prefill pulls it from the rank's group when it has room; until
//! its `PdDecodeMsg::WritebackLanded` the context stays charged here, which is
//! the write-back's back-pressure on the decode. The request itself completes
//! at its last token, as without a write-back.
//!
//! [`PdPrefillIngress`](super::pd_prefill_ingress::PdPrefillIngress) — the
//! prefill side of PD. Requests arrive fresh, as with [`LocalIngress`], but
//! leave at their first token: the ingress holds a finished prompt's
//! context on its rank for the decode side's pull
//! ([`RequestIngress::HANDS_OFF_PREFILLS`]), and with a write-back takes the
//! decode's finished rounds back into that rank (`pd_prefill_ingress.rs`).
//!
//! Reading order: stage vocabulary → trait → local ingress → hand-off ingress.

use std::collections::{HashMap, VecDeque};

use crate::common::{PdStage, RequestId, Time, UnifiedStage, WorkerId};
use crate::worker::gpu_cluster::{KvSource, SharedGpuCluster};
use crate::worker::kv::{HandoffKv, KvStore, PrefixKv, SharedKvAccounting};
use crate::worker::shared::advance_scope::PartitionId;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{
    DecodeWriteback, PdDecodeEvent, PdDecodeMsg, WorkerEventCommon, WorkerMsgCommon,
};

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
    /// PD prefill: the decode side's pull of the request's held context
    /// landed at the given time.
    ReleaseKv(RequestId, Time),
    /// PD prefill: a decode sends a finished round's context back.
    Writeback(DecodeWriteback),
}

/// Where a chunked-prefill lifecycle's requests come from.
pub trait RequestIngress {
    type Msg;
    type Event;
    /// A hand-off not yet placed on a rank.
    type Handoff;
    const STAGES: LifecycleStages;

    /// Whether a request that finishes its prefill here with outputs left
    /// leaves for a decode elsewhere ([`Self::hand_off_prefilled`]) instead
    /// of decoding here. Such a lifecycle stamps `STAGES.decode` at the
    /// hand-off: its requests' decode here is the wait for the pull.
    const HANDS_OFF_PREFILLS: bool = false;

    fn route(msg: Self::Msg) -> Inbound<Self::Handoff>;
    fn handoff_request(handoff: &Self::Handoff) -> RequestId;
    /// Output tokens a fresh request reserves KV for here: every one, or,
    /// when prefills are handed off, only the first, which the prefill
    /// computes (the decode side reserves the rest).
    fn reserved_output_tokens(target_output_tokens: u32) -> u32 {
        match Self::HANDS_OFF_PREFILLS {
            true => target_output_tokens.min(1),
            false => target_output_tokens,
        }
    }
    /// Hold a finished prompt's `kv_tokens` of context on `partition` for the
    /// decode side's pull; the hand-off is emitted by
    /// [`Self::emit_handed_off`]. Only when [`Self::HANDS_OFF_PREFILLS`].
    fn hand_off_prefilled<K: HandoffKv>(
        &mut self,
        kv_store: &mut K,
        request: RequestId,
        partition: PartitionId,
        kv_tokens: u64,
    ) {
        let _ = (kv_store, request, partition, kv_tokens);
        unreachable!("only a PD prefill ingress hands a prefilled request off")
    }
    /// Emit the hand-offs since the last call, in hand-off order.
    fn emit_handed_off(&mut self, worker: WorkerId, events: &mut Vec<Self::Event>) {
        let _ = (worker, events);
    }
    /// The decode side pulled `request`'s held context at `at`.
    fn release_handoff<K: HandoffKv>(&mut self, kv_store: &mut K, request: RequestId, at: Time) {
        let _ = (kv_store, request, at);
        unreachable!("only a PD prefill ingress holds a context for a decode pull")
    }
    /// Queue a decode's write-back of a round prefilled here.
    fn accept_writeback(&mut self, writeback: DecodeWriteback) {
        let _ = writeback;
        unreachable!("only a PD prefill ingress takes a decode's context back")
    }
    /// When the ingress next needs a formation without new work: the next
    /// write-back landing; `None` for none.
    fn next_landing<K: HandoffKv>(&self, kv_store: &K) -> Option<Time> {
        let _ = kv_store;
        None
    }
    /// Queue `handoff` on the rank the lifecycle placed it on.
    fn queue_handoff(&mut self, partition: u16, handoff: Self::Handoff, context: &WorkerContext);
    /// Hand-offs placed on `partition` whose pull has not started: they wait,
    /// as queued requests do, in the balancer's load.
    fn waiting_handoffs(&self, partition: usize) -> u32;
    /// Context tokens of the hand-offs queued for or pulling into
    /// `partition` (the `least-kv-tokens` placement's arriving load).
    fn pending_handoff_tokens(&self, _partition: usize) -> u64 {
        0
    }
    /// Hand-offs whose pull has not started, on every rank.
    fn queued_handoffs(&self) -> u32;
    fn cancel_handoff(&mut self, request: RequestId) -> bool;
    /// At a formation: put the landed pulls' requests into decode (pushed to
    /// `entered_decode`), then start the pulls whose footprint fits. A PD
    /// prefill ingress lands and starts its write-backs here instead.
    fn advance_handoffs<K: HandoffKv>(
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

    fn advance_handoffs<K: HandoffKv>(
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
    /// Where the prefill instance holds the context.
    source: KvSource,
    /// Context tokens the prefill computed: the decode's resident KV.
    context_tokens: u64,
    /// The prefill worker holding the source KV until the pull lands.
    prefill_worker: WorkerId,
}

#[derive(Clone, Debug)]
struct InFlightPull {
    handoff: Handoff,
    partition: u16,
    pull_end: Time,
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
        }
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
        self.in_flight.retain(|pull| {
            let due = pull.pull_end <= now;
            if due {
                landed.push(pull.clone());
            }
            !due
        });
        // Landing order, then start order.
        self.landed.sort_by_key(|pull| pull.pull_end);
        for pull in &self.landed {
            let request = pull.handoff.request;
            let remaining = {
                let mut store = context.requests.borrow_mut();
                let record = &mut store[request];
                context.stamp_stage(record, pull.pull_end, PdStage::PendingDecode as u16);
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

    fn start_pulls<K: HandoffKv>(&mut self, kv_store: &mut K, context: &WorkerContext, now: Time) {
        for (partition, waiting) in self.waiting.iter_mut().enumerate() {
            let partition = partition as u16;
            while let Some(handoff) = waiting.front() {
                if self
                    .rank_cap
                    .is_some_and(|cap| kv_store.status_active(partition) >= cap)
                {
                    break;
                }
                let remaining = {
                    let store = context.requests.borrow();
                    let record = &store[handoff.request];
                    record
                        .request
                        .definition
                        .target_output_tokens
                        .saturating_sub(record.progress.output_tokens_emitted)
                };
                let context_tokens = u32::try_from(handoff.context_tokens)
                    .expect("handed-off context exceeds u32 tokens");
                let footprint = kv_store.footprint(handoff.request, context_tokens, remaining);
                if !kv_store.fits(partition, &footprint) {
                    break;
                }
                let handoff = waiting.pop_front().unwrap();
                kv_store.reserve(handoff.request, partition, footprint, now);
                let pull_end = self.cluster.borrow_mut().submit_kv_pull(
                    now,
                    &handoff.source,
                    self.receive_group_ids[usize::from(partition)],
                    || self.kv_accounting.transfer_bytes(handoff.context_tokens),
                    "pd_kv_pull",
                    "",
                );
                let request = handoff.request;
                self.in_flight.push(InFlightPull {
                    handoff,
                    partition,
                    pull_end,
                });
                let mut store = context.requests.borrow_mut();
                context.stamp_stage(&mut store[request], now, PdStage::Transfer as u16);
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
                source,
                context_tokens: tokens,
                prefill_worker,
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
        self.waiting[usize::from(partition)].push_back(handoff);
    }

    fn waiting_handoffs(&self, partition: usize) -> u32 {
        u32::try_from(self.waiting[partition].len()).expect("hand-off queue exceeds u32")
    }

    fn pending_handoff_tokens(&self, partition: usize) -> u64 {
        let waiting: u64 = self.waiting[partition]
            .iter()
            .map(|h| h.context_tokens)
            .sum();
        let pulling: u64 = self
            .in_flight
            .iter()
            .filter(|pull| usize::from(pull.partition) == partition)
            .map(|pull| pull.handoff.context_tokens)
            .sum();
        waiting + pulling
    }

    fn queued_handoffs(&self) -> u32 {
        self.waiting
            .iter()
            .map(|waiting| waiting.len() as u32)
            .sum()
    }

    fn cancel_handoff(&mut self, request: RequestId) -> bool {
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

    fn advance_handoffs<K: HandoffKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        events: &mut Vec<Self::Event>,
        entered_decode: &mut Vec<RequestId>,
        now: Time,
    ) {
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
