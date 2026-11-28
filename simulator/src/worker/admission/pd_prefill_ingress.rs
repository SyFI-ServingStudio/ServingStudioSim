//! The prefill side of PD as a chunked-prefill ingress: requests arrive fresh
//! and leave at their first token.
//!
//! A [`RequestIngress`] beside [`LocalIngress`](super::request_ingress::LocalIngress)
//! and [`HandoffIngress`](super::request_ingress::HandoffIngress). The
//! lifecycle (`ChunkedPrefillAdmission`) still owns placement over the
//! attention DP ranks (retained-prefix affinity, sticky sessions with host
//! tiers, the `dp_placement` balancer), the per-rank queues, chunking, the
//! prefill budget and the tier reads, exactly as on a colocated worker. This
//! ingress owns what differs on a PD prefill instance:
//!
//! - the PD prefill protocol (`PdPrefillMsg` / `PdPrefillEvent`) and its stage
//!   vocabulary, in which this lifecycle's "decode" is the wait for the pull
//!   (`PdStage::PrefillDoneAwaitPull`);
//! - KV for a fresh request covers its prompt and first token only
//!   ([`RequestIngress::reserved_output_tokens`]); the decode side reserves the
//!   rest;
//! - the exit: a prompt that finishes with outputs left is held on its rank
//!   ([`PdHandoff`], `HandoffKv::hold`, still counted in the rank's capacity)
//!   and handed off as `PrefillDone`, whose source is the one slice the rank's
//!   send group holds, sized by this side's layout (`StageHandoffBytes` with
//!   the rank's layout as its one stage), as a pipeline's stages size theirs.
//!   The decode side's `ReleaseKv` releases the hold (`pd_release`: retain the
//!   prompt as the session's prefix on that rank, or drop it). A request with
//!   one output token completes here;
//! - with a write-back, the decode's finished rounds: each lands on the rank
//!   that prefilled it ([`PdHandoff::round_partition`]), scattered from the
//!   decode rank to that rank's group (`pd_kv_writeback`), in HBM or, with
//!   `writeback_landing: dram`, in the rank's DRAM tier. Sessions stay on
//!   their rank with tiers, so the next round reads it there.
//!
//! No decode iterations run here: a held request is in no decode membership,
//! so every batch is prefill only.

use std::rc::Rc;

use crate::common::{PdStage, RequestId, Time, WorkerId};
use crate::worker::gpu_cluster::KvSource;
use crate::worker::kv::HandoffKv;
use crate::worker::shared::advance_scope::PartitionId;
use crate::worker::shared::context::WorkerContext;
use crate::worker::types::{DecodeWriteback, PdPrefillEvent, PdPrefillMsg};

use super::pd_handoff::{LandedWriteback, PdHandoff};
use super::request_ingress::{Inbound, LifecycleStages, RequestIngress};

/// PD prefill: fresh requests, handed off at their first token.
#[derive(Debug)]
pub struct PdPrefillIngress {
    handoff: PdHandoff,
    /// Per rank: the comm group over the rank's GPUs that sends its
    /// hand-offs and receives its write-backs.
    send_group_ids: Vec<u16>,
    /// Scratch for the write-backs one formation lands.
    landed: Vec<LandedWriteback>,
}

impl PdPrefillIngress {
    pub(crate) fn new(handoff: PdHandoff, send_group_ids: Vec<u16>) -> Self {
        assert!(
            !send_group_ids.is_empty(),
            "a PD prefill ingress needs one send group per rank"
        );
        Self {
            handoff,
            send_group_ids,
            landed: Vec::new(),
        }
    }
}

impl RequestIngress for PdPrefillIngress {
    type Msg = PdPrefillMsg;
    type Event = PdPrefillEvent;
    type Handoff = std::convert::Infallible;
    const STAGES: LifecycleStages = LifecycleStages {
        pending: PdStage::PendingPrefill as u16,
        prefill: PdStage::Prefill as u16,
        decode: PdStage::PrefillDoneAwaitPull as u16,
        done: PdStage::Done as u16,
    };
    const HANDS_OFF_PREFILLS: bool = true;

    fn route(msg: Self::Msg) -> Inbound<Self::Handoff> {
        match msg {
            PdPrefillMsg::Request(request) => Inbound::Request(request),
            PdPrefillMsg::ReleaseKv { req, at } => Inbound::ReleaseKv(req, at),
            PdPrefillMsg::Writeback(writeback) => Inbound::Writeback(writeback),
        }
    }

    fn handoff_request(handoff: &Self::Handoff) -> RequestId {
        match *handoff {}
    }

    fn hand_off_prefilled<K: HandoffKv>(
        &mut self,
        kv_store: &mut K,
        request: RequestId,
        partition: PartitionId,
        kv_tokens: u64,
    ) {
        self.handoff
            .hand_off(kv_store, request, partition, kv_tokens);
    }

    fn emit_handed_off(&mut self, worker: WorkerId, events: &mut Vec<Self::Event>) {
        for handoff in self.handoff.take_handed_off() {
            debug_assert_eq!(handoff.stage_bytes.len(), 1, "a rank sends one slice");
            let send_gid = self.send_group_ids[usize::from(handoff.partition)];
            events.push(PdPrefillEvent::PrefillDone {
                worker,
                req: handoff.request,
                source: KvSource::Slices(Rc::from([(send_gid, handoff.stage_bytes[0])])),
                kv_tokens: handoff.kv_tokens,
            });
        }
    }

    fn release_handoff<K: HandoffKv>(&mut self, kv_store: &mut K, request: RequestId, at: Time) {
        self.handoff.release(kv_store, request, at);
    }

    /// The round lands on the rank that prefilled it: that rank's group
    /// receives it. A write-back with no round here (not a session's, or
    /// superseded) is acknowledged without a transfer.
    fn accept_writeback(&mut self, mut writeback: DecodeWriteback) {
        writeback.stage_groups = match self.handoff.round_partition(writeback.req) {
            Some(partition) => Rc::from([self.send_group_ids[usize::from(partition)]]),
            None => Rc::from([]),
        };
        self.handoff.accept_writeback(writeback);
    }

    fn next_landing<K: HandoffKv>(&self, kv_store: &K) -> Option<Time> {
        self.handoff.next_writeback_landing(kv_store)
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

    fn queue_handoff(&mut self, _partition: u16, handoff: Self::Handoff, _context: &WorkerContext) {
        match handoff {}
    }

    /// Land the write-backs due by `now` (acknowledged to their decodes),
    /// then start the waiting ones.
    fn advance_handoffs<K: HandoffKv>(
        &mut self,
        kv_store: &mut K,
        context: &WorkerContext,
        events: &mut Vec<Self::Event>,
        _entered_decode: &mut Vec<RequestId>,
        now: Time,
    ) {
        self.landed.clear();
        self.handoff
            .advance_writebacks(kv_store, now, &mut self.landed);
        for landed in self.landed.drain(..) {
            debug_assert!(
                landed.supersedes.is_none(),
                "a rank's write-back is never a shared-pool one"
            );
            events.push(PdPrefillEvent::WritebackLanded {
                worker: context.id,
                req: landed.request,
                decode_worker: landed.decode_worker,
                at: landed.at,
            });
        }
    }

    fn request_complete(worker: WorkerId, request: RequestId) -> Self::Event {
        PdPrefillEvent::RequestComplete {
            worker,
            req: request,
        }
    }
}
