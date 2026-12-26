//! Completion rule for a pipeline head that is the prefill side of a PD
//! deployment: a sibling of [`ExternalDecode`](super::external_decode), whose
//! decode also runs elsewhere but hands its context back at once.
//!
//! Here the decode side pulls the context first. A request whose prompt left
//! the last stage with its first token, and has outputs left, is handed off:
//! its context stays held on the pipeline (counted in capacity, no longer a
//! running request, `HandoffKv::hold`) and a `PrefillDone` carries what the
//! decode needs: the context tokens and each stage's slice of them
//! ([`StageHandoffBytes`]). When the decode side's pull lands it releases the
//! hold (`PipelineHeadMsg::ReleaseKv`), and the pipeline keeps the prompt's
//! context as the session's retained prefix ([`PdRelease::Retain`]: HBM, then
//! the host tiers as a finished round) or frees it ([`PdRelease::Drop`]). A
//! request with one output token completes here.
//!
//! With a write-back ([`PdHandoff::with_writeback`], `writeback_target:
//! sticky-prefill`) the decode returns each finished session round's whole
//! context (prompt and output KV, with the round-end state) to this head,
//! which prefilled it; the next round of the session comes back here (L6
//! keeps sessions on their pipeline), so it hits prompt and outputs instead of
//! the prompt alone. The rule remembers each handed-off session request's
//! round (`HandoffKv::writeback_round`) and which request is each session's
//! latest. A decode's `DecodeWriteback` starts at its arrival: each stage's
//! slice, from the same layout helper as the hand-off, is scattered from the
//! decode rank to the stages' groups (`GpuCluster::submit_kv_writeback`, kind
//! `pd_kv_writeback`, tagged with the request), the RDMA write into the head's
//! host memory a real system issues. It holds nothing on the head meanwhile,
//! so the decode never waits on the head's HBM; the decode keeps its copy
//! until the landing. At the landing the store puts the round into the head's
//! DRAM tier, superseding the session's shorter copies, or drops it if a
//! later round of the session has already been handed off
//! (`HandoffKv::restore_writeback`); the head then acknowledges it
//! (`PipelineHeadEvent::WritebackLanded`) so the decode frees its copy. The
//! DRAM write itself is not priced, as an HBM eviction's write into DRAM is
//! not. `pd_release: retain` still keeps the prompt at the pull: a next round
//! arriving before the write-back lands hits the prompt.
//!
//! With `writeback_payload: delta` a write-back sends only what this head
//! lacks: each stage's growth past the session's longest copy resident here
//! when it starts (`HandoffKv::session_resident_tokens`: the prompt
//! `pd_release: retain` kept, or a tier's entry), plus the per-request state
//! ([`StageHandoffBytes::delta_bytes_at`]); with nothing resident, the whole
//! context. That is what an append-only cache (per-token KV) needs; a cache
//! whose state is not append-only (a recurrent state) still sends its state,
//! its per-request part. Only the bytes on the wire change: the landing still
//! makes the whole round the DRAM tier's entry, as if the head stitched its
//! resident prefix to the delta, a host-side copy left unpriced as tier
//! writes are.

use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use crate::common::{RequestId, Time, WorkerId};
use crate::worker::config::{PdRelease, WritebackPayload};
use crate::worker::gpu_cluster::{SharedGpuCluster, TransferId};
use crate::worker::kv::{HandBack, HandoffKv, StageHandoffBytes};
use crate::worker::shared::advance_scope::PartitionId;
use crate::worker::types::DecodeWriteback;

/// One request handed off to a PD decode pool, until the shell emits it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillHandoff {
    pub request: RequestId,
    /// The rank of every stage that holds it.
    pub partition: PartitionId,
    pub kv_tokens: u64,
    /// Each stage's slice of the context, in stage order.
    pub stage_bytes: Rc<[u64]>,
}

/// A decode's write-back that is done here: landed, or dropped because it
/// returns no session round handed off here. The decode holding the context
/// may free it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LandedWriteback {
    pub request: RequestId,
    pub decode_worker: WorkerId,
    pub at: Time,
}

/// A request whose last prefill chunk a microbatch carries
/// (`pd_early_handoff`): the whole context the pipeline will hand off, and
/// each stage's slice of what it holds already (all but that chunk).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EarlyHandoffNote {
    pub request: RequestId,
    pub partition: PartitionId,
    pub kv_tokens: u64,
    pub ready_stage_bytes: Rc<[u64]>,
}

#[derive(Debug)]
pub(crate) struct PdHandoff {
    release: PdRelease,
    stage_bytes: StageHandoffBytes,
    /// Handed off in the microbatch being completed, not yet emitted.
    handed_off: Vec<PrefillHandoff>,
    /// Taking the decode's write-backs back in; `None` without.
    writeback: Option<PdWriteback>,
    /// Last chunks noted at commit, not yet taken; `None`: no early
    /// hand-off.
    early: Option<Vec<EarlyHandoffNote>>,
}

/// The write-back side of [`PdHandoff`].
struct PdWriteback {
    cluster: SharedGpuCluster,
    payload: WritebackPayload,
    /// Each handed-off session request's round and the partition holding it,
    /// until its write-back starts: the write-back lands there, or where late
    /// binding has moved the session.
    rounds: HashMap<RequestId, (PartitionId, HandBack)>,
    /// Each session's latest handed-off request: only its write-back is the
    /// session's current context.
    latest: HashMap<u32, RequestId>,
    /// Write-backs arrived since the last advance, in arrival order.
    arrived: VecDeque<DecodeWriteback>,
    /// Started write-backs' transfers.
    transfers: Vec<(TransferId, RequestId)>,
    /// Started write-backs: the decode worker to acknowledge, and the session.
    in_flight: HashMap<RequestId, (WorkerId, u32)>,
}

impl std::fmt::Debug for PdWriteback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdWriteback")
            .field("rounds", &self.rounds.len())
            .field("arrived", &self.arrived.len())
            .field("in_flight", &self.in_flight.len())
            .finish()
    }
}

impl PdHandoff {
    pub(crate) fn new(release: PdRelease, stage_bytes: StageHandoffBytes) -> Self {
        Self {
            release,
            stage_bytes,
            handed_off: Vec::new(),
            writeback: None,
            early: None,
        }
    }

    /// Take each finished session round's context back from the decode,
    /// scattered over `cluster` to the stages, sending `payload`.
    pub(crate) fn with_writeback(
        mut self,
        cluster: SharedGpuCluster,
        payload: WritebackPayload,
    ) -> Self {
        self.writeback = Some(PdWriteback {
            cluster,
            payload,
            rounds: HashMap::new(),
            latest: HashMap::new(),
            arrived: VecDeque::new(),
            transfers: Vec::new(),
            in_flight: HashMap::new(),
        });
        self
    }

    /// Note each request's last prefill chunk when its microbatch is
    /// committed (`pd_early_handoff`).
    pub(crate) fn with_early(mut self) -> Self {
        self.early = Some(Vec::new());
        self
    }

    /// A committed microbatch carries `request`'s last chunk: the pipeline
    /// will hold `kv_tokens`, of which `ready_tokens` now.
    pub(crate) fn note_last_chunk(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        kv_tokens: u64,
        ready_tokens: u64,
    ) {
        if let Some(early) = &mut self.early {
            early.push(EarlyHandoffNote {
                request,
                partition,
                kv_tokens,
                ready_stage_bytes: self.stage_bytes.bytes_at(ready_tokens),
            });
        }
    }

    pub(crate) fn take_early(&mut self, out: &mut Vec<EarlyHandoffNote>) {
        if let Some(early) = &mut self.early {
            out.append(early);
        }
    }

    /// Hold `request`'s `kv_tokens` of context for the decode side's pull.
    pub(crate) fn hand_off<K: HandoffKv>(
        &mut self,
        kv_store: &mut K,
        request: RequestId,
        partition: PartitionId,
        kv_tokens: u64,
    ) {
        if let Some(writeback) = &mut self.writeback {
            if let Some(round) = kv_store.writeback_round(request) {
                writeback.rounds.insert(request, (partition, round));
                writeback.latest.insert(round.session_id(), request);
            }
        }
        kv_store.hold(partition, request, kv_tokens);
        self.handed_off.push(PrefillHandoff {
            request,
            partition,
            kv_tokens,
            stage_bytes: self.stage_bytes.bytes_at(kv_tokens),
        });
    }

    /// The hand-offs since the last call, in completion order.
    pub(crate) fn take_handed_off(&mut self) -> std::vec::Drain<'_, PrefillHandoff> {
        self.handed_off.drain(..)
    }

    /// The decode side pulled `request`'s context: release its hold.
    pub(crate) fn release<K: HandoffKv>(&self, kv_store: &mut K, request: RequestId, at: Time) {
        match self.release {
            PdRelease::Retain => kv_store.complete_handoff(request, at),
            PdRelease::Drop => kv_store.drop_handoff(request, at),
        }
    }

    /// Queue a decode's write-back of a round handed off here.
    pub(crate) fn accept_writeback(&mut self, writeback: DecodeWriteback) {
        self.writeback
            .as_mut()
            .expect("only a PD prefill head with a write-back takes a decode's context back")
            .arrived
            .push_back(writeback);
    }

    /// Put back the write-backs landed by `now`, pushing each to `done`,
    /// then start the ones that arrived, each at its arrival.
    pub(crate) fn advance_writebacks<K: HandoffKv>(
        &mut self,
        kv_store: &mut K,
        now: Time,
        done: &mut Vec<LandedWriteback>,
    ) {
        let Some(writeback) = &mut self.writeback else {
            return;
        };
        let mut landed: Vec<(Time, RequestId)> = Vec::new();
        let mut cluster = writeback.cluster.borrow_mut();
        writeback
            .transfers
            .retain(|&(transfer, request)| match cluster.landed(transfer, now) {
                Some(at) => {
                    landed.push((at, request));
                    false
                }
                None => true,
            });
        drop(cluster);
        landed.sort_unstable();
        for (at, request) in landed {
            let (decode_worker, session) = writeback
                .in_flight
                .remove(&request)
                .expect("a landed write-back was started here");
            let current = writeback.latest.get(&session) == Some(&request);
            if current {
                writeback.latest.remove(&session);
            }
            kv_store.restore_writeback(request, current, at);
            done.push(LandedWriteback {
                request,
                decode_worker,
                at,
            });
        }
        while let Some(front) = writeback.arrived.pop_front() {
            // Not a session round handed off here: nothing to take back.
            let Some((partition, round)) = writeback.rounds.remove(&front.req) else {
                done.push(LandedWriteback {
                    request: front.req,
                    decode_worker: front.decode_worker,
                    at: front.at,
                });
                continue;
            };
            let stage_bytes = match writeback.payload {
                WritebackPayload::Full => self.stage_bytes.bytes_at(front.kv_tokens),
                WritebackPayload::Delta => {
                    let resident = kv_store.session_resident_tokens(
                        partition,
                        round.session_id(),
                        front.kv_tokens,
                    );
                    self.stage_bytes.delta_bytes_at(front.kv_tokens, resident)
                }
            };
            assert_eq!(
                stage_bytes.len(),
                front.stage_groups.len(),
                "a write-back sends one slice to each stage"
            );
            let destinations: Vec<(u16, u64)> = front
                .stage_groups
                .iter()
                .copied()
                .zip(stage_bytes.iter().copied())
                .collect();
            // The request id tags its rows in `raw/gpu_cluster.parquet`, so a
            // write-back's duration and bytes can be read per request.
            let transfer = writeback.cluster.borrow_mut().submit_kv_writeback(
                front.at,
                front.source_gid,
                &destinations,
                "pd_kv_writeback",
                &format!("req{}", front.req.0),
            );
            writeback.transfers.push((transfer, front.req));
            kv_store.start_writeback(partition, front.req, round, front.kv_tokens);
            writeback
                .in_flight
                .insert(front.req, (front.decode_worker, round.session_id()));
        }
    }

    /// Before when no write-back in flight can land; `None` without one.
    pub(crate) fn next_writeback_landing(&self) -> Option<Time> {
        let writeback = self.writeback.as_ref()?;
        let cluster = writeback.cluster.borrow();
        let transfers = writeback.transfers.iter();
        transfers
            .map(|&(transfer, _)| cluster.earliest_landing(transfer))
            .min()
    }
}
