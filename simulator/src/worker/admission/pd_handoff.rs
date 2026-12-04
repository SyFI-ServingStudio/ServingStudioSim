//! Completion rule for the prefill side of a PD deployment: a pipeline head,
//! or an attention-DP chunked-prefill worker through its PD prefill ingress
//! (`pd_prefill_ingress.rs`). A sibling of
//! [`ExternalDecode`](super::external_decode), whose decode also runs
//! elsewhere but hands its context back at once.
//!
//! Each hand-off is held on the partition that prefilled it (a pipeline
//! head's one partition, or an attention DP rank), and the rule remembers that
//! partition: a session round's write-back lands back on it.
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
//! latest. A decode's `DecodeWriteback` waits, in arrival order, until the
//! store has room for it (`HandoffKv::has_writeback_room`: HBM's loading area,
//! shared with tier reads, or the hold fitting); the decode keeps the context
//! charged meanwhile. It then starts: each stage's slice, from the same layout
//! helper as the hand-off, is scattered from the decode rank to the stages'
//! groups (`GpuCluster::submit_kv_writeback`, kind `pd_kv_writeback`), and the
//! store holds it until it lands. At the landing the store puts the context
//! back as the session's retained prefix, superseding every older copy, or
//! drops it if a later round of the session has already been handed off; the
//! head then acknowledges it (`PipelineHeadEvent::WritebackLanded`) so the
//! decode frees its copy. `pd_release: retain` still keeps the prompt at the
//! pull: a next round arriving before the write-back lands hits the prompt.
//!
//! Landing in DRAM ([`PdHandoff::with_dram_writeback`], `writeback_landing:
//! dram`) the write-back is the RDMA write into the head's host memory a real
//! system issues: it starts at its arrival, priced by the same scatter, and
//! holds nothing on the head meanwhile (no HBM, no loading area,
//! `HandoffKv::start_dram_writeback`), so the decode never waits on the
//! head's HBM. Its landing is the DRAM write done (tier writes are free, as
//! an HBM eviction's write into DRAM is). There the round becomes the DRAM
//! tier's entry for the session (`TierChain::land_round`), DRAM making room
//! by evicting its least recently used entries down the tier chain as it
//! does for HBM's evictions, and supersedes the session's shorter copies (HBM's
//! retained prefix, each tier's); a stale round is dropped, and one no tier
//! can hold leaves the older copies in place. The next round is served by
//! the normal tier read, as any DRAM-resident prefix.
//!
//! Delta payload ([`PdHandoff::with_delta_payload`], `writeback_payload:
//! delta`). A cache that only appends per-token KV (MLA latent + indexer, no
//! recurrent state) already sits on this head up to the session's resident
//! copy (the prompt `pd_release: retain` kept, or a host tier's entry), so a
//! sticky write-back sends only the tokens past that copy
//! (`HandoffKv::session_resident_tokens` when it starts) plus the per-request
//! state ([`StageHandoffBytes::delta_bytes_at`]); with nothing resident it
//! sends the whole context. Only the bytes on the wire change: the landing
//! still makes the whole round the session's copy (HBM's retained prefix, or
//! the DRAM tier's entry), as if the head stitched its resident prefix to the
//! delta. That stitch (an HBM or SSD prefix copied into the DRAM entry) is
//! not priced; tier writes are free anyway.
//!
//! With a shared DRAM pool ([`PdHandoff::with_pool_writeback`],
//! `writeback_target: shared-pool`) the round goes to the pool instead, still
//! through the head that prefilled it, which keeps the session's latest
//! request. Nothing waits: the pool makes room by its own LRU, so the decode
//! never waits on a head's HBM area (the phase-4 circular wait, a decode
//! holding its copy until a head's loading area frees while the head waits on
//! that decode, cannot form). A stale round (a later one of the session was
//! handed off) and one larger than any segment are acknowledged at once.
//! Otherwise the store prices the write from the decode rank to the segment
//! (`HandoffKv::start_pool_writeback`) and, at the landing, the round
//! supersedes the session's shorter copies here and pool-wide
//! (`HandoffKv::invalidate_older_copies`); the landing carries the session
//! and tokens so L6 invalidates the other heads' HBM copies too.
//!
//! Pending cap ([`PendingCap`], `pd_max_pending_kv_fraction`). A sticky
//! write-back landing in HBM waits on HBM's loading area, and the decode
//! keeps its copy meanwhile, so the head must not let its own requests close
//! that area for good. The head's *pending* KV is what it has committed to requests not yet
//! released to the decode: its reservations (running prefills), its held
//! hand-offs (`HandoffKv::committed_kv_units`), and for each request whose
//! tier read has started (reading or landed, not yet admitted; `FreshReads`)
//! the larger of its whole footprint and what its read holds. Retained
//! prefixes are evictable and not pending; write-backs land without waiting
//! on anything and are not either.
//! A new request is admitted, or its tier read started, only while pending
//! plus its footprint stays within the limit, or when nothing is pending (a
//! request larger than the limit then runs alone). Landed reads, running
//! prefills and write-backs are never gated.
//!
//! The default limit is the capacity less HBM's loading area `A`
//! ([`KvCacheStore::pending_kv_limit`](crate::worker::kv::KvCacheStore)).
//! Invariant: `pending <= capacity - A` whenever more than one request is
//! pending. Why the phase-4 circular wait cannot form: a write-back waits only
//! while the area holds something. Reads and write-backs in flight land on
//! their own, so a lasting wait needs the area full of landed reads whose
//! requests admission refuses. The front one, `x`, is refused only if
//! `promised + max(held, A) + footprint(x) > capacity`. With no write-back in
//! flight `held` is the hand-offs plus the other reads' holds, each counted
//! in pending at least at its hold, so `promised + held + footprint(x) <= pending <=
//! capacity - A`, and `promised + A + footprint(x) <= capacity` likewise: `x`
//! fits, is admitted (the cap does not gate it), and gives its area share
//! back. So the area drains, and a write-back starts and lands, freeing the
//! decode, which can then pull and release the head's hand-offs. Without a
//! loading area (unstaged write-backs wait for their hold to fit) the default
//! limit is the whole capacity and the cap adds nothing.
//!
//! A write-back landing in DRAM or the pool waits on nothing on the head, so
//! the decode's copies free on their own and the wait cannot form: as without
//! a write-back, there is no default limit (`pd_max_pending_kv_fraction` still
//! sets one).

use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use crate::common::{IdMap, RequestId, Time, WorkerId};
use crate::worker::config::PdRelease;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::{HandBack, HandoffKv, StageHandoffBytes, WritebackRoom};
use crate::worker::shared::advance_scope::PartitionId;
use crate::worker::types::DecodeWriteback;

/// A PD prefill head's pending KV against its limit, for one formation
/// (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingCap {
    limit: u64,
    pending: u64,
}

impl PendingCap {
    /// Commit `units` more if pending stays within the limit or nothing is
    /// pending yet; otherwise commit nothing.
    pub(super) fn take(&mut self, units: u64) -> bool {
        if self.pending > 0 && self.pending + units > self.limit {
            return false;
        }
        self.pending += units;
        true
    }
}

/// One request handed off to a PD decode pool, until the shell emits it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillHandoff {
    pub request: RequestId,
    /// The partition holding the context.
    pub partition: PartitionId,
    pub kv_tokens: u64,
    /// Each stage's slice of the context, in stage order.
    pub stage_bytes: Rc<[u64]>,
}

/// A decode's write-back that is done here: landed, or dropped because it
/// could never fit. The decode holding the context may free it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LandedWriteback {
    pub request: RequestId,
    pub decode_worker: WorkerId,
    pub at: Time,
    /// A pool write-back that became the session's current context: its
    /// session and tokens, superseding shorter copies on every head.
    pub supersedes: Option<(u32, u64)>,
}

#[derive(Debug)]
pub(crate) struct PdHandoff {
    release: PdRelease,
    stage_bytes: StageHandoffBytes,
    /// Handed off in the microbatch being completed, not yet emitted.
    handed_off: Vec<PrefillHandoff>,
    /// Taking the decode's write-backs back in; `None` without.
    writeback: Option<PdWriteback>,
    /// The bound on pending KV units; `None`: unbounded.
    pending_limit: Option<u64>,
}

/// The write-back side of [`PdHandoff`].
struct PdWriteback {
    cluster: SharedGpuCluster,
    /// Each handed-off session request's round and the partition that
    /// prefilled it, until its write-back starts.
    rounds: IdMap<RequestId, (HandBack, PartitionId)>,
    /// Each session's latest handed-off request: only its write-back is the
    /// session's current context.
    latest: HashMap<u32, RequestId>,
    /// Write-backs waiting for room, in arrival order, each with whether it
    /// has waited (it then starts when room appears, not at its arrival).
    waiting: VecDeque<(DecodeWriteback, bool)>,
    /// Started write-backs: the decode worker to acknowledge, the session,
    /// and the context's tokens.
    in_flight: IdMap<RequestId, (WorkerId, u32, u64)>,
    landing: Landing,
    /// Send only the tokens this head does not still hold
    /// (`writeback_payload: delta`; module docs).
    delta: bool,
}

/// Where [`PdWriteback`] lands a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Landing {
    /// This head's HBM (`writeback_landing: hbm`), once there is room.
    Hbm,
    /// This head's DRAM tier (`writeback_landing: dram`), at once.
    Dram,
    /// The shared DRAM pool (`writeback_target: shared-pool`), at once.
    Pool,
}

impl std::fmt::Debug for PdWriteback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdWriteback")
            .field("rounds", &self.rounds.len())
            .field("waiting", &self.waiting.len())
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
            pending_limit: None,
        }
    }

    /// Bound the head's pending KV by `limit` units (module docs).
    pub(crate) fn with_pending_limit(mut self, limit: u64) -> Self {
        self.pending_limit = Some(limit);
        self
    }

    #[cfg(test)]
    pub(crate) fn without_pending_limit(mut self) -> Self {
        self.pending_limit = None;
        self
    }

    /// This formation's pending cap: the store's committed KV (tier reads'
    /// holds included) plus `reading_units`, what the whole footprints of the
    /// requests whose tier reads have started exceed their holds by; `None`
    /// when unbounded.
    pub(super) fn pending_cap<K: HandoffKv>(
        &self,
        kv_store: &K,
        partition: PartitionId,
        reading_units: u64,
    ) -> Option<PendingCap> {
        self.pending_limit.map(|limit| PendingCap {
            limit,
            pending: kv_store.committed_kv_units(partition) + reading_units,
        })
    }

    /// Take each finished session round's context back from the decode,
    /// scattered over `cluster` to the stages.
    pub(crate) fn with_writeback(mut self, cluster: SharedGpuCluster) -> Self {
        self.writeback = Some(PdWriteback {
            cluster,
            rounds: IdMap::default(),
            latest: HashMap::new(),
            waiting: VecDeque::new(),
            in_flight: IdMap::default(),
            landing: Landing::Hbm,
            delta: false,
        });
        self
    }

    /// Take each finished session round's context back into this head's
    /// DRAM tier (`writeback_landing: dram`), scattered over `cluster` to the
    /// stages as [`Self::with_writeback`]'s.
    pub(crate) fn with_dram_writeback(self, cluster: SharedGpuCluster) -> Self {
        let mut this = self.with_writeback(cluster);
        this.writeback.as_mut().unwrap().landing = Landing::Dram;
        this
    }

    /// Send only the context this head does not still hold
    /// (`writeback_payload: delta`): a sticky write-back's slices shrink to
    /// the tokens past the session's longest resident copy here (module
    /// docs). Needs a sticky write-back (HBM or DRAM landing).
    pub(crate) fn with_delta_payload(mut self) -> Self {
        let writeback = self
            .writeback
            .as_mut()
            .expect("a delta payload trims a write-back");
        assert!(
            writeback.landing != Landing::Pool,
            "a delta payload trims a sticky write-back, not a pool write-back"
        );
        writeback.delta = true;
        self
    }

    /// Take each finished session round's context into the shared DRAM pool,
    /// priced from the decode rank to the segment over `cluster`.
    pub(crate) fn with_pool_writeback(self, cluster: SharedGpuCluster) -> Self {
        let mut this = self.with_writeback(cluster);
        this.writeback.as_mut().unwrap().landing = Landing::Pool;
        this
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
                writeback.rounds.insert(request, (round, partition));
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

    /// The partition a write-back of `request` would land on: the one that
    /// prefilled it, while its round waits to be taken back.
    pub(crate) fn round_partition(&self, request: RequestId) -> Option<PartitionId> {
        let writeback = self.writeback.as_ref()?;
        writeback
            .rounds
            .get(&request)
            .map(|&(_, partition)| partition)
    }

    /// Queue a decode's write-back of a round handed off here.
    pub(crate) fn accept_writeback(&mut self, writeback: DecodeWriteback) {
        self.writeback
            .as_mut()
            .expect("only a PD prefill head with a write-back takes a decode's context back")
            .waiting
            .push_back((writeback, false));
    }

    /// Put back the write-backs landed by `now`, pushing each to `done`,
    /// then start the waiting ones, in order, while the store has room on the
    /// partition that prefilled each.
    pub(crate) fn advance_writebacks<K: HandoffKv>(
        &mut self,
        kv_store: &mut K,
        now: Time,
        done: &mut Vec<LandedWriteback>,
    ) {
        let Some(writeback) = &mut self.writeback else {
            return;
        };
        for (request, at) in kv_store.take_landed_writebacks(now) {
            let (decode_worker, session, tokens) = writeback
                .in_flight
                .remove(&request)
                .expect("a landed write-back was started here");
            let current = writeback.latest.get(&session) == Some(&request);
            if current {
                writeback.latest.remove(&session);
            }
            let pooled = writeback.landing == Landing::Pool;
            let supersedes = (pooled && current).then_some((session, tokens));
            kv_store.restore_writeback(request, current, at);
            done.push(LandedWriteback {
                request,
                decode_worker,
                at,
                supersedes,
            });
        }
        if writeback.landing == Landing::Pool {
            while let Some((front, _)) = writeback.waiting.pop_front() {
                let round = writeback.rounds.remove(&front.req);
                let current = round.is_some_and(|(round, _)| {
                    writeback.latest.get(&round.session_id()) == Some(&front.req)
                });
                let ready = match round {
                    Some((round, partition)) if current => kv_store.start_pool_writeback(
                        partition,
                        front.req,
                        round,
                        front.kv_tokens,
                        front.source_gid,
                        front.at,
                    ),
                    _ => None,
                };
                match (ready, round) {
                    (Some(_), Some((round, _))) => {
                        writeback.in_flight.insert(
                            front.req,
                            (front.decode_worker, round.session_id(), front.kv_tokens),
                        );
                    }
                    _ => done.push(LandedWriteback {
                        request: front.req,
                        decode_worker: front.decode_worker,
                        at: front.at,
                        supersedes: None,
                    }),
                }
            }
            return;
        }
        while let Some((front, waited)) = writeback.waiting.front() {
            let round = writeback.rounds.get(&front.req).copied();
            let room = match round {
                // DRAM takes it as it lands, holding nothing meanwhile.
                Some(_) if writeback.landing == Landing::Dram => WritebackRoom::Start,
                Some((_, partition)) => kv_store.has_writeback_room(partition, front.kv_tokens),
                // Not a session round handed off here: nothing to take back.
                None => WritebackRoom::Never,
            };
            match room {
                WritebackRoom::Wait => {
                    for (_, waited) in &mut writeback.waiting {
                        *waited = true;
                    }
                    break;
                }
                WritebackRoom::Never => {
                    let (front, waited) = writeback.waiting.pop_front().unwrap();
                    writeback.rounds.remove(&front.req);
                    done.push(LandedWriteback {
                        request: front.req,
                        decode_worker: front.decode_worker,
                        at: if waited { now } else { front.at },
                        supersedes: None,
                    });
                }
                WritebackRoom::Start => {
                    let start = if *waited { now } else { front.at };
                    let (front, _) = writeback.waiting.pop_front().unwrap();
                    let (round, partition) = round.expect("a write-back with room has a round");
                    writeback.rounds.remove(&front.req);
                    let stage_bytes = match writeback.delta {
                        false => self.stage_bytes.bytes_at(front.kv_tokens),
                        true => {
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
                    // The request id tags its rows in `raw/gpu_cluster.parquet`,
                    // so a write-back's duration and bytes can be read per request.
                    let ready = writeback.cluster.borrow_mut().submit_kv_writeback(
                        start,
                        front.source_gid,
                        &destinations,
                        "pd_kv_writeback",
                        &format!("req{}", front.req.0),
                    );
                    if writeback.landing == Landing::Dram {
                        kv_store.start_dram_writeback(
                            partition,
                            front.req,
                            round,
                            front.kv_tokens,
                            ready,
                        );
                    } else {
                        kv_store.start_writeback(
                            partition,
                            front.req,
                            round,
                            front.kv_tokens,
                            ready,
                            start,
                        );
                    }
                    writeback.in_flight.insert(
                        front.req,
                        (front.decode_worker, round.session_id(), front.kv_tokens),
                    );
                }
            }
        }
    }

    /// When the next write-back lands; `None` without a write-back.
    pub(crate) fn next_writeback_landing<K: HandoffKv>(&self, kv_store: &K) -> Option<Time> {
        self.writeback.as_ref()?;
        kv_store.next_writeback_landing()
    }
}
