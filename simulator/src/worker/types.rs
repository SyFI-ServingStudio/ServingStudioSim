//! Shared L5 worker vocabulary — the iter-wise FSM scaffolding plus the L6-facing
//! message / event / status / config types reused by every iter-wise worker
//! (`BareboneWorker`, `HpUnifiedWorker`, `PdPrefillWorker`, `PdDecodeWorker`) and
//! the [`IterWorker`](crate::worker::iter_worker::IterWorker) trait.
//!
//! These used to live in the former monolithic barebone worker file. They have a
//! neutral home here so no concrete cadence shell owns the shared protocol
//! vocabulary.

use std::rc::Rc;

use crate::arch::contract::UnifiedArchInput;
use crate::common::{RequestId, Time, WorkerId};
use crate::worker::admission::LoadBalance;
use crate::worker::gpu_cluster::KvSource;

// ── FSM types ────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerFsmState {
    Idle,
    Active,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterCursor {
    NotStarted,
    Computing,
    Done,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchFsmState {
    pub cursor: IterCursor,
    pub compute_end: Time,
}

/// Shell-owned composition of one whole-model iteration.
///
/// KV membership remains authoritative in the KV axis. This plan only states
/// whether each partition's resident decode requests participate in the
/// current iteration, so a prefill-only scheduler can leave those requests
/// resident without charging or advancing them. A pipeline head narrows that
/// to a selected subset: requests whose previous step is still in flight on a
/// later stage stay resident but sit the microbatch out.
#[derive(Clone, Debug, Default)]
pub struct IterBatchPlan {
    decode_participation: Vec<bool>,
    /// Per partition, sorted: the only resident decodes that run when the
    /// partition participates. `None` means all of them.
    selected_decodes: Vec<Option<Vec<RequestId>>>,
    /// The deferred back pass this step runs (back batching); copied into
    /// [`crate::arch::contract::UnifiedArchInput::back_pass`].
    pub back_pass: Option<Vec<Vec<(u32, u32)>>>,
    /// The prefill chunks whose DSA layers run context-parallel over every
    /// attention DP rank this step, in formation order; empty unless the
    /// worker runs DSA context parallel. Execution splits each over the ranks.
    pub dsa_cp: Vec<DsaCpPlanned>,
}

/// One prefill chunk admission placed context-parallel
/// ([`IterBatchPlan::dsa_cp`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsaCpPlanned {
    /// The request's KV partition; the chunk is one of its prefill admits.
    pub owner: u16,
    pub request: RequestId,
    /// Prefix tokens the owner broadcasts to the other ranks first.
    pub broadcast_prefix_tokens: u32,
}

impl IterBatchPlan {
    pub(crate) fn reset_decode_participation(&mut self, num_partitions: usize, participates: bool) {
        self.decode_participation.clear();
        self.decode_participation
            .resize(num_partitions, participates);
        self.selected_decodes.clear();
        self.selected_decodes.resize(num_partitions, None);
    }

    pub(crate) fn set_partition_runs_decode(&mut self, partition: u16, runs_decode: bool) {
        let entry = self
            .decode_participation
            .get_mut(usize::from(partition))
            .expect("batch plan partition must exist");
        *entry = runs_decode;
    }

    /// Run only `requests` among the partition's resident decodes.
    pub(crate) fn select_partition_decodes(
        &mut self,
        partition: u16,
        mut requests: Vec<RequestId>,
    ) {
        self.set_partition_runs_decode(partition, !requests.is_empty());
        requests.sort_unstable();
        self.selected_decodes[usize::from(partition)] = Some(requests);
    }

    pub(crate) fn partition_runs_decode(&self, partition: u16) -> bool {
        self.decode_participation
            .get(usize::from(partition))
            .copied()
            .expect("batch plan partition must exist")
    }

    /// Whether resident decode `request` runs, given its partition participates.
    pub(crate) fn decode_member_runs(&self, partition: u16, request: RequestId) -> bool {
        match &self.selected_decodes[usize::from(partition)] {
            None => true,
            Some(selected) => selected.binary_search(&request).is_ok(),
        }
    }
}

// ── Messages / events (L6 interface) ──────────────────────────────────────────
//
// Each worker carries its own `type Msg` / `type Event` (associated types on
// `IterWorker`), so adding a new worker with role-specific messages or events
// never forces a change to existing workers' files. Workers that have NO role-
// specific traffic (barebone, HP) use `WorkerMsgCommon` / `WorkerEventCommon`
// directly; PD prefill / PD decode each have their own flat enum that inlines
// the universal `Request` / `RequestComplete` variant alongside the role-
// specific ones. Flat (not nested) — a new universal message would touch each
// flat enum once, but every call site is single-level (no `::Common(...)`).

/// Universal request admission. Worker types that have no role-specific
/// messages (`BareboneWorker`, `HpUnifiedWorker`) use this as their `Msg`
/// directly; PD workers inline the `Request` variant in their own enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerMsgCommon {
    Request(RequestId),
}

/// Universal completion event. Worker types that have no role-specific events
/// (`BareboneWorker`, `HpUnifiedWorker`) use this as their `Event` directly;
/// PD workers inline the `RequestComplete` variant in their own enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerEventCommon {
    RequestComplete { worker: WorkerId, req: RequestId },
}

/// PD prefill worker's full message set: the universal `Request` (inlined,
/// single-level), the decode-side ack `ReleaseKv` that lets it drop a held KV
/// reservation, and, with a write-back, the decode's finished round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdPrefillMsg {
    /// Admit a new request — same shape as the universal `Request` (kept
    /// flat so call sites are single-level).
    Request(RequestId),
    /// Decode → prefill ack: a request's KV has fully landed at the decode
    /// side, so this prefill worker can drop its held reservation. Routed by
    /// L6 from a `PdDecodeEvent::PullComplete` to the originating prefill
    /// worker by `WorkerId` (*not* placement-chosen) — only that worker
    /// holds the request's KV slot.
    ReleaseKv { req: RequestId, at: Time },
    /// Write-back (`writeback_target: sticky-prefill`): the decode finished a
    /// round this worker prefilled and sends its whole context back. Routed
    /// by L6 from `PdDecodeEvent::WritebackReady`; the worker fills in its
    /// own destination group (`stage_groups`), the rank that prefilled it.
    Writeback(DecodeWriteback),
}

/// PD prefill worker's full event set: the universal `RequestComplete`
/// (inlined; single-token requests finish on prefill) plus the handoff signal
/// that L6 forwards to the decode pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdPrefillEvent {
    /// Universal completion (inlined). Single-token requests finish at the
    /// prefill worker; multi-token requests emit `PrefillDone` instead and
    /// hand off to decode.
    RequestComplete { worker: WorkerId, req: RequestId },
    /// A PD prefill worker finished a request's prefill; L6 hands it off to a
    /// decode pool. `source` is where the sender holds the KV: its comm group
    /// (registered at prefill worker construction; the receiver sizes the
    /// pull), or the slices it sizes itself, such as the one slice of an
    /// attention DP rank's group; `kv_tokens` is the request's KV token count
    /// produced by prefill (resident prefix plus recomputed prefix/fresh
    /// prompt). Together they let L6 build the matching `PdDecodeMsg::Handoff`
    /// without re-deriving it from the request definition.
    PrefillDone {
        worker: WorkerId,
        req: RequestId,
        source: KvSource,
        kv_tokens: u64,
    },
    /// Write-back: `req`'s write-back landed at `at` and `decode_worker`,
    /// which holds its context, may free it (`PdDecodeMsg::WritebackLanded`).
    WritebackLanded {
        worker: WorkerId,
        req: RequestId,
        decode_worker: WorkerId,
        at: Time,
    },
}

/// PD decode worker's full message set: the universal `Request` (inlined) plus
/// the prefill-side handoff that admits an already-prefilled request and
/// triggers the KV pull from the sender's comm group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdDecodeMsg {
    /// Admit a new request — same shape as the universal `Request` (kept
    /// flat so call sites are single-level).
    Request(RequestId),
    /// PD handoff: this decode pool admits an already-prefilled request and must
    /// pull its KV from the sender's comm group. Only the sender side is in the
    /// wire message — the destination is the receiving decode worker's own
    /// pre-registered comm group, which it already knows; the worker fills its
    /// `recv_gid` in when assembling the internal `TransferPlan`.
    Handoff {
        req: RequestId,
        /// Where the prefill side holds the KV: one sender comm group
        /// (registered at prefill worker construction), or a pipeline's
        /// per-stage slices with their bytes.
        source: KvSource,
        /// Total KV **tokens** produced by prefill and transferred for this
        /// request. From a single sender group the decode side converts them
        /// to wire bytes with its KV accounting's `transfer_bytes`; slices
        /// carry the sender's bytes ([`GpuCluster::submit_kv_pull`]).
        ///
        /// [`GpuCluster::submit_kv_pull`]: crate::worker::GpuCluster::submit_kv_pull
        tokens: u64,
        /// The prefill worker that holds this request's KV until the pull
        /// completes. Carried through the decode worker's pending-pull → in-
        /// flight lifecycle so the worker can later ack the prefill side
        /// (`PdPrefillMsg::ReleaseKv`) and let it free its held capacity.
        prefill_worker: WorkerId,
    },
    /// Write-back (`writeback_target: sticky-prefill`): the prefill side took
    /// in `req`'s write-back at `at`, so the decode may free the context it
    /// held for it. Routed by L6 from `PipelineHeadEvent::WritebackLanded` or
    /// `PdPrefillEvent::WritebackLanded`.
    WritebackLanded { req: RequestId, at: Time },
}

/// PD decode worker's full event set: the universal `RequestComplete` (inlined)
/// plus the pull-landed ack that triggers `ReleaseKv` back to the source
/// prefill worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdDecodeEvent {
    /// Universal completion (inlined). The decode worker finishes a request
    /// after emitting all its output tokens.
    RequestComplete { worker: WorkerId, req: RequestId },
    /// A PD decode worker's pull just landed — the corresponding prefill worker
    /// can drop its held KV. `worker` is the decode worker (the emitter);
    /// `prefill_worker` is the target prefill worker, copied from the pull's
    /// `TransferPlan` so L6 can route the ack without consulting the request store.
    PullComplete {
        worker: WorkerId,
        req: RequestId,
        prefill_worker: WorkerId,
    },
    /// Write-back (`writeback_target: sticky-prefill`): `req` finished
    /// decoding and the decode holds its whole context, `kv_tokens` (its
    /// prompt and every output but the last) with the round-end state, until
    /// `prefill_worker`, which prefilled it, has taken it back from the
    /// decode rank's group `source_gid` (`PdDecodeMsg::WritebackLanded`).
    /// `at`: when the decode finished it.
    WritebackReady {
        worker: WorkerId,
        req: RequestId,
        prefill_worker: WorkerId,
        kv_tokens: u64,
        source_gid: u16,
        at: Time,
    },
}

// ── Universal-request ergonomics ──────────────────────────────────────────────
//
// `From<RequestId>` on every Msg enum lets the pool controller's universal
// `admit(rid)` convenience build the right concrete `W::Msg` via `rid.into()`,
// without each call site naming the variant.

impl From<RequestId> for WorkerMsgCommon {
    fn from(req: RequestId) -> Self {
        Self::Request(req)
    }
}
impl From<RequestId> for PdPrefillMsg {
    fn from(req: RequestId) -> Self {
        Self::Request(req)
    }
}
impl From<RequestId> for PdDecodeMsg {
    fn from(req: RequestId) -> Self {
        Self::Request(req)
    }
}

// ── PD transfer vocabulary ────────────────────────────────────────────────────

/// Fully-resolved transfer plan used inside a decode worker's pending-pull
/// queue. Sender side comes off the incoming `Handoff` message; destination
/// side is the receiving decode worker's own comm-group id (pre-resolved at
/// construction). `prefill_worker` is the owner of the held KV at the source
/// side, threaded through so the decode worker can ack the prefill side once
/// the pull lands. `tokens` is the wire KV count; from a single sender group
/// `cluster.submit_kv_pull` sends its `transfer_bytes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferPlan {
    pub source: KvSource,
    pub recv_gid: u16,
    pub tokens: u64,
    pub prefill_worker: WorkerId,
}

// ── layer-wise AFD vocabulary (disagg attn / ffn workers) ──────────────────────
//
// AFD splits a decoder layer at the attn/ffn boundary into two worker pools.
// **attn-initiated**: a request enters the ATTN pool first (KV-locality placement),
// the attn worker reserves its KV and locally picks a slot, and the slot's entry
// into layer-0 emits an `IterStart` that the controller aggregates to trigger the
// ffn prolog (embed + layer-0 QKV). The per-layer handshake is **slot-addressed**:
// the ffn produces a layer's QKV and the controller signals the attn worker via
// `ReadyNotification { slot }`; the attn worker computes that slot's attention and
// emits `AttnLayerOutputsReady { slot }`, which the controller aggregates across all
// workers (same slot ⇒ same layer, lockstep) into one big ffn batch. Flat enums,
// matching the PD style above. Cross-worker alignment is by SLOT INDEX + layer
// (lockstep), never by request — which request sits in which slot is each worker's
// own local choice. A few fields (per-shard byte split) are provisional.

/// Attn worker messages. A request is first `Admit`ted (KV reservation + a locally-
/// chosen slot); the worker announces the slot's iteration via the `IterStart`
/// event when it reaches layer-0, and the micro-batch then enters the pull/compute
/// pipeline via `ReadyNotification` (layer-0 QKV from the prolog and every later
/// layer's QKV are the SAME slot-addressed message). An empty slot stays dormant at
/// layer 0 (no `ReadyNotification`, no churn) until requests are admitted into it.
/// L6 passes ids only — the worker reads the shared store for requested
/// prompt/output work and durable token progress, while its `KvStore` tracks
/// runtime KV state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnWorkerMsg {
    /// KV-admit: the attn pool placed `req` on this worker (KV locality); the worker
    /// reserves its KV and picks a local slot. Per-request (admitted once). Pure —
    /// it carries NO QKV (the prolog is attn-initiated via `IterStart`). The worker
    /// reads `prompt_tokens` / `target_output_tokens` from the typed request —
    /// hence id only.
    Admit { req: RequestId },
    /// ffn→attn per-layer handshake and the worker's ONLY compute entry: layer
    /// `layer`'s QKV for the micro-batch in slot `slot` is ready to pull from
    /// `send_gid`. `bytes` is the ffn's producer-computed handoff size — the attn
    /// side reads it, never recomputes (it lacks `ffn_to_attn_bytes_per_token`).
    /// The notification is **slot-addressed**: the attn worker owns slot assignment,
    /// stamps the slot tag on its `IterStart` / `AttnLayerOutputsReady`, and L6 echoes
    /// it here so the worker routes the handshake to its slot in O(1) — no request
    /// set on the wire (the slot already knows its local members). Covers layer 0
    /// (from the prolog) through the last layer uniformly.
    ReadyNotification {
        slot: u8,
        layer: u16,
        send_gid: u16,
        bytes: u64,
    },
    /// The attn pool's per-layer flush barrier completed for `slot` at `layer`: every
    /// worker in the pool reported that `(slot, layer)`, so this worker may advance
    /// its slot one layer. It is the release for a slot parked in `AwaitFlush` after
    /// emitting its `AttnLayerOutputsReady` — the gate that keeps a slot (especially an
    /// EMPTY one, vacuously `input_ready`) from bursting through every layer in one
    /// tick ahead of the pool's lockstep. One layer advanced per `SlotFlushed`.
    SlotFlushed { slot: u8, layer: u16 },
    /// Drop `req`'s KV (the ffn Terminal completed it; the flow routes the release
    /// here). Per-request; the worker tracks its own KV count.
    Release { req: RequestId, at: Time },
}

/// Attn worker events. The attn worker is a pure attention+KV engine — it has NO
/// completion semantics (it never sees `decode_len` or token counts), so it emits
/// no `RequestComplete`. Iteration completion is decided by the ffn Terminal
/// (`FfnWorkerEvent::IterComplete { completed }`); the flow then sends this worker
/// an `AttnWorkerMsg::Release` to drop the KV (no ack event needed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttnWorkerEvent {
    /// PD-for-AFD only: the initial prompt-KV pull landed on the attention
    /// worker. The three-pool flow routes this acknowledgement back to the
    /// originating prefill worker so it can release its held reservation. The
    /// normal colocated AFD worker never emits this variant.
    KvPullComplete {
        worker: WorkerId,
        req: RequestId,
        prefill_worker: WorkerId,
    },
    /// A slot reached layer-0 and is reporting the layer-(-1) start boundary for a
    /// new iteration. `reqs` may be empty; empty reports are how shards with no local
    /// tokens participate in the all-worker Bootstrap barrier. The controller
    /// aggregates same-slot `IterStart`s across workers into one ffn prolog
    /// (PRE_ATTN), whose layer-0 QKV returns as `ReadyNotification { slot, 0 }`.
    /// Emitted exactly once per iteration (guarded by the worker's `iter_announced`).
    /// `worker` attributes it (events from all workers share one sink).
    IterStart {
        worker: WorkerId,
        slot: u8,
        reqs: Vec<RequestId>,
        /// Query tokens for this worker's slot: resolved prefill compute for a
        /// fresh request, otherwise one token per decode request.
        tokens: u64,
    },
    /// This micro-batch finished `layer`'s attention; the ffn side pulls `bytes`
    /// (= `attn_to_ffn_bytes_per_token × tokens`, producer-computed here) from
    /// `send_gid` (this shard's recv/send endpoint). Carries `slot` (the micro-batch's
    /// slot tag, which L6 echoes back in the next `ReadyNotification` to keep the
    /// handshake slot-addressed) and `reqs` (so L6 aggregates whose output is ready;
    /// empty for an empty slot's lockstep completion). Batch-granular.
    ///
    /// `tokens` is this shard's query-token count for the batch (prefill = resolved
    /// compute tokens, decode = 1 per request; 0 for an empty lockstep slot) — the same
    /// `batch_query_tokens` the compute cost is keyed off. L6 uses it to split the
    /// ffn→attn QKV scatter by each shard's token share (the exact dual of the summed
    /// attn→ffn `bytes` pull), so the split is by tokens directly, not by the
    /// `attn_to_ffn`-scaled `bytes`.
    AttnLayerOutputsReady {
        worker: WorkerId,
        slot: u8,
        reqs: Vec<RequestId>,
        tokens: u64,
        layer: u16,
        send_gid: u16,
        bytes: u64,
    },
}

/// Which ffn section(s) a task computes. The `downstream` attn layer is derived:
/// `Bootstrap → 0`, `Bridge{upstream} → upstream + 1`, `Terminal → none`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnTaskKind {
    /// embed + pre_attn(0); feeds attn layer 0. Input is local (no pull).
    Bootstrap,
    /// post_attn(upstream) + fused pre_attn(upstream+1); feeds attn layer upstream+1.
    Bridge { upstream: u16 },
    /// post_attn(last) + epilogue; emits the iteration's output token.
    Terminal,
}

/// Whether a request has more decode iterations after a Terminal task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterEndState {
    MoreWork,
    Complete,
}

/// One producer chunk for an attn→ffn input pull. The attn worker owns `send_gid`
/// because it registered the source comm group; the attn pool only preserves the
/// per-worker source list while aggregating the layer barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FfnPullSource {
    pub send_gid: u16,
    pub bytes: u64,
}

/// One unit of ffn work: a micro-batch's section for one layer step. `reqs` is the
/// **total** workload — the flat request set, NOT pre-grouped. The worker (L5) owns
/// the DP-shard partition and builds the L4 `FfnArchInput` itself. `tokens` is an
/// L5-produced query count that L6 only sums while aggregating attention shards;
/// L6 never re-derives it from the request store or constructs arch vocabulary.
/// `pull_sources` are the source chunks for the attn→ffn input pull (empty for
/// Bootstrap, whose input is local). `slot` is the pipeline slot the controller
/// aggregated this batch from; the worker echoes it back on the resulting event so
/// L6 routes the QKV / token without re-deriving it. Built by the AFD ffn pool (L6).
#[derive(Clone, Debug)]
pub struct FfnTask {
    pub kind: FfnTaskKind,
    pub slot: u8,
    pub reqs: Vec<RequestId>,
    pub pull_sources: Vec<FfnPullSource>,
    /// Total query tokens for this batch (prefill = resolved compute tokens,
    /// decode = 1 each) — the workload size that drives the FFN cost and the
    /// ffn→attn handoff bytes. `IterStart` supplies the Bootstrap count;
    /// `AttnLayerOutputsReady` supplies Bridge/Terminal counts. The controller
    /// only aggregates those L5 facts, so the FFN worker never guesses a prefix
    /// hit or re-reads prompt lengths from the request store.
    pub tokens: u64,
}

/// Ffn worker message set: a single `Task` (the pool composes the batch + token
/// groups, so there is no degenerate `From<RequestId>` admit).
#[derive(Clone, Debug)]
pub enum FfnWorkerMsg {
    Task(FfnTask),
}

/// Ffn worker event set. The two variants mirror the two distinct downstream
/// actions (PD-style: distinct action → distinct variant), so each carries only
/// its own payload — no dead fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FfnWorkerEvent {
    /// A Bootstrap/Bridge section finished: its QKV output is ready for the
    /// downstream attn layer to pull (`out_bytes` from `out_send_gid`). The worker
    /// stays layer-graph-agnostic — L6 maps `kind` to the downstream attn layer
    /// (`Bootstrap → 0`, `Bridge{upstream} → upstream + 1`) and uses `slot` (echoed
    /// from the task) to scatter the QKV back to that slot. `kind` is never
    /// `Terminal` here (the worker emits `IterComplete` for that).
    SectionReady {
        worker: WorkerId,
        slot: u8,
        kind: FfnTaskKind,
        reqs: Vec<RequestId>,
        out_send_gid: u16,
        out_bytes: u64,
    },
    /// A Terminal section finished: the iteration's output token was emitted for
    /// every request in `reqs` (the micro-batch from `slot`). `completed` lists those
    /// that hit `decode_len` this iteration (the rest loop back for another decode —
    /// the attn slot wraps to layer-0 and re-announces via `IterStart`).
    IterComplete {
        worker: WorkerId,
        slot: u8,
        reqs: Vec<RequestId>,
        completed: Vec<RequestId>,
    },
}

// ── Pipeline-parallel protocol ───────────────────────────────────────────────

/// One microbatch's activations moving from one pipeline stage to the next.
///
/// The head stage lowers the batch once; every stage costs its own layers on the
/// same shared `input`. `send_gid` and `ready_at` say where and when the previous
/// stage's output is resident, so the receiving stage submits its own pull.
#[derive(Clone, Debug)]
pub struct PipelineMicrobatch {
    /// Head-local sequence number. Every stage logs its cost under this
    /// iteration id, so one microbatch's rows line up across stage cost logs.
    pub id: u64,
    pub input: Rc<UnifiedArchInput>,
    pub activation_bytes: u64,
    pub send_gid: u16,
    pub ready_at: Time,
}

/// A PD decode's write-back of one finished round, as L6 routes it to the
/// pipeline head that prefilled the round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeWriteback {
    pub req: RequestId,
    /// Context tokens written back: the prompt and every output but the last.
    pub kv_tokens: u64,
    /// The decode rank's comm group the context is sent from.
    pub source_gid: u16,
    /// Each stage's comm group, stage 0 first: stage `s` receives its own
    /// layers' slice.
    pub stage_groups: Rc<[u16]>,
    /// The decode worker holding the context until the write-back lands.
    pub decode_worker: WorkerId,
    /// When the decode finished the round.
    pub at: Time,
}

/// Pipeline head (stage 0) message set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineHeadMsg {
    Request(RequestId),
    /// Microbatch `microbatch` left the last stage at `at`.
    MicrobatchExit {
        microbatch: u64,
        at: Time,
    },
    /// PD prefill head: the decode side's pull of `req` landed at `at`, so the
    /// pipeline may release the context it held for it. Routed by L6 from a
    /// `PdDecodeEvent::PullComplete` to the head that emitted `PrefillDone`.
    ReleaseKv {
        req: RequestId,
        at: Time,
    },
    /// PD prefill head with a write-back: the decode finished a round it
    /// prefilled and sends its whole context back to the stages. Routed by
    /// L6 from `PdDecodeEvent::WritebackReady`.
    Writeback(DecodeWriteback),
    /// PD prefill head in a shared DRAM pool: another head's pool write-back
    /// of `req` made `tokens` context tokens `session`'s current context at
    /// `at`; drop the shorter copies here. Routed by L6 from a
    /// `WritebackLanded` whose `supersedes` is set, to every other head.
    InvalidateSession {
        req: RequestId,
        session: u32,
        tokens: u64,
        at: Time,
    },
}

/// Pipeline head event set.
#[derive(Clone, Debug)]
pub enum PipelineHeadEvent {
    /// Stage 0 finished the microbatch; L6 hands it to stage 1.
    MicrobatchLaunched {
        worker: WorkerId,
        microbatch: PipelineMicrobatch,
    },
    RequestComplete {
        worker: WorkerId,
        req: RequestId,
    },
    /// PD prefill head: `req`'s prompt left the last stage with its first
    /// token, and the pipeline holds its `kv_tokens` of context until the
    /// decode side acknowledges the pull (`PipelineHeadMsg::ReleaseKv`). Each
    /// stage holds only its own layers: `stage_bytes[s]` is what stage `s`
    /// sends, so L6 pairs it with that stage's send group.
    PrefillDone {
        worker: WorkerId,
        req: RequestId,
        kv_tokens: u64,
        stage_bytes: Rc<[u64]>,
    },
    /// PD prefill head with a write-back: `req`'s write-back landed at `at`
    /// and the decode worker holding its context may free it
    /// (`PdDecodeMsg::WritebackLanded`).
    WritebackLanded {
        worker: WorkerId,
        req: RequestId,
        decode_worker: WorkerId,
        at: Time,
        /// A shared-pool write-back that became its session's current
        /// context: the session and its tokens, for L6 to invalidate the
        /// shorter copies on the other heads.
        supersedes: Option<(u32, u64)>,
    },
}

/// Pipeline follower stage message set.
#[derive(Clone, Debug)]
pub enum PipelineStageMsg {
    Microbatch(PipelineMicrobatch),
}

/// Pipeline follower stage event set.
#[derive(Clone, Debug)]
pub enum PipelineStageEvent {
    /// This stage finished the microbatch. `microbatch.send_gid`/`ready_at` now
    /// name this stage's output; L6 hands it to the next stage, or reports the
    /// exit to the head when this was the last stage.
    StageDone {
        worker: WorkerId,
        microbatch: PipelineMicrobatch,
    },
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WorkerStatus {
    pub queued_requests: u32,
    pub active_requests: u32,
}

// ── Config ──────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub balance: LoadBalance,
    /// This worker's KV-cache memory allowance in bytes (its GPU's attention
    /// budget). Same per-worker tier as `gpu_name`; times the attention shard
    /// count it is one KV partition's budget, which the arch's
    /// `kv_cache_layout` turns into capacity units.
    pub attn_kv_bytes: u64,
    /// Mirror of `io.log_output_token_times`: when off, decodes do not build the
    /// per-token timestamp array (the hot-path cost on saturated runs). Threaded
    /// to `RequestRecord::record_token` / `record_first_token`.
    pub log_output_token_times: bool,
    /// Mirror of `io.log_stage_transitions`: when off, `record_stage` still
    /// tracks `current_stage` but never appends to the per-request stage timeline.
    /// Threaded to `RequestRecord::record_stage` at each queue/worker transition.
    pub log_stage_transitions: bool,
    /// Mirror of `io.kv_log_stride`: the per-worker `KvSampler` emits one
    /// `kv_snapshot` row every `kv_log_stride` per-iteration submits (running-max
    /// throttle). Larger = fewer rows / coarser occupancy series; `1` logs every
    /// iteration.
    pub kv_log_stride: u32,
    /// Mirror of `io.cost_log_mode`: which iterations write a `cost_log` row.
    pub cost_log: crate::log::CostLogPolicy,
    /// GPU wall / kernel time multiplier (≥ 1.0): the worker advances its clock by
    /// `kernel_time * gpu_time_multiplier`, modeling inter-kernel overhead not
    /// attributed to any single kernel. 1.0 = no overhead. From the worker
    /// selector; passed to `CostBuffers`, applied where a segment's wall time is
    /// returned (cost_log stays pre-scale).
    pub gpu_time_multiplier: f64,
    /// Multiplier for prefill-bearing iterations (from the chunked-prefill
    /// selector). `None` applies `gpu_time_multiplier` to every iteration.
    pub prefill_gpu_time_multiplier: Option<f64>,
    /// Optional per-iteration prefill token budget (from the worker selector).
    /// `Some(n)`: admission reserves the budget for live decodes (1 tok/req)
    /// then fills the remainder with whole prefills, force-admitting one
    /// over-long prefill when the group holds budget but nothing yet. `None`
    /// means unbounded (`u32::MAX` internally). For the multi-group worker the
    /// budget is applied per DP group. See
    /// [`crate::worker::admission::prefill_fits_budget`].
    pub max_batch_tokens: Option<u32>,
    /// Queue discipline the admission lifecycle uses to pick the head it gates
    /// (from the worker selector). The iter-wise lifecycles and the pipeline
    /// head read it.
    pub pending_order: crate::worker::admission::PendingOrderKind,
    /// Whether chunked prefill may share an iteration with resident decode.
    /// Only `ChunkedPrefillAdmission` reads this; other lifecycles state their
    /// fixed composition directly in the per-iteration batch plan.
    pub batch_policy: crate::worker::config::BatchPolicy,
    /// KV admission/retraction mechanics for chunked prefill. Other worker
    /// recipes retain the full-footprint default.
    pub kv_admission: crate::worker::config::KvAdmissionConfig,
    /// Cap each pipeline microbatch's decodes at `ceil(resident decodes /
    /// depth)` instead of scheduling every ready decode (vLLM). Only the
    /// pipeline head recipe reads it.
    pub balance_decode_microbatches: bool,
    /// Balanced retention of a pipeline's retained prefixes and the measured
    /// cost of the pull a hit makes (`None`: each stage keeps its copies).
    /// Only the pipeline head recipe reads it.
    pub balanced_retention: Option<crate::worker::kv::BalancedRetentionSpec>,
    /// How much prefill a pipeline microbatch, or a chunked-prefill DP rank's
    /// share of an iteration, takes. Only the two chunked recipes read it.
    pub microbatch_budget: crate::worker::admission::MicrobatchBudget,
    /// Order of started prompts against queued ones (the selector's `srpt`).
    /// Only the two chunked recipes read it.
    pub started_order: crate::worker::admission::StartedOrder,
    /// Wait after which a queued request is served before the rest, and the
    /// cost-class order of those requests; `None`: no bound. Only the two
    /// chunked recipes read it.
    pub force_schedule: Option<crate::worker::admission::ForceSchedule>,
    /// Back-pass batching (chunked-prefill and pipeline-head recipes on a
    /// bounded-replay arch); `None` runs the ordinary forward.
    pub back_batching: Option<crate::worker::shared::back_stash::BackBatchingSpec>,
    /// Microbatches a pipeline head may keep in flight beyond its depth.
    pub pipeline_extra_in_flight: u16,
    /// Pipeline back batching: dispatch each back pass as its own unit
    /// (virtual stages) instead of inside the front's stage steps.
    pub pipeline_split_back: bool,
    /// Ranked prefill order (`square_*` options); `None`: off.
    pub prefill_rank: Option<crate::worker::admission::PrefillRank>,
    /// Whether and how completed-session KV uses the dynamically available
    /// attention slack. This never adds capacity beyond `attn_kv_bytes`.
    pub prefix_cache: crate::worker::kv::PrefixCacheConfig,
    /// Whether KV charges include the serving engine's own allocation (padding,
    /// state copies, engine blocks, in-flight window tokens).
    pub kv_overhead: crate::worker::kv::KvOverhead,
    /// Where a finished request keeps sliding-window tails and recurrent state
    /// for prefix reuse. `None` follows `kv_overhead`.
    pub prefix_resume_points: Option<crate::worker::kv::PrefixResumePoints>,
    /// Also keep them at every multiple of this many tokens.
    pub prefix_resume_interval: Option<u32>,
    /// Layout parts charged other entry bytes than `kv_overhead` gives them.
    pub kv_part_padding: Vec<crate::worker::kv::PartPadding>,
    /// The engine block in tokens, overriding the arch layout's.
    pub kv_block_tokens: Option<u32>,
    /// Which round-end recurrent states a retained context keeps. Only the
    /// two chunked recipes set it.
    pub state_retention: crate::worker::kv::StateRetention,
    /// Each anchor stays in the host tier it first lands in. Only the
    /// pipeline recipe reads it.
    pub recurrent_state_anchors_in_place: bool,
    /// Decode runs elsewhere: the pipeline head completes a request at its
    /// first token and takes its context back from the decode.
    pub external_decode: bool,
    /// PD prefill: the pipeline head holds each request's context after its
    /// first token until the decode side's pull lands, then retains or drops
    /// it. `None`: not a PD prefill. Only the pipeline recipe reads it.
    pub pd_handoff: Option<crate::worker::config::PdRelease>,
    /// PD write-back (`writeback_target: sticky-prefill`): a PD decode sends
    /// each finished session round's whole context back to the prefill head
    /// that prefilled it, which takes it in as the session's retained prefix.
    /// Read by the PD speculative decode recipe and, with `pd_handoff`, the
    /// pipeline recipe.
    pub pd_writeback: bool,
    /// PD prefill: the bound on the head's pending KV as a fraction of its
    /// capacity (`pd_max_pending_kv_fraction`); `None`: the derived default
    /// (`admission/pd_handoff.rs`). Only the pipeline recipe reads it.
    pub pd_max_pending_kv_fraction: Option<f64>,
    /// With `pd_writeback` on a PD prefill head: the round goes into the
    /// shared DRAM pool (`writeback_target: shared-pool`), not this head's
    /// HBM. Only the pipeline recipe reads it.
    pub pd_writeback_pool: bool,
    /// With `pd_writeback` on a PD prefill head, not into the pool: the
    /// round lands in this head's DRAM tier at once (`writeback_landing:
    /// dram`), not in its HBM. Only the pipeline recipe reads it.
    pub pd_writeback_dram: bool,
    /// With a sticky `pd_writeback` on a PD prefill head: send only the
    /// tokens the head does not still hold (`writeback_payload: delta`).
    /// Only the pipeline recipe reads it.
    pub pd_writeback_delta: bool,
    /// PD decode: the most requests a rank decodes or pulls at once
    /// (`pd_decode_rank_cap`); `None`: KV capacity only.
    pub pd_decode_rank_cap: Option<u32>,
    /// The PD prefill heads' shared DRAM pool (`shared_pool`): this head's
    /// DRAM tier (`prefix_tiers[0]`, its segment) joins it. Only the
    /// pipeline recipe reads it.
    pub shared_dram_pool: Option<crate::worker::kv::SharedDramPool>,
    /// Host tiers behind the prefix cache, fastest first. Only the pipeline
    /// recipe reads them.
    pub prefix_tiers: Vec<crate::worker::kv::TierSpec>,
    /// Tiers hold the stages' mean bytes instead of the most loaded stage's.
    pub prefix_tier_balanced_load: bool,
    /// Tiers hold the model's unique per-token bytes over the stages
    /// (balanced retention's form).
    pub prefix_tier_unique_bytes: bool,
    /// The bound on a tier read's wait for its channel; `None`: unbounded.
    pub prefix_tier_read_wait: Option<crate::worker::admission::ReadWait>,
    /// A session context older than the run is read from the slowest tier.
    pub prefix_tier_warm_start: bool,
    /// Fraction of HBM (and of DRAM with an SSD behind it) kept as loading
    /// areas staged tier reads go through; `0`: reads are not staged.
    pub prefix_tier_loading_area: f64,
    /// Tiers store each recurrent state over this ratio; `1`: uncompressed.
    pub tier_state_compression_ratio: f64,
    /// Tokens one step may have in flight, which caps what admission charges a
    /// sliding window. `None` is two steps of `max_batch_tokens` (vLLM's async
    /// scheduling), or the whole prompt without a token budget.
    pub kv_max_in_flight_tokens: Option<u32>,
    /// The longest request the arch serves (`IterArchSel::max_model_len`). Used
    /// only to report KV concurrency at that length (`kv_cache.json`); `None`
    /// when the arch cannot give one.
    pub max_model_len: Option<u32>,
    /// Whether non-final prefill chunks end on the layout's checkpoint block
    /// when the layout keeps a resumable recurrent state and prefix caching is
    /// on. `None` follows `kv_overhead`: vLLM aligns, the model alone does not.
    pub prefill_chunk_alignment: Option<crate::worker::config::PrefillChunkAlignment>,
    /// Candidate positions the drafter proposes per request per iteration (from
    /// the worker selector). The verify width is one more than this. Only the
    /// speculative recipe reads it, and it must match the width the model was
    /// built for — it selects a profiled kernel shape, so the two cannot drift.
    /// `0` means the worker does not speculate.
    pub speculative_draft_tokens: u32,
    /// Seed for the per-iteration draft-acceptance draws. `None` uses `0`: the
    /// draw must be reproducible run-to-run like every other modeled quantity,
    /// so this selects *which* deterministic stream, never whether there is one.
    pub speculative_acceptance_seed: Option<u64>,
    /// Attention-DP partition placement (from the chunked-prefill selector).
    /// Only multi-partition chunked-prefill workers read it.
    pub dp_placement: crate::worker::config::DpPlacement,
    /// Soft affinity of cross-stream heads (`cross_prefix_affinity_slack_tokens`);
    /// `None`: hard. Only the chunked-prefill recipe reads it.
    pub cross_prefix_affinity_slack: Option<u64>,
    /// SGLang's prefill delayer on a colocated chunked lifecycle; `None`: off.
    /// Only the colocated `chunked_prefill` and `speculative` recipes read it
    /// (a PD decode pool runs no prefill).
    pub prefill_delayer: Option<crate::worker::admission::PrefillDelayerConfig>,
    /// Per attention DP rank, at most this many fresh prompts admitted per
    /// iteration; `None`: no cap. Only the chunked recipes read it.
    pub prefill_max_requests: Option<u32>,
    /// Shared prefill budget and decode-starvation bound (speculative only).
    pub phase_switch: crate::worker::admission::PhaseSwitchConfig,
    /// The measured copy engine (`copy_engine_batch`, route `peer_pull`) a
    /// phase-switched server gathers KDA state with; set by the deployment
    /// for a phase-switched arch, `None` otherwise.
    pub copy_engine: Option<crate::worker::kv::BalancedRetentionSpec>,
    /// How a phase-switched server balances a retained context (speculative
    /// only).
    pub retain_rebalance: crate::worker::kv::RetainRebalance,
    /// A phase-switched server's KV facts (TP-prefill replica, KDA gather,
    /// copy engine), set by the speculative recipe from its model; `None`
    /// for every other worker.
    pub phase_switch_kv: Option<crate::worker::kv::PhaseSwitchKvConfig>,
    /// DSA context-parallel prefill (speculative only); `None`: off.
    pub dsa_cp: Option<crate::worker::admission::DsaCpConfig>,
}

impl WorkerConfig {
    /// Whether a session's later requests follow its last placement when no
    /// HBM prefix pins them: its context may sit in this worker's host tiers
    /// (`prefix_tiers`), which no other worker or partition can read, or come
    /// back from an external decode to where it was prefilled
    /// (`external_decode`). Read by the chunked recipe's
    /// in-worker partition rule and by the unified DP pool's replica rule.
    pub fn sticky_sessions(&self) -> bool {
        !self.prefix_tiers.is_empty() || self.external_decode
    }
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            balance: LoadBalance::Single,
            attn_kv_bytes: 80_000_000_000, // 80 GB
            log_output_token_times: false,
            log_stage_transitions: true,
            kv_log_stride: 8,
            cost_log: crate::log::CostLogPolicy::Full,
            gpu_time_multiplier: 1.0,
            prefill_gpu_time_multiplier: None,
            max_batch_tokens: None,
            pending_order: crate::worker::admission::PendingOrderKind::default(),
            batch_policy: crate::worker::config::BatchPolicy::Mix,
            kv_admission: crate::worker::config::KvAdmissionConfig::FullFootprint,
            balance_decode_microbatches: false,
            balanced_retention: None,
            microbatch_budget: crate::worker::admission::MicrobatchBudget::default(),
            started_order: crate::worker::admission::StartedOrder::StartOrder,
            force_schedule: None,
            back_batching: None,
            pipeline_extra_in_flight: 0,
            pipeline_split_back: false,
            prefill_rank: None,
            prefix_cache: crate::worker::kv::PrefixCacheConfig::default(),
            kv_overhead: crate::worker::kv::KvOverhead::Vllm,
            prefix_resume_points: None,
            prefix_resume_interval: None,
            kv_part_padding: Vec::new(),
            kv_block_tokens: None,
            state_retention: crate::worker::kv::StateRetention::Latest { k: 1 },
            recurrent_state_anchors_in_place: false,
            external_decode: false,
            pd_handoff: None,
            pd_writeback: false,
            pd_max_pending_kv_fraction: None,
            pd_writeback_pool: false,
            pd_writeback_dram: false,
            pd_writeback_delta: false,
            pd_decode_rank_cap: None,
            shared_dram_pool: None,
            prefix_tiers: Vec::new(),
            prefix_tier_balanced_load: false,
            prefix_tier_unique_bytes: false,
            prefix_tier_read_wait: None,
            prefix_tier_warm_start: false,
            prefix_tier_loading_area: 0.0,
            tier_state_compression_ratio: 1.0,
            kv_max_in_flight_tokens: None,
            max_model_len: None,
            prefill_chunk_alignment: None,
            speculative_draft_tokens: 0,
            speculative_acceptance_seed: None,
            dp_placement: crate::worker::config::DpPlacement::RoundRobin,
            cross_prefix_affinity_slack: None,
            prefill_delayer: None,
            prefill_max_requests: None,
            phase_switch: Default::default(),
            phase_switch_kv: None,
            dsa_cp: None,
            copy_engine: None,
            retain_rebalance: Default::default(),
        }
    }
}
