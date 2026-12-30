//! `IterWorker` — the L6-facing surface shared by every iter-wise worker.
//! A worker may be backed by `IterwiseUnifiedModel`, a paired model-specific
//! input contract, or multiple resident models; L6 deliberately sees none of
//! those construction details. `WorkerFactory<W>` stamps concrete workers and
//! `SimpleDpFlow<W>` drives only this trait.
//!
//! Construction stays OFF the trait: family-local `build_*_worker` recipes choose
//! the concrete composition, while factories/controllers keep only that builder
//! call. The trait therefore carries only per-tick driving methods.

use common::{SessionInput, Time, WorkerId};
use crate::worker::types::{AttnWorkerEvent, AttnWorkerMsg, WorkerStatus};

/// The surface L6 drives an iter-wise worker through each tick: read its id (for
/// GPU inventory + placement), hand it work (`enqueue`), advance its FSM while
/// pushing role-specific events into the caller's `events` sink (`tick`), and
/// read its load for placement (`status`). `tick` returns the worker's next
/// wakeup so the pool can skip non-due workers on the fixed global clock without
/// entering their FSM. Events are pushed (self-tagged with the worker id)
/// rather than buffered + pulled, so the pool needs no separate per-worker
/// drain sweep.
///
/// Each worker carries its own `Msg` / `Event` associated types — so adding a
/// new worker with role-specific traffic never forces a change in existing
/// workers. The unified workers use `WorkerMsgCommon` / `WorkerEventCommon`; PD and
/// AFD use their own flat, role-specific enums.
///
/// The shared `GpuCluster` is not part of this trait — every worker takes a
/// `SharedGpuCluster` at construction (used by PD workers for runtime
/// transfers; ignored by the unified workers after their one-shot `allocate`).
pub trait IterWorker {
    /// Role-specific message set this worker accepts. Always wraps
    /// `WorkerMsgCommon` (which carries the universal `Request`).
    type Msg;
    /// Role-specific event set this worker emits. Always wraps
    /// `WorkerEventCommon` (which carries the universal `RequestComplete`).
    type Event;

    fn id(&self) -> WorkerId;
    fn enqueue(&mut self, msg: Self::Msg);
    fn tick(&mut self, now: Time, events: &mut Vec<Self::Event>) -> Option<Time>;
    fn status(&self) -> WorkerStatus;
    /// Retained (reusable) tokens of this session's prefix in the worker's KV;
    /// pool placement sends a session back to the worker that holds the most.
    /// Workers without a prefix-retaining KV report 0 (no affinity).
    fn retained_prefix_tokens(&self, _session_input: SessionInput) -> u32 {
        0
    }
}

/// What the AFD attention pool needs beyond [`IterWorker`]: it places a new
/// request on the worker whose KV will grow the least.
pub trait AfdAttnWorker: IterWorker<Msg = AttnWorkerMsg, Event = AttnWorkerEvent> {
    /// The KV this worker's admitted and queued requests grow to.
    fn estimated_peak_kv(&self) -> u64;
}
