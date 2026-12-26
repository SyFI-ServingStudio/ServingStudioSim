//! WHEN a loaded arrival is allowed to enter the system.
//!
//! Release has three orthogonal axes over the same immutable arrival list:
//! [`ArrivalMode`] decides when a new top-level unit becomes *eligible*,
//! [`CapacityLimit`] decides how many units may be *active* at once, and
//! [`SessionDependency`] decides whether a row is independent or waits for the
//! preceding round of its session. Keeping them separate permits every
//! combination without growing a cross-product enum. The last is no choice: a
//! trace with sessions chains its rounds, and one without has none to chain.
//!
//! Arrival and capacity used to be one axis, which made two of the four
//! combinations unrepresentable: a timeline replay could not be capped, and a
//! capped run had to discard the timeline. TraceLab has always composed them —
//! it waits for a session's arrival and *then* acquires a permit — so the weld
//! was also the reason a measured run and a simulated run could not be said to
//! release work the same way.

use anyhow::{bail, Result};

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use super::graph::{ReleaseGraph, Releases};
use super::{InputFileSchema, ReleaseMetadata, TraceTag};
use crate::common::{RequestId, Time};

pub use req_frontend::release::ArrivalMode;

/// ServingStudioSim's resolved pacing input.
///
/// [`ArrivalMode`] is the shared cross-consumer choice. The rate stays beside
/// it here because ServingStudioSim stores rate-1-normalized arrivals, while the measured
/// client rescales a trace from its observed absolute rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArrivalSchedule {
    mode: ArrivalMode,
    request_rate: f64,
}

impl ArrivalSchedule {
    pub const CONFIG_CHOICES: &'static [&'static str] = ArrivalMode::CONFIG_CHOICES;

    pub fn parse(name: &str, request_rate: f64) -> Result<Self> {
        let mode = ArrivalMode::parse_config(name)?;
        if mode == ArrivalMode::TraceTimed && !(request_rate.is_finite() && request_rate > 0.0) {
            bail!("request_rate must be finite and > 0 (got {request_rate})");
        }
        Ok(Self { mode, request_rate })
    }

    pub fn trace_timed(request_rate: f64) -> Result<Self> {
        Self::parse("trace_timed", request_rate)
    }

    pub fn saturated() -> Self {
        Self {
            mode: ArrivalMode::Saturated,
            // Unused in saturated mode; finite so debugging never shows a
            // sentinel value that resembles a real arithmetic failure.
            request_rate: 1.0,
        }
    }
}

/// How many top-level units may be active at once.
///
/// A *unit* is a session when the trace declares sessions and rounds are
/// chained, and a request otherwise. That distinction is the whole point: a
/// session owns its slot from the moment its first round is released until its
/// last round completes, including across every tool wait in between. A cap of
/// two therefore means two conversations, not two requests — matching the
/// permit TraceLab holds for the lifetime of a session task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CapacityLimit {
    max_active_units: Option<usize>,
}

impl CapacityLimit {
    pub fn unlimited() -> Self {
        Self {
            max_active_units: None,
        }
    }

    pub fn parse(max_active_units: Option<usize>) -> Result<Self> {
        if max_active_units == Some(0) {
            bail!("workload.max_concurrency must be greater than 0");
        }
        Ok(Self { max_active_units })
    }

    fn admits(self, active_units: u64) -> bool {
        match self.max_active_units {
            None => true,
            Some(limit) => active_units < limit as u64,
        }
    }
}

/// Whether requests are causally independent or chained within each session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SessionDependency {
    Independent,
    Chained,
}

impl SessionDependency {
    /// What a trace declaring `schema` replays: its sessions' rounds chained
    /// when it has sessions (the `session` tag, or a format whose rows are
    /// rounds), each row on its own otherwise. A session trace's later rounds
    /// carry their session's arrival, not their own, so replaying them
    /// independently would release a whole conversation at once.
    pub(crate) fn of(schema: &InputFileSchema) -> Self {
        if schema.carries(TraceTag::Session) || schema.input_file_format.has_session_topology() {
            Self::Chained
        } else {
            Self::Independent
        }
    }
}

#[derive(Debug)]
pub(super) struct ReplayScheduler {
    arrival: ArrivalSchedule,
    capacity: CapacityLimit,
    dependency: SessionDependencyState,
    active: ActiveUnits,
    /// Whether the trace cursor is inside a run of units that were already due
    /// but could not enter purely for lack of a slot.
    ///
    /// It decides which instant a head is stamped with. Normally that is the
    /// unit's own trace arrival, deliberately, so the tick granularity of the
    /// drain loop never leaks into arrival times. But a unit the cap held back
    /// did not arrive when the trace says: the measured runner acquires its
    /// permit *after* waiting for the arrival and only then sends, so its clock
    /// starts at the permit. Stamping the trace time instead would charge the
    /// simulated request for a wait the measured one never reports.
    ///
    /// This remains set while one drain call consumes several newly opened
    /// slots. Clearing it after the first admission would stamp only that
    /// request with the permit time and incorrectly charge its deferred peers
    /// from their original trace arrival.
    capacity_backlogged: bool,
    /// The head candidate the cursor rests on and its release facts, kept while
    /// arrival or capacity holds it back. `next_ready` runs every tick, and a
    /// held head would otherwise be re-read each time: its graph flag and, from
    /// a cached trace, its record decoded from the mapping. Rows never change,
    /// so the entry stays valid until the cursor moves past it.
    head: Option<(usize, ReleaseMetadata)>,
}

/// Which top-level units currently hold a capacity slot.
///
/// Under [`SessionDependency::Independent`] a unit is a request, and the count
/// the frontend already maintains — emitted minus completed — is exactly right.
///
/// Under [`SessionDependency::Chained`] it is not. A session between rounds has
/// no request in flight but is still very much active: it is sitting in a tool
/// wait, and its next round is already scheduled. Counting requests would hand
/// its slot to a different conversation and then let both run, so a cap of two
/// would admit three sessions. This ledger counts the conversation instead.
#[derive(Debug)]
enum ActiveUnits {
    /// Delegated to the caller's in-flight count.
    Requests,
    Sessions {
        /// Sessions whose head has been released and whose final round has not
        /// completed. Held across tool waits.
        open_sessions: HashSet<u32>,
        /// Rows declaring no session at all; each is its own unit while in
        /// flight, exactly as an independent request would be.
        standalone_in_flight: u64,
        /// With `dependency` edges the unit is a session *tree*:
        /// `open_sessions` holds tree roots, and this counts each open tree's
        /// sessions that are spawned (or running) and not yet finished. The
        /// root's slot frees when it reaches zero. Empty without edges.
        tree_live: HashMap<u32, u32>,
    },
}

impl ActiveUnits {
    fn count(&self, in_flight: u64) -> u64 {
        match self {
            Self::Requests => in_flight,
            Self::Sessions {
                open_sessions,
                standalone_in_flight,
                ..
            } => open_sessions.len() as u64 + standalone_in_flight,
        }
    }

    /// Record that `release` just entered the system.
    ///
    /// A later round is deliberately not counted again: its session was already
    /// admitted when its head was released and has held the slot ever since.
    fn on_release(
        &mut self,
        release: &ReleaseMetadata,
        has_predecessor: bool,
        trees: Option<&ReleaseGraph>,
    ) {
        let Self::Sessions {
            open_sessions,
            standalone_in_flight,
            tree_live,
        } = self
        else {
            return;
        };
        match release.session {
            Some(session) => {
                // A spawned session's head counts as having a predecessor (its
                // spawner): it was counted into its tree when spawned.
                if !has_predecessor {
                    open_sessions.insert(session.session_id);
                    if trees.is_some() {
                        tree_live.insert(session.session_id, 1);
                    }
                }
            }
            None => *standalone_in_flight += 1,
        }
    }

    /// Record that `release` completed. A session frees its slot only when its
    /// *last* round finishes.
    fn on_completion(
        &mut self,
        release: &ReleaseMetadata,
        has_successor: bool,
        trees: Option<&ReleaseGraph>,
    ) {
        let Self::Sessions {
            open_sessions,
            standalone_in_flight,
            tree_live,
        } = self
        else {
            return;
        };
        match release.session {
            Some(session) => {
                if has_successor {
                    return;
                }
                let Some(trees) = trees else {
                    open_sessions.remove(&session.session_id);
                    return;
                };
                let root = trees.root_of(session.session_id);
                let live = tree_live
                    .get_mut(&root)
                    .expect("a finishing session's tree is open");
                *live -= 1;
                if *live == 0 {
                    tree_live.remove(&root);
                    open_sessions.remove(&root);
                }
            }
            None => *standalone_in_flight = standalone_in_flight.saturating_sub(1),
        }
    }

    /// `count` child sessions of the tree rooted at `root` were just spawned.
    fn on_spawn(&mut self, root: u32, count: u32) {
        if let Self::Sessions { tree_live, .. } = self {
            *tree_live
                .get_mut(&root)
                .expect("a spawning session's tree is open") += count;
        }
    }
}

/// Run state of the `dependency` tag's edges.
///
/// The edges themselves are the trace's [`ReleaseGraph`]; this holds only what
/// the run changed, for the rows it touched, so it stays as small as the set
/// of rows in flight rather than the trace.
#[derive(Debug, Default)]
struct DependencyGate {
    /// `depends_on` rows not yet completed, for every row one of whose
    /// dependencies has completed and that has not been released since. A row
    /// absent here waits on all of its [`ReleaseGraph::depends_on_count`].
    unmet: HashMap<u32, u32>,
    /// Rows otherwise due that wait only for their `depends_on` rows.
    parked: HashSet<u32>,
}

impl DependencyGate {
    fn unmet(&self, graph: &ReleaseGraph, index: u32) -> u32 {
        self.unmet
            .get(&index)
            .copied()
            .unwrap_or_else(|| graph.depends_on_count(index as usize))
    }

    /// Hold `index` back if some row it depends on has not completed. A row
    /// let through is released, so its entry is no longer needed.
    fn park_if_blocked(&mut self, graph: &ReleaseGraph, index: u32) -> bool {
        if self.unmet(graph, index) > 0 {
            self.parked.insert(index);
            return true;
        }
        self.unmet.remove(&index);
        false
    }

    /// `finished` completed at `now`: schedule the sessions it spawns and
    /// re-queue every parked row it was the last outstanding dependency of.
    /// Returns how many sessions it spawned.
    fn on_completion(
        &mut self,
        graph: &ReleaseGraph,
        finished: u32,
        now: Time,
        ready: &mut BinaryHeap<Reverse<(Time, u32)>>,
    ) -> u32 {
        let mut spawned = 0;
        for (child, wait) in graph.spawns(finished as usize) {
            ready.push(Reverse((now + wait, child)));
            spawned += 1;
        }
        for dependent in graph.dependents(finished as usize) {
            let unmet = self.unmet(graph, dependent);
            assert!(unmet > 0, "a dependent has an unmet count until released");
            self.unmet.insert(dependent, unmet - 1);
            if unmet == 1 && self.parked.remove(&dependent) {
                ready.push(Reverse((now, dependent)));
            }
        }
        spawned
    }
}

#[derive(Debug)]
enum SessionDependencyState {
    Independent {
        cursor: usize,
    },
    /// A conversation's rounds enter one at a time: a session **head** replays
    /// its pacing discipline, and every later round waits for its predecessor
    /// to complete plus that predecessor's `tool_wait`.
    ///
    /// A successor deliberately ignores its own trace `arrival_time`. That
    /// timestamp records how fast the machine the trace was captured on served
    /// the previous round — which is the very thing this simulation exists to
    /// predict. Replaying it would smuggle the recording system's throughput in
    /// as a floor.
    ///
    Chained {
        /// Next round of each session ([`ReleaseGraph::successor`]) and which
        /// rows are later rounds or spawned heads
        /// ([`ReleaseGraph::has_predecessor`]): those enter through `ready`,
        /// not through the head cursor, so the cursor scan skips them. With
        /// the `dependency` tag also the cross-session edges.
        graph: ReleaseGraph,
        /// Next head candidate, in trace order.
        cursor: usize,
        /// Successors unlocked by a completion, keyed by the instant their
        /// predecessor's tool wait elapses. A heap rather than a queue because
        /// waits differ per round: a long wait at the front must not hold back a
        /// short one unlocked later. Spawned session heads and rows released
        /// by their last dependency enter here too.
        ready: BinaryHeap<Reverse<(Time, u32)>>,
        /// Run state of the `dependency` tag's edges; `None` without them.
        gate: Option<DependencyGate>,
    },
}

impl ReplayScheduler {
    pub(super) fn new(
        arrival: ArrivalSchedule,
        capacity: CapacityLimit,
        dependency: SessionDependency,
        graph: ReleaseGraph,
    ) -> Self {
        let (dependency, active) = match dependency {
            SessionDependency::Independent => (
                SessionDependencyState::Independent { cursor: 0 },
                ActiveUnits::Requests,
            ),
            SessionDependency::Chained => (
                SessionDependencyState::Chained {
                    gate: graph.has_edges().then(DependencyGate::default),
                    graph,
                    cursor: 0,
                    ready: BinaryHeap::new(),
                },
                ActiveUnits::Sessions {
                    open_sessions: HashSet::new(),
                    standalone_in_flight: 0,
                    tree_live: HashMap::new(),
                },
            ),
        };
        Self {
            arrival,
            capacity,
            dependency,
            active,
            capacity_backlogged: false,
            head: None,
        }
    }

    /// The next arrival that may enter right now: its index into `arrivals` plus
    /// the arrival time to stamp it with. `None` = nothing releasable this tick.
    ///
    /// Advances the dependency state's cursor on success, so the caller's drain
    /// loop is just "keep asking until it says no".
    ///
    /// The scheduler accepts only [`ReleaseMetadata`], so it cannot inspect a
    /// request definition even accidentally.
    pub(super) fn next_ready(
        &mut self,
        releases: &Releases,
        in_flight: u64,
        now: Time,
    ) -> Option<(usize, Time)> {
        let admits_new_unit = self.capacity.admits(self.active.count(in_flight));

        let (index, mut release_time) = match &mut self.dependency {
            SessionDependencyState::Independent { cursor } => {
                if *cursor >= releases.len() {
                    return None;
                }
                let release = match self.head {
                    Some((index, release)) if index == *cursor => release,
                    _ => {
                        let release = releases.get(*cursor);
                        self.head = Some((*cursor, release));
                        release
                    }
                };
                let Some(release_time) = release_time(self.arrival, &release, now) else {
                    self.capacity_backlogged = false;
                    return None;
                };
                if !admits_new_unit {
                    self.capacity_backlogged = true;
                    return None;
                }
                (take(cursor), release_time)
            }
            SessionDependencyState::Chained {
                graph,
                cursor,
                ready,
                gate,
            } => {
                // Live conversations first: a successor whose tool wait has
                // elapsed is already mid-session, so it outranks starting a new
                // one. Stamped with `now`, not its trace time — the release
                // instant is its real arrival.
                //
                // Capacity is not consulted here, and that is the contract, not
                // an oversight: its session was admitted when its head was
                // released and has held the slot through the tool wait. Gating
                // it again would deadlock a full run, since the only thing that
                // frees a slot is the completion of a session this very branch
                // has to release.
                //
                // A due row still waiting for a `depends_on` row is parked; the
                // completion that clears its last dependency re-queues it.
                while let Some(&Reverse((due, index))) = ready.peek() {
                    if due > now {
                        break;
                    }
                    ready.pop();
                    if gate
                        .as_mut()
                        .is_some_and(|gate| gate.park_if_blocked(graph, index))
                    {
                        continue;
                    }
                    return self.admit(releases, index as usize, now);
                }
                // Otherwise the next session head due by its own arrival. Rows
                // already spoken for by a chain are stepped over; they enter
                // through `ready` and must not be released twice.
                let mut head = None;
                while *cursor < releases.len() {
                    let release = match self.head {
                        Some((index, release)) if index == *cursor => release,
                        _ => {
                            if graph.has_predecessor(*cursor) {
                                *cursor += 1;
                                continue;
                            }
                            let release = releases.get(*cursor);
                            self.head = Some((*cursor, release));
                            release
                        }
                    };
                    // Arrival is checked before capacity so that a unit that has
                    // not arrived yet is never recorded as capacity-deferred.
                    let Some(release_time) = release_time(self.arrival, &release, now) else {
                        self.capacity_backlogged = false;
                        return None;
                    };
                    if !admits_new_unit {
                        self.capacity_backlogged = true;
                        return None;
                    }
                    head = Some((take(cursor), release_time));
                    break;
                }
                head?
            }
        };
        if self.capacity_backlogged {
            release_time = release_time.max(now);
        }
        self.admit(releases, index, release_time)
    }

    /// Book a release into the ledger and hand it back to the drain loop.
    fn admit(
        &mut self,
        releases: &Releases,
        index: usize,
        release_time: Time,
    ) -> Option<(usize, Time)> {
        let (has_predecessor, trees) = match &self.dependency {
            SessionDependencyState::Chained { graph, gate, .. } => {
                (graph.has_predecessor(index), gate.as_ref().map(|_| graph))
            }
            SessionDependencyState::Independent { .. } => (false, None),
        };
        self.active
            .on_release(&releases.get(index), has_predecessor, trees);
        Some((index, release_time))
    }

    /// A request finished at `now`. Only chaining reacts: it unlocks that round's
    /// successor, due once the completing round's own `tool_wait` elapses, and
    /// with `dependency` edges the sessions it spawns and the rows it was the
    /// last dependency of.
    pub(super) fn on_completion(&mut self, releases: &Releases, request: RequestId, now: Time) {
        let SessionDependencyState::Chained {
            graph, ready, gate, ..
        } = &mut self.dependency
        else {
            return;
        };
        let finished = request.0 as usize;
        let release = releases.get(finished);
        let next = graph.successor(finished);
        if let Some(gate) = gate.as_mut() {
            // Spawns are counted into the tree before the finishing session is
            // counted out, so a session that spawns on its last round never
            // drains its tree to zero in between.
            let spawned = gate.on_completion(graph, finished as u32, now, ready);
            if spawned > 0 {
                let session = release
                    .session
                    .expect("the dependency tag needs session rows")
                    .session_id;
                self.active.on_spawn(graph.root_of(session), spawned);
            }
        }
        self.active
            .on_completion(&release, next.is_some(), gate.as_ref().map(|_| &*graph));
        let Some(next) = next else {
            return;
        };
        let tool_wait_after = release
            .session
            .map_or(Time::ZERO, |session| session.tool_wait_after);
        ready.push(Reverse((now + tool_wait_after, next)));
    }
}

fn release_time(arrival: ArrivalSchedule, release: &ReleaseMetadata, now: Time) -> Option<Time> {
    match arrival.mode {
        ArrivalMode::TraceTimed => {
            let due = effective_arrival(release.trace_arrival_time_ms, arrival.request_rate);
            (due <= now).then_some(due)
        }
        ArrivalMode::Saturated => Some(now),
    }
}

/// Read a cursor and step it past the entry it just yielded.
#[inline]
fn take(cursor: &mut usize) -> usize {
    let index = *cursor;
    *cursor += 1;
    index
}

/// Effective arrival time: the rate-1-normalized `arrival_time` remapped to the
/// target `request_rate` (req/s). Higher rate ⇒ arrivals sooner.
fn effective_arrival(arrival_time: f64, request_rate: f64) -> Time {
    Time::from_ms(arrival_time / request_rate)
}
