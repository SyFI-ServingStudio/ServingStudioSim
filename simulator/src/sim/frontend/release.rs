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

use super::dependency::ReleaseDependencies;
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
    idle_caps: IdleCaps,
}

/// AIPerf's agentic-replay idle caps (opt-in; both `None` by default). While
/// nothing of a session *tree* (the `dependency` tag's root and every session
/// it spawned) is in flight, its pending tool-wait / spawn timers shift so the
/// tree idles at most `tree` (`trace_idle_gap_cap_seconds`, 300 s in the
/// agentx scenario); while nothing at all is in flight, every pending timer
/// shifts so the system idles at most `system`
/// (`system_idle_gap_cap_seconds`, 10 s). A trace row cannot express either
/// (it does not know what else is in flight), so the trace carries the
/// recorded, uncapped waits and the replay applies the caps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IdleCaps {
    pub tree: Option<Time>,
    pub system: Option<Time>,
}

impl ArrivalSchedule {
    pub const CONFIG_CHOICES: &'static [&'static str] = ArrivalMode::CONFIG_CHOICES;

    pub fn parse(name: &str, request_rate: f64) -> Result<Self> {
        let mode = ArrivalMode::parse_config(name)?;
        if mode == ArrivalMode::TraceTimed && !(request_rate.is_finite() && request_rate > 0.0) {
            bail!("request_rate must be finite and > 0 (got {request_rate})");
        }
        Ok(Self {
            mode,
            request_rate,
            idle_caps: IdleCaps::default(),
        })
    }

    /// Apply AIPerf's idle caps (see [`IdleCaps`]); they need the `dependency`
    /// tag's session trees.
    pub fn with_idle_caps(mut self, idle_caps: IdleCaps) -> Self {
        self.idle_caps = idle_caps;
        self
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
            idle_caps: IdleCaps::default(),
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
    /// Requests in flight per session tree and in total, kept only when an
    /// idle cap is set.
    tree_in_flight: HashMap<u32, u32>,
    total_in_flight: u64,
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
        /// With the `dependency` tag, the unit is a session *tree*:
        /// `open_sessions` holds tree roots, and this counts each open tree's
        /// sessions that are spawned (or running) and not yet finished. The
        /// root's slot frees when it reaches zero. Empty without the tag.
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
        trees: Option<&ReleaseDependencies>,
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
        trees: Option<&ReleaseDependencies>,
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

/// Runtime state of the `dependency` tag's edges.
#[derive(Debug)]
struct DependencyGate {
    edges: ReleaseDependencies,
    /// Rows with `depends_on` rows not yet completed, and how many.
    unmet: HashMap<u32, u32>,
    /// Rows otherwise due that wait only for their `depends_on` rows.
    parked: HashSet<u32>,
}

impl DependencyGate {
    fn new(edges: ReleaseDependencies) -> Self {
        Self {
            unmet: edges.depends_on_count.clone(),
            parked: HashSet::new(),
            edges,
        }
    }

    /// Hold `index` back if some row it depends on has not completed.
    fn park_if_blocked(&mut self, index: u32) -> bool {
        if self.unmet.contains_key(&index) {
            self.parked.insert(index);
            return true;
        }
        false
    }

    /// `finished` completed at `now`: schedule the sessions it spawns and
    /// release every parked row it was the last outstanding dependency of.
    /// Returns how many sessions it spawned.
    fn on_completion(
        &mut self,
        finished: u32,
        now: Time,
        ready: &mut BinaryHeap<Reverse<(Time, u32)>>,
    ) -> u32 {
        let mut spawned = 0;
        if let Some(children) = self.edges.spawns.get(&finished) {
            for &child in children {
                let (_, wait) = self.edges.spawn[&child];
                ready.push(Reverse((now + wait, child)));
                spawned += 1;
            }
        }
        if let Some(dependents) = self.edges.dependents.get(&finished) {
            for &dependent in dependents {
                let unmet = self
                    .unmet
                    .get_mut(&dependent)
                    .expect("a dependent has an unmet count until released");
                *unmet -= 1;
                if *unmet == 0 {
                    self.unmet.remove(&dependent);
                    if self.parked.remove(&dependent) {
                        ready.push(Reverse((now, dependent)));
                    }
                }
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
        /// `successor[i]` = the next round of the same session, if any.
        successor: Vec<Option<u32>>,
        /// `true` where a row is a later round: it enters through `ready`, not
        /// through the head cursor, so the cursor scan skips it.
        has_predecessor: Vec<bool>,
        /// Next head candidate, in trace order.
        cursor: usize,
        /// Successors unlocked by a completion, keyed by the instant their
        /// predecessor's tool wait elapses. A heap rather than a queue because
        /// waits differ per round: a long wait at the front must not hold back a
        /// short one unlocked later. Spawned session heads and rows released by
        /// their last dependency enter here too.
        ready: BinaryHeap<Reverse<(Time, u32)>>,
        /// Cross-session edges of the `dependency` tag; `None` without it.
        gate: Option<DependencyGate>,
    },
}

impl ReplayScheduler {
    pub(super) fn new(
        arrival: ArrivalSchedule,
        capacity: CapacityLimit,
        dependency: SessionDependency,
        releases: &[ReleaseMetadata],
        edges: Option<ReleaseDependencies>,
    ) -> Self {
        let (dependency, active) = match dependency {
            SessionDependency::Independent => (
                SessionDependencyState::Independent { cursor: 0 },
                ActiveUnits::Requests,
            ),
            SessionDependency::Chained => {
                let (successor, mut has_predecessor) = build_chains(releases);
                if let Some(edges) = &edges {
                    // A spawned head enters through `ready` when its spawner
                    // completes, never through the head cursor.
                    for &child in edges.spawn.keys() {
                        has_predecessor[child as usize] = true;
                    }
                }
                (
                    SessionDependencyState::Chained {
                        successor,
                        has_predecessor,
                        cursor: 0,
                        ready: BinaryHeap::new(),
                        gate: edges.map(DependencyGate::new),
                    },
                    ActiveUnits::Sessions {
                        open_sessions: HashSet::new(),
                        standalone_in_flight: 0,
                        tree_live: HashMap::new(),
                    },
                )
            }
        };
        Self {
            arrival,
            capacity,
            dependency,
            active,
            capacity_backlogged: false,
            tree_in_flight: HashMap::new(),
            total_in_flight: 0,
        }
    }

    fn idle_caps_on(&self) -> bool {
        self.arrival.idle_caps.tree.is_some() || self.arrival.idle_caps.system.is_some()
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
        releases: &[ReleaseMetadata],
        in_flight: u64,
        now: Time,
    ) -> Option<(usize, Time)> {
        let admits_new_unit = self.capacity.admits(self.active.count(in_flight));

        let (index, mut release_time) = match &mut self.dependency {
            SessionDependencyState::Independent { cursor } => {
                let release = releases.get(*cursor)?;
                let Some(release_time) = release_time(self.arrival, release, now) else {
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
                has_predecessor,
                cursor,
                ready,
                gate,
                ..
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
                        .is_some_and(|gate| gate.park_if_blocked(index))
                    {
                        continue;
                    }
                    return self.admit(releases, index as usize, now);
                }
                // Otherwise the next session head due by its own arrival. Rows
                // already spoken for by a chain are stepped over; they enter
                // through `ready` and must not be released twice.
                let mut head = None;
                while let Some(release) = releases.get(*cursor) {
                    if has_predecessor[*cursor] {
                        *cursor += 1;
                        continue;
                    }
                    // Arrival is checked before capacity so that a unit that has
                    // not arrived yet is never recorded as capacity-deferred.
                    let Some(release_time) = release_time(self.arrival, release, now) else {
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
        releases: &[ReleaseMetadata],
        index: usize,
        release_time: Time,
    ) -> Option<(usize, Time)> {
        let (has_predecessor, trees) = match &self.dependency {
            SessionDependencyState::Chained {
                has_predecessor,
                gate,
                ..
            } => (
                has_predecessor[index],
                gate.as_ref().map(|gate| &gate.edges),
            ),
            SessionDependencyState::Independent { .. } => (false, None),
        };
        self.active
            .on_release(&releases[index], has_predecessor, trees);
        if self.arrival.idle_caps.tree.is_some() || self.arrival.idle_caps.system.is_some() {
            self.total_in_flight += 1;
            if let (Some(trees), Some(session)) = (trees, releases[index].session) {
                *self
                    .tree_in_flight
                    .entry(trees.root_of(session.session_id))
                    .or_default() += 1;
            }
        }
        Some((index, release_time))
    }

    /// A request finished at `now`. Only chaining reacts: it unlocks that round's
    /// successor, due once the completing round's own `tool_wait` elapses.
    pub(super) fn on_completion(
        &mut self,
        releases: &[ReleaseMetadata],
        request: RequestId,
        now: Time,
    ) {
        let SessionDependencyState::Chained {
            successor,
            ready,
            gate,
            ..
        } = &mut self.dependency
        else {
            return;
        };
        let finished = request.0 as usize;
        let next = successor.get(finished).copied().flatten();
        if let Some(gate) = gate.as_mut() {
            // Spawns are counted into the tree before the finishing session is
            // counted out, so a session that spawns on its last round never
            // drains its tree to zero in between.
            let spawned = gate.on_completion(finished as u32, now, ready);
            if spawned > 0 {
                let session = releases[finished]
                    .session
                    .expect("the dependency tag needs session rows")
                    .session_id;
                self.active.on_spawn(gate.edges.root_of(session), spawned);
            }
        }
        self.active.on_completion(
            &releases[finished],
            next.is_some(),
            gate.as_ref().map(|gate| &gate.edges),
        );
        if let Some(next) = next {
            let tool_wait_after = releases[finished]
                .session
                .map_or(Time::ZERO, |session| session.tool_wait_after);
            ready.push(Reverse((now + tool_wait_after, next)));
        }
        if self.idle_caps_on() {
            self.apply_idle_caps(releases, finished, now);
        }
    }

    /// AIPerf's idle caps, right after `finished` completed at `now`: if its
    /// tree now has nothing in flight, the tree's pending timers move earlier
    /// so its earliest fires at most `tree` from now; if nothing at all is in
    /// flight, every pending timer moves so the earliest fires at most
    /// `system` from now. Nothing can join a tree or the system while it is
    /// idle except through these timers, so shifting them once is the whole
    /// idle period.
    fn apply_idle_caps(&mut self, releases: &[ReleaseMetadata], finished: usize, now: Time) {
        let caps = self.arrival.idle_caps;
        let SessionDependencyState::Chained { ready, gate, .. } = &mut self.dependency else {
            return;
        };
        self.total_in_flight = self.total_in_flight.saturating_sub(1);
        let root_of = |index: u32| -> Option<u32> {
            let gate = gate.as_ref()?;
            let session = releases[index as usize].session?;
            Some(gate.edges.root_of(session.session_id))
        };
        if let (Some(cap), Some(root)) = (caps.tree, root_of(finished as u32)) {
            let live = self.tree_in_flight.get_mut(&root).map(|n| {
                *n = n.saturating_sub(1);
                *n
            });
            if live == Some(0) {
                self.tree_in_flight.remove(&root);
                let entries: Vec<(Time, u32)> = ready.drain().map(|Reverse(e)| e).collect();
                let earliest = entries
                    .iter()
                    .filter(|(_, i)| root_of(*i) == Some(root))
                    .map(|(due, _)| *due)
                    .min();
                let shift = earliest
                    .map(|due| excess(due, now + cap))
                    .unwrap_or(Time::ZERO);
                for (due, index) in entries {
                    let due = if shift > Time::ZERO && root_of(index) == Some(root) {
                        due - shift
                    } else {
                        due
                    };
                    ready.push(Reverse((due, index)));
                }
            }
        }
        if let Some(cap) = caps.system {
            if self.total_in_flight == 0 {
                if let Some(&Reverse((earliest, _))) = ready.peek() {
                    let shift = excess(earliest, now + cap);
                    if shift > Time::ZERO {
                        let entries: Vec<(Time, u32)> = ready.drain().map(|Reverse(e)| e).collect();
                        for (due, index) in entries {
                            ready.push(Reverse((due - shift, index)));
                        }
                    }
                }
            }
        }
    }
}

/// How far `due` lies past `limit` (zero when it does not).
fn excess(due: Time, limit: Time) -> Time {
    if due > limit {
        due - limit
    } else {
        Time::ZERO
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

/// Link each session's rows into a chain, in trace order.
///
/// One pass, keyed by `session_id`: whatever row of a session was seen last
/// becomes the predecessor of the next one. Rows declaring no session are left
/// unlinked, which makes them heads. They therefore follow whichever pacing
/// discipline was selected.
///
/// Note there is no predecessor *pointer* on the arrival: a chain is derived
/// here from a stable `session_id`, not carried per-row. A pointer would have to
/// be re-keyed every time a round completes; a session id never moves.
fn build_chains(releases: &[ReleaseMetadata]) -> (Vec<Option<u32>>, Vec<bool>) {
    let mut successor = vec![None; releases.len()];
    let mut has_predecessor = vec![false; releases.len()];
    let mut latest_round: HashMap<u32, usize> = HashMap::new();
    for (index, release) in releases.iter().enumerate() {
        let Some(session_id) = release.session.map(|session| session.session_id) else {
            continue;
        };
        if let Some(previous) = latest_round.insert(session_id, index) {
            successor[previous] = Some(index as u32);
            has_predecessor[index] = true;
        }
    }
    (successor, has_predecessor)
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
