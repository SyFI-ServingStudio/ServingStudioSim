//! Event-driven max-min fair sharing of the cluster's links between transfers.
//!
//! A **port** is one direction of one comm group's links on one hop, with
//! capacity 1. A **flow** is one transfer, gather or scatter. Alone it takes
//! `latency + work`; its `work` part loads port `p` with `load_p ≤ work` of
//! link time (the bottleneck port has `load == work`). At speed `s` (the share
//! of its uncontended pace, `0 < s ≤ 1`) it uses `s · load_p / work` of port
//! `p`. The speeds are the max-min fair allocation under `Σ usage ≤ 1` at every
//! port, found by progressive filling and recomputed whenever a flow starts or
//! its work ends, for the flows connected to the change through shared ports.
//! There is no other parameter.
//!
//! The latency part follows the work and occupies no port. A flow that never
//! shares a bottleneck lands at exactly `start + latency + work`, in integer
//! nanoseconds.
//!
//! Which behavior this stands for, and what it leaves out, is in
//! `simulator/src/worker/README.md` ("Transfers between workers").
//!
//! Callers drive the clock: [`FlowEngine::step`] processes events up to `now`.
//! A flow submitted for a time the engine has passed (a caller acting at its
//! tick on something that happened within it) starts then if its ports have
//! been idle since, else as soon as they were, else, with a port in use, at
//! the engine's clock: finished shares are never rewritten.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::common::Time;

const NEVER: Time = Time::from_ns(u64::MAX);

/// Fills within this relative distance of the lowest saturate together: ties
/// split by rounding would cost a pass each, not change a speed.
const TIE: f64 = 1e-12;

/// What a flow needs, priced by the caller.
#[derive(Clone, Debug)]
pub(super) struct FlowSpec {
    pub(super) at: Time,
    pub(super) latency: Time,
    /// Uncontended duration of the bandwidth part.
    pub(super) work: Time,
    /// `(port, load)`: link time the flow needs from each port, `≤ work`.
    pub(super) ports: Vec<(u32, Time)>,
}

impl FlowSpec {
    /// Duration on idle ports.
    pub(super) fn solo(&self) -> Time {
        self.latency + self.work
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct FlowId(u32);

impl FlowId {
    pub(super) fn index(self) -> usize {
        self.0 as usize
    }
}

/// A flow whose last byte arrived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LandedFlow {
    pub(super) id: FlowId,
    /// The end of the bandwidth part: the ports are free from here.
    pub(super) work_end: Time,
    pub(super) landed: Time,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Waiting for its start time.
    Queued,
    /// Moving bytes.
    Active,
    /// All bytes sent; lands at the time.
    Tail(Time),
}

#[derive(Debug)]
struct Flow {
    spec: FlowSpec,
    phase: Phase,
    /// `(port, usage at speed 1)`; empty without work.
    usage: Vec<(u32, f64)>,
    speed: f64,
    /// Work left at `since`, in uncontended ns.
    left: f64,
    since: Time,
    /// End of the work at the current speed.
    work_end: Time,
}

#[derive(Debug, Default)]
struct Port {
    active: Vec<u32>,
    /// When the last flow on it ended.
    idle_since: Time,
}

/// Progressive filling's per-port state, kept to avoid reallocation.
#[derive(Clone, Copy, Debug, Default)]
struct Fill {
    visited: bool,
    /// Capacity the frozen flows leave.
    capacity: f64,
    /// Summed usage of the flows not frozen yet, and their number.
    demand: f64,
    open: u32,
}

#[derive(Debug)]
pub(super) struct FlowEngine {
    now: Time,
    flows: Vec<Option<Flow>>,
    free: Vec<u32>,
    ports: Vec<Port>,
    /// Queued flows by start time, then submission.
    queued: BinaryHeap<Reverse<(Time, u64, u32)>>,
    /// Flows past their work, by landing time, then submission.
    tails: BinaryHeap<Reverse<(Time, u64, u32)>>,
    submitted: u64,
    active: Vec<u32>,
    /// Ports whose set of flows changed since the last fill.
    dirty: Vec<u32>,
    /// The next event, exact while `dirty` is empty.
    next: Time,
    fill: Vec<Fill>,
    fill_ports: Vec<u32>,
    fill_flows: Vec<u32>,
}

impl FlowEngine {
    pub(super) fn new() -> Self {
        Self {
            now: Time::ZERO,
            flows: Vec::new(),
            free: Vec::new(),
            ports: Vec::new(),
            queued: BinaryHeap::new(),
            tails: BinaryHeap::new(),
            submitted: 0,
            active: Vec::new(),
            dirty: Vec::new(),
            next: NEVER,
            fill: Vec::new(),
            fill_ports: Vec::new(),
            fill_flows: Vec::new(),
        }
    }

    /// Queue a flow; it starts when [`Self::step`] reaches `spec.at`.
    pub(super) fn submit(&mut self, spec: FlowSpec) -> FlowId {
        let ports = spec.ports.iter().map(|&(p, _)| p as usize + 1).max();
        if let Some(count) = ports.filter(|&count| count > self.ports.len()) {
            self.ports.resize_with(count, Port::default);
            self.fill.resize(count, Fill::default());
        }
        let work = spec.work.as_ns() as f64;
        let usage = match spec.work {
            Time::ZERO => Vec::new(),
            _ => spec
                .ports
                .iter()
                .filter(|&&(_, load)| load > Time::ZERO)
                .map(|&(port, load)| (port, (load.as_ns() as f64 / work).min(1.0)))
                .collect(),
        };
        let at = spec.at;
        let flow = Flow {
            spec,
            phase: Phase::Queued,
            usage,
            speed: 0.0,
            left: work,
            since: at,
            work_end: NEVER,
        };
        let slot = match self.free.pop() {
            Some(slot) => {
                self.flows[slot as usize] = Some(flow);
                slot
            }
            None => {
                self.flows.push(Some(flow));
                self.flows.len() as u32 - 1
            }
        };
        self.queued.push(Reverse((at, self.submitted, slot)));
        self.submitted += 1;
        self.next = self.next.min(at);
        FlowId(slot)
    }

    /// Process events up to `now` until a flow lands; `None` once no event is
    /// left up to `now`. The landed flow's id is free for reuse afterwards.
    pub(super) fn step(&mut self, now: Time) -> Option<LandedFlow> {
        loop {
            if self.next > now {
                self.now = self.now.max(now);
                return None;
            }
            // Something submitted for the past does not move the clock back.
            self.now = self.now.max(self.next);
            self.end_work();
            if let Some(landed) = self.land() {
                // More events may be due at this same instant.
                self.next = self.now;
                return Some(landed);
            }
            self.start_queued();
            self.share();
            self.next = self.next_event();
        }
    }

    /// No landing of `id` can come before this, whatever starts or ends
    /// meanwhile, and once [`Self::step`] has returned `None` it is later than
    /// that step's `now`; exact for a flow at full speed.
    pub(super) fn earliest_landing(&self, id: FlowId) -> Time {
        let flow = self.flow(id.0);
        match flow.phase {
            Phase::Queued => flow.spec.at + flow.spec.solo(),
            Phase::Tail(landing) => landing,
            Phase::Active if flow.speed == 1.0 => flow.work_end + flow.spec.latency,
            Phase::Active => {
                let left = left_at(flow, self.now);
                self.now + Time::from_ns((left as u64).max(1)) + flow.spec.latency
            }
        }
    }

    fn flow(&self, slot: u32) -> &Flow {
        self.flows[slot as usize].as_ref().expect("a live flow")
    }

    fn next_event(&self) -> Time {
        let end = self
            .active
            .iter()
            .map(|&slot| self.flow(slot).work_end)
            .min()
            .unwrap_or(NEVER);
        let peek = |heap: &BinaryHeap<Reverse<(Time, u64, u32)>>| {
            heap.peek().map_or(NEVER, |Reverse((at, _, _))| *at)
        };
        end.min(peek(&self.queued)).min(peek(&self.tails))
    }

    /// Move the flows whose work ended to their latency part.
    fn end_work(&mut self) {
        let mut i = 0;
        while i < self.active.len() {
            let slot = self.active[i];
            let work_end = self.flow(slot).work_end;
            if work_end > self.now {
                i += 1;
                continue;
            }
            self.active.swap_remove(i);
            let usage = std::mem::take(&mut self.flows[slot as usize].as_mut().unwrap().usage);
            for &(port, _) in &usage {
                let state = &mut self.ports[port as usize];
                state.active.retain(|&other| other != slot);
                state.idle_since = state.idle_since.max(work_end);
                self.dirty.push(port);
            }
            self.enter_tail(slot, work_end);
        }
    }

    fn enter_tail(&mut self, slot: u32, work_end: Time) {
        let flow = self.flows[slot as usize].as_mut().unwrap();
        let landing = work_end + flow.spec.latency;
        flow.work_end = work_end;
        flow.phase = Phase::Tail(landing);
        self.tails.push(Reverse((landing, self.submitted, slot)));
        self.submitted += 1;
    }

    fn land(&mut self) -> Option<LandedFlow> {
        let &Reverse((landed, _, slot)) = self.tails.peek()?;
        if landed > self.now {
            return None;
        }
        self.tails.pop();
        let flow = self.flows[slot as usize].take().expect("a live flow");
        self.free.push(slot);
        Some(LandedFlow {
            id: FlowId(slot),
            work_end: flow.work_end,
            landed,
        })
    }

    fn start_queued(&mut self) {
        while let Some(&Reverse((at, _, slot))) = self.queued.peek() {
            if at > self.now {
                break;
            }
            self.queued.pop();
            let flow = self.flows[slot as usize].as_ref().unwrap();
            let mut start = at;
            for &(port, _) in &flow.usage {
                let port = &self.ports[port as usize];
                start = start.max(match port.active.is_empty() {
                    true => port.idle_since,
                    false => self.now,
                });
            }
            // Alone on its ports from `start` to now, if that is past.
            let end = start + flow.spec.work;
            if end <= self.now {
                for i in 0..flow.usage.len() {
                    let port = self.flow(slot).usage[i].0;
                    self.ports[port as usize].idle_since = end;
                }
                self.enter_tail(slot, end);
                continue;
            }
            let flow = self.flows[slot as usize].as_mut().unwrap();
            flow.phase = Phase::Active;
            flow.since = start;
            flow.speed = 1.0;
            flow.work_end = end;
            for &(port, _) in &flow.usage {
                self.ports[port as usize].active.push(slot);
                self.dirty.push(port);
            }
            self.active.push(slot);
        }
    }

    /// Recompute the speeds of every flow connected to a changed port.
    fn share(&mut self) {
        if self.dirty.is_empty() {
            return;
        }
        let mut ports = std::mem::take(&mut self.fill_ports);
        let mut flows = std::mem::take(&mut self.fill_flows);
        ports.clear();
        flows.clear();
        for port in self.dirty.drain(..) {
            if !self.fill[port as usize].visited {
                self.fill[port as usize].visited = true;
                ports.push(port);
            }
        }
        let mut speeds_open = 0;
        let mut i = 0;
        while i < ports.len() {
            let mut fill = Fill {
                visited: true,
                capacity: 1.0,
                demand: 0.0,
                open: 0,
            };
            for &slot in &self.ports[ports[i] as usize].active {
                let flow = self.flows[slot as usize].as_ref().unwrap();
                for &(port, usage) in &flow.usage {
                    if port == ports[i] {
                        fill.demand += usage;
                        fill.open += 1;
                    } else if !self.fill[port as usize].visited {
                        self.fill[port as usize].visited = true;
                        ports.push(port);
                    }
                }
                // Listed once, at its first port.
                if flow.usage[0].0 == ports[i] {
                    flows.push(slot);
                    speeds_open += 1;
                }
            }
            self.fill[ports[i] as usize] = fill;
            i += 1;
        }
        // A negative speed marks a flow not frozen yet.
        let previous: Vec<f64> = flows
            .iter()
            .map(|&slot| {
                std::mem::replace(&mut self.flows[slot as usize].as_mut().unwrap().speed, -1.0)
            })
            .collect();
        let mut open: Vec<u32> = ports.clone();
        // Filling only rises; holding to that keeps rounding out of the levels.
        let mut reached = 0.0f64;
        while speeds_open > 0 {
            open.retain(|&port| self.fill[port as usize].open > 0);
            let level_of = |fill: &Fill| (fill.capacity / fill.demand).max(reached);
            let level = open
                .iter()
                .map(|&port| level_of(&self.fill[port as usize]))
                .fold(f64::INFINITY, f64::min);
            let limit = level * (1.0 + TIE);
            let speed = match level >= 1.0 - TIE {
                true => 1.0,
                false => level,
            };
            let saturated: Vec<u32> = open
                .iter()
                .copied()
                .filter(|&port| level_of(&self.fill[port as usize]) <= limit)
                .collect();
            reached = level;
            for port in saturated {
                for &slot in &self.ports[port as usize].active {
                    let flow = self.flows[slot as usize].as_mut().unwrap();
                    if flow.speed >= 0.0 {
                        continue;
                    }
                    flow.speed = speed;
                    speeds_open -= 1;
                    for &(used, usage) in &flow.usage {
                        let fill = &mut self.fill[used as usize];
                        fill.capacity -= speed * usage;
                        fill.demand -= usage;
                        fill.open -= 1;
                    }
                }
            }
        }
        for (&slot, &before) in flows.iter().zip(&previous) {
            let now = self.now;
            let flow = self.flows[slot as usize].as_mut().unwrap();
            // An unchanged speed keeps its end, free of rounding.
            if flow.speed != before {
                let speed = std::mem::replace(&mut flow.speed, before);
                flow.left = left_at(flow, now);
                flow.since = now;
                flow.speed = speed;
                flow.work_end = now + Time::from_ns((flow.left / speed).round() as u64);
            }
        }
        for &port in &ports {
            self.fill[port as usize].visited = false;
        }
        self.fill_ports = ports;
        self.fill_flows = flows;
    }
}

/// Work left at `now`, at the flow's speed since its last change.
fn left_at(flow: &Flow, now: Time) -> f64 {
    (flow.left - flow.speed * (now - flow.since).as_ns() as f64).max(0.0)
}

#[cfg(test)]
mod tests;
