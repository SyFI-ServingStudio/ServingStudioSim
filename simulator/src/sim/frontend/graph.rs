//! The run-independent release topology of a trace, in a flat byte layout.
//!
//! Replay needs, per row, the next round of its session, whether it enters
//! through a predecessor (a later round or a spawned session head), and with
//! the `dependency` tag the sessions it spawns, the rows waiting on it, how
//! many rows it waits on, and every session's tree root. None of that depends
//! on the run (arrival mode, capacity): it is a function of the rows alone.
//!
//! It used to be rebuilt at every load as `Vec`s and hash maps over every row,
//! and the dependency resolution behind it hashed every source id. On the
//! 26M-row AgentX trace that was ~6 GB of private memory per run (peak ~8.5 GB)
//! although a 3 h run admits a small fraction of the rows. Now it is built
//! once, when the trace cache is written, as the byte layout below, and every
//! later run reads it straight from the mapped cache: shared page cache, no
//! private copy. A parse without the cache builds the same bytes in memory, so
//! replay has one reader either way.
//!
//! Layout (little-endian; every section starts 8-aligned), `n` rows, `s`
//! sessions (largest session id + 1):
//!
//! ```text
//! header   u64 x 6: n, s, has_edges, spawn_edges, dependent_edges, 0
//! successor        u32 x n          next round of the row's session, or NONE
//! flags            u8  x n          bit 0: enters through a predecessor
//! -- only when has_edges (the dependency tag declared an edge) --
//! depends_on_count u32 x n          distinct `depends_on` rows
//! spawn_offsets    u32 x (n + 1)    CSR over rows: the child heads each spawns
//! spawn_children   u32 x spawn_edges   (in row order, as resolution pushed them)
//! spawn_waits      u64 x spawn_edges   the child's spawn wait (Time units)
//! dep_offsets      u32 x (n + 1)    CSR over rows: rows listing it in depends_on
//! dependents       u32 x dependent_edges (in row order)
//! session_root     u32 x s          tree root of every session (itself if top-level)
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;

use super::arrival::{DeclaredDependency, ReleaseMetadata};
use super::cache::CachedTrace;
use super::dependency::ReleaseDependencies;
use crate::common::Time;

const NONE: u32 = u32::MAX;
const HEADER_BYTES: usize = 48;
const HAS_PREDECESSOR: u8 = 1;

/// Where each section of a graph of a given shape starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    rows: usize,
    sessions: usize,
    has_edges: bool,
    spawn_edges: usize,
    dependent_edges: usize,
    successor: usize,
    flags: usize,
    depends_on_count: usize,
    spawn_offsets: usize,
    spawn_children: usize,
    spawn_waits: usize,
    dep_offsets: usize,
    dependents: usize,
    session_root: usize,
    end: usize,
}

fn take(at: &mut usize, bytes: usize) -> usize {
    let start = *at;
    *at = (start + bytes).div_ceil(8) * 8;
    start
}

impl Layout {
    fn of(
        rows: usize,
        sessions: usize,
        has_edges: bool,
        spawn_edges: usize,
        dependent_edges: usize,
    ) -> Self {
        let mut at = HEADER_BYTES;
        let edged = |count: usize| if has_edges { count } else { 0 };
        let successor = take(&mut at, 4 * rows);
        let flags = take(&mut at, rows);
        let depends_on_count = take(&mut at, 4 * edged(rows));
        let spawn_offsets = take(&mut at, 4 * edged(rows + 1));
        let spawn_children = take(&mut at, 4 * edged(spawn_edges));
        let spawn_waits = take(&mut at, 8 * edged(spawn_edges));
        let dep_offsets = take(&mut at, 4 * edged(rows + 1));
        let dependents = take(&mut at, 4 * edged(dependent_edges));
        let session_root = take(&mut at, 4 * edged(sessions));
        Self {
            rows,
            sessions,
            has_edges,
            spawn_edges: edged(spawn_edges),
            dependent_edges: edged(dependent_edges),
            successor,
            flags,
            depends_on_count,
            spawn_offsets,
            spawn_children,
            spawn_waits,
            dep_offsets,
            dependents,
            session_root,
            end: at,
        }
    }

    /// The layout `bytes` declares, if it is exactly that long.
    fn read(bytes: &[u8]) -> std::result::Result<Self, String> {
        if bytes.len() < HEADER_BYTES {
            return Err("release graph header runs past the file".into());
        }
        let header = |slot: usize| u64_at(bytes, 8 * slot);
        let count = |slot: usize| -> std::result::Result<usize, String> {
            usize::try_from(header(slot))
                .ok()
                .filter(|&count| count <= bytes.len())
                .ok_or_else(|| "release graph counts run past the file".to_string())
        };
        let flag = header(2);
        if flag > 1 || header(5) != 0 {
            return Err("release graph header is malformed".into());
        }
        let layout = Self::of(count(0)?, count(1)?, flag == 1, count(3)?, count(4)?);
        if layout.end != bytes.len() {
            return Err(format!(
                "release graph is {} bytes, its header declares {}",
                bytes.len(),
                layout.end
            ));
        }
        Ok(layout)
    }
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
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
fn build_chains(releases: &[ReleaseMetadata]) -> (Vec<u32>, Vec<u8>) {
    let mut successor = vec![NONE; releases.len()];
    let mut flags = vec![0u8; releases.len()];
    let mut latest_round: HashMap<u32, usize> = HashMap::new();
    for (index, release) in releases.iter().enumerate() {
        let Some(session_id) = release.session.map(|session| session.session_id) else {
            continue;
        };
        if let Some(previous) = latest_round.insert(session_id, index) {
            successor[previous] = index as u32;
            flags[index] |= HAS_PREDECESSOR;
        }
    }
    (successor, flags)
}

/// Resolve `declared` (row `i`'s edges in source ids) and encode the whole
/// release topology of `releases`. Fails as dependency resolution does.
pub(super) fn build(
    releases: &[ReleaseMetadata],
    declared: &[Option<Box<DeclaredDependency>>],
    source_request_ids: &[&str],
) -> Result<Vec<u8>> {
    anyhow::ensure!(
        releases.len() < NONE as usize,
        "a trace holds at most {} rows",
        NONE - 1
    );
    let edges = ReleaseDependencies::resolve(releases, declared, source_request_ids)?;
    let graph = encode(releases, edges.as_ref());
    anyhow::ensure!(
        Layout::read(&graph)
            .is_ok_and(|layout| layout.spawn_edges.max(layout.dependent_edges) < NONE as usize),
        "too many dependency edges for the release graph"
    );
    Ok(graph)
}

fn encode(releases: &[ReleaseMetadata], edges: Option<&ReleaseDependencies>) -> Vec<u8> {
    let rows = releases.len();
    let (successor, mut flags) = build_chains(releases);
    let sessions = releases
        .iter()
        .filter_map(|release| {
            release
                .session
                .map(|session| session.session_id as usize + 1)
        })
        .max()
        .unwrap_or(0);
    let mut spawn_offsets = Vec::new();
    let mut spawn_children = Vec::new();
    let mut spawn_waits = Vec::new();
    let mut dep_offsets = Vec::new();
    let mut dependents = Vec::new();
    let mut depends_on_count = Vec::new();
    let mut session_root = Vec::new();
    if let Some(edges) = edges {
        // A spawned head enters through its spawner's completion, never
        // through the head cursor.
        for &child in edges.spawn.keys() {
            flags[child as usize] |= HAS_PREDECESSOR;
        }
        spawn_offsets.push(0u32);
        dep_offsets.push(0u32);
        for row in 0..rows as u32 {
            for &child in edges.spawns.get(&row).map_or(&[][..], Vec::as_slice) {
                spawn_children.push(child);
                spawn_waits.push(edges.spawn[&child].1 .0);
            }
            spawn_offsets.push(spawn_children.len() as u32);
            dependents.extend_from_slice(edges.dependents.get(&row).map_or(&[][..], Vec::as_slice));
            dep_offsets.push(dependents.len() as u32);
            depends_on_count.push(edges.depends_on_count.get(&row).copied().unwrap_or(0));
        }
        session_root = (0..sessions as u32)
            .map(|session| edges.root_of(session))
            .collect();
    }
    let layout = Layout::of(
        rows,
        sessions,
        edges.is_some(),
        spawn_children.len(),
        dependents.len(),
    );
    let mut out = vec![0u8; layout.end];
    for (slot, value) in [
        rows as u64,
        sessions as u64,
        u64::from(edges.is_some()),
        spawn_children.len() as u64,
        dependents.len() as u64,
        0,
    ]
    .into_iter()
    .enumerate()
    {
        out[8 * slot..8 * slot + 8].copy_from_slice(&value.to_le_bytes());
    }
    let put_u32 = |out: &mut [u8], at: usize, values: &[u32]| {
        for (index, value) in values.iter().enumerate() {
            out[at + 4 * index..at + 4 * index + 4].copy_from_slice(&value.to_le_bytes());
        }
    };
    put_u32(&mut out, layout.successor, &successor);
    out[layout.flags..layout.flags + rows].copy_from_slice(&flags);
    put_u32(&mut out, layout.depends_on_count, &depends_on_count);
    put_u32(&mut out, layout.spawn_offsets, &spawn_offsets);
    put_u32(&mut out, layout.spawn_children, &spawn_children);
    for (index, wait) in spawn_waits.iter().enumerate() {
        let at = layout.spawn_waits + 8 * index;
        out[at..at + 8].copy_from_slice(&wait.to_le_bytes());
    }
    put_u32(&mut out, layout.dep_offsets, &dep_offsets);
    put_u32(&mut out, layout.dependents, &dependents);
    put_u32(&mut out, layout.session_root, &session_root);
    out
}

#[derive(Debug)]
enum Storage {
    Owned(Vec<u8>),
    /// `start..start + len` of the mapped trace cache.
    Mapped {
        trace: Arc<CachedTrace>,
        start: usize,
        len: usize,
    },
}

/// A trace's release topology (see the module docs), owned or mapped.
#[derive(Debug)]
pub(super) struct ReleaseGraph {
    storage: Storage,
    layout: Layout,
}

impl ReleaseGraph {
    /// Encoded bytes built by [`build`].
    pub(super) fn owned(bytes: Vec<u8>) -> Self {
        let layout = Layout::read(&bytes).expect("a graph built in memory is well formed");
        Self {
            storage: Storage::Owned(bytes),
            layout,
        }
    }

    /// The graph section `start..start + len` of `trace`'s mapping, which
    /// [`check`] accepted when the cache was opened.
    pub(super) fn mapped(trace: Arc<CachedTrace>, start: usize, len: usize) -> Self {
        let layout = Layout::read(&trace.bytes()[start..start + len])
            .expect("the release graph was checked when the cache was opened");
        Self {
            storage: Storage::Mapped { trace, start, len },
            layout,
        }
    }

    fn bytes(&self) -> &[u8] {
        match &self.storage {
            Storage::Owned(bytes) => bytes,
            Storage::Mapped { trace, start, len } => &trace.bytes()[*start..*start + *len],
        }
    }

    /// Whether the `dependency` tag declared any edge.
    pub(super) fn has_edges(&self) -> bool {
        self.layout.has_edges
    }

    /// The next round of row `index`'s session.
    pub(super) fn successor(&self, index: usize) -> Option<u32> {
        let next = u32_at(self.bytes(), self.layout.successor + 4 * index);
        (next != NONE).then_some(next)
    }

    /// Whether row `index` enters through a predecessor (a later round, or a
    /// spawned head) rather than through the head cursor.
    pub(super) fn has_predecessor(&self, index: usize) -> bool {
        self.bytes()[self.layout.flags + index] & HAS_PREDECESSOR != 0
    }

    /// Number of distinct rows row `index` waits on (`depends_on`).
    pub(super) fn depends_on_count(&self, index: usize) -> u32 {
        if !self.layout.has_edges {
            return 0;
        }
        u32_at(self.bytes(), self.layout.depends_on_count + 4 * index)
    }

    fn range(&self, offsets: usize, index: usize) -> std::ops::Range<usize> {
        let bytes = self.bytes();
        u32_at(bytes, offsets + 4 * index) as usize..u32_at(bytes, offsets + 4 * index + 4) as usize
    }

    /// The child session heads row `index` spawns when it completes, each
    /// with its spawn wait, in row order.
    pub(super) fn spawns(&self, index: usize) -> impl Iterator<Item = (u32, Time)> + '_ {
        let range = if self.layout.has_edges {
            self.range(self.layout.spawn_offsets, index)
        } else {
            0..0
        };
        range.map(move |edge| {
            let bytes = self.bytes();
            (
                u32_at(bytes, self.layout.spawn_children + 4 * edge),
                Time(u64_at(bytes, self.layout.spawn_waits + 8 * edge)),
            )
        })
    }

    /// Rows that list row `index` in their `depends_on`, in row order.
    pub(super) fn dependents(&self, index: usize) -> impl Iterator<Item = u32> + '_ {
        let range = if self.layout.has_edges {
            self.range(self.layout.dep_offsets, index)
        } else {
            0..0
        };
        range.map(move |edge| u32_at(self.bytes(), self.layout.dependents + 4 * edge))
    }

    /// Root session of `session`'s tree (itself when top-level or without
    /// dependency edges).
    pub(super) fn root_of(&self, session: u32) -> u32 {
        if !self.layout.has_edges || session as usize >= self.layout.sessions {
            return session;
        }
        u32_at(
            self.bytes(),
            self.layout.session_root + 4 * session as usize,
        )
    }
}

/// Whether `bytes` is a well-formed graph of a `rows`-row trace, checked
/// value by value so no later read can go out of bounds.
pub(super) fn check(bytes: &[u8], rows: usize) -> std::result::Result<(), String> {
    let layout = Layout::read(bytes)?;
    if layout.rows != rows {
        return Err(format!(
            "release graph has {} rows, the trace {rows}",
            layout.rows
        ));
    }
    validate(bytes, &layout)
}

/// Every index in range and every CSR monotone.
fn validate(bytes: &[u8], layout: &Layout) -> std::result::Result<(), String> {
    let n = layout.rows;
    for index in 0..n {
        let next = u32_at(bytes, layout.successor + 4 * index);
        if (next != NONE && next as usize >= n)
            || bytes[layout.flags + index] & !HAS_PREDECESSOR != 0
        {
            return Err(format!("release graph row {index} is malformed"));
        }
    }
    if !layout.has_edges {
        return Ok(());
    }
    for (offsets, values, count) in [
        (
            layout.spawn_offsets,
            layout.spawn_children,
            layout.spawn_edges,
        ),
        (
            layout.dep_offsets,
            layout.dependents,
            layout.dependent_edges,
        ),
    ] {
        let mut previous = 0u32;
        for index in 0..=n {
            let offset = u32_at(bytes, offsets + 4 * index);
            if offset < previous || (index == 0 && offset != 0) {
                return Err("release graph offsets are not monotone".into());
            }
            previous = offset;
        }
        if previous as usize != count {
            return Err("release graph offsets do not end at the edge count".into());
        }
        for edge in 0..count {
            if u32_at(bytes, values + 4 * edge) as usize >= n {
                return Err(format!("release graph edge {edge} names no row"));
            }
        }
    }
    for session in 0..layout.sessions {
        if u32_at(bytes, layout.session_root + 4 * session) as usize >= layout.sessions {
            return Err(format!("release graph session {session} has a bad root"));
        }
    }
    Ok(())
}

/// The release facts of every row: owned, or decoded from the mapped cache
/// on each read.
#[derive(Debug)]
pub(super) enum Releases {
    Owned(Vec<ReleaseMetadata>),
    Cached(Arc<CachedTrace>),
}

impl Releases {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Owned(releases) => releases.len(),
            Self::Cached(trace) => trace.len(),
        }
    }

    /// Row `index`'s release facts; `index < len()`.
    pub(super) fn get(&self, index: usize) -> ReleaseMetadata {
        match self {
            Self::Owned(releases) => releases[index],
            Self::Cached(trace) => trace.release(index),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::RequestId;
    use crate::sim::frontend::SessionReleaseMetadata;

    fn releases(sessions: &[Option<u32>]) -> Vec<ReleaseMetadata> {
        sessions
            .iter()
            .enumerate()
            .map(|(row, session)| ReleaseMetadata {
                request_id: RequestId(row as u32),
                trace_arrival_time_ms: 0.0,
                session: session.map(|session_id| SessionReleaseMetadata {
                    session_id,
                    tool_wait_after: Time::ZERO,
                }),
            })
            .collect()
    }

    fn dep(
        spawned_by: Option<&str>,
        wait: u64,
        depends_on: &[&str],
    ) -> Option<Box<DeclaredDependency>> {
        Some(Box::new(DeclaredDependency {
            spawned_by: spawned_by.map(str::to_string),
            spawn_wait: Time(wait),
            depends_on: depends_on.iter().map(|id| id.to_string()).collect(),
        }))
    }

    /// The encoded graph answers every query as the resolved maps do.
    #[test]
    fn encodes_chains_spawns_dependents_and_roots() {
        // session 0: r0, r1 (joins on r2, r4); session 1: r2, r3, spawned by
        // r0 after 7; session 2: r4 spawned by r2 (tree of 0); r5 standalone;
        // session 3: r6 top-level.
        let rel = releases(&[Some(0), Some(0), Some(1), Some(1), Some(2), None, Some(3)]);
        let ids: Vec<&str> = vec!["r0", "r1", "r2", "r3", "r4", "r5", "r6"];
        let declared = vec![
            None,
            dep(None, 0, &["r4", "r2", "r2"]),
            dep(Some("r0"), 7, &[]),
            None,
            dep(Some("r2"), 3, &[]),
            None,
            None,
        ];
        let graph = ReleaseGraph::owned(build(&rel, &declared, &ids).unwrap());
        assert!(graph.has_edges());
        let successors: Vec<_> = (0..7).map(|row| graph.successor(row)).collect();
        assert_eq!(successors, [Some(1), None, Some(3), None, None, None, None]);
        let preds: Vec<_> = (0..7).map(|row| graph.has_predecessor(row)).collect();
        assert_eq!(preds, [false, true, true, true, true, false, false]);
        assert_eq!(graph.spawns(0).collect::<Vec<_>>(), [(2, Time(7))]);
        assert_eq!(graph.spawns(2).collect::<Vec<_>>(), [(4, Time(3))]);
        assert_eq!(graph.spawns(1).count(), 0);
        assert_eq!(graph.dependents(2).collect::<Vec<_>>(), [1]);
        assert_eq!(graph.dependents(4).collect::<Vec<_>>(), [1]);
        assert_eq!(graph.depends_on_count(1), 2);
        assert_eq!(graph.depends_on_count(0), 0);
        assert_eq!(
            (0..4).map(|s| graph.root_of(s)).collect::<Vec<_>>(),
            [0, 0, 0, 3]
        );
        assert_eq!(graph.root_of(99), 99);
    }

    #[test]
    fn without_edges_only_chains_are_kept() {
        let rel = releases(&[Some(5), Some(5), None]);
        let graph =
            ReleaseGraph::owned(build(&rel, &[None, None, None], &["a", "b", "c"]).unwrap());
        assert!(!graph.has_edges());
        assert_eq!(graph.successor(0), Some(1));
        assert!(graph.has_predecessor(1));
        assert!(!graph.has_predecessor(2));
        assert_eq!(graph.depends_on_count(1), 0);
        assert_eq!(graph.spawns(0).count(), 0);
        assert_eq!(graph.root_of(5), 5);
    }

    #[test]
    fn a_truncated_or_out_of_range_graph_is_rejected() {
        let rel = releases(&[Some(0), Some(0)]);
        let mut bytes = build(&rel, &[None, None], &["a", "b"]).unwrap();
        assert!(Layout::read(&bytes[..bytes.len() - 8]).is_err());
        let layout = Layout::read(&bytes).unwrap();
        bytes[layout.successor..layout.successor + 4].copy_from_slice(&9u32.to_le_bytes());
        assert!(validate(&bytes, &layout).is_err());
    }
}
