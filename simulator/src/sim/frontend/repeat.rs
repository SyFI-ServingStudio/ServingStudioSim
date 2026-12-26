//! Replay a loaded trace several times, optionally shuffled
//! (`workload.trace_repeat`, `workload.trace_shuffle_seed`).
//!
//! A closed-loop run that would otherwise start every session of a trace
//! before the run ends needs a longer trace; one whose file order is not a
//! uniform mix needs the order mixed. Both used to be pre-expanded CSV files
//! derived from the published trace. They are a replay setting instead, so a
//! run reads the published file as it is.
//!
//! The unit copied and shuffled is a session *tree*: a session with every
//! session it spawned (the `dependency` tag), a session alone without the tag,
//! or a row without a session. Every copy gets its own request and session ids
//! — copy `k > 0` appends `#k` to a session id, and a request id of the
//! canonical `session_<session>_round_<n>` form names the renamed session
//! (`session_<session>#k_round_<n>`); any other request id gets `#k` appended —
//! and its `spawned_by`, `depends_on` and `prefix_from` references stay inside
//! the copy, so no two copies share a prefix chain or an edge.
//!
//! Without a seed the copies follow one another in trace order, each one's
//! arrival timeline shifted by `period` = the last arrival plus the mean gap
//! between tree arrivals. With a seed the trees of all copies, in that same
//! copy-major order, are permuted as Python's `random.Random(seed).shuffle`
//! permutes a list, each tree's rows kept together and in order; the tree at
//! position `j` then arrives at the `j mod N`-th smallest original tree arrival
//! plus `(j div N) * period` (N trees per copy), its later rows keeping their
//! offsets. Python's permutation makes a seed mean the same order to the
//! Python tools that derived such traces before (TraceLab v3.1's
//! `v31_for_sim.py --repeat K --seed S`), so a run can be checked against them.
//!
//! The result is what loading the expanded file would give: dense ids follow
//! the new row order, exactly as the loader assigns them.

use std::collections::HashMap;

use anyhow::{bail, Result};

use super::arrival::{DeclaredDependency, ReleaseMetadata, ScheduledRequest};
use super::dependency::ReleaseDependencies;
use super::schema::{SourceIdentities, TraceDefinition};
use crate::common::{RequestId, SessionInput, Time};

/// How many times a trace is replayed and in what order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceRepeat {
    copies: u32,
    shuffle_seed: Option<u64>,
}

impl Default for TraceRepeat {
    fn default() -> Self {
        Self::ONCE
    }
}

impl TraceRepeat {
    /// The trace once, as written.
    pub const ONCE: Self = Self {
        copies: 1,
        shuffle_seed: None,
    };

    pub fn new(copies: u32, shuffle_seed: Option<u64>) -> Result<Self> {
        if copies == 0 {
            bail!("workload.trace_repeat must be at least 1");
        }
        Ok(Self {
            copies,
            shuffle_seed,
        })
    }

    pub(super) fn is_once(self) -> bool {
        self == Self::ONCE
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TreeKey {
    /// Root session of a tree.
    Session(u32),
    /// A row without a session.
    Row(usize),
}

/// Expand parsed `requests` (with their `identities` and declared edges) per
/// `plan`. Arrivals must already be non-decreasing in row order; the caller
/// checks the result's again (a shuffled tree whose later rows arrive after
/// the next tree's slot breaks the order and is rejected there).
pub(super) fn apply<D: TraceDefinition>(
    plan: TraceRepeat,
    requests: Vec<ScheduledRequest<D>>,
    identities: SourceIdentities,
) -> Result<(Vec<ScheduledRequest<D>>, SourceIdentities)> {
    if plan.is_once() {
        return Ok((requests, identities));
    }
    let copies = plan.copies;
    let releases: Vec<ReleaseMetadata> = requests.iter().map(|request| request.release).collect();
    let edges = ReleaseDependencies::resolve(
        &releases,
        identities.declared_dependencies(),
        identities.request_source_ids(),
    )?;
    let edges = edges.as_ref();

    // Trees in order of first appearance, each with its rows in order.
    let mut tree_index: HashMap<TreeKey, usize> = HashMap::new();
    let mut tree_rows: Vec<Vec<usize>> = Vec::new();
    for (row, request) in requests.iter().enumerate() {
        let key = match request.release.session {
            Some(session) => TreeKey::Session(edges.map_or(session.session_id, |edges| {
                edges.root_of(session.session_id)
            })),
            None => TreeKey::Row(row),
        };
        let tree = *tree_index.entry(key).or_insert_with(|| {
            tree_rows.push(Vec::new());
            tree_rows.len() - 1
        });
        tree_rows[tree].push(row);
    }
    let trees = tree_rows.len();
    let total_trees = trees as u64 * copies as u64;
    let total_rows = requests.len() as u64 * copies as u64;
    if total_rows > u32::MAX as u64 || total_trees > u32::MAX as u64 {
        bail!(
            "workload.trace_repeat {copies} makes {total_rows} rows, more than request ids can \
             number"
        );
    }

    let arrival = |row: usize| requests[row].release.trace_arrival_time_ms;
    let tree_arrival: Vec<f64> = tree_rows.iter().map(|rows| arrival(rows[0])).collect();
    let mut sorted_arrivals = tree_arrival.clone();
    sorted_arrivals.sort_by(f64::total_cmp);
    let last_arrival = requests
        .iter()
        .map(|request| request.release.trace_arrival_time_ms)
        .fold(f64::NEG_INFINITY, f64::max);
    let period = last_arrival
        + (sorted_arrivals[trees - 1] - sorted_arrivals[0]) / (trees.max(2) - 1) as f64;

    // (copy, source row, arrival) of every output row, in output order.
    let mut emitted: Vec<(u32, usize, f64)> = Vec::with_capacity(total_rows as usize);
    match plan.shuffle_seed {
        None => {
            for copy in 0..copies {
                let shift = copy as f64 * period;
                emitted.extend((0..requests.len()).map(|row| (copy, row, arrival(row) + shift)));
            }
        }
        Some(seed) => {
            let mut order: Vec<(u32, usize)> = (0..copies)
                .flat_map(|copy| (0..trees).map(move |tree| (copy, tree)))
                .collect();
            PythonRandom::new(seed).shuffle(&mut order);
            for (position, &(copy, tree)) in order.iter().enumerate() {
                let slot = sorted_arrivals[position % trees] + (position / trees) as f64 * period;
                let first = tree_arrival[tree];
                emitted.extend(
                    tree_rows[tree]
                        .iter()
                        .map(|&row| (copy, row, slot + (arrival(row) - first))),
                );
            }
        }
    }

    // Dense session ids by first appearance in the new order, as the loader
    // would assign them; a `prefix_from` source may come later, so all are
    // assigned before any row is rebuilt.
    let source_sessions = identities.session_source_ids();
    let source_requests = identities.request_source_ids();
    let mut session_ids: HashMap<(u32, u32), u32> = HashMap::new();
    let mut session_names: Vec<String> = Vec::new();
    let mut session_starts: Vec<Time> = Vec::new();
    for &(copy, row, arrival) in &emitted {
        if let Some(session) = requests[row].release.session {
            session_ids
                .entry((copy, session.session_id))
                .or_insert_with(|| {
                    session_names.push(copy_name(
                        &source_sessions[session.session_id as usize],
                        copy,
                    ));
                    session_starts.push(Time::from_ms(arrival));
                    session_names.len() as u32 - 1
                });
        }
    }
    let session = |copy: u32, source: u32| session_ids[&(copy, source)];

    // A row's name in copy `copy`; `depends_on` / `spawned_by` name rows.
    let request_name = |row: usize, copy: u32| -> String {
        let name = &source_requests[row];
        if copy == 0 {
            return name.clone();
        }
        if let Some(session) = requests[row].release.session {
            let session = &source_sessions[session.session_id as usize];
            if let Some(round) = name
                .strip_prefix("session_")
                .and_then(|rest| rest.strip_prefix(session.as_str()))
                .and_then(|rest| rest.strip_prefix("_round_"))
            {
                return format!("session_{session}#{copy}_round_{round}");
            }
        }
        format!("{name}#{copy}")
    };
    let declared: HashMap<usize, &DeclaredDependency> = identities
        .declared_dependencies()
        .iter()
        .map(|(request, dependency)| (request.0 as usize, dependency))
        .collect();
    let row_of: HashMap<&str, usize> = if !declared.is_empty() {
        source_requests
            .iter()
            .enumerate()
            .map(|(row, name)| (name.as_str(), row))
            .collect()
    } else {
        HashMap::new()
    };
    let reference = |name: &mut String, copy: u32| {
        // Resolved after the repeat; an unknown id keeps its error message.
        *name = match row_of.get(name.as_str()) {
            Some(&row) => request_name(row, copy),
            None => format!("{name}#{copy}"),
        };
    };

    let mut request_names = Vec::with_capacity(emitted.len());
    let mut dependencies = Vec::with_capacity(declared.len() * copies as usize);
    let mut output = Vec::with_capacity(emitted.len());
    for (index, &(copy, row, arrival)) in emitted.iter().enumerate() {
        let mut request = requests[row].clone();
        request.release.request_id = RequestId(index as u32);
        request.release.trace_arrival_time_ms = arrival;
        if let Some(release_session) = &mut request.release.session {
            release_session.session_id = session(copy, release_session.session_id);
        }
        if let Some(SessionInput::Session {
            session_id,
            session_start_time,
            prefix_source,
            ..
        }) = request.definition.session_input_mut()
        {
            *session_id = session(copy, *session_id);
            *session_start_time = session_starts[*session_id as usize];
            if let Some(prefix_source) = prefix_source {
                prefix_source.session_id = session(copy, prefix_source.session_id);
            }
        }
        if let Some(&dependency) = declared.get(&row) {
            let mut dependency = dependency.clone();
            if copy > 0 {
                if let Some(parent) = &mut dependency.spawned_by {
                    reference(parent, copy);
                }
                for on in &mut dependency.depends_on {
                    reference(on, copy);
                }
            }
            dependencies.push((RequestId(index as u32), dependency));
        }
        request_names.push(request_name(row, copy));
        output.push(request);
    }
    let mut identities = SourceIdentities::from_parts(session_names, request_names, dependencies);
    identities.finish_loading()?;
    Ok((output, identities))
}

/// Copy `copy`'s name for source session id `name`: the id itself for the
/// first copy.
fn copy_name(name: &str, copy: u32) -> String {
    if copy == 0 {
        name.to_string()
    } else {
        format!("{name}#{copy}")
    }
}

/// CPython's `random.Random` (MT19937, `init_by_array` seeding), just far
/// enough for `shuffle`: the same seed permutes a list the same way.
struct PythonRandom {
    state: [u32; 624],
    index: usize,
}

impl PythonRandom {
    const N: usize = 624;
    const M: usize = 397;

    /// `random.Random(seed)` for a non-negative integer seed: `init_by_array`
    /// over the seed's 32-bit words, least significant first (one word for 0).
    fn new(seed: u64) -> Self {
        let key: Vec<u32> = if seed >> 32 == 0 {
            vec![seed as u32]
        } else {
            vec![seed as u32, (seed >> 32) as u32]
        };
        let mut state = [0u32; Self::N];
        state[0] = 19_650_218;
        for i in 1..Self::N {
            state[i] = 1_812_433_253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..Self::N.max(key.len()) {
            state[i] = (state[i] ^ (state[i - 1] ^ (state[i - 1] >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= Self::N {
                state[0] = state[Self::N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..Self::N - 1 {
            state[i] = (state[i]
                ^ (state[i - 1] ^ (state[i - 1] >> 30)).wrapping_mul(1_566_083_941))
            .wrapping_sub(i as u32);
            i += 1;
            if i >= Self::N {
                state[0] = state[Self::N - 1];
                i = 1;
            }
        }
        state[0] = 0x8000_0000;
        Self {
            state,
            index: Self::N,
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= Self::N {
            for k in 0..Self::N {
                let y =
                    (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % Self::N] & 0x7fff_ffff);
                let mag = if y & 1 == 0 { 0 } else { 0x9908_b0df };
                self.state[k] = self.state[(k + Self::M) % Self::N] ^ (y >> 1) ^ mag;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `_randbelow_with_getrandbits(n)`, for 1 <= n < 2^32.
    fn below(&mut self, n: u32) -> u32 {
        let bits = 32 - n.leading_zeros();
        loop {
            let r = self.next_u32() >> (32 - bits);
            if r < n {
                return r;
            }
        }
    }

    /// `random.shuffle`: Fisher-Yates from the back.
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i as u32 + 1) as usize;
            items.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shuffled(seed: u64, n: usize) -> Vec<usize> {
        let mut items: Vec<usize> = (0..n).collect();
        PythonRandom::new(seed).shuffle(&mut items);
        items
    }

    /// Reference permutations from CPython 3.12:
    /// `x = list(range(n)); random.Random(seed).shuffle(x)`.
    #[test]
    fn shuffle_matches_cpython() {
        assert_eq!(shuffled(0, 10), vec![7, 8, 1, 5, 3, 4, 2, 0, 9, 6]);
        assert_eq!(shuffled(0, 1), vec![0]);
        assert_eq!(shuffled(0, 2), vec![0, 1]);
        assert_eq!(
            shuffled(7, 25),
            vec![
                13, 19, 5, 22, 23, 16, 7, 24, 9, 6, 15, 0, 18, 8, 14, 21, 11, 3, 17, 2, 1, 20, 12,
                4, 10
            ]
        );
        assert_eq!(
            shuffled((1 << 40) + 3, 12),
            vec![10, 7, 2, 6, 9, 11, 5, 4, 1, 8, 0, 3]
        );
        let long = shuffled(0, 87_230);
        assert_eq!(
            &long[..8],
            &[48808, 27107, 71774, 55890, 25187, 67876, 44107, 1174]
        );
        assert_eq!(&long[long.len() - 4..], &[33936, 5306, 55125, 50494]);
    }

    #[test]
    fn zero_copies_is_rejected() {
        assert!(TraceRepeat::new(0, None).is_err());
        assert!(TraceRepeat::new(1, None).unwrap().is_once());
        assert!(!TraceRepeat::new(1, Some(0)).unwrap().is_once());
    }
}
