//! The run-independent release topology of a trace, in a flat byte layout.
//!
//! Replay needs, per row, the next round of its session and whether the row
//! enters through a predecessor (a later round) rather than through the head
//! cursor. Neither depends on the run (arrival mode, capacity): both are a
//! function of the rows alone.
//!
//! Rebuilt at every load as `Vec`s over every row, together with a release
//! record and a request-store slot per row, that was per-run private memory
//! proportional to the whole trace, although a closed-loop run admits a small
//! fraction of a large trace. So it is built once, when the trace cache is
//! written, as the byte layout below, and every later run reads it straight
//! from the mapped cache: shared page cache, no private copy. A parse without
//! the cache builds the same bytes in memory, so replay has one reader either
//! way.
//!
//! Layout (little-endian; every section starts 8-aligned), `n` rows:
//!
//! ```text
//! header     u64: n
//! successor  u32 x n   next round of the row's session, or NONE
//! flags      u8  x n   bit 0: enters through a predecessor
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;

use super::arrival::ReleaseMetadata;
use super::cache::CachedTrace;

const NONE: u32 = u32::MAX;
const HEADER_BYTES: usize = 8;
const HAS_PREDECESSOR: u8 = 1;

/// Where each section of a graph of `rows` rows starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    rows: usize,
    successor: usize,
    flags: usize,
    end: usize,
}

fn take(at: &mut usize, bytes: usize) -> usize {
    let start = *at;
    *at = (start + bytes).div_ceil(8) * 8;
    start
}

impl Layout {
    fn of(rows: usize) -> Self {
        let mut at = HEADER_BYTES;
        let successor = take(&mut at, 4 * rows);
        let flags = take(&mut at, rows);
        Self {
            rows,
            successor,
            flags,
            end: at,
        }
    }

    /// The layout `bytes` declares, if it is exactly that long.
    fn read(bytes: &[u8]) -> std::result::Result<Self, String> {
        if bytes.len() < HEADER_BYTES {
            return Err("release graph header runs past the file".into());
        }
        let rows = usize::try_from(u64_at(bytes, 0))
            .ok()
            .filter(|&rows| rows <= bytes.len())
            .ok_or_else(|| "release graph row count runs past the file".to_string())?;
        let layout = Self::of(rows);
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

/// Encode the release topology of `releases`.
pub(super) fn build(releases: &[ReleaseMetadata]) -> Result<Vec<u8>> {
    anyhow::ensure!(
        releases.len() < NONE as usize,
        "a trace holds at most {} rows",
        NONE - 1
    );
    let rows = releases.len();
    let (successor, flags) = build_chains(releases);
    let layout = Layout::of(rows);
    let mut out = vec![0u8; layout.end];
    out[0..8].copy_from_slice(&(rows as u64).to_le_bytes());
    for (index, value) in successor.iter().enumerate() {
        let at = layout.successor + 4 * index;
        out[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    out[layout.flags..layout.flags + rows].copy_from_slice(&flags);
    Ok(out)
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

    /// The next round of row `index`'s session.
    pub(super) fn successor(&self, index: usize) -> Option<u32> {
        let next = u32_at(self.bytes(), self.layout.successor + 4 * index);
        (next != NONE).then_some(next)
    }

    /// Whether row `index` enters through a predecessor (a later round of its
    /// session) rather than through the head cursor.
    pub(super) fn has_predecessor(&self, index: usize) -> bool {
        self.bytes()[self.layout.flags + index] & HAS_PREDECESSOR != 0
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

/// Every successor names a row and every flag is known.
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
    use crate::common::{RequestId, Time};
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

    /// Interleaved sessions chain in row order; a row without a session is a
    /// head with no successor.
    #[test]
    fn encodes_each_sessions_chain_in_row_order() {
        let rel = releases(&[Some(5), Some(2), Some(5), None, Some(2), Some(5)]);
        let graph = ReleaseGraph::owned(build(&rel).unwrap());
        let successors: Vec<_> = (0..6).map(|row| graph.successor(row)).collect();
        assert_eq!(successors, [Some(2), Some(4), Some(5), None, None, None]);
        let preds: Vec<_> = (0..6).map(|row| graph.has_predecessor(row)).collect();
        assert_eq!(preds, [false, false, true, false, true, true]);
    }

    #[test]
    fn a_truncated_or_out_of_range_graph_is_rejected() {
        let rel = releases(&[Some(0), Some(0)]);
        let mut bytes = build(&rel).unwrap();
        assert!(check(&bytes, 2).is_ok());
        assert!(check(&bytes, 3).is_err());
        assert!(Layout::read(&bytes[..bytes.len() - 8]).is_err());
        let layout = Layout::read(&bytes).unwrap();
        bytes[layout.successor..layout.successor + 4].copy_from_slice(&9u32.to_le_bytes());
        assert!(validate(&bytes, &layout).is_err());
        let mut flagged = build(&rel).unwrap();
        flagged[layout.flags] = 0b10;
        assert!(validate(&flagged, &layout).is_err());
    }
}
