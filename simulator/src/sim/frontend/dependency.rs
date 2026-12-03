//! Cross-session release edges declared by the `dependency` trace tag.
//!
//! A session trace on its own chains each session's rounds. Agentic traces add
//! edges between sessions (req-frontend's `RequestDependency` documents the
//! columns): a round can *spawn* a child session when it completes, and any
//! round can *depend on* other rounds completing before it is released. This
//! module resolves those edges from source ids to dense row indices once, when
//! a trace is parsed (the result is encoded into the [`super::graph`] that the
//! trace cache stores and replay reads), and checks the cross-row facts a single row cannot: every referenced
//! id exists, a spawn names an earlier row of another session, a top-level
//! session head declares no `depends_on` (it is released by arrival and
//! capacity, not by completions), and the whole graph is acyclic, so no round
//! can wait forever on itself.
//!
//! A spawned session belongs to its spawner's *session tree*. The tree, not the
//! session, is the capacity unit: the root holds its slot until every session
//! of the tree has finished, the way an agent's lane stays busy until its
//! subagents have drained.

use std::collections::{HashMap, VecDeque};

use anyhow::{bail, Result};

use super::arrival::{DeclaredDependency, ReleaseMetadata};
use crate::common::Time;

/// Resolved edges, indexed by row (= dense request id).
#[derive(Debug, Default, PartialEq)]
pub(super) struct ReleaseDependencies {
    /// Rows that start a child session: the spawning row and the wait after
    /// its completion.
    pub(super) spawn: HashMap<u32, (u32, Time)>,
    /// Child-session heads each row spawns when it completes.
    pub(super) spawns: HashMap<u32, Vec<u32>>,
    /// Rows that list a row in their `depends_on`.
    pub(super) dependents: HashMap<u32, Vec<u32>>,
    /// Number of distinct `depends_on` rows of each row that has any.
    pub(super) depends_on_count: HashMap<u32, u32>,
    /// Root session of every child session (top-level sessions are absent:
    /// they are their own root).
    pub(super) session_root: HashMap<u32, u32>,
}

impl ReleaseDependencies {
    /// Resolve `declared[i]` (row `i`'s edges in source ids) against
    /// `source_request_ids` (row `i`'s own id). `None` when no row declares an
    /// edge, so a trace without the tag keeps the plain chained replay.
    pub(super) fn resolve(
        releases: &[ReleaseMetadata],
        declared: &[Option<Box<DeclaredDependency>>],
        source_request_ids: &[&str],
    ) -> Result<Option<Self>> {
        if declared.iter().all(Option::is_none) {
            return Ok(None);
        }
        let index: HashMap<&str, u32> = source_request_ids
            .iter()
            .enumerate()
            .map(|(row, id)| (*id, row as u32))
            .collect();
        let lookup = |row: usize, id: &str, column: &str| -> Result<u32> {
            index.get(id).copied().ok_or_else(|| {
                anyhow::anyhow!(
                    "request {:?}: {column} names {id:?}, which is not a request of this trace",
                    source_request_ids[row]
                )
            })
        };
        let session_of = |row: usize| -> Result<u32> {
            releases[row]
                .session
                .map(|session| session.session_id)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "request {:?}: the dependency tag needs session rows",
                        source_request_ids[row]
                    )
                })
        };

        let mut deps = Self::default();
        let mut first_row_of_session: HashMap<u32, usize> = HashMap::new();
        for (row, release) in releases.iter().enumerate() {
            if let Some(session) = release.session {
                first_row_of_session
                    .entry(session.session_id)
                    .or_insert(row);
            }
        }
        for (row, declared) in declared.iter().enumerate() {
            let Some(declared) = declared else { continue };
            let session = session_of(row)?;
            let is_head = first_row_of_session.get(&session) == Some(&row);
            if let Some(parent_id) = declared.spawned_by.as_deref() {
                let parent = lookup(row, parent_id, "spawned_by")?;
                if !is_head {
                    bail!(
                        "request {:?}: spawned_by on a row that is not its session's first round",
                        source_request_ids[row]
                    );
                }
                if parent as usize >= row || session_of(parent as usize)? == session {
                    bail!(
                        "request {:?}: spawned_by must name an earlier row of another session",
                        source_request_ids[row]
                    );
                }
                let parent_session = session_of(parent as usize)?;
                let root = *deps
                    .session_root
                    .get(&parent_session)
                    .unwrap_or(&parent_session);
                deps.session_root.insert(session, root);
                deps.spawn.insert(row as u32, (parent, declared.spawn_wait));
                deps.spawns.entry(parent).or_default().push(row as u32);
            }
            let mut on: Vec<u32> = declared
                .depends_on
                .iter()
                .map(|id| lookup(row, id, "depends_on"))
                .collect::<Result<_>>()?;
            on.sort_unstable();
            on.dedup();
            if on.is_empty() {
                continue;
            }
            if is_head && declared.spawned_by.is_none() {
                bail!(
                    "request {:?}: a top-level session's first round is released by its arrival; \
                     it cannot also declare depends_on",
                    source_request_ids[row]
                );
            }
            deps.depends_on_count.insert(row as u32, on.len() as u32);
            for on in on {
                deps.dependents.entry(on).or_default().push(row as u32);
            }
        }
        deps.check_acyclic(releases, source_request_ids)?;
        Ok(Some(deps))
    }

    /// Kahn's algorithm over every release edge: session predecessor ->
    /// successor, spawner -> child head, dependency -> dependent.
    fn check_acyclic(
        &self,
        releases: &[ReleaseMetadata],
        source_request_ids: &[&str],
    ) -> Result<()> {
        let n = releases.len();
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut indegree = vec![0u32; n];
        let mut last_of_session: HashMap<u32, usize> = HashMap::new();
        for (row, release) in releases.iter().enumerate() {
            if let Some(session) = release.session {
                if let Some(previous) = last_of_session.insert(session.session_id, row) {
                    out[previous].push(row as u32);
                    indegree[row] += 1;
                }
            }
        }
        for (&from, children) in &self.spawns {
            for &child in children {
                out[from as usize].push(child);
                indegree[child as usize] += 1;
            }
        }
        for (&from, dependents) in &self.dependents {
            for &dependent in dependents {
                out[from as usize].push(dependent);
                indegree[dependent as usize] += 1;
            }
        }
        let mut queue: VecDeque<usize> = (0..n).filter(|&row| indegree[row] == 0).collect();
        let mut visited = 0usize;
        while let Some(row) = queue.pop_front() {
            visited += 1;
            for &next in &out[row] {
                indegree[next as usize] -= 1;
                if indegree[next as usize] == 0 {
                    queue.push_back(next as usize);
                }
            }
        }
        if visited != n {
            let stuck = (0..n)
                .find(|&row| indegree[row] > 0)
                .expect("a row is left");
            bail!(
                "the dependency edges form a cycle; request {:?} can never be released",
                source_request_ids[stuck]
            );
        }
        Ok(())
    }

    pub(super) fn root_of(&self, session: u32) -> u32 {
        *self.session_root.get(&session).unwrap_or(&session)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::RequestId;
    use crate::sim::frontend::SessionReleaseMetadata;

    fn releases(sessions: &[u32]) -> Vec<ReleaseMetadata> {
        sessions
            .iter()
            .enumerate()
            .map(|(row, &session_id)| ReleaseMetadata {
                request_id: RequestId(row as u32),
                trace_arrival_time_ms: 0.0,
                session: Some(SessionReleaseMetadata {
                    session_id,
                    tool_wait_after: Time::ZERO,
                }),
            })
            .collect()
    }

    fn ids(n: usize) -> Vec<&'static str> {
        (0..n)
            .map(|row| &*Box::leak(format!("r{row}").into_boxed_str()))
            .collect()
    }

    fn dep(spawned_by: Option<&str>, depends_on: &[&str]) -> Option<Box<DeclaredDependency>> {
        Some(Box::new(DeclaredDependency {
            spawned_by: spawned_by.map(str::to_string),
            spawn_wait: Time::ZERO,
            depends_on: depends_on.iter().map(|id| id.to_string()).collect(),
        }))
    }

    #[test]
    fn no_declared_edge_means_no_dependency_state() {
        let rel = releases(&[0, 0]);
        assert!(ReleaseDependencies::resolve(&rel, &[None, None], &ids(2))
            .unwrap()
            .is_none());
    }

    #[test]
    fn resolves_a_spawn_and_a_join_into_one_tree() {
        // session 0: r0, r1 (joins on r2); session 1: r2 spawned by r0.
        let rel = releases(&[0, 0, 1]);
        let declared = vec![None, dep(None, &["r2"]), dep(Some("r0"), &[])];
        let deps = ReleaseDependencies::resolve(&rel, &declared, &ids(3))
            .unwrap()
            .unwrap();
        assert_eq!(deps.spawns[&0], vec![2]);
        assert_eq!(deps.dependents[&2], vec![1]);
        assert_eq!(deps.root_of(1), 0);
        assert_eq!(deps.root_of(0), 0);
    }

    #[test]
    fn rejects_unknown_ids_late_spawns_and_cycles() {
        let rel = releases(&[0, 0, 1]);
        let unknown = vec![None, dep(None, &["nope"]), None];
        assert!(ReleaseDependencies::resolve(&rel, &unknown, &ids(3)).is_err());
        let rel_late = releases(&[0, 1, 0]);
        let late = vec![None, dep(Some("r2"), &[]), None];
        assert!(ReleaseDependencies::resolve(&rel_late, &late, &ids(3)).is_err());
        // r1 waits on r2, and r2's session is spawned by r1: a cycle.
        let cycle = vec![None, dep(None, &["r2"]), dep(Some("r1"), &[])];
        let error = ReleaseDependencies::resolve(&rel, &cycle, &ids(3)).unwrap_err();
        assert!(error.to_string().contains("cycle"), "{error}");
    }

    #[test]
    fn rejects_depends_on_on_a_top_level_head() {
        let rel = releases(&[0, 1]);
        let declared = vec![None, dep(None, &["r0"])];
        assert!(ReleaseDependencies::resolve(&rel, &declared, &ids(2)).is_err());
    }
}
