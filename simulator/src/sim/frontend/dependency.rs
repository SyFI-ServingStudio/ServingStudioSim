//! Cross-session release edges declared by the `dependency` trace tag.
//!
//! A session trace on its own chains each session's rounds. Agentic traces add
//! edges between sessions (req-frontend's `RequestDependency` documents the
//! columns): a round can *spawn* a child session when it completes, and any
//! round can *depend on* other rounds completing before it is released. This
//! module resolves those edges from source ids to rows once, when a trace is
//! parsed (the result is encoded into the [`super::graph`] that the trace cache
//! stores and replay reads), and checks the cross-row facts a single row
//! cannot: every referenced id exists, a spawn names an earlier row of another
//! session, a top-level session head declares no `depends_on` (it is released
//! by arrival and capacity, not by completions), and the whole graph is
//! acyclic, so no round can wait forever on itself.
//!
//! A spawned session belongs to its spawner's *session tree*. The tree, not the
//! session, is the capacity unit: the root holds its slot until every session
//! of the tree has finished, the way an agent's lane stays busy until its
//! subagents have drained.

use std::collections::{HashMap, VecDeque};

use anyhow::{anyhow, bail, Result};

use super::arrival::{DeclaredDependency, ReleaseMetadata};
use crate::common::{RequestId, Time};

/// Resolved edges, by row (= dense request id).
#[derive(Debug, Default, PartialEq)]
pub(super) struct ReleaseDependencies {
    /// Child-session heads each row spawns when it completes, with each
    /// child's wait after that completion, in row order of the children.
    pub(super) spawns: HashMap<u32, Vec<(u32, Time)>>,
    /// Rows that list a row in their `depends_on`, in row order.
    pub(super) dependents: HashMap<u32, Vec<u32>>,
    /// Number of distinct `depends_on` rows of each row that has any.
    pub(super) depends_on_count: HashMap<u32, u32>,
    /// Root session of every child session (top-level sessions are absent:
    /// they are their own root).
    session_root: HashMap<u32, u32>,
}

impl ReleaseDependencies {
    /// Resolve `declared` (edges in source ids, by row, in row order) against
    /// `source_request_ids` (every row's own id). `None` when no row declares
    /// an edge, so a trace without the tag keeps the plain chained replay.
    pub(super) fn resolve(
        releases: &[ReleaseMetadata],
        declared: &[(RequestId, DeclaredDependency)],
        source_request_ids: &[String],
    ) -> Result<Option<Self>> {
        if declared.is_empty() {
            return Ok(None);
        }
        let index: HashMap<&str, u32> = source_request_ids
            .iter()
            .enumerate()
            .map(|(row, id)| (id.as_str(), row as u32))
            .collect();
        let lookup = |row: usize, id: &str, column: &str| -> Result<u32> {
            index.get(id).copied().ok_or_else(|| {
                anyhow!(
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
                    anyhow!(
                        "request {:?}: the dependency tag needs session rows",
                        source_request_ids[row]
                    )
                })
        };

        let mut first_row_of_session: HashMap<u32, usize> = HashMap::new();
        for (row, release) in releases.iter().enumerate() {
            if let Some(session) = release.session {
                first_row_of_session
                    .entry(session.session_id)
                    .or_insert(row);
            }
        }
        let mut deps = Self::default();
        for (request, declared) in declared {
            let row = request.0 as usize;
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
                let parent_session = session_of(parent as usize)?;
                if parent as usize >= row || parent_session == session {
                    bail!(
                        "request {:?}: spawned_by must name an earlier row of another session",
                        source_request_ids[row]
                    );
                }
                // The parent row is earlier, so its session's root is final.
                let root = deps.root_of(parent_session);
                deps.session_root.insert(session, root);
                deps.spawns
                    .entry(parent)
                    .or_default()
                    .push((row as u32, declared.spawn_wait));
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
        source_request_ids: &[String],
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
        let spawn_edges = self
            .spawns
            .iter()
            .flat_map(|(&from, children)| children.iter().map(move |&(child, _)| (from, child)));
        let dependency_edges = self
            .dependents
            .iter()
            .flat_map(|(&from, dependents)| dependents.iter().map(move |&to| (from, to)));
        for (from, to) in spawn_edges.chain(dependency_edges) {
            out[from as usize].push(to);
            indegree[to as usize] += 1;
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

    /// Tree root of `session` (itself when top-level).
    pub(super) fn root_of(&self, session: u32) -> u32 {
        *self.session_root.get(&session).unwrap_or(&session)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    fn ids(n: usize) -> Vec<String> {
        (0..n).map(|row| format!("r{row}")).collect()
    }

    fn dep(
        row: u32,
        spawned_by: Option<&str>,
        depends_on: &[&str],
    ) -> (RequestId, DeclaredDependency) {
        (
            RequestId(row),
            DeclaredDependency {
                spawned_by: spawned_by.map(str::to_string),
                spawn_wait: Time::ZERO,
                depends_on: depends_on.iter().map(|id| id.to_string()).collect(),
            },
        )
    }

    #[test]
    fn no_declared_edge_means_no_dependency_state() {
        let rel = releases(&[0, 0]);
        assert!(ReleaseDependencies::resolve(&rel, &[], &ids(2))
            .unwrap()
            .is_none());
    }

    /// A grandchild joins its grandparent's tree; duplicate `depends_on` ids
    /// count once.
    #[test]
    fn resolves_spawns_and_joins_into_one_tree() {
        // session 0: r0, r1 (joins on r2 twice); session 1: r2 spawned by r0;
        // session 2: r3 spawned by r2.
        let rel = releases(&[0, 0, 1, 2]);
        let declared = vec![
            dep(1, None, &["r2", "r2"]),
            dep(2, Some("r0"), &[]),
            dep(3, Some("r2"), &[]),
        ];
        let deps = ReleaseDependencies::resolve(&rel, &declared, &ids(4))
            .unwrap()
            .unwrap();
        assert_eq!(deps.spawns[&0], vec![(2, Time::ZERO)]);
        assert_eq!(deps.dependents[&2], vec![1]);
        assert_eq!(deps.depends_on_count[&1], 1);
        assert_eq!(
            (0..3).map(|s| deps.root_of(s)).collect::<Vec<_>>(),
            [0, 0, 0]
        );
    }

    #[test]
    fn rejects_unknown_ids_late_spawns_and_cycles() {
        let rel = releases(&[0, 0, 1]);
        let unknown = vec![dep(1, None, &["nope"])];
        let error = ReleaseDependencies::resolve(&rel, &unknown, &ids(3)).unwrap_err();
        assert!(
            error.to_string().contains("not a request of this trace"),
            "{error}"
        );
        let rel_late = releases(&[0, 1, 0]);
        let late = vec![dep(1, Some("r2"), &[])];
        assert!(ReleaseDependencies::resolve(&rel_late, &late, &ids(3)).is_err());
        // r1 waits on r2, and r2's session is spawned by r1: a cycle.
        let cycle = vec![dep(1, None, &["r2"]), dep(2, Some("r1"), &[])];
        let error = ReleaseDependencies::resolve(&rel, &cycle, &ids(3)).unwrap_err();
        assert!(error.to_string().contains("cycle"), "{error}");
    }

    #[test]
    fn rejects_depends_on_on_a_top_level_head() {
        let rel = releases(&[0, 1]);
        let declared = vec![dep(1, None, &["r0"])];
        assert!(ReleaseDependencies::resolve(&rel, &declared, &ids(2)).is_err());
    }
}
