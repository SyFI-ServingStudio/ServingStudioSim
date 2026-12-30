//! Which partition a request goes to when it arrives.

use crate::worker::kv::KvCacheStore;
use std::collections::HashMap;

use common::SessionInput;

#[derive(Clone, Copy, Debug)]
pub enum LoadBalance {
    Single,
    RoundRobin {
        next: u16,
    },
    /// vLLM's data-parallel load balancer (`DPLBAsyncMPClient.
    /// get_core_engine_for_request`, vllm/v1/engine/core_client.py:1546-1597):
    /// the engine with the lowest `waiting + running` wins, waiting requests
    /// count extra as KV usage climbs past one half, and the scan start rotates
    /// after every placement so ties spread round-robin.
    LeastLoaded {
        next: u16,
    },
}

impl LoadBalance {
    /// The balancer a recipe with `partitions` attention-DP partitions uses
    /// for the selector's `dp_placement`.
    pub(crate) fn for_dp(partitions: usize, placement: crate::worker::config::DpPlacement) -> Self {
        use crate::worker::config::DpPlacement;
        match (partitions, placement) {
            (1, _) => Self::Single,
            (_, DpPlacement::RoundRobin) => Self::RoundRobin { next: 0 },
            (_, DpPlacement::VllmLeastLoaded) => Self::LeastLoaded { next: 0 },
            (_, DpPlacement::LateBinding) => {
                unreachable!("late binding places no request at arrival (pipeline head)")
            }
        }
    }
}

/// One partition's load as vLLM's DP coordinator reports it per engine.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PartitionLoad {
    /// Requests placed on the partition and not yet started.
    pub waiting: u32,
    /// Requests the partition is prefilling or decoding.
    pub running: u32,
    /// Fraction of the partition's KV capacity in use, in `[0, 1]`.
    pub kv_usage: f64,
}

impl PartitionLoad {
    /// vLLM's engine score (core_client.py:1571-1579). With one API client the
    /// exact in-flight count equals `waiting + running`; waiting requests are
    /// penalised by up to 3x as KV usage rises from 50% to 100%.
    fn vllm_score(self) -> f64 {
        let mut score = f64::from(self.waiting) + f64::from(self.running);
        if self.waiting > 0 {
            score += f64::from(self.waiting) * 6.0 * (self.kv_usage - 0.5).max(0.0);
        }
        score
    }
}

impl LoadBalance {
    /// Choose a partition without applying its capacity gate. Load-aware
    /// policies must use [`Self::choose_by_load`].
    pub(crate) fn choose(&mut self, num_partitions: usize) -> usize {
        match self {
            Self::Single => 0,
            Self::RoundRobin { next } => {
                let partition = (*next as usize) % num_partitions;
                *next = ((*next as usize + 1) % num_partitions) as u16;
                partition
            }
            Self::LeastLoaded { .. } => {
                panic!("LeastLoaded placement needs partition loads; use choose_by_load")
            }
        }
    }

    /// Whether [`Self::choose_by_load`] reads the loads it is given.
    pub(crate) fn needs_load(&self) -> bool {
        matches!(self, Self::LeastLoaded { .. })
    }

    /// Choose a partition from per-partition loads (`loads[i]` is partition
    /// `i`). Policies that ignore load fall back to [`Self::choose`].
    pub(crate) fn choose_by_load(&mut self, loads: &[PartitionLoad]) -> usize {
        let Self::LeastLoaded { next } = self else {
            return self.choose(loads.len());
        };
        let num_partitions = loads.len();
        let start = (*next as usize) % num_partitions;
        let mut best = start;
        let mut best_score = f64::INFINITY;
        for offset in 0..num_partitions {
            let partition = (start + offset) % num_partitions;
            let score = loads[partition].vllm_score();
            if score < best_score {
                best_score = score;
                best = partition;
            }
        }
        *next = ((start + 1) % num_partitions) as u16;
        best
    }
}

/// Which partition a new request goes to: the one holding its context, else
/// the balance policy's.
pub(crate) struct SessionPlacement {
    balance: LoadBalance,
    /// The partition each session last ran on, when sessions are sticky.
    sessions: Option<HashMap<u32, usize>>,
    /// Soft affinity of cross-stream heads
    /// ([`Self::set_soft_cross_affinity`]); `None`: hard, as a session's own
    /// retained context.
    cross_slack: Option<u64>,
}

impl SessionPlacement {
    pub(crate) fn new(balance: LoadBalance) -> Self {
        Self {
            balance,
            sessions: None,
            cross_slack: None,
        }
    }

    /// Keep each session on the partition of its last request, as a router
    /// that knows where the session's host-tier copy lives would.
    pub(crate) fn set_sticky_sessions(&mut self) {
        self.sessions = Some(HashMap::new());
    }

    /// A cross-stream head (a session's first request sharing a prefix with
    /// another session's context, `SessionInput::Session::prefix_source`)
    /// goes to the partition holding its source unless that partition's
    /// prefill backlog exceeds the least-backlogged one's by more than the
    /// shared prefix plus `slack_tokens`; it then goes there and recomputes
    /// the prefix (each partition's tiers are its own). Not vLLM.
    pub(crate) fn set_soft_cross_affinity(&mut self, slack_tokens: u64) {
        self.cross_slack = Some(slack_tokens);
    }

    /// The partition of a new request of `session_input`. `backlog` is a
    /// partition's prefill backlog in tokens, `waiting` its queued requests.
    pub(crate) fn place(
        &mut self,
        kv_store: &KvCacheStore,
        session_input: SessionInput,
        backlog: impl Fn(usize) -> u64,
        waiting: impl Fn(usize) -> u32,
    ) -> usize {
        let partitions = kv_store.num_partitions();
        let partition = match self.affine(kv_store, session_input) {
            Some(affine) => self.soften(kv_store, session_input, affine, backlog),
            None if !self.balance.needs_load() => self.balance.choose(partitions),
            None => {
                let loads: Vec<PartitionLoad> = (0..partitions)
                    .map(|partition| PartitionLoad {
                        waiting: waiting(partition),
                        running: kv_store.status_active(partition as u16),
                        kv_usage: kv_store.kv_usage(partition as u16),
                    })
                    .collect();
                self.balance.choose_by_load(&loads)
            }
        };
        if let (Some(sessions), Some(session_id)) = (&mut self.sessions, session_input.session_id())
        {
            sessions.insert(session_id, partition);
        }
        partition
    }

    /// The partition retaining the session's (or its cross-stream prefix
    /// source's) context, else a sticky session's last partition, else its
    /// prefix source session's, whose host-tier copy lives there.
    fn affine(&self, kv_store: &KvCacheStore, session_input: SessionInput) -> Option<usize> {
        if let Some(partition) = kv_store.retained_prefix_partition(session_input) {
            return Some(usize::from(partition));
        }
        let sessions = self.sessions.as_ref()?;
        [session_input.session_id(), session_input.prefix_source()]
            .into_iter()
            .flatten()
            .find_map(|session_id| sessions.get(&session_id).copied())
    }

    /// `affine`, or under soft cross affinity, for a cross-stream head whose
    /// affinity comes from its source alone, the least-backlogged partition
    /// (the lower on a tie) when `affine`'s backlog is too long.
    fn soften(
        &self,
        kv_store: &KvCacheStore,
        session_input: SessionInput,
        affine: usize,
        backlog: impl Fn(usize) -> u64,
    ) -> usize {
        let Some(slack) = self.cross_slack else {
            return affine;
        };
        if session_input.prefix_source().is_none()
            || self
                .affine(kv_store, session_input.without_prefix_source())
                .is_some()
        {
            return affine;
        }
        let (min, least) = (0..kv_store.num_partitions())
            .map(|partition| (backlog(partition), partition))
            .min()
            .expect("at least one partition");
        let shared = u64::from(session_input.declared_prefix_tokens());
        if backlog(affine) > min + shared + slack {
            least
        } else {
            affine
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(waiting: u32, running: u32, kv_usage: f64) -> PartitionLoad {
        PartitionLoad {
            waiting,
            running,
            kv_usage,
        }
    }

    #[test]
    fn the_selector_placement_picks_the_balancer() {
        use crate::worker::config::DpPlacement;
        assert!(matches!(
            LoadBalance::for_dp(1, DpPlacement::VllmLeastLoaded),
            LoadBalance::Single
        ));
        assert!(matches!(
            LoadBalance::for_dp(4, DpPlacement::RoundRobin),
            LoadBalance::RoundRobin { next: 0 }
        ));
        assert!(matches!(
            LoadBalance::for_dp(4, DpPlacement::VllmLeastLoaded),
            LoadBalance::LeastLoaded { next: 0 }
        ));
    }

    #[test]
    fn round_robin_wraps_across_partitions() {
        let mut placement = LoadBalance::RoundRobin { next: 0 };
        assert_eq!(placement.choose(2), 0);
        assert_eq!(placement.choose(2), 1);
        assert_eq!(placement.choose(2), 0);
    }

    #[test]
    fn least_loaded_rotates_ties_like_round_robin() {
        let mut placement = LoadBalance::LeastLoaded { next: 0 };
        let idle = [PartitionLoad::default(); 3];
        assert_eq!(placement.choose_by_load(&idle), 0);
        assert_eq!(placement.choose_by_load(&idle), 1);
        assert_eq!(placement.choose_by_load(&idle), 2);
        assert_eq!(placement.choose_by_load(&idle), 0);
    }

    #[test]
    fn least_loaded_picks_fewest_outstanding_requests() {
        let mut placement = LoadBalance::LeastLoaded { next: 0 };
        let loads = [load(0, 5, 0.1), load(1, 1, 0.1), load(0, 3, 0.1)];
        assert_eq!(placement.choose_by_load(&loads), 1);
        // The scan start moved to partition 1 but the minimum is unchanged.
        assert_eq!(placement.choose_by_load(&loads), 1);
    }

    #[test]
    fn least_loaded_penalises_waiting_under_kv_pressure() {
        let mut placement = LoadBalance::LeastLoaded { next: 0 };
        // Partition 0: 2 waiting at 100% KV -> 2 + 2 + 2*6*0.5 = 10.
        // Partition 1: 0 waiting, 8 running -> 8.
        let loads = [load(2, 2, 1.0), load(0, 8, 1.0)];
        assert_eq!(placement.choose_by_load(&loads), 1);
        // Below 50% usage the penalty is off: 4 < 8.
        let mut placement = LoadBalance::LeastLoaded { next: 0 };
        let loads = [load(2, 2, 0.5), load(0, 8, 0.5)];
        assert_eq!(placement.choose_by_load(&loads), 0);
    }

    #[test]
    fn non_load_policies_ignore_loads() {
        let mut placement = LoadBalance::RoundRobin { next: 0 };
        let loads = [load(9, 9, 1.0), PartitionLoad::default()];
        assert_eq!(placement.choose_by_load(&loads), 0);
        assert_eq!(placement.choose_by_load(&loads), 1);
        assert!(!placement.needs_load());
        assert!(LoadBalance::LeastLoaded { next: 0 }.needs_load());
    }
}
