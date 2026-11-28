//! Partition placement policy used by local admission lifecycles.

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
    /// Not vLLM: the partition holding the fewest context tokens (its decode
    /// requests' KV plus the hand-offs queued or pulling into it), since a
    /// decode step's sparse-attention indexer and host-miss work grow with
    /// context; ties rotate as [`Self::LeastLoaded`]'s and fall back to its
    /// request score.
    LeastKvTokens {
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
            (_, DpPlacement::LeastKvTokens) => Self::LeastKvTokens { next: 0 },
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
    /// Context tokens the partition decodes or is about to (read only by
    /// [`LoadBalance::LeastKvTokens`]).
    pub kv_tokens: u64,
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
            Self::LeastLoaded { .. } | Self::LeastKvTokens { .. } => {
                panic!("load-aware placement needs partition loads; use choose_by_load")
            }
        }
    }

    /// Whether [`Self::choose_by_load`] reads the loads it is given.
    pub(crate) fn needs_load(&self) -> bool {
        matches!(self, Self::LeastLoaded { .. } | Self::LeastKvTokens { .. })
    }

    /// Whether [`Self::choose_by_load`] reads [`PartitionLoad::kv_tokens`].
    pub(crate) fn needs_kv_tokens(&self) -> bool {
        matches!(self, Self::LeastKvTokens { .. })
    }

    /// The score a load-aware policy minimises, lexicographically.
    fn score(&self, load: PartitionLoad) -> (f64, f64) {
        match self {
            Self::LeastKvTokens { .. } => (load.kv_tokens as f64, load.vllm_score()),
            _ => (load.vllm_score(), 0.0),
        }
    }

    /// Choose a partition from per-partition loads (`loads[i]` is partition
    /// `i`). Policies that ignore load fall back to [`Self::choose`].
    pub(crate) fn choose_by_load(&mut self, loads: &[PartitionLoad]) -> usize {
        let (Self::LeastLoaded { next } | Self::LeastKvTokens { next }) = *self else {
            return self.choose(loads.len());
        };
        let num_partitions = loads.len();
        let start = (next as usize) % num_partitions;
        let mut best = start;
        let mut best_score = (f64::INFINITY, f64::INFINITY);
        for offset in 0..num_partitions {
            let partition = (start + offset) % num_partitions;
            let score = self.score(loads[partition]);
            if score < best_score {
                best_score = score;
                best = partition;
            }
        }
        if let Self::LeastLoaded { next } | Self::LeastKvTokens { next } = self {
            *next = ((start + 1) % num_partitions) as u16;
        }
        best
    }
}

impl LoadBalance {
    /// [`Self::choose_by_load`] restricted to the partitions `eligible`
    /// admits; `None` when it admits none.
    pub(crate) fn choose_among(
        &mut self,
        loads: &[PartitionLoad],
        eligible: &[bool],
    ) -> Option<usize> {
        let num_partitions = eligible.len();
        let (start, by_load) = match *self {
            Self::Single => return eligible.first().copied().unwrap_or(false).then_some(0),
            Self::RoundRobin { next } => (next as usize % num_partitions, false),
            Self::LeastLoaded { next } | Self::LeastKvTokens { next } => {
                (next as usize % num_partitions, true)
            }
        };
        let mut best: Option<(usize, (f64, f64))> = None;
        for offset in 0..num_partitions {
            let partition = (start + offset) % num_partitions;
            if !eligible[partition] {
                continue;
            }
            if !by_load {
                best = Some((partition, (0.0, 0.0)));
                break;
            }
            let score = self.score(loads[partition]);
            if best.is_none_or(|(_, best_score)| score < best_score) {
                best = Some((partition, score));
            }
        }
        let (chosen, _) = best?;
        match self {
            Self::RoundRobin { next } => *next = ((chosen + 1) % num_partitions) as u16,
            Self::LeastLoaded { next } | Self::LeastKvTokens { next } => {
                *next = ((start + 1) % num_partitions) as u16
            }
            Self::Single => {}
        }
        Some(chosen)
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
            kv_tokens: 0,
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

    #[test]
    fn choose_among_skips_ranks_that_do_not_fit() {
        let loads = [load(0, 0, 0.0), load(0, 5, 0.0), load(0, 1, 0.0)];
        let mut least = LoadBalance::LeastLoaded { next: 0 };
        assert_eq!(least.choose_among(&loads, &[false, true, true]), Some(2));
        assert_eq!(least.choose_among(&loads, &[false, false, false]), None);
        let mut round_robin = LoadBalance::RoundRobin { next: 0 };
        assert_eq!(
            round_robin.choose_among(&loads, &[false, true, true]),
            Some(1)
        );
        assert_eq!(
            round_robin.choose_among(&loads, &[true, true, false]),
            Some(0)
        );
    }
}
