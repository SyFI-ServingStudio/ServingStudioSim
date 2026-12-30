//! When a rank may fill its prefill budget, before started or queued prompts
//! compete for it. The worker counts executed batches, including decode-only
//! batches. Empty scheduling attempts and elapsed time do not advance the count.
//! DP dummy batches while waiting for reads or synchronizing at wave end
//! are not simulated.

use crate::worker::admission::request_steps::RankPrompts;
use crate::worker::admission::PendingOrderPolicy;
use crate::worker::kv::KvCacheStore;
use crate::worker::types::WorkerStatus;

pub(super) struct PrefillSchedule {
    interval: u64,
    /// Lifetime iteration count at the start of this DP wave.
    wave_start: u64,
    /// A rank that left fresh prompts queued on its last unthrottled
    /// attempt may try again immediately (vLLM's prefill_capacity_bound).
    capacity_bound: Vec<bool>,
}

impl PrefillSchedule {
    pub(super) fn new(interval: u32, ranks: usize) -> Self {
        assert!(interval > 0, "prefill_schedule_interval must be positive");
        Self {
            interval: u64::from(interval),
            wave_start: 0,
            capacity_bound: vec![false; ranks],
        }
    }

    pub(super) fn defer(&self, iterations: u64, rank: u16, kv: &KvCacheStore) -> bool {
        self.interval > 1
            && (iterations - self.wave_start) % self.interval != 0
            && !self.capacity_bound[usize::from(rank)]
            && kv.has_live_decode(rank)
    }

    pub(super) fn after_fill(&mut self, rank: u16, prompts: &RankPrompts) {
        if self.interval > 1 {
            self.capacity_bound[usize::from(rank)] = prompts.queue.len() > 0;
        }
    }

    /// Inspect the whole worker only when a wave reset is possible. PD
    /// workers include outstanding handoffs in their queued requests.
    pub(super) fn wave_ended(&self, status: impl FnOnce() -> WorkerStatus) -> bool {
        if self.interval == 1 || self.capacity_bound.len() == 1 {
            return false;
        }
        let status = status();
        status.queued_requests == 0 && status.active_requests == 0
    }

    pub(super) fn start_wave(&mut self, iterations: u64) {
        self.wave_start = iterations;
    }
}
