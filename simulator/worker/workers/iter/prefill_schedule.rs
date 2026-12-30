//! Decide whether a rank may compute fresh or started prompt chunks.
//! Both rules count executed batches. The simulator omits DP dummy batches
//! while waiting for reads or synchronizing at wave end.

use crate::worker::admission::request_steps::RankPrompts;
use crate::worker::admission::PendingOrderPolicy;
use crate::worker::config::PrefillScheduleMode;
use crate::worker::kv::KvCacheStore;
use crate::worker::types::WorkerStatus;

pub(super) enum PrefillSchedule {
    /// Count every Nth batch from the start of a DP wave (vLLM).
    Periodic {
        interval: u64,
        wave_start: u64,
        /// A rank that left fresh prompts queued may retry immediately.
        capacity_bound: Vec<bool>,
    },
    /// Each prefill batch protects the following N decode steps (SGLang).
    AfterPrefill {
        interval: u32,
        min_decodes: u32,
        remaining: Vec<u32>,
    },
}

impl PrefillSchedule {
    pub(super) fn new(
        mode: PrefillScheduleMode,
        interval: u32,
        min_decodes: u32,
        ranks: usize,
    ) -> Self {
        assert!(interval > 0, "prefill_schedule_interval must be positive");
        match mode {
            PrefillScheduleMode::Periodic => Self::Periodic {
                interval: u64::from(interval),
                wave_start: 0,
                capacity_bound: vec![false; ranks],
            },
            PrefillScheduleMode::AfterPrefill => Self::AfterPrefill {
                interval,
                min_decodes,
                remaining: vec![0; ranks],
            },
        }
    }

    pub(super) fn defer(
        &mut self,
        iterations: u64,
        rank: u16,
        kv: &KvCacheStore,
        any_decode: bool,
    ) -> bool {
        match self {
            Self::Periodic {
                interval,
                wave_start,
                capacity_bound,
            } => {
                *interval > 1
                    && (iterations - *wave_start) % *interval != 0
                    && !capacity_bound[usize::from(rank)]
                    && kv.has_live_decode(rank)
            }
            Self::AfterPrefill {
                min_decodes,
                remaining,
                ..
            } => {
                let left = &mut remaining[usize::from(rank)];
                // DP ranks share each extend step but compare the threshold
                // against their own running batch. Without any decode there
                // would be no real batch to advance the countdown.
                if *left == 0 {
                    return false;
                }
                if !any_decode || (*min_decodes > 0 && kv.live_decode_count(rank) < *min_decodes) {
                    *left = 0;
                }
                *left > 0
            }
        }
    }

    pub(super) fn after_fill(&mut self, rank: u16, prompts: &RankPrompts) {
        if let Self::Periodic {
            interval,
            capacity_bound,
            ..
        } = self
        {
            if *interval > 1 {
                capacity_bound[usize::from(rank)] = !prompts.queue.is_empty();
            }
        }
    }

    /// The final batch, after any context-parallel placement, determines
    /// whether any rank ran prefill. Even a continuation chunk counts.
    pub(super) fn after_batch(&mut self, has_prefill: bool) {
        if let Self::AfterPrefill {
            interval,
            remaining,
            ..
        } = self
        {
            if has_prefill {
                remaining.fill(*interval);
            } else {
                for left in remaining {
                    *left = left.saturating_sub(1);
                }
            }
        }
    }

    /// PD workers include outstanding handoffs in their queued requests.
    pub(super) fn wave_ended(&self, status: impl FnOnce() -> WorkerStatus) -> bool {
        let Self::Periodic {
            interval,
            capacity_bound,
            ..
        } = self
        else {
            return false;
        };
        if *interval == 1 || capacity_bound.len() == 1 {
            return false;
        }
        let status = status();
        status.queued_requests == 0 && status.active_requests == 0
    }

    pub(super) fn start_wave(&mut self, iterations: u64) {
        if let Self::Periodic { wave_start, .. } = self {
            *wave_start = iterations;
        }
    }
}
