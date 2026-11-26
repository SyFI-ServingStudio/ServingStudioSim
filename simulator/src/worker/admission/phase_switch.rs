//! Phase-switched scheduling: one prefill budget shared by every attention DP
//! partition, and a bound on how long prefill-only iterations may starve live
//! decode.
//!
//! A phase-switched engine prices a prefill iteration as one tensor-parallel
//! pass over every partition's chunks, so its budget is one number, not one
//! per partition ([`PhaseSwitchConfig::shared_prefill_tokens`]). Under a
//! non-mixed batch policy prefill wins every pass it has work; the optional
//! bound turns the next pass decode-only once decode has waited through
//! `max_consecutive_prefill_iterations` prefill iterations or
//! `decode_starvation` of simulated time. Without either knob prefill always
//! wins, as SGLang's non-mixed scheduler does.

use crate::common::{RequestId, Time};

use super::placement::{LoadBalance, PartitionLoad};

/// Resolved knobs; the default changes nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseSwitchConfig {
    /// Prefill tokens all partitions share per iteration; `None` gives every
    /// partition its own `max_batch_tokens`.
    pub shared_prefill_tokens: Option<u32>,
    pub max_consecutive_prefill_iterations: Option<u32>,
    pub decode_starvation: Option<Time>,
}

impl PhaseSwitchConfig {
    pub(crate) fn bounds_starvation(&self) -> bool {
        self.max_consecutive_prefill_iterations.is_some() || self.decode_starvation.is_some()
    }
}

/// Prefill iterations live decode has waited through.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct DecodeStarvation {
    /// Consecutive iterations in which some partition with live decode did
    /// not decode.
    iterations: u32,
    /// When the first of them formed.
    since: Option<Time>,
}

impl DecodeStarvation {
    /// Whether the pass at `now` must be decode-only.
    pub(super) fn due(&self, config: &PhaseSwitchConfig, now: Time) -> bool {
        config
            .max_consecutive_prefill_iterations
            .is_some_and(|limit| self.iterations >= limit)
            || config
                .decode_starvation
                .zip(self.since)
                .is_some_and(|(limit, since)| {
                    Time::from_ns(now.as_ns().saturating_sub(since.as_ns())) >= limit
                })
    }

    /// Record a formed pass: `starved` when live decode sat out on some
    /// partition.
    pub(super) fn record(&mut self, starved: bool, now: Time) {
        if starved {
            self.iterations += 1;
            self.since.get_or_insert(now);
        } else {
            *self = Self::default();
        }
    }
}

/// A phase-switched server's TP prefill on the admission side: the owner a
/// prompt binds to at its final chunk, and the copy-engine queue of KDA
/// gathers between prefill end and decode (`kv::shared::phase_switch_kv`).
#[derive(Debug)]
pub(crate) struct TpPrefill {
    /// The selector's `dp_placement`, choosing among the ranks that fit.
    owner_balance: LoadBalance,
    /// When the worker's copy engine finishes its last queued gather (FIFO).
    copy_free_at: Time,
    /// Gathers in flight, in landing order.
    gathers: Vec<TpGather>,
    /// A pass that formed nothing while gathers ran: the next is due when
    /// the first lands.
    idle_until: Option<Time>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TpGather {
    pub(crate) lands: Time,
    pub(crate) request: RequestId,
    pub(crate) owner: u16,
    pub(crate) remaining_output_tokens: u32,
}

impl TpPrefill {
    pub(crate) fn new(owner_balance: LoadBalance) -> Self {
        Self {
            owner_balance,
            copy_free_at: Time::ZERO,
            gathers: Vec::new(),
            idle_until: None,
        }
    }

    /// The owner among the ranks `fits` admits, by `loads`; `None` when none.
    pub(crate) fn choose_owner(&mut self, loads: &[PartitionLoad], fits: &[bool]) -> Option<u16> {
        self.owner_balance
            .choose_among(loads, fits)
            .map(|owner| owner as u16)
    }

    /// Queue `request`'s gather of `copy` behind the copy engine's backlog.
    pub(crate) fn start_gather(
        &mut self,
        request: RequestId,
        owner: u16,
        remaining_output_tokens: u32,
        copy: Time,
        now: Time,
    ) {
        let lands = self.copy_free_at.max(now) + copy;
        self.copy_free_at = lands;
        self.gathers.push(TpGather {
            lands,
            request,
            owner,
            remaining_output_tokens,
        });
    }

    /// Gathers landed by `now`, in landing order.
    pub(crate) fn take_landed(&mut self, now: Time) -> Vec<TpGather> {
        self.idle_until = None;
        let landed = self.gathers.partition_point(|gather| gather.lands <= now);
        self.gathers.drain(..landed).collect()
    }

    pub(crate) fn next_landing(&self) -> Option<Time> {
        self.gathers.first().map(|gather| gather.lands)
    }

    /// A pass formed nothing: wait for the next landing.
    pub(crate) fn idle_on_gathers(&mut self) {
        self.idle_until = self.next_landing();
    }

    pub(crate) fn idle_until(&self) -> Option<Time> {
        self.idle_until
    }

    /// Drop a cancelled request's gather; the store releases its charges.
    pub(crate) fn cancel(&mut self, request: RequestId) {
        self.gathers.retain(|gather| gather.request != request);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_iteration_bound_trips_after_the_limit_and_resets_on_a_decode() {
        let config = PhaseSwitchConfig {
            max_consecutive_prefill_iterations: Some(2),
            ..Default::default()
        };
        let mut starvation = DecodeStarvation::default();
        assert!(!starvation.due(&config, Time::ZERO));
        starvation.record(true, Time::from_ms_u64(1));
        assert!(!starvation.due(&config, Time::from_ms_u64(2)));
        starvation.record(true, Time::from_ms_u64(2));
        assert!(starvation.due(&config, Time::from_ms_u64(3)));
        starvation.record(false, Time::from_ms_u64(3));
        assert!(!starvation.due(&config, Time::from_ms_u64(4)));
    }

    #[test]
    fn the_time_bound_counts_from_the_first_starved_iteration() {
        let config = PhaseSwitchConfig {
            decode_starvation: Some(Time::from_ms_u64(10)),
            ..Default::default()
        };
        let mut starvation = DecodeStarvation::default();
        starvation.record(true, Time::from_ms_u64(5));
        starvation.record(true, Time::from_ms_u64(9));
        assert!(!starvation.due(&config, Time::from_ms_u64(14)));
        assert!(starvation.due(&config, Time::from_ms_u64(15)));
    }
}
