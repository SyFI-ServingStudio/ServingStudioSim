//! Incremental shortest-job-first pending-request selection, keyed on the
//! request's whole KV footprint or on the prefill it still has to compute.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::common::RequestId;

use super::{AdmissionCandidate, PendingOrderPolicy};

/// What "job size" means for [`ShortestJobFirst`]. Frozen at enqueue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JobSize {
    /// Prompt, declared prefix and remaining output: the KV the request holds.
    #[default]
    KvTokens,
    /// Prefill tokens to compute: the fresh prompt plus the part of the
    /// declared prefix that was not resident at enqueue, the work between the
    /// request and its first token.
    PrefillTokens,
}

impl JobSize {
    fn of(self, candidate: &AdmissionCandidate) -> u64 {
        match self {
            Self::KvTokens => candidate.queued_kv_tokens(),
            Self::PrefillTokens => {
                let declared = candidate.session_input.declared_prefix_tokens();
                u64::from(candidate.fresh_prompt_tokens)
                    + u64::from(declared.saturating_sub(candidate.resident_prefix_tokens))
            }
        }
    }
}

struct ShortestWorkFirst {
    candidate: AdmissionCandidate,
    work: u64,
}

impl Ord for ShortestWorkFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        other.work.cmp(&self.work).then_with(|| {
            other
                .candidate
                .enqueue_sequence
                .cmp(&self.candidate.enqueue_sequence)
        })
    }
}

impl PartialOrd for ShortestWorkFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Eq for ShortestWorkFirst {}

impl PartialEq for ShortestWorkFirst {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

#[derive(Default)]
pub struct ShortestJobFirst {
    queue: BinaryHeap<ShortestWorkFirst>,
    queued_kv_tokens: u64,
    queued_prompt_tokens: u64,
    size: JobSize,
    /// SGLang `--shortest-prefill-aging-factor`: each prefill token run while
    /// a request waits lowers its rank by this many tokens. Every waiter ages
    /// by the same count, so the rank is the static key
    /// `work + aging * handed_out_at_enqueue`. 0 is pure shortest-first.
    aging: f64,
    /// Prefill tokens run in this partition so far, chunk by chunk as they are
    /// scheduled (SGLang's `processed_tokens_counter`), fed by
    /// [`PendingOrderPolicy::on_prefill_scheduled`].
    handed_out: u64,
}

impl ShortestJobFirst {
    pub fn new() -> Self {
        Self::default()
    }

    /// Order by `size` instead of the KV footprint.
    pub fn by(size: JobSize) -> Self {
        Self {
            size,
            ..Self::default()
        }
    }

    /// Order by `size`, aged as SGLang's `--shortest-prefill-aging-factor`.
    pub fn by_aged(size: JobSize, aging: f64) -> Self {
        assert!(aging >= 0.0 && aging.is_finite(), "aging must be >= 0");
        Self {
            size,
            aging,
            ..Self::default()
        }
    }
}

impl PendingOrderPolicy for ShortestJobFirst {
    type Context = ();

    fn push(&mut self, candidate: AdmissionCandidate, _context: &mut Self::Context) {
        self.queued_kv_tokens += candidate.queued_kv_tokens();
        self.queued_prompt_tokens += u64::from(candidate.fresh_prompt_tokens);
        let work = self.size.of(&candidate) + (self.aging * self.handed_out as f64) as u64;
        self.queue.push(ShortestWorkFirst { candidate, work });
    }

    fn peek(&self) -> Option<AdmissionCandidate> {
        self.queue.peek().map(|entry| entry.candidate)
    }

    fn on_prefill_scheduled(&mut self, tokens: u64) {
        self.handed_out += tokens;
    }

    fn pop(&mut self, _context: &mut Self::Context) -> Option<AdmissionCandidate> {
        let candidate = self.queue.pop()?.candidate;
        self.queued_kv_tokens -= candidate.queued_kv_tokens();
        self.queued_prompt_tokens -= u64::from(candidate.fresh_prompt_tokens);
        Some(candidate)
    }

    /// `BinaryHeap` has no keyed removal. Cancellation is a rare control path;
    /// rebuilding here keeps the per-iteration `peek`/`pop` path incremental.
    fn remove(&mut self, request: RequestId) -> Option<AdmissionCandidate> {
        let mut removed = None;
        let retained: Vec<ShortestWorkFirst> = std::mem::take(&mut self.queue)
            .into_vec()
            .into_iter()
            .filter_map(|entry| {
                if entry.candidate.request_id == request {
                    removed = Some(entry.candidate);
                    None
                } else {
                    Some(entry)
                }
            })
            .collect();
        self.queue = BinaryHeap::from(retained);
        if let Some(candidate) = removed {
            self.queued_kv_tokens -= candidate.queued_kv_tokens();
            self.queued_prompt_tokens -= u64::from(candidate.fresh_prompt_tokens);
        }
        removed
    }

    fn contains(&self, request: RequestId) -> bool {
        self.queue
            .iter()
            .any(|entry| entry.candidate.request_id == request)
    }

    fn len(&self) -> usize {
        self.queue.len()
    }

    fn queued_kv_tokens(&self) -> u64 {
        self.queued_kv_tokens
    }

    fn queued_prompt_tokens(&self) -> u64 {
        self.queued_prompt_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{SessionInput, Time};

    fn candidate(
        request_id: u32,
        enqueue_sequence: u64,
        fresh_prompt_tokens: u32,
        remaining_output_tokens: u32,
    ) -> AdmissionCandidate {
        AdmissionCandidate {
            request_id: RequestId(request_id),
            enqueue_sequence,
            fresh_prompt_tokens,
            remaining_output_tokens,
            session_input: SessionInput::Standalone,
            conversation_start_time: Time::ZERO,
            resident_prefix_tokens: 0,
            retracted: false,
        }
    }

    #[test]
    fn selects_the_smallest_total_job() {
        let mut policy = ShortestJobFirst::new();
        policy.push(candidate(0, 0, 10, 2), &mut ());
        policy.push(candidate(1, 1, 4, 1), &mut ());

        assert_eq!(policy.peek().unwrap().request_id, RequestId(1));
        assert_eq!(policy.pop(&mut ()).unwrap().request_id, RequestId(1));
        assert_eq!(policy.queued_kv_tokens(), 12);
    }

    #[test]
    fn equal_work_uses_monotonic_enqueue_sequence() {
        let mut policy = ShortestJobFirst::new();
        policy.push(candidate(0, 7, 4, 1), &mut ());
        policy.push(candidate(1, 8, 3, 2), &mut ());

        assert_eq!(policy.pop(&mut ()).unwrap().request_id, RequestId(0));
    }

    #[test]
    fn prefill_size_ignores_a_resident_prefix_and_counts_a_missing_one() {
        let mut policy = ShortestJobFirst::by(JobSize::PrefillTokens);
        // 900 fresh tokens behind a fully resident 100k prefix: 900 to compute.
        let mut cached = candidate(0, 0, 900, 1);
        cached.session_input = SessionInput::PinnedPrefix {
            prefix_tokens: 100_000,
        };
        cached.resident_prefix_tokens = 100_000;
        // 500 fresh tokens whose 1000-token prefix is gone: 1500 to compute.
        let mut evicted = candidate(1, 1, 500, 1);
        evicted.session_input = SessionInput::PinnedPrefix {
            prefix_tokens: 1_000,
        };
        policy.push(evicted, &mut ());
        policy.push(cached, &mut ());

        assert_eq!(policy.pop(&mut ()).unwrap().request_id, RequestId(0));
        assert_eq!(policy.pop(&mut ()).unwrap().request_id, RequestId(1));
    }

    #[test]
    fn aging_lets_a_long_waiter_pass_a_shorter_late_arrival() {
        // A (50 tokens) waits; B (10) goes first and 10 prefill tokens run.
        // C (45) arrives after that: pure shortest-first takes C, but A has aged
        // by 1.0 x 10 tokens since C's clock started, so A (50) beats C (45 + 10).
        let order = |aging: f64| {
            let mut policy = if aging > 0.0 {
                ShortestJobFirst::by_aged(JobSize::PrefillTokens, aging)
            } else {
                ShortestJobFirst::by(JobSize::PrefillTokens)
            };
            policy.push(candidate(0, 0, 50, 1), &mut ());
            policy.push(candidate(1, 1, 10, 1), &mut ());
            assert_eq!(policy.pop(&mut ()).unwrap().request_id, RequestId(1));
            policy.on_prefill_scheduled(10);
            policy.push(candidate(2, 2, 45, 1), &mut ());
            [policy.pop(&mut ()), policy.pop(&mut ())].map(|c| c.unwrap().request_id.0)
        };
        assert_eq!(order(0.0), [2, 0]);
        assert_eq!(order(1.0), [0, 2]);
        // Too little aging to close the 5-token gap: still shortest-first.
        assert_eq!(order(0.4), [2, 0]);
    }

    #[test]
    fn only_scheduled_prefill_ages_waiters() {
        // Popping a request runs none of its prefill: the clock moves only when
        // tokens are scheduled.
        let mut policy = ShortestJobFirst::by_aged(JobSize::PrefillTokens, 1.0);
        policy.push(candidate(0, 0, 64, 1), &mut ());
        policy.pop(&mut ());
        policy.push(candidate(1, 1, 7, 1), &mut ());
        policy.on_prefill_scheduled(8);
        policy.push(candidate(2, 2, 5, 1), &mut ());
        // Keys 7 + 0 and 5 + 8: the earlier, longer waiter goes first.
        assert_eq!(policy.pop(&mut ()).unwrap().request_id, RequestId(1));
    }

    #[test]
    fn aged_ordering_is_chosen_only_for_shortest_prefill_first() {
        use crate::worker::admission::policy::{PendingOrder, PendingOrderKind};
        assert!(matches!(
            PendingOrder::new_aged(PendingOrderKind::ShortestPrefillFirst, 0.5),
            PendingOrder::ShortestJobFirst(ShortestJobFirst { aging, .. }) if aging == 0.5
        ));
        assert!(matches!(
            PendingOrder::new_aged(PendingOrderKind::Fifo, 0.5),
            PendingOrder::Fifo(_)
        ));
    }

    #[test]
    fn remove_updates_membership_and_queued_kv() {
        let mut policy = ShortestJobFirst::new();
        policy.push(candidate(0, 0, 10, 2), &mut ());
        policy.push(candidate(1, 1, 4, 1), &mut ());

        assert_eq!(
            policy.remove(RequestId(0)).unwrap().request_id,
            RequestId(0)
        );
        assert!(!policy.contains(RequestId(0)));
        assert_eq!(policy.queued_kv_tokens(), 5);
        assert_eq!(policy.queued_prompt_tokens(), 4);
    }
}
