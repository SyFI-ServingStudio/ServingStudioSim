//! Incremental shortest-job-first pending-request selection, keyed on the
//! request's whole KV footprint or on the prefill it still has to compute.

use std::collections::BTreeMap;

use common::{IdMap, RequestId};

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

/// A queued request's place: shortest work first, then earliest enqueue.
/// `enqueue_sequence` is unique within an admission instance, so the order
/// is total; the id only keeps the key unique should a sequence repeat.
type Place = (u64, u64, u32);

/// An ordered map, not a heap: the same total order (so the same `peek` /
/// `pop` sequence), O(log n) keyed removal (`Deadline::promote` removes every
/// request that turns overdue) and in-order visits without popping
/// ([`PendingOrderPolicy::visit_in_order`]).
#[derive(Default)]
pub struct ShortestJobFirst {
    queue: BTreeMap<Place, AdmissionCandidate>,
    places: IdMap<RequestId, Place>,
    queued_kv_tokens: u64,
    queued_prompt_tokens: u64,
    size: JobSize,
    /// Priority credit per token of prefill scheduled while waiting.
    aging: f64,
    scheduled_tokens: u64,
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

    pub(super) fn with_aging(mut self, aging: f64) -> Self {
        assert!(aging.is_finite() && aging >= 0.0);
        self.aging = aging;
        self
    }

    pub(super) fn note_prefill(&mut self, tokens: impl FnOnce() -> u64) {
        if self.aging > 0.0 {
            self.scheduled_tokens += tokens();
        }
    }

    fn take(&mut self, place: Place) -> AdmissionCandidate {
        let candidate = self
            .queue
            .remove(&place)
            .expect("a placed request is queued");
        self.places.remove(&candidate.request_id);
        self.queued_kv_tokens -= candidate.queued_kv_tokens();
        self.queued_prompt_tokens -= u64::from(candidate.fresh_prompt_tokens);
        candidate
    }
}

impl PendingOrderPolicy for ShortestJobFirst {
    fn push(&mut self, mut candidate: AdmissionCandidate) {
        self.queued_kv_tokens += candidate.queued_kv_tokens();
        self.queued_prompt_tokens += u64::from(candidate.fresh_prompt_tokens);
        // All waiting requests earn credit at the same rate. Drop the
        // common current-time term so the key stays fixed in the BTreeMap.
        let mut work = self.size.of(&candidate);
        if self.aging > 0.0 {
            let at = *candidate
                .prefill_at_enqueue
                .get_or_insert(self.scheduled_tokens);
            work = work.saturating_add((self.aging * at as f64) as u64);
        }
        let place = (work, candidate.enqueue_sequence, candidate.request_id.0);
        let previous = self.places.insert(candidate.request_id, place);
        assert!(
            previous.is_none(),
            "request {} queued twice",
            candidate.request_id.0
        );
        self.queue.insert(place, candidate);
    }

    fn peek(&self) -> Option<AdmissionCandidate> {
        self.queue
            .first_key_value()
            .map(|(_, &candidate)| candidate)
    }

    fn pop(&mut self) -> Option<AdmissionCandidate> {
        let place = *self.queue.first_key_value()?.0;
        Some(self.take(place))
    }

    fn remove(&mut self, request: RequestId) -> Option<AdmissionCandidate> {
        let place = *self.places.get(&request)?;
        Some(self.take(place))
    }

    fn contains(&self, request: RequestId) -> bool {
        self.places.contains_key(&request)
    }

    fn visit_in_order(&self, visit: &mut dyn FnMut(AdmissionCandidate) -> bool) -> bool {
        for &candidate in self.queue.values() {
            if !visit(candidate) {
                break;
            }
        }
        true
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
    use common::{SessionInput, Time};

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
            prefill_at_enqueue: None,
            retracted: false,
        }
    }

    #[test]
    fn shortest_prefill_aging_keeps_the_original_key_when_a_pass_returns_a_request() {
        for (aging, expected) in [(0.0, 1), (0.25, 1), (0.5, 0), (1.0, 0)] {
            let mut queue = ShortestJobFirst::by(JobSize::PrefillTokens).with_aging(aging);
            queue.push(candidate(0, 0, 9, 1));
            queue.note_prefill(|| 8);
            // A hits-first pass temporarily removes a miss. Putting it
            // back must preserve the time it spent waiting.
            let miss = queue.pop().unwrap();
            queue.push_front(miss);
            queue.push(candidate(1, 1, 5, 1));
            assert_eq!(queue.queued_prompt_tokens(), 14);
            assert_eq!(queue.pop().unwrap().request_id, RequestId(expected));
        }
    }

    #[test]
    fn selects_the_smallest_total_job() {
        let mut policy = ShortestJobFirst::new();
        policy.push(candidate(0, 0, 10, 2));
        policy.push(candidate(1, 1, 4, 1));

        assert_eq!(policy.peek().unwrap().request_id, RequestId(1));
        assert_eq!(policy.pop().unwrap().request_id, RequestId(1));
        assert_eq!(policy.queued_kv_tokens(), 12);
    }

    #[test]
    fn equal_work_uses_monotonic_enqueue_sequence() {
        let mut policy = ShortestJobFirst::new();
        policy.push(candidate(0, 7, 4, 1));
        policy.push(candidate(1, 8, 3, 2));

        assert_eq!(policy.pop().unwrap().request_id, RequestId(0));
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
        policy.push(evicted);
        policy.push(cached);

        assert_eq!(policy.pop().unwrap().request_id, RequestId(0));
        assert_eq!(policy.pop().unwrap().request_id, RequestId(1));
    }

    /// The ordered map serves exactly what a max-heap on (shortest work,
    /// earliest enqueue) served, under random pushes, pops and keyed
    /// removals with many ties in work; `visit_in_order` walks the pop order.
    #[test]
    fn matches_a_heap_under_pushes_pops_and_removals() {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for size in [JobSize::KvTokens, JobSize::PrefillTokens] {
            let mut policy = ShortestJobFirst::by(size);
            let mut heap: BinaryHeap<Reverse<(u64, u64, u32)>> = BinaryHeap::new();
            let mut queued: Vec<AdmissionCandidate> = Vec::new();
            let mut sequence = 0;
            for step in 0..20_000u32 {
                match next(10) {
                    0..=4 => {
                        // Few distinct sizes, so work ties often.
                        let mut c = candidate(step, sequence, 1 + next(4) as u32, next(3) as u32);
                        c.session_input = SessionInput::PinnedPrefix {
                            prefix_tokens: next(3) as u32,
                        };
                        c.resident_prefix_tokens = next(3) as u32;
                        sequence += 1;
                        policy.push(c);
                        heap.push(Reverse((size.of(&c), c.enqueue_sequence, step)));
                        queued.push(c);
                    }
                    5..=7 => {
                        let expected = heap.pop().map(|Reverse((_, _, id))| RequestId(id));
                        assert_eq!(policy.peek().map(|c| c.request_id), expected);
                        assert_eq!(policy.pop().map(|c| c.request_id), expected);
                        queued.retain(|c| Some(c.request_id) != expected);
                    }
                    _ if !queued.is_empty() => {
                        let gone = queued.swap_remove(next(queued.len() as u64) as usize);
                        assert_eq!(policy.remove(gone.request_id), Some(gone));
                        assert!(!policy.contains(gone.request_id));
                        heap.retain(|&Reverse((_, _, id))| id != gone.request_id.0);
                    }
                    _ => {}
                }
                assert_eq!(policy.len(), heap.len());
                let kv: u64 = queued.iter().map(|c| c.queued_kv_tokens()).sum();
                assert_eq!(policy.queued_kv_tokens(), kv);
            }
            let mut visited = Vec::new();
            assert!(policy.visit_in_order(&mut |c| {
                visited.push(c.request_id);
                true
            }));
            let popped: Vec<RequestId> = std::iter::from_fn(|| policy.pop())
                .map(|c| c.request_id)
                .collect();
            assert_eq!(visited, popped);
        }
    }

    #[test]
    fn remove_updates_membership_and_queued_kv() {
        let mut policy = ShortestJobFirst::new();
        policy.push(candidate(0, 0, 10, 2));
        policy.push(candidate(1, 1, 4, 1));

        assert_eq!(
            policy.remove(RequestId(0)).unwrap().request_id,
            RequestId(0)
        );
        assert!(!policy.contains(RequestId(0)));
        assert_eq!(policy.queued_kv_tokens(), 5);
        assert_eq!(policy.queued_prompt_tokens(), 4);
    }
}
