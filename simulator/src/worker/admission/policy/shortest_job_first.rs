//! Incremental shortest-job-first pending-request selection, keyed on the
//! request's whole KV footprint or on the prefill it still has to compute.

use std::collections::BTreeMap;

use crate::common::{IdMap, RequestId};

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
/// `enqueue_sequence` is unique per freeze, so the order is total; the id
/// only keeps the key unique should a sequence ever repeat.
type Place = (u64, u64, u32);

/// Ordered map instead of a heap: the same total order (so the same
/// `peek`/`pop` sequence), plus O(log n) keyed removal (`Deadline::promote`
/// removes every request that turns overdue) and in-order visits without
/// popping ([`PendingOrderPolicy::visit_in_order`]).
#[derive(Default)]
pub struct ShortestJobFirst {
    queue: BTreeMap<Place, AdmissionCandidate>,
    places: IdMap<RequestId, Place>,
    queued_kv_tokens: u64,
    queued_prompt_tokens: u64,
    size: JobSize,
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
    type Context = ();

    fn push(&mut self, candidate: AdmissionCandidate, _context: &mut Self::Context) {
        self.queued_kv_tokens += candidate.queued_kv_tokens();
        self.queued_prompt_tokens += u64::from(candidate.fresh_prompt_tokens);
        let place = (
            self.size.of(&candidate),
            candidate.enqueue_sequence,
            candidate.request_id.0,
        );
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

    fn pop(&mut self, _context: &mut Self::Context) -> Option<AdmissionCandidate> {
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
