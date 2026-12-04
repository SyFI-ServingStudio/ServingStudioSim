//! FIFO pending-request selection.

use std::collections::VecDeque;

use crate::common::RequestId;

use super::{AdmissionCandidate, PendingOrderPolicy};

#[derive(Default)]
pub struct FifoOrder {
    queue: VecDeque<AdmissionCandidate>,
    queued_kv_tokens: u64,
    queued_prompt_tokens: u64,
}

impl FifoOrder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl PendingOrderPolicy for FifoOrder {
    type Context = ();

    #[inline]
    fn push(&mut self, candidate: AdmissionCandidate, _context: &mut Self::Context) {
        self.queued_kv_tokens += candidate.queued_kv_tokens();
        self.queued_prompt_tokens += u64::from(candidate.fresh_prompt_tokens);
        self.queue.push_back(candidate);
    }

    #[inline]
    fn push_front(&mut self, candidate: AdmissionCandidate, _context: &mut Self::Context) {
        self.queued_kv_tokens += candidate.queued_kv_tokens();
        self.queued_prompt_tokens += u64::from(candidate.fresh_prompt_tokens);
        self.queue.push_front(candidate);
    }

    #[inline]
    fn peek(&self) -> Option<AdmissionCandidate> {
        self.queue.front().copied()
    }

    #[inline]
    fn pop(&mut self, _context: &mut Self::Context) -> Option<AdmissionCandidate> {
        let candidate = self.queue.pop_front()?;
        self.queued_kv_tokens -= candidate.queued_kv_tokens();
        self.queued_prompt_tokens -= u64::from(candidate.fresh_prompt_tokens);
        Some(candidate)
    }

    fn remove(&mut self, request: RequestId) -> Option<AdmissionCandidate> {
        let position = self
            .queue
            .iter()
            .position(|candidate| candidate.request_id == request)?;
        let candidate = self
            .queue
            .remove(position)
            .expect("position came from the same FIFO");
        self.queued_kv_tokens -= candidate.queued_kv_tokens();
        self.queued_prompt_tokens -= u64::from(candidate.fresh_prompt_tokens);
        Some(candidate)
    }

    #[inline]
    fn contains(&self, request: RequestId) -> bool {
        self.queue
            .iter()
            .any(|candidate| candidate.request_id == request)
    }

    fn visit_in_order(&self, visit: &mut dyn FnMut(AdmissionCandidate) -> bool) -> bool {
        for &candidate in &self.queue {
            if !visit(candidate) {
                break;
            }
        }
        true
    }

    #[inline]
    fn len(&self) -> usize {
        self.queue.len()
    }

    #[inline]
    fn queued_kv_tokens(&self) -> u64 {
        self.queued_kv_tokens
    }

    #[inline]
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
        fresh_prompt_tokens: u32,
        remaining_output_tokens: u32,
    ) -> AdmissionCandidate {
        AdmissionCandidate {
            request_id: RequestId(request_id),
            enqueue_sequence: u64::from(request_id),
            fresh_prompt_tokens,
            remaining_output_tokens,
            session_input: SessionInput::Standalone,
            conversation_start_time: Time::from_ms_u64(u64::from(request_id)),
            resident_prefix_tokens: 0,
            retracted: false,
        }
    }

    #[test]
    fn preserves_arrival_order_and_tracks_queued_kv() {
        let mut policy = FifoOrder::new();
        policy.push(candidate(0, 10, 2), &mut ());
        policy.push(candidate(1, 4, 1), &mut ());

        assert_eq!(policy.peek().unwrap().request_id, RequestId(0));
        assert_eq!(policy.queued_kv_tokens(), 17);
        assert_eq!(policy.queued_prompt_tokens(), 14);
        assert_eq!(policy.pop(&mut ()).unwrap().request_id, RequestId(0));
        assert_eq!(policy.queued_kv_tokens(), 5);
    }

    #[test]
    fn remove_updates_membership_and_queued_kv() {
        let mut policy = FifoOrder::new();
        policy.push(candidate(0, 10, 2), &mut ());
        policy.push(candidate(1, 4, 1), &mut ());

        assert_eq!(
            policy.remove(RequestId(1)).unwrap().request_id,
            RequestId(1)
        );
        assert!(!policy.contains(RequestId(1)));
        assert_eq!(policy.queued_kv_tokens(), 12);
    }
}
