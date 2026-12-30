//! KV admission by an estimate of the output still to come, and the
//! retraction that covers a wrong estimate.
//!
//! A waiting request is admitted when its prompt and `new_token_ratio` of the
//! running requests' remaining outputs fit; every decode step then checks that
//! its physical allocation fits and, while it does not, takes a running
//! request back to the waiting queue. The ratio rises to what a retraction
//! shows and decays on every step without one (SGLang's `PrefillAdder` and
//! `Scheduler.update_running_batch`; vLLM retracts first come, first served).

use std::cmp::Reverse;

use common::{IdMap, RequestId, Time};
use crate::worker::config::{BoundedFutureKvAdmissionConfig, DecodeRetractionPolicy};
use crate::worker::kv::{KvCacheStore, KvFootprint};
use crate::worker::shared::context::WorkerContext;

use super::AdmissionCandidate;

/// What `candidate` reserves on `partition`, or `None` when it does not fit:
/// by estimate under `bounded`, else its whole footprint.
/// `decode_step_tokens` as [`KvCacheStore::fits_bounded_future`] takes it.
pub(in crate::worker) fn footprint_if_fits(
    bounded: Option<&BoundedFuture>,
    kv_store: &KvCacheStore,
    partition: u16,
    candidate: AdmissionCandidate,
    post_prefill_context_tokens: u32,
    decode_step_tokens: u32,
) -> Option<KvFootprint> {
    if let Some(bounded) = bounded {
        return bounded.footprint_if_fits(
            kv_store,
            partition,
            candidate,
            post_prefill_context_tokens,
            decode_step_tokens,
        );
    }
    let whole = kv_store.footprint(
        candidate.request_id,
        post_prefill_context_tokens,
        candidate.remaining_output_tokens,
    );
    kv_store.fits(partition, &whole).then_some(whole)
}

pub(in crate::worker) struct BoundedFuture {
    config: BoundedFutureKvAdmissionConfig,
    new_token_ratio: f64,
    /// Order in which each running request last entered the running set; FCFS
    /// retraction takes the most recent one.
    entered: IdMap<RequestId, u64>,
    next: u64,
}

impl BoundedFuture {
    pub(in crate::worker) fn new(config: BoundedFutureKvAdmissionConfig) -> Self {
        assert_eq!(
            config.page_size, 1,
            "bounded-future currently requires page_size=1; larger pages need allocated-length state"
        );
        Self {
            config,
            new_token_ratio: config.initial_new_token_ratio,
            entered: IdMap::default(),
            next: 0,
        }
    }

    fn footprint_if_fits(
        &self,
        kv_store: &KvCacheStore,
        partition: u16,
        candidate: AdmissionCandidate,
        post_prefill_context_tokens: u32,
        decode_step_tokens: u32,
    ) -> Option<KvFootprint> {
        let footprint = kv_store.bounded_future_footprint(
            candidate.request_id,
            post_prefill_context_tokens,
            candidate.remaining_output_tokens,
            self.config.max_future_tokens,
            self.config.page_size,
        );
        kv_store
            .fits_bounded_future(
                partition,
                &footprint,
                self.config.max_future_tokens,
                self.new_token_ratio,
                decode_step_tokens,
            )
            .then_some(footprint)
    }

    /// `request` joined the running set.
    pub(in crate::worker) fn enter(&mut self, request: RequestId) {
        self.entered.insert(request, self.next);
        self.next += 1;
    }

    pub(in crate::worker) fn leave(&mut self, request: RequestId) {
        self.entered.remove(&request);
    }

    /// Nothing runs or waits: SGLang starts its estimate over
    /// (`Scheduler::on_idle`).
    pub(in crate::worker) fn reset(&mut self) {
        self.new_token_ratio = self.config.initial_new_token_ratio;
    }

    /// Retract decodes until every partition fits its next decode step, each
    /// request advancing up to `step_tokens`; `requeue` puts each back in its
    /// partition's queue. Returns whether it retracted.
    pub(in crate::worker) fn make_room(
        &mut self,
        kv_store: &mut KvCacheStore,
        context: &WorkerContext,
        step_tokens: u32,
        now: Time,
        mut requeue: impl FnMut(&KvCacheStore, u16, RequestId, DecodeRetractionPolicy),
    ) -> bool {
        let policy = self.config.retraction_policy;
        let mut retracted_any = false;
        for partition in 0..kv_store.num_partitions() as u16 {
            while kv_store.has_live_decode(partition)
                && kv_store.prepare_next_decode(partition, self.config.page_size, step_tokens, now)
                    > 0
            {
                assert!(
                    kv_store.live_decode_count(partition) > 1,
                    "bounded-future decode cannot fit its last request; abort lifecycle is required"
                );
                let request = match policy {
                    DecodeRetractionPolicy::Length => shortest_output(kv_store, context, partition),
                    DecodeRetractionPolicy::Fcfs => self.latest_entered(kv_store, partition),
                }
                .expect("decode shortfall requires a retraction candidate");
                kv_store.release(request, partition);
                self.leave(request);
                requeue(kv_store, partition, request, policy);
                retracted_any = true;
            }
        }
        if retracted_any {
            self.raise_ratio(kv_store, context);
        } else {
            let config = self.config;
            let decay = (config.initial_new_token_ratio - config.minimum_new_token_ratio)
                / f64::from(config.new_token_ratio_decay_steps);
            self.new_token_ratio =
                (self.new_token_ratio - decay).max(config.minimum_new_token_ratio);
        }
        retracted_any
    }

    fn raise_ratio(&mut self, kv_store: &KvCacheStore, context: &WorkerContext) {
        let store = context.requests.borrow();
        let mut decoded_tokens = 0u64;
        let mut max_new_tokens = 0u64;
        let mut requests = 0u64;
        for partition in 0..kv_store.num_partitions() as u16 {
            for (request, _, _) in kv_store.decode_states(partition) {
                let record = &store[request];
                decoded_tokens += u64::from(record.progress.output_tokens_emitted);
                max_new_tokens += u64::from(record.request.definition.target_output_tokens);
                requests += 1;
            }
        }
        let numerator = decoded_tokens
            .checked_add(u64::from(self.config.retract_decode_steps) * requests)
            .expect("post-retraction ratio numerator overflow");
        self.new_token_ratio = (numerator as f64 / (max_new_tokens + 1) as f64).min(1.0);
    }

    /// vLLM's FCFS preemption: the request that most recently entered the
    /// running set goes first.
    fn latest_entered(&self, kv_store: &KvCacheStore, partition: u16) -> Option<RequestId> {
        kv_store
            .decode_states(partition)
            .map(|(request, _, _)| request)
            .max_by_key(|request| self.entered[request])
    }

    #[cfg(test)]
    pub(in crate::worker) fn new_token_ratio(&self) -> f64 {
        self.new_token_ratio
    }
}

/// SGLang's retraction by length: the fewest outputs emitted, then the longest
/// input, then the latest member.
fn shortest_output(
    kv_store: &KvCacheStore,
    context: &WorkerContext,
    partition: u16,
) -> Option<RequestId> {
    let store = context.requests.borrow();
    kv_store
        .decode_states(partition)
        .map(|(request, _, _)| request)
        .enumerate()
        .min_by_key(|&(index, request)| {
            let record = &store[request];
            let definition = &record.request.definition;
            let input_tokens = definition
                .prompt_tokens
                .checked_add(definition.session.declared_prefix_tokens())
                .expect("retraction input length overflow");
            (
                record.progress.output_tokens_emitted,
                Reverse(input_tokens),
                Reverse(index),
            )
        })
        .map(|(_, request)| request)
}
