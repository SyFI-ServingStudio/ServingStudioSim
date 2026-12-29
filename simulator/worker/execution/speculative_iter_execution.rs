//! Whole-iteration input construction and cost evaluation for a speculating model.
//!
//! Structurally the sibling of [`UnifiedIterExecution`](super::UnifiedIterExecution):
//! same borrowed-membership rendering, same reused output buffer, same one fused
//! `iter` section. It differs in exactly one fact — a resident decode request
//! submits a whole verify window instead of one row — and that fact reshapes the
//! decode side of the L4 input:
//!
//! - the ordinary adapter's `decode_kv_lens` becomes `decode_requests`, a
//!   `(kv_len, query_len)` pair per request, because query rows can no longer be
//!   recovered from request count;
//! - `decode_tokens` counts **query rows**, not requests, which is what the L4
//!   contract defines it as and what `batch_tokens` must sum to;
//! - `total_kv_len` stays the pre-verify resident KV — the cache-pressure fact —
//!   while each request's own `kv_len` is the longest context its final verify
//!   row sees.
//!
//! The width is the worker's `draft_tokens + 1` except for a request at the
//! context limit, whose window vLLM clips
//! ([`SpeculativeDecodeInput::verify_query_len`]); `decode_tokens` sums the
//! per-request widths. It does not own how far a request advances after the
//! verify: that is the lifecycle's `SpeculativeDecodeCompletion`.

use crate::worker::kv::KvCacheStore;
use std::sync::Arc;

use common::{DecodingStrategy, RequestRecord, SharedRequests, Time};
use contract::{
    DsaCpChunk, DsaCpScope, SpeculativeArchGroupInput, SpeculativeArchInput,
    SpeculativeDecodeInput, SpeculativeUnifiedModel,
};
use crate::worker::admission::speculative_accepted_length;
use crate::worker::cost_buffers::CostBuffers;
use crate::worker::execution::IterModelExecution;
use crate::worker::types::IterBatchPlan;

use super::dsa_cp_split::{contiguous_segments, water_fill_shares};

/// Output tokens `record`'s request has still to emit.
fn outputs_left(record: &RequestRecord) -> u32 {
    record
        .request
        .definition
        .target_output_tokens
        .saturating_sub(record.progress.output_tokens_emitted)
}

pub struct SpeculativeIterExecution<M: SpeculativeUnifiedModel> {
    model: Arc<M>,
    cost: CostBuffers,
    /// Candidate positions drafted per request per iteration, a worker-lifetime
    /// constant: the model was compiled for the `draft_tokens + 1` verify
    /// width. A request at `max_model_len` verifies fewer rows
    /// ([`SpeculativeDecodeInput::verify_query_len`]).
    draft_tokens: u32,
    /// The completion's acceptance seed, so each request's committed rows are
    /// the ones its verify will retire.
    acceptance_seed: u64,
    /// What of a DSA context-parallel chunk runs on its segments' ranks;
    /// `None` when the worker runs none.
    dsa_cp_scope: Option<DsaCpScope>,
}

impl<M: SpeculativeUnifiedModel> SpeculativeIterExecution<M> {
    pub(crate) fn new(
        model: Arc<M>,
        cost: CostBuffers,
        draft_tokens: u32,
        acceptance_seed: u64,
    ) -> Self {
        assert!(
            draft_tokens > 0,
            "a speculative execution adapter must draft at least one candidate; \
             zero drafts is the ordinary unified adapter"
        );
        Self {
            model,
            cost,
            draft_tokens,
            acceptance_seed,
            dsa_cp_scope: None,
        }
    }

    /// Water-fill the plan's DSA context-parallel chunks over the ranks and
    /// run `scope` of each on its segments' ranks; the model must run DSA
    /// context parallel, and price `scope`.
    pub(crate) fn with_dsa_cp(mut self, scope: DsaCpScope) -> Self {
        let facts = self
            .model
            .dsa_context_parallel()
            .expect("dsa_cp needs an arch compiled with dsa_context_parallel: true");
        assert!(
            scope != DsaCpScope::Layer || facts.layer_scope,
            "dsa_cp_scope: layer needs an arch compiled with layer_context_parallel: true"
        );
        self.dsa_cp_scope = Some(scope);
        self
    }

    fn build_input(
        &self,
        kv_store: &KvCacheStore,
        requests: &SharedRequests,
        batch_plan: &IterBatchPlan,
        out: &mut SpeculativeArchInput,
    ) {
        let num_partitions = kv_store.num_partitions();
        out.draft_tokens = self.draft_tokens;
        out.groups
            .resize_with(num_partitions, SpeculativeArchGroupInput::default);
        out.groups.truncate(num_partitions);

        let max_model_len = self.model.max_model_len();
        out.drafts_unused = true;
        for partition in 0..num_partitions as u16 {
            let group = &mut out.groups[partition as usize];
            group.clear();
            for request in kv_store.prefill_admits(partition) {
                let resolved_prefill = kv_store.resolved_prefill_context(request);
                let (prefix_tokens, chunk_tokens) = resolved_prefill.active_chunk();
                let finishes = chunk_tokens == resolved_prefill.remaining_prefill_tokens();
                out.drafts_unused &= !finishes || outputs_left(&requests.borrow()[request]) <= 1;
                group
                    .prefill_chunk_pairs
                    .push((prefix_tokens, chunk_tokens));
                group.prefill_tokens += chunk_tokens;
            }
            if batch_plan.partition_runs_decode(partition) {
                let request_store = requests.borrow();
                for (request, current_kv) in kv_store.decode_members(partition) {
                    let record = &request_store[request];
                    // The batch this adapter bills must be the batch the
                    // lifecycle will advance. Both facts are asserted here so a
                    // mismatched composition fails while lowering the input,
                    // not later inside `complete_decodes`.
                    assert!(
                        matches!(
                            record.request.definition.decoding,
                            DecodingStrategy::Speculative { .. }
                        ),
                        "speculative worker received standard request {}",
                        request.0
                    );
                    let outputs_left = outputs_left(record);
                    assert!(
                        outputs_left > 0,
                        "completed request {} remained in speculative decode membership",
                        request.0
                    );
                    let query_len = SpeculativeDecodeInput::verify_query_len(
                        current_kv,
                        self.draft_tokens,
                        max_model_len,
                    );
                    // Admission keeps prompt + output within max_model_len, so
                    // the pending target token always has room.
                    assert!(
                        query_len > 0,
                        "speculative request {} has no room below max_model_len {max_model_len} \
                         for its pending token: resident_kv={current_kv}",
                        request.0
                    );
                    let DecodingStrategy::Speculative { accept_rate } =
                        &record.request.definition.decoding
                    else {
                        unreachable!("asserted speculative above");
                    };
                    let committed_rows = speculative_accepted_length(
                        self.acceptance_seed,
                        self.draft_tokens,
                        request,
                        record.progress.output_tokens_emitted,
                        accept_rate,
                        outputs_left,
                        query_len,
                    );
                    // Its drafts may all be rejected, so only the last token is
                    // sure to end it.
                    out.drafts_unused &= outputs_left <= 1;
                    let current_kv = current_kv as u32;
                    group.decode_requests.push(SpeculativeDecodeInput {
                        // Resident KV excludes the pending target input token.
                        // Every query, including that token, extends context.
                        kv_len: current_kv + query_len,
                        query_len,
                        committed_rows,
                    });
                    group.decode_tokens += query_len;
                    group.total_kv_len += current_kv;
                }
            }
            group.batch_tokens = group.prefill_tokens + group.decode_tokens;
        }
        if num_partitions > 1 {
            out.tokens_per_source_rank.clear();
            out.tokens_per_source_rank
                .extend(out.groups.iter().map(|group| group.batch_tokens));
        } else {
            out.tokens_per_source_rank.clear();
        }
        out.dsa_cp.clear();
        if !batch_plan.dsa_cp.is_empty() {
            self.split_dsa_cp(kv_store, batch_plan, out);
        }
    }

    /// Lower the plan's context-parallel chunks: each chunk's index among its
    /// owner's prefill pairs and its water-filled segments over the ranks
    /// (`dsa_cp_split`).
    fn split_dsa_cp(
        &self,
        kv_store: &KvCacheStore,
        batch_plan: &IterBatchPlan,
        out: &mut SpeculativeArchInput,
    ) {
        let scope = self
            .dsa_cp_scope
            .expect("a DSA context-parallel plan needs with_dsa_cp");
        let pair_index = |owner: u16, request| {
            let mut index = 0;
            let mut found = None;
            for admit in kv_store.prefill_admits(owner) {
                if admit == request {
                    found = Some(index);
                }
                index += 1;
            }
            found.expect("a context-parallel chunk is one of its owner's prefill admits")
        };
        let chunks: Vec<(u16, u32, u32)> = batch_plan
            .dsa_cp
            .iter()
            .map(|planned| {
                (
                    planned.owner,
                    pair_index(planned.owner, planned.request),
                    planned.broadcast_prefix_tokens,
                )
            })
            .collect();
        // Each rank's DSA work without the context-parallel chunks (their
        // owners lose them), grown by each chunk's segments.
        let mut rank_pairs: Vec<Vec<(u32, u32)>> = Vec::new();
        let mut rank_decodes: Vec<Vec<u32>> = Vec::new();
        let mut rank_segments: Vec<Vec<(u32, u32)>> = Vec::new();
        let mut bases: Vec<f64> = Vec::new();
        for (rank, group) in out.groups.iter().enumerate() {
            let pairs = group
                .prefill_chunk_pairs
                .iter()
                .enumerate()
                .filter(|&(index, _)| {
                    !chunks.iter().any(|&(owner, pair, _)| {
                        usize::from(owner) == rank && pair as usize == index
                    })
                })
                .map(|(_, &pair)| pair)
                .collect::<Vec<_>>();
            let decodes = group
                .decode_requests
                .iter()
                .map(|decode| decode.kv_len)
                .collect::<Vec<_>>();
            bases.push(self.model.dsa_rank_time_ms(&pairs, &[], &decodes));
            rank_segments.push(Vec::new());
            rank_pairs.push(pairs);
            rank_decodes.push(decodes);
        }
        for (owner, pair_index, broadcast_prefix_tokens) in chunks {
            let (prefix, append) =
                out.groups[usize::from(owner)].prefill_chunk_pairs[pair_index as usize];
            let slopes: Vec<f64> = (0..out.groups.len())
                .map(|rank| {
                    let mut with_chunk = rank_segments[rank].clone();
                    with_chunk.push((prefix, append));
                    let grown = self.model.dsa_rank_time_ms(
                        &rank_pairs[rank],
                        &with_chunk,
                        &rank_decodes[rank],
                    );
                    ((grown - bases[rank]) / f64::from(append)).max(f64::MIN_POSITIVE)
                })
                .collect();
            let segments = contiguous_segments(prefix, &water_fill_shares(&bases, &slopes, append));
            for segment in &segments {
                let rank = usize::from(segment.rank);
                rank_segments[rank].push((segment.prefix, segment.tokens));
                bases[rank] = self.model.dsa_rank_time_ms(
                    &rank_pairs[rank],
                    &rank_segments[rank],
                    &rank_decodes[rank],
                );
            }
            out.dsa_cp.push(DsaCpChunk {
                owner,
                pair_index,
                segments,
                broadcast_prefix_tokens,
                scope,
            });
        }
    }

    pub(crate) fn evaluate_iteration(
        &mut self,
        input: &SpeculativeArchInput,
        iteration: u64,
        now: Time,
    ) -> Time {
        self.cost
            .run_speculative_iter(self.model.as_ref(), input, iteration, now)
    }
}

impl<M> IterModelExecution for SpeculativeIterExecution<M>
where
    M: SpeculativeUnifiedModel,
{
    type Input = SpeculativeArchInput;

    fn build_iteration_input(
        &self,
        kv_store: &KvCacheStore,
        requests: &SharedRequests,
        batch_plan: &IterBatchPlan,
        out: &mut Self::Input,
    ) {
        self.build_input(kv_store, requests, batch_plan, out);
    }

    fn evaluate_iteration(&mut self, input: &Self::Input, iteration: u64, now: Time) -> Time {
        SpeculativeIterExecution::evaluate_iteration(self, input, iteration, now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use common::{AcceptanceProfile, RequestId, SessionInput, SharedRequests, WorkerId};
    use crate::test_helpers::shared_with;
    use kernel::{CostManifest, CostManifestDoc, LeafMetrics};
    use crate::worker::kv::{KvAccounting, KvCacheStore};

    const DRAFT_TOKENS: u32 = 3;
    const MAX_MODEL_LEN: u32 = 4096;
    const PROMPT_TOKENS: u32 = 8;

    /// Answers only what the adapter reads: layout facts and the model length
    /// that bounds a complete verify window.
    struct FakeSpeculativeModel;

    impl SpeculativeUnifiedModel for FakeSpeculativeModel {
        fn eval_speculative_iter(
            &self,
            _batch: &SpeculativeArchInput,
            _slots: &mut Vec<LeafMetrics>,
            _scratch: &mut Vec<LeafMetrics>,
        ) -> LeafMetrics {
            LeafMetrics::ZERO
        }

        fn cost_log_manifest(&self) -> CostManifest {
            CostManifest::empty()
        }

        fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
            contract::kv_layout::KvCacheLayout::new().with_part(
                contract::kv_layout::KvCachePart::per_token(
                    "kv",
                    1,
                    contract::kv_layout::KvPrecision::FP8_E4M3,
                ),
            )
        }

        fn max_model_len(&self) -> u32 {
            MAX_MODEL_LEN
        }

        fn gpus_per_replica(&self) -> u16 {
            1
        }
    }

    fn execution() -> SpeculativeIterExecution<FakeSpeculativeModel> {
        let cost = CostBuffers::new(
            None,
            crate::log::CostLogPolicy::Full,
            "test",
            WorkerId(0),
            &CostManifestDoc::single("iter", FakeSpeculativeModel.cost_log_manifest()),
            1.0,
        );
        SpeculativeIterExecution::new(Arc::new(FakeSpeculativeModel), cost, DRAFT_TOKENS, 0)
    }

    /// `count` resident speculative decode requests, each holding
    /// `context_tokens` of KV, plus the request store the adapter reads.
    fn resident_decodes(count: u32, context_tokens: u32) -> (KvCacheStore, SharedRequests) {
        let rows: Vec<(u32, u32, u32)> = (0..count).map(|id| (id, context_tokens, 64)).collect();
        let requests = shared_with(&rows);
        {
            let mut store = requests.borrow_mut();
            for id in 0..count {
                let record = &mut store[RequestId(id)];
                record.request.definition.decoding = DecodingStrategy::Speculative {
                    accept_rate: AcceptanceProfile::Uniform(0.5),
                };
                record.progress.prefill_tokens_processed = context_tokens;
                record.record_token(Time::ZERO, false);
            }
        }
        let mut kv_store =
            KvCacheStore::without_prefix_cache(1, KvAccounting::tokens_for_test(10_000_000), None);
        for id in 0..count {
            let request = RequestId(id);
            let footprint = kv_store.footprint(request, context_tokens, 64);
            KvCacheStore::reserve(&mut kv_store, request, 0, footprint, Time::ZERO);
            kv_store.commit_resident(request, 0, context_tokens as u64, 64);
        }
        (kv_store, requests)
    }

    fn plan_running_decode(runs_decode: bool) -> IterBatchPlan {
        let mut plan = IterBatchPlan::default();
        plan.reset_decode_participation(1, runs_decode);
        plan
    }

    #[test]
    fn a_verify_batch_charges_query_rows_not_requests() {
        // The defect this catches: copying the ordinary adapter's
        // `decode_tokens = decode_requests.len()`, which under-charges the
        // verify pass by the whole draft window and makes `batch_tokens`
        // disagree with the rows the model actually forwards.
        let execution = execution();
        let (kv_store, requests) = resident_decodes(4, PROMPT_TOKENS);
        let mut input = SpeculativeArchInput::default();

        execution.build_input(&kv_store, &requests, &plan_running_decode(true), &mut input);

        let group = &input.groups[0];
        assert_eq!(group.decode_requests.len(), 4);
        assert_eq!(group.decode_tokens, 4 * (DRAFT_TOKENS + 1));
        assert_eq!(
            group.batch_tokens,
            group.prefill_tokens + group.decode_tokens
        );
        assert!(
            group
                .decode_requests
                .iter()
                .all(|d| d.query_len == DRAFT_TOKENS + 1),
            "away from max_model_len the width is the profiled kernel shape"
        );
        assert_eq!(input.draft_tokens, DRAFT_TOKENS);
    }

    /// Drafts are of use to a decode with more than its last token to sample,
    /// and to a prompt that ends this step and has more than one; one such
    /// request in the step is enough.
    #[test]
    fn a_step_says_when_no_request_can_use_its_drafts() {
        // A decode that has emitted one of its `outputs[0]` tokens, and a
        // prompt of 8 that computes `chunk` of it.
        let step = |outputs: [u32; 2], chunk: u32| {
            let (mut kv_store, requests) = resident_decodes(2, PROMPT_TOKENS);
            let prompt = RequestId(1);
            {
                let mut store = requests.borrow_mut();
                for id in 0..2 {
                    store[RequestId(id)].request.definition.target_output_tokens =
                        outputs[id as usize];
                }
                store[prompt].progress = Default::default();
            }
            kv_store.release(prompt, 0);
            if chunk > 0 {
                let context =
                    kv_store.preview_prefill_context(0, PROMPT_TOKENS, SessionInput::Standalone);
                let footprint = kv_store.footprint(prompt, PROMPT_TOKENS, outputs[1]);
                kv_store.reserve_chunked_prefill_context(prompt, 0, context, footprint, Time::ZERO);
                kv_store.schedule_prefill_chunk(prompt, 0, chunk);
            }
            let mut input = SpeculativeArchInput::default();
            execution().build_input(&kv_store, &requests, &plan_running_decode(true), &mut input);
            input.drafts_unused
        };
        assert!(!step([3, 9], 0));
        assert!(step([2, 9], 0), "the decode samples its last token");
        assert!(step([2, 9], 4), "and the prompt goes on");
        assert!(!step([2, 9], 8), "the prompt ends");
        assert!(step([2, 1], 8), "its only token is this one");
        assert!(!step([3, 9], 4), "the decode has a verify to come");
    }

    #[test]
    fn a_verify_row_sees_the_context_the_drafts_would_add() {
        // `total_kv_len` is pre-verify cache pressure; the per-request `kv_len`
        // is what the final row attends over. Reporting one for the other
        // either misprices attention or misprices KV capacity.
        let execution = execution();
        let (kv_store, requests) = resident_decodes(2, PROMPT_TOKENS);
        let mut input = SpeculativeArchInput::default();

        execution.build_input(&kv_store, &requests, &plan_running_decode(true), &mut input);

        let group = &input.groups[0];
        assert_eq!(group.total_kv_len, 2 * PROMPT_TOKENS);
        assert!(group
            .decode_requests
            .iter()
            .all(|d| d.kv_len == PROMPT_TOKENS + DRAFT_TOKENS + 1));
    }

    #[test]
    fn a_window_whose_sampled_position_fits_is_not_clipped() {
        // The last full window: its final row sits at max_model_len - 2, so the
        // token this step samples lands at the last position the model has.
        let execution = execution();
        let (kv_store, requests) = resident_decodes(1, MAX_MODEL_LEN - DRAFT_TOKENS - 2);
        let mut input = SpeculativeArchInput::default();

        execution.build_input(&kv_store, &requests, &plan_running_decode(true), &mut input);

        let decode = input.groups[0].decode_requests[0];
        assert_eq!(decode.query_len, DRAFT_TOKENS + 1);
        assert_eq!(decode.kv_len, MAX_MODEL_LEN - 1);
    }

    #[test]
    fn a_request_near_the_model_limit_verifies_only_the_rows_that_fit() {
        // vLLM clips `num_new_tokens` to `max_model_len - num_computed - 1`, so a
        // request within `draft_tokens` of the limit verifies fewer drafts. The
        // batch bills exactly those rows and its context stays whole.
        let execution = execution();
        let (kv_store, requests) = resident_decodes(2, PROMPT_TOKENS);
        let (boundary_store, boundary_requests) = resident_decodes(1, MAX_MODEL_LEN - 3);
        let mut input = SpeculativeArchInput::default();

        execution.build_input(
            &boundary_store,
            &boundary_requests,
            &plan_running_decode(true),
            &mut input,
        );
        let group = &input.groups[0];
        let clipped = group.decode_requests[0];
        assert_eq!((clipped.kv_len, clipped.query_len), (MAX_MODEL_LEN - 1, 2));
        assert!(
            (1..=2).contains(&clipped.committed_rows),
            "a clipped verify commits no more rows than it ran"
        );
        assert_eq!(group.decode_tokens, 2);
        assert_eq!(group.batch_tokens, 2);
        assert_eq!(group.total_kv_len, MAX_MODEL_LEN - 3);
        assert_eq!(
            group.decode_requests[0].check_verify_row(DRAFT_TOKENS, MAX_MODEL_LEN),
            Ok(true)
        );

        // Requests away from the limit keep the full window.
        execution.build_input(&kv_store, &requests, &plan_running_decode(true), &mut input);
        assert_eq!(input.groups[0].decode_tokens, 2 * (DRAFT_TOKENS + 1));
    }

    #[test]
    fn a_prefill_only_iteration_charges_no_verify_rows() {
        // Resident decodes that the plan excluded are not advanced this
        // iteration, so charging their verify window would bill work the
        // simulation never performs.
        let execution = execution();
        let (kv_store, requests) = resident_decodes(3, PROMPT_TOKENS);
        let mut input = SpeculativeArchInput::default();

        execution.build_input(
            &kv_store,
            &requests,
            &plan_running_decode(false),
            &mut input,
        );

        let group = &input.groups[0];
        assert!(group.decode_requests.is_empty());
        assert_eq!(group.decode_tokens, 0);
        assert_eq!(group.total_kv_len, 0);
        assert_eq!(group.batch_tokens, 0);
    }

    #[test]
    fn a_reused_input_buffer_carries_nothing_from_the_previous_iteration() {
        // The buffer is held across iterations; a missed `clear` would keep
        // stale verify rows and silently inflate every later batch.
        let execution = execution();
        let mut input = SpeculativeArchInput::default();

        let (busy, busy_requests) = resident_decodes(5, PROMPT_TOKENS);
        execution.build_input(
            &busy,
            &busy_requests,
            &plan_running_decode(true),
            &mut input,
        );
        let (idle, idle_requests) = resident_decodes(1, PROMPT_TOKENS);
        execution.build_input(
            &idle,
            &idle_requests,
            &plan_running_decode(true),
            &mut input,
        );

        let group = &input.groups[0];
        assert_eq!(group.decode_requests.len(), 1);
        assert_eq!(group.decode_tokens, DRAFT_TOKENS + 1);
        assert_eq!(group.total_kv_len, PROMPT_TOKENS);
    }
}
