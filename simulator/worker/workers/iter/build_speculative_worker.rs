//! Builds the speculative workers (`speculative_worker.rs`).
//!
//! [`speculative_parts`] builds the flow both run; `build_speculative_worker`
//! makes it the colocated worker, `build_pd_speculative_decode_worker` the PD
//! decode one. The scheduling options and the host tiers behind each rank's HBM
//! are those of `build_chunked_prefill_worker`.
//!
//! Chunk-end alignment comes from the same `prefill_chunk_end_quantum`; the
//! drafter adds whether the prompt's last checkpoint moves one block earlier
//! (`SpeculativeUnifiedModel::prunes_last_prefix_block`). Only the chunk-end
//! stop reads this; prefix-hit lengths do not yet drop the block. A layout
//! without resumable recurrent state gets no alignment.

use std::path::PathBuf;
use std::sync::Arc;

use contract::{SpeculativeArchInput, SpeculativeUnifiedModel};
use common::{IdMap, PoolId, SharedRequests, WorkerId};
use crate::log::PrefixCacheLogger;
use crate::worker::admission::dsa_placement::DsaPlacement;
use crate::worker::admission::external_decode::ExternalDecode;
use crate::worker::admission::request_steps::{running_cap, LifecycleStages};
use crate::worker::admission::{
    BudgetTally, ChunkEndAlignment, EnqueueSequence, SpeculativeDecodeCompletion,
};
use crate::worker::config::BatchPolicy;
use crate::worker::execution::SpeculativeIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::TierBytes;
use crate::worker::types::{IterBatchPlan, WorkerConfig};

use super::speculative_worker::{Prompts, SpeculativeFlow, SpeculativeWorker};
use crate::worker::workers::iter_build_essentials::{
    bounded_future, fresh_reads, iteration_budget, kv_cache_store, prefill_chunk_end_quantum,
    prepare_iter_build_essentials, rank_prompts, resolve_kv_accounting, session_placement,
    started_order, with_hisparse_host_tier, with_host_tiers,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_speculative_worker<M: SpeculativeUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> SpeculativeWorker<M> {
    let parts = speculative_parts(
        id,
        pool_tag,
        model,
        requests,
        &config,
        cost_log_dir,
        pool,
        gpu_name,
        &cluster,
        LifecycleStages::UNIFIED,
    );
    SpeculativeWorker {
        flow: parts.flow,
        external_decode: config.external_decode.then(ExternalDecode::default),
    }
}

/// The flow both speculative workers run, and what a PD decode worker needs to
/// receive KV beside it.
pub(super) struct SpeculativeParts<M: SpeculativeUnifiedModel> {
    pub(super) flow: SpeculativeFlow<M>,
    /// The worker's first GPU; attention DP rank `r` spans
    /// `allocation_base + r * num_attn_shards ..` the next `num_attn_shards`.
    pub(super) allocation_base: u16,
    pub(super) num_attn_shards: u16,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn speculative_parts<M: SpeculativeUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: &WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: &SharedGpuCluster,
    stages: LifecycleStages,
) -> SpeculativeParts<M> {
    let max_batch_tokens = config
        .max_batch_tokens
        .expect("speculative worker requires max_batch_tokens");
    let draft_tokens = config.speculative_draft_tokens;
    assert!(
        draft_tokens > 0,
        "speculative worker requires speculative_draft_tokens > 0; \
         zero drafts is the chunked-prefill worker"
    );
    let drafting_slots = model.drafting_slots_per_request();
    assert!(
        draft_tokens
            .checked_add(1)
            .and_then(|width| width.checked_add(drafting_slots))
            .is_some_and(|width| width <= max_batch_tokens),
        "speculative verify width must fit max_batch_tokens"
    );
    let prefix_cache_logger = cost_log_dir
        .as_deref()
        .map(|dir| PrefixCacheLogger::open(dir, pool_tag, id));
    let num_partitions = model.num_attn_dp_groups().max(1) as usize;
    let num_attn_shards = model.num_attn_shards();
    let kv_cache_layout = model.kv_cache_layout();
    let kv_accounting = resolve_kv_accounting(&kv_cache_layout, num_attn_shards, config);
    let chunk_end_alignment =
        prefill_chunk_end_quantum(&kv_accounting, config).map(|quantum| ChunkEndAlignment {
            quantum,
            last_checkpoint_one_block_early: model.prunes_last_prefix_block(),
        });
    tracing::info!(
        worker = id.0,
        pool_tag,
        kv_capacity_units = kv_accounting.capacity_units(),
        kv_bytes_per_unit = kv_accounting.bytes_per_unit(),
        chunk_end_alignment = ?chunk_end_alignment,
        max_batch_tokens,
        "speculative chunked prefill KV"
    );
    let essentials = prepare_iter_build_essentials(
        id,
        pool_tag,
        requests,
        config,
        cost_log_dir,
        pool,
        gpu_name,
        cluster,
        model.gpus_per_replica(),
        model.cost_log_manifest(),
        &kv_accounting,
        num_partitions,
    );
    let kv_store = kv_cache_store(
        kv_accounting,
        num_partitions,
        num_attn_shards,
        config,
        essentials.sampler,
        prefix_cache_logger,
    );
    let (kv_store, tier_bytes) = with_hisparse_host_tier(
        kv_store,
        TierBytes::of_layout(&kv_cache_layout).per_gpu(num_attn_shards),
        model.kv_host_offload(),
        num_attn_shards,
        config,
    );
    // Host tiers behind each rank's HBM, as on `chunked_prefill`.
    let kv_store = with_host_tiers(kv_store, tier_bytes, config, essentials.tiers_reports);
    // One seed for the completion that retires each verify and the execution
    // that bills its commit.
    let acceptance_seed = config.speculative_acceptance_seed.unwrap_or(0);
    let decode =
        SpeculativeDecodeCompletion::new(draft_tokens, model.max_model_len(), acceptance_seed);
    let mut execution = SpeculativeIterExecution::new(
        Arc::clone(&model),
        essentials.cost,
        draft_tokens,
        acceptance_seed,
    );
    // DSA context parallel: copies charged in KV, placement in the flow, the
    // water-fill split in execution.
    let kv_store = match config.dsa_cp {
        Some(dsa_cp) => {
            let facts = model
                .dsa_context_parallel()
                .expect("dsa_cp needs an arch compiled with dsa_context_parallel: true");
            assert_eq!(
                usize::from(facts.ranks),
                num_partitions,
                "dsa_cp spans every attention DP rank"
            );
            execution = execution.with_dsa_cp(dsa_cp.scope);
            kv_store.with_dsa_cp_copy(&facts.copy_layout, f64::from(dsa_cp.copy_reserve_ppm) / 1e6)
        }
        None => kv_store,
    };
    let max_running_requests = running_cap(config.max_num_seqs);

    let flow = SpeculativeFlow {
        context: essentials.context,
        kv_store,
        execution,
        prompts: Prompts {
            ranks: rank_prompts(config, num_partitions),
            started_order: started_order(config),
            reads: fresh_reads(config, num_partitions),
            bounded: bounded_future(config, num_partitions),
            budget: iteration_budget(config),
            max_batch_tokens,
            chunk_end_alignment,
            decode_rows: match config.batch_policy {
                BatchPolicy::Mix => decode.query_tokens_per_request(),
                BatchPolicy::SeparatePrefillPriority => 0,
            },
            drafting_slots,
            dsa_cp: config.dsa_cp.map(DsaPlacement::new),
            stages,
            prefilling: IdMap::default(),
        },
        placement: session_placement(config, num_partitions),
        enqueue_sequence: EnqueueSequence::default(),
        batch_policy: config.batch_policy,
        prefill_schedule: super::prefill_schedule::PrefillSchedule::new(
            config.prefill_schedule_mode,
            config.prefill_schedule_interval,
            config.prefill_schedule_min_decodes,
            num_partitions,
        ),
        decode,
        max_running_requests,
        tally: config
            .microbatch_budget
            .varies()
            .then(|| BudgetTally::new(id.0)),
        batch_plan: IterBatchPlan::default(),
        input: SpeculativeArchInput::default(),
        iterations: 0,
        compute_end: None,
    };
    SpeculativeParts {
        flow,
        allocation_base: essentials.allocation_base,
        num_attn_shards,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use contract::SpeculativeArchInput;
    use common::{AcceptanceProfile, DecodingStrategy, RequestId, Time};
    use crate::test_helpers::{lm, shared_with, test_cluster};
    use kernel::LeafMetrics;
    use crate::worker::config::{BoundedFutureKvAdmissionConfig, KvAdmissionConfig};
    use crate::worker::iter_worker::IterWorker;
    use crate::worker::types::{WorkerEventCommon, WorkerMsgCommon};
    use crate::worker::DecodeRetractionPolicy;

    const DRAFT_TOKENS: u32 = 5;
    const PROMPT_TOKENS: u32 = 8;
    const OUTPUT_TOKENS: u32 = 12;

    /// Fixed 1 ms per iteration, mirroring `FakeModel` on the ordinary face, so
    /// a 1 ms tick step drives exactly one iteration and a test can count them.
    struct FakeSpeculativeModel;

    impl SpeculativeUnifiedModel for FakeSpeculativeModel {
        fn eval_speculative_iter(
            &self,
            batch: &SpeculativeArchInput,
            slots: &mut Vec<LeafMetrics>,
            _scratch: &mut Vec<LeafMetrics>,
        ) -> LeafMetrics {
            slots.clear();
            assert_eq!(batch.draft_tokens, DRAFT_TOKENS);
            for group in &batch.groups {
                assert_eq!(
                    group.total_kv_len,
                    group
                        .decode_requests
                        .iter()
                        .map(|request| request.kv_len - request.query_len)
                        .sum::<u32>(),
                    "real KV admission stores computed context, excluding pending queries",
                );
            }
            lm(1.0)
        }

        fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
            contract::kv_layout::KvCacheLayout::new().with_part(
                contract::kv_layout::KvCachePart::per_token(
                    "kv",
                    1024,
                    contract::kv_layout::KvPrecision::FP8_E4M3,
                ),
            )
        }

        fn max_model_len(&self) -> u32 {
            8192
        }

        fn gpus_per_replica(&self) -> u16 {
            1
        }
    }

    fn config(kv_admission: KvAdmissionConfig) -> WorkerConfig {
        WorkerConfig {
            attn_kv_bytes: 1_000_000_000,
            max_batch_tokens: Some(2048),
            kv_admission,
            speculative_draft_tokens: DRAFT_TOKENS,
            speculative_acceptance_seed: Some(7),
            ..WorkerConfig::default()
        }
    }

    fn build(
        config: WorkerConfig,
        requests: SharedRequests,
    ) -> SpeculativeWorker<FakeSpeculativeModel> {
        build_speculative_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeSpeculativeModel),
            requests,
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    #[test]
    fn speculative_prefill_counts_batches_instead_of_draft_tokens() {
        use crate::worker::config::PrefillScheduleMode::{AfterPrefill, Periodic};

        for (mode, interval, next) in [(Periodic, 1, 1), (Periodic, 3, 3), (AfterPrefill, 3, 4)] {
            let store = shared_with(&[(0, 10, 100), (1, 10, 2)]);
            for id in [RequestId(0), RequestId(1)] {
                store.borrow_mut()[id].request.definition.decoding =
                    DecodingStrategy::Speculative {
                        accept_rate: AcceptanceProfile::Uniform(1.0),
                    };
            }
            let mut cfg = config(KvAdmissionConfig::FullFootprint);
            cfg.prefill_schedule_interval = interval;
            cfg.prefill_schedule_mode = mode;
            let mut worker = build(cfg, store);
            let mut events = Vec::new();
            worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
            worker.tick(Time::from_ms(0.0), &mut events);
            worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
            for step in 1..=next {
                worker.tick(Time::from_ms(f64::from(step)), &mut events);
                assert_eq!(worker.status().queued_requests, u32::from(step < next));
            }
        }
    }

    /// One request at `accept_rate`, run to completion. Returns the number of
    /// 1 ms iterations it took.
    fn iterations_to_complete(accept_rate: f32) -> u64 {
        let store = shared_with(&[(0, PROMPT_TOKENS, OUTPUT_TOKENS)]);
        store.borrow_mut()[RequestId(0)].request.definition.decoding =
            DecodingStrategy::Speculative {
                accept_rate: AcceptanceProfile::Uniform(accept_rate),
            };
        let mut worker = build(config(KvAdmissionConfig::FullFootprint), store);
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));

        let mut events = Vec::new();
        for step in 0..200u64 {
            worker.tick(Time::from_ms(step as f64), &mut events);
            if events.contains(&WorkerEventCommon::RequestComplete {
                worker: WorkerId(0),
                req: RequestId(0),
            }) {
                return step;
            }
        }
        panic!("the request never completed");
    }

    #[test]
    fn the_recipe_composes_a_worker_the_shell_accepts() {
        // Compile-time proof of the production tuple: the `IterWorker` bound is
        // what rejects a mismatched KV / lifecycle / execution combination.
        fn assert_iter_worker<W: IterWorker>() {}
        assert_iter_worker::<SpeculativeWorker<FakeSpeculativeModel>>();
    }

    #[test]
    fn a_fully_accepting_engine_finishes_in_a_fraction_of_the_decode_steps() {
        // The defect this catches: retiring one token per step in the
        // speculative recipe. The worker would still run and still emit the
        // right token count — it would just silently model no speedup at all.
        let accepting = iterations_to_complete(1.0);
        let rejecting = iterations_to_complete(0.0);
        assert!(
            accepting * 2 < rejecting,
            "a k={DRAFT_TOKENS} chain retires up to {} tokens per verify, but the \
             accepting run took {accepting} iterations against {rejecting}",
            DRAFT_TOKENS + 1
        );
    }

    #[test]
    fn every_acceptance_rate_emits_exactly_the_requested_output_length() {
        // Acceptance changes how fast tokens retire, never how many: an
        // over-long chain past `target_output_tokens` must be truncated.
        for accept_rate in [0.0, 0.5, 1.0] {
            let store = shared_with(&[(0, PROMPT_TOKENS, OUTPUT_TOKENS)]);
            store.borrow_mut()[RequestId(0)].request.definition.decoding =
                DecodingStrategy::Speculative {
                    accept_rate: AcceptanceProfile::Uniform(accept_rate),
                };
            let mut worker = build(config(KvAdmissionConfig::FullFootprint), store.clone());
            worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
            for step in 0..200u64 {
                worker.tick(Time::from_ms(step as f64), &mut Vec::new());
            }

            let store = store.borrow();
            let record = &store[RequestId(0)];
            assert!(record.lifecycle.completed, "accept_rate={accept_rate}");
            let observation = record.telemetry.speculative.as_ref().unwrap();
            assert_eq!(observation.query_width, 6);
            assert_eq!(observation.prefill_chunks, 1);
            assert_eq!(observation.emitted_tokens, 11);
            assert_eq!(observation.pending_decode, None);
            assert_eq!(observation.pending_prefill, None);
            if accept_rate == 0.0 {
                assert_eq!(observation.decode_rounds, 11);
                assert_eq!(observation.resident_kv_sum, 143);
            } else if accept_rate == 1.0 {
                assert_eq!(observation.decode_rounds, 2);
                assert_eq!(observation.resident_kv_sum, 22);
            }
            assert_eq!(
                record.progress.output_tokens_emitted, OUTPUT_TOKENS,
                "accept_rate={accept_rate}"
            );
        }
    }

    #[test]
    fn bounded_future_admission_retracts_before_a_verify_overflows_kv() {
        // The defect this catches: sizing a speculating engine's decode headroom
        // at one token per request. A verify advances up to k+1 positions, so
        // the store would overfill silently and retract only afterwards.
        use std::sync::atomic::{AtomicU32, Ordering};
        const CAPACITY: u64 = 76;
        const OUTPUT: u32 = 24;
        struct CapacityModel {
            most_decodes: AtomicU32,
        }
        impl SpeculativeUnifiedModel for CapacityModel {
            fn eval_speculative_iter(
                &self,
                batch: &SpeculativeArchInput,
                slots: &mut Vec<LeafMetrics>,
                scratch: &mut Vec<LeafMetrics>,
            ) -> LeafMetrics {
                for group in &batch.groups {
                    self.most_decodes
                        .fetch_max(group.decode_requests.len() as u32, Ordering::Relaxed);
                }
                FakeSpeculativeModel.eval_speculative_iter(batch, slots, scratch)
            }
            fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
                contract::kv_layout::KvCacheLayout::new().with_part(
                    contract::kv_layout::KvCachePart::per_token(
                        "kv",
                        1024,
                        contract::kv_layout::KvPrecision::FP8_E4M3,
                    ),
                )
            }
            fn max_model_len(&self) -> u32 {
                8192
            }
            fn gpus_per_replica(&self) -> u16 {
                1
            }
        }
        let rows: Vec<_> = (0..4).map(|id| (id, PROMPT_TOKENS, OUTPUT)).collect();
        let requests = shared_with(&rows);
        for id in 0..4 {
            requests.borrow_mut()[RequestId(id)]
                .request
                .definition
                .decoding = DecodingStrategy::Speculative {
                accept_rate: AcceptanceProfile::Uniform(1.0),
            };
        }
        let model = Arc::new(CapacityModel {
            most_decodes: AtomicU32::new(0),
        });
        let mut config = config(KvAdmissionConfig::BoundedFuture(
            BoundedFutureKvAdmissionConfig {
                page_size: 1,
                max_future_tokens: 8,
                initial_new_token_ratio: 0.0,
                minimum_new_token_ratio: 0.0,
                new_token_ratio_decay_steps: 1,
                retract_decode_steps: 1,
                retraction_policy: DecodeRetractionPolicy::Length,
            },
        ));
        config.attn_kv_bytes = CAPACITY * 1024;
        let mut worker = build_speculative_worker(
            WorkerId(0),
            "test",
            model.clone(),
            requests.clone(),
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        for id in 0..4 {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
        }
        for tick in 0..400 {
            // `KvCacheStore::advance` asserts the store never overfills.
            worker.tick(Time::from_ms(tick as f64), &mut Vec::new());
        }

        let requests = requests.borrow();
        for id in 0..4 {
            let record = &requests[RequestId(id)];
            assert!(record.lifecycle.completed, "request {id}");
            assert_eq!(
                record.progress.output_tokens_emitted, OUTPUT,
                "request {id}"
            );
        }
        assert!(
            (0..4).any(|id| requests[RequestId(id)].telemetry.retraction_count > 0),
            "the pressure this test builds must force a retraction"
        );
        // Full-footprint would hold two (2 x 32 of 76 tokens); bounded-future
        // admits on the near future and decodes more at once.
        assert!(model.most_decodes.load(Ordering::Relaxed) > 2);
    }

    #[test]
    #[should_panic(expected = "speculative_draft_tokens > 0")]
    fn a_worker_that_drafts_nothing_is_not_a_speculative_worker() {
        let mut config = config(KvAdmissionConfig::FullFootprint);
        config.speculative_draft_tokens = 0;
        build(config, shared_with(&[]));
    }

    #[test]
    #[should_panic(expected = "verify width must fit max_batch_tokens")]
    fn a_batch_must_fit_at_least_one_verify_window() {
        let mut config = config(KvAdmissionConfig::FullFootprint);
        config.max_batch_tokens = Some(DRAFT_TOKENS);
        build(config, shared_with(&[]));
    }

    #[test]
    fn drafting_slots_are_charged_to_every_scheduled_request() {
        // The defect this catches: budgeting a parallel drafter's requests at
        // the verify width alone. vLLM charges DFlash K more slots per scheduled
        // request, so at 33 tokens and k=5 it runs 3 requests per step, not 5.
        use std::sync::atomic::{AtomicU32, Ordering};
        const BUDGET: u32 = 33;
        struct DraftSlotModel {
            drafting_slots: u32,
            most_requests: AtomicU32,
        }
        impl SpeculativeUnifiedModel for DraftSlotModel {
            fn eval_speculative_iter(
                &self,
                batch: &SpeculativeArchInput,
                slots: &mut Vec<LeafMetrics>,
                scratch: &mut Vec<LeafMetrics>,
            ) -> LeafMetrics {
                for group in &batch.groups {
                    let requests = group.request_count();
                    assert!(group.batch_tokens + requests * self.drafting_slots <= BUDGET);
                    self.most_requests.fetch_max(requests, Ordering::Relaxed);
                }
                FakeSpeculativeModel.eval_speculative_iter(batch, slots, scratch)
            }
            fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
                contract::kv_layout::KvCacheLayout::new().with_part(
                    contract::kv_layout::KvCachePart::per_token(
                        "kv",
                        1024,
                        contract::kv_layout::KvPrecision::FP8_E4M3,
                    ),
                )
            }
            fn max_model_len(&self) -> u32 {
                8192
            }
            fn gpus_per_replica(&self) -> u16 {
                1
            }
            fn drafting_slots_per_request(&self) -> u32 {
                self.drafting_slots
            }
        }
        for (drafting_slots, expected_requests) in [(0, 5), (DRAFT_TOKENS, 3)] {
            let rows: Vec<_> = (0..8).map(|id| (id, 1, OUTPUT_TOKENS)).collect();
            let requests = shared_with(&rows);
            for id in 0..8 {
                requests.borrow_mut()[RequestId(id)]
                    .request
                    .definition
                    .decoding = DecodingStrategy::Speculative {
                    accept_rate: AcceptanceProfile::Uniform(0.0),
                };
            }
            let model = Arc::new(DraftSlotModel {
                drafting_slots,
                most_requests: AtomicU32::new(0),
            });
            let mut config = config(KvAdmissionConfig::FullFootprint);
            config.max_batch_tokens = Some(BUDGET);
            let mut worker = build_speculative_worker(
                WorkerId(0),
                "test",
                model.clone(),
                requests.clone(),
                config,
                None,
                PoolId(0),
                "test-gpu",
                test_cluster(),
            );
            for id in 0..8 {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            }
            for tick in 0..200 {
                worker.tick(Time::from_ms(tick as f64), &mut Vec::new());
            }
            for id in 0..8 {
                assert!(requests.borrow()[RequestId(id)].lifecycle.completed);
            }
            assert_eq!(
                model.most_requests.load(Ordering::Relaxed),
                expected_requests,
                "drafting_slots={drafting_slots}"
            );
        }
    }

    /// DSA context parallelism delays short chunks one step beside a running
    /// decode. Catches a delayed prompt lost (its whole prompt was scheduled,
    /// so it was not among the started ones) or started twice (its chunk was
    /// partial, so it already was).
    #[test]
    fn delayed_short_chunks_run_once_each_in_the_next_step() {
        use std::sync::Mutex;
        struct ContextParallelModel {
            prefill_tokens: Mutex<Vec<u32>>,
        }
        impl SpeculativeUnifiedModel for ContextParallelModel {
            fn eval_speculative_iter(
                &self,
                batch: &SpeculativeArchInput,
                slots: &mut Vec<LeafMetrics>,
                scratch: &mut Vec<LeafMetrics>,
            ) -> LeafMetrics {
                let tokens = batch.groups.iter().map(|group| group.prefill_tokens).sum();
                self.prefill_tokens.lock().unwrap().push(tokens);
                FakeSpeculativeModel.eval_speculative_iter(batch, slots, scratch)
            }
            fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
                FakeSpeculativeModel.kv_cache_layout()
            }
            fn max_model_len(&self) -> u32 {
                8192
            }
            fn gpus_per_replica(&self) -> u16 {
                1
            }
            fn dsa_context_parallel(&self) -> Option<contract::DsaCpFacts> {
                Some(contract::DsaCpFacts {
                    copy_layout: self.kv_cache_layout(),
                    ranks: 1,
                    layer_scope: false,
                })
            }
        }
        let requests = shared_with(&[(0, 1, 40), (1, 10, 1), (2, 60, 1)]);
        for id in 0..3 {
            requests.borrow_mut()[RequestId(id)]
                .request
                .definition
                .decoding = DecodingStrategy::Speculative {
                accept_rate: AcceptanceProfile::Uniform(0.0),
            };
        }
        let model = Arc::new(ContextParallelModel {
            prefill_tokens: Mutex::new(Vec::new()),
        });
        let mut config = config(KvAdmissionConfig::FullFootprint);
        // 50 tokens beside the decode's verify.
        config.max_batch_tokens = Some(50 + DRAFT_TOKENS + 1);
        config.dsa_cp = Some(crate::worker::admission::DsaCpConfig {
            threshold_append: 512,
            small_max_iterations: 1,
            copy_reserve_ppm: 0,
            scope: contract::DsaCpScope::Dsa,
        });
        let mut worker = build_speculative_worker(
            WorkerId(0),
            "test",
            model.clone(),
            requests.clone(),
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
        worker.tick(Time::ZERO, &mut Vec::new());
        worker.enqueue(WorkerMsgCommon::Request(RequestId(1)));
        worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
        for tick in 1..6 {
            worker.tick(Time::from_ms(tick as f64), &mut Vec::new());
        }
        // Request 0's prompt; the step that delays 10 and 40 tokens; request 2's
        // 50; request 1's 10, request 2's last 10 being a new short chunk that
        // waits one step; those 10.
        assert_eq!(
            *model.prefill_tokens.lock().unwrap(),
            vec![1, 0, 50, 10, 10, 0]
        );
        for (id, prompt) in [(1, 10), (2, 60)] {
            let record = &requests.borrow()[RequestId(id)];
            assert!(record.lifecycle.completed);
            assert_eq!(record.progress.prefill_tokens_processed, prompt);
        }
    }

    /// A model whose captured graph holds `CAP` requests never sees more,
    /// one-token outputs (which never become a resident decode) included, and
    /// a queued request takes a slot as soon as one frees.
    #[test]
    fn a_worker_cap_bounds_prefills_and_decodes_together() {
        use std::sync::atomic::{AtomicU32, Ordering};
        const CAP: u32 = 2;
        struct CappedModel {
            most: AtomicU32,
        }
        impl SpeculativeUnifiedModel for CappedModel {
            fn eval_speculative_iter(
                &self,
                batch: &SpeculativeArchInput,
                slots: &mut Vec<LeafMetrics>,
                scratch: &mut Vec<LeafMetrics>,
            ) -> LeafMetrics {
                self.most
                    .fetch_max(batch.groups[0].request_count(), Ordering::Relaxed);
                FakeSpeculativeModel.eval_speculative_iter(batch, slots, scratch)
            }
            fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
                FakeSpeculativeModel.kv_cache_layout()
            }
            fn max_model_len(&self) -> u32 {
                FakeSpeculativeModel.max_model_len()
            }
            fn gpus_per_replica(&self) -> u16 {
                1
            }
        }
        let outputs = [OUTPUT_TOKENS, 1, 1, 1, OUTPUT_TOKENS, OUTPUT_TOKENS];
        let rows: Vec<_> = (0u32..)
            .zip(outputs)
            .map(|(id, output)| (id, 5 * PROMPT_TOKENS, output))
            .collect();
        // Under the small budget the prompts take several chunks, and a started
        // prompt holds its slot between them.
        for max_batch_tokens in [2048, CAP * (DRAFT_TOKENS + 1)] {
            let requests = shared_with(&rows);
            for &(id, ..) in &rows {
                requests.borrow_mut()[RequestId(id)]
                    .request
                    .definition
                    .decoding = DecodingStrategy::Speculative {
                    accept_rate: AcceptanceProfile::Uniform(0.0),
                };
            }
            let model = Arc::new(CappedModel {
                most: AtomicU32::new(0),
            });
            let mut config = config(KvAdmissionConfig::FullFootprint);
            config.max_batch_tokens = Some(max_batch_tokens);
            config.max_num_seqs = Some(CAP);
            let mut worker = build_speculative_worker(
                WorkerId(0),
                "main",
                model.clone(),
                requests.clone(),
                config,
                None,
                PoolId(0),
                "test-gpu",
                test_cluster(),
            );
            for &(id, ..) in &rows {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            }
            for tick in 0..400 {
                worker.tick(Time::from_ms(tick as f64), &mut Vec::new());
            }
            let requests = requests.borrow();
            for &(id, ..) in &rows {
                assert!(requests[RequestId(id)].lifecycle.completed, "request {id}");
            }
            let most = model.most.load(Ordering::Relaxed);
            assert_eq!(most, CAP, "the cap must be reached");
        }
    }

    #[test]
    fn short_prefills_cannot_overfill_the_following_verify_batch() {
        struct BoundedBatchModel;
        impl SpeculativeUnifiedModel for BoundedBatchModel {
            fn eval_speculative_iter(
                &self,
                batch: &SpeculativeArchInput,
                slots: &mut Vec<LeafMetrics>,
                scratch: &mut Vec<LeafMetrics>,
            ) -> LeafMetrics {
                assert!(batch.groups.iter().all(|group| group.batch_tokens <= 8));
                FakeSpeculativeModel.eval_speculative_iter(batch, slots, scratch)
            }
            fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
                contract::kv_layout::KvCacheLayout::new().with_part(
                    contract::kv_layout::KvCachePart::per_token(
                        "kv",
                        1024,
                        contract::kv_layout::KvPrecision::FP8_E4M3,
                    ),
                )
            }
            fn max_model_len(&self) -> u32 {
                8192
            }
            fn gpus_per_replica(&self) -> u16 {
                1
            }
        }
        for (batch_policy, prompt_tokens) in [
            (crate::worker::config::BatchPolicy::Mix, 1),
            (crate::worker::config::BatchPolicy::Mix, 9),
            (
                crate::worker::config::BatchPolicy::SeparatePrefillPriority,
                1,
            ),
            (
                crate::worker::config::BatchPolicy::SeparatePrefillPriority,
                9,
            ),
        ] {
            let rows: Vec<_> = (0..8)
                .map(|id| (id, prompt_tokens, if id % 3 == 0 { 1 } else { 8 }))
                .collect();
            let requests = shared_with(&rows);
            for id in 0..8 {
                requests.borrow_mut()[RequestId(id)]
                    .request
                    .definition
                    .decoding = DecodingStrategy::Speculative {
                    accept_rate: AcceptanceProfile::Uniform(0.0),
                };
            }
            let mut config = config(KvAdmissionConfig::FullFootprint);
            config.max_batch_tokens = Some(8);
            config.batch_policy = batch_policy;
            let mut worker = build_speculative_worker(
                WorkerId(0),
                "test",
                Arc::new(BoundedBatchModel),
                requests.clone(),
                config,
                None,
                PoolId(0),
                "test-gpu",
                test_cluster(),
            );
            for id in 0..8 {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            }
            for tick in 0..100 {
                worker.tick(Time::from_ms(tick as f64), &mut Vec::new());
            }
            for id in 0..8 {
                assert!(requests.borrow()[RequestId(id)].lifecycle.completed);
            }
        }
    }

    #[test]
    fn a_hybrid_layout_aligns_chunks_and_a_pruning_drafter_stops_a_block_early() {
        // The defect this catches: a speculative recipe that ignores the
        // layout's checkpoint block (vLLM's Mamba `align` mode), or ignores
        // that an MTP/EAGLE drafter moves the prompt's last checkpoint one
        // block earlier. An 18-token prompt under an 18-token cap with a
        // 4-token block runs whole (plain), 16 + 2 (aligned), or 12 + 6
        // (aligned, pruning drafter).
        use contract::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart};
        use crate::worker::config::PrefillChunkAlignment;
        use std::sync::Mutex;
        struct HybridModel {
            prunes: bool,
            chunks: Mutex<Vec<(u32, u32)>>,
        }
        impl SpeculativeUnifiedModel for HybridModel {
            fn eval_speculative_iter(
                &self,
                batch: &SpeculativeArchInput,
                slots: &mut Vec<LeafMetrics>,
                _scratch: &mut Vec<LeafMetrics>,
            ) -> LeafMetrics {
                slots.clear();
                for group in &batch.groups {
                    self.chunks
                        .lock()
                        .unwrap()
                        .extend_from_slice(&group.prefill_chunk_pairs);
                }
                lm(1.0)
            }
            fn kv_cache_layout(&self) -> KvCacheLayout {
                KvCacheLayout::new()
                    .with_part(KvCachePart::per_token(
                        "kv",
                        1,
                        contract::kv_layout::KvPrecision::FP8_E4M3,
                    ))
                    .with_part(KvCachePart::per_request(
                        "state",
                        1,
                        contract::kv_layout::KvPrecision::FP8_E4M3,
                    ))
                    .with_engine(EngineOverhead {
                        block_tokens: Some(4),
                        fixed_device_bytes: 0,
                    })
            }
            fn max_model_len(&self) -> u32 {
                8192
            }
            fn gpus_per_replica(&self) -> u16 {
                1
            }
            fn prunes_last_prefix_block(&self) -> bool {
                self.prunes
            }
        }
        for (alignment, prunes, expected) in [
            (Some(PrefillChunkAlignment::Plain), true, vec![(0, 18)]),
            (None, false, vec![(0, 16), (16, 2)]),
            (None, true, vec![(0, 12), (12, 6)]),
        ] {
            let requests = shared_with(&[(0, 18, 2)]);
            requests.borrow_mut()[RequestId(0)]
                .request
                .definition
                .decoding = DecodingStrategy::Speculative {
                accept_rate: AcceptanceProfile::Uniform(0.0),
            };
            let model = Arc::new(HybridModel {
                prunes,
                chunks: Mutex::new(Vec::new()),
            });
            let mut config = config(KvAdmissionConfig::FullFootprint);
            config.max_batch_tokens = Some(18);
            config.prefill_chunk_alignment = alignment;
            let mut worker = build_speculative_worker(
                WorkerId(0),
                "test",
                model.clone(),
                requests.clone(),
                config,
                None,
                PoolId(0),
                "test-gpu",
                test_cluster(),
            );
            worker.enqueue(WorkerMsgCommon::Request(RequestId(0)));
            for tick in 0..20 {
                worker.tick(Time::from_ms(tick as f64), &mut Vec::new());
            }
            assert!(requests.borrow()[RequestId(0)].lifecycle.completed);
            assert_eq!(
                *model.chunks.lock().unwrap(),
                expected,
                "alignment={alignment:?} prunes={prunes}"
            );
        }
    }

    /// Session 7 round 0 (50 tokens), a 100-token prompt that evicts it from
    /// the 120-token HBM, then round 1 declaring 51 tokens, 50 with KV.
    /// Returns round 1's prefix-cache hit. The `chunked` worker's tier test,
    /// on the speculating worker.
    fn round_one_hit_after_eviction(prefix_tiers: Vec<crate::worker::kv::TierSpec>) -> Option<u32> {
        use crate::test_helpers::FakeSpeculativeModel;
        let store = shared_with(&[(0, 50, 1), (1, 100, 1), (2, 4, 1)]);
        {
            let mut requests = store.borrow_mut();
            for (id, declared, arrival_ms) in [(0, 0, 0.0), (2, 51, 10.0)] {
                let request = &mut requests[RequestId(id)].request;
                request.definition.session = common::SessionInput::Session {
                    session_id: 7,
                    session_start_time: Time::ZERO,
                    declared_prefix_tokens: declared,
                    prefix_source: None,
                };
                request.core.arrival_time = Time::from_ms(arrival_ms);
            }
            for id in 0..3 {
                requests[RequestId(id)].request.definition.decoding =
                    DecodingStrategy::Speculative {
                        accept_rate: AcceptanceProfile::Uniform(1.0),
                    };
            }
        }
        let mut worker = build_speculative_worker(
            WorkerId(0),
            "main",
            Arc::new(FakeSpeculativeModel {
                ms: 1.0,
                dp_groups: 1,
                draft_tokens: DRAFT_TOKENS,
            }),
            store.clone(),
            WorkerConfig {
                max_batch_tokens: Some(256),
                attn_kv_bytes: 120,
                speculative_draft_tokens: DRAFT_TOKENS,
                prefix_tiers,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        let mut events = Vec::new();
        for (id, from) in [(0, 0.0), (1, 4.0), (2, 10.0)] {
            worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            let mut now = Time::from_ms(from);
            while now <= Time::from_ms(from + 5.0) {
                let Some(next) = worker.tick(now, &mut events) else {
                    break;
                };
                now = next.max(now + Time::from_ms(0.1));
            }
        }
        assert_eq!(events.len(), 3);
        let hit = store.borrow()[RequestId(2)]
            .telemetry
            .prefix_cache_hit_tokens;
        hit
    }

    #[test]
    fn a_speculating_worker_reads_an_evicted_session_back_from_its_dram() {
        let dram = crate::worker::kv::TierSpec {
            name: "dram",
            capacity_gb: 1e-6,
            read_gb_per_s: 1e-4,
            writes: crate::worker::kv::TierWrites::EveryContext,
            policy: crate::worker::PrefixCachePolicy::Lru,
        };
        assert_eq!(round_one_hit_after_eviction(vec![dram]), Some(50));
        assert_eq!(round_one_hit_after_eviction(Vec::new()), Some(0));
    }
}
