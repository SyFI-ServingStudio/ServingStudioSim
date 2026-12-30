//! Multi-partition hard-capped chunked-prefill worker recipe.
//!
//! When the arch's layout keeps a resumable recurrent state and prefix caching
//! is on, vLLM runs it in its Mamba `align` cache mode, which only checkpoints
//! state at block boundaries and therefore ends every non-final prefill chunk
//! on one. The lifecycle gets that block as its chunk-end quantum to match,
//! unless the selector asks for `plain` chunking.
//!
//! A model that broadcasts a cached prefix to its context-parallel ranks
//! (`PrefixRedistribution::WholePrefix`) keeps a retained context in one copy, so it
//! costs `1 / num_attn_shards` of an active one.
//!
//! Host tiers, if the config has any, sit behind each attention DP rank's
//! prefix cache, one set per rank, each GPU storing and reading its share of
//! the layout's bytes; reads stage through loading areas when the config has
//! one. With tiers or `external_decode` sessions stick to their rank, and
//! with `external_decode` a request completes at its first token and its
//! decode elsewhere hands the context back. Not vLLM.

use std::path::PathBuf;
use std::sync::Arc;

use common::{IdMap, PoolId, SharedRequests, WorkerId};
use contract::{IterwiseUnifiedModel, PrefixRedistribution, UnifiedArchInput};
use crate::log::PrefixCacheLogger;
use crate::worker::admission::request_steps::{running_cap, LifecycleStages};
use crate::worker::admission::back_batching::BackBatching;
use crate::worker::admission::external_decode::ExternalDecode;
use crate::worker::admission::{BudgetTally, ChunkEndAlignment, EnqueueSequence};
use crate::worker::config::BatchPolicy;
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::{RetainedScale, TierBytes};
use crate::worker::shared::back_stash::{back_window, model_probe, BackStash};
use crate::worker::types::{IterBatchPlan, WorkerConfig};

use super::chunked_prefill_worker::{ChunkedPrefillWorker, Prompts};
use crate::worker::workers::iter_build_essentials::{
    bounded_future, fresh_reads, iteration_budget, kv_cache_store_with_retained_scale,
    prefill_chunk_end_quantum, prepare_iter_build_essentials, rank_prompts, resolve_kv_accounting,
    session_placement, started_order, with_hisparse_host_tier, with_host_tiers,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_chunked_prefill_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> ChunkedPrefillWorker<M> {
    chunked_prefill_parts(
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
    )
    .engine
}

/// The engine, and what a PD decode worker needs to receive KV beside it.
pub(super) struct ChunkedPrefillParts<M: IterwiseUnifiedModel> {
    pub(super) engine: ChunkedPrefillWorker<M>,
    /// The worker's first GPU; attention DP rank `r` spans
    /// `allocation_base + r * num_attn_shards ..` the next `num_attn_shards`.
    pub(super) allocation_base: u16,
    pub(super) num_attn_shards: u16,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn chunked_prefill_parts<M: IterwiseUnifiedModel>(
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
) -> ChunkedPrefillParts<M> {
    let max_batch_tokens = config
        .max_batch_tokens
        .expect("chunked-prefill worker requires max_batch_tokens");
    let prefix_cache_logger = cost_log_dir
        .as_deref()
        .map(|dir| PrefixCacheLogger::open(dir, pool_tag, id));
    let num_partitions = model.num_attn_dp_groups().max(1) as usize;
    let kv_cache_layout = model.kv_cache_layout();
    let kv_accounting = resolve_kv_accounting(&kv_cache_layout, model.num_attn_shards(), config);
    let chunk_end_quantum = prefill_chunk_end_quantum(&kv_accounting, config);
    tracing::info!(
        worker = id.0,
        pool_tag,
        kv_capacity_units = kv_accounting.capacity_units(),
        kv_bytes_per_unit = kv_accounting.bytes_per_unit(),
        chunk_end_quantum,
        max_batch_tokens,
        "chunked prefill KV"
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
    let redistribution = model.prefix_redistribution();
    let retained_scale = if redistribution == PrefixRedistribution::WholePrefix {
        RetainedScale::one_of(model.num_attn_shards())
    } else {
        RetainedScale::ONE
    };
    let partition_tier_bytes = if redistribution.stores_tiers_once() {
        TierBytes::of_layout_once(&kv_cache_layout)
    } else {
        TierBytes::of_layout(&kv_cache_layout)
    };
    let kv_store = kv_cache_store_with_retained_scale(
        kv_accounting,
        num_partitions,
        model.num_attn_shards(),
        config,
        essentials.sampler,
        prefix_cache_logger,
        retained_scale,
    );
    let (kv_store, tier_bytes) = with_hisparse_host_tier(
        kv_store,
        partition_tier_bytes.per_gpu(model.num_attn_shards()),
        model.kv_host_offload(),
        model.num_attn_shards(),
        config,
    );
    let kv_store = with_host_tiers(kv_store, tier_bytes, config, essentials.tiers_reports);
    assert!(max_batch_tokens > 0, "chunked prefill cap must be positive");
    let back = config.back_batching.map(|spec| {
        BackBatching::new(BackStash::new(
            spec,
            model
                .back_pass_window()
                .unwrap_or_else(|| back_window(&model.kv_cache_layout())),
            num_partitions,
            model_probe(Arc::clone(&model), num_partitions),
        ))
    });

    let max_running_requests = running_cap(config.max_num_seqs);

    let num_attn_shards = model.num_attn_shards();
    let engine = ChunkedPrefillWorker {
        context: essentials.context,
        kv_store,
        execution: UnifiedIterExecution::new(model, essentials.cost),
        prompts: Prompts {
            ranks: rank_prompts(config, num_partitions),
            started_order: started_order(config),
            reads: fresh_reads(config, num_partitions),
            bounded: bounded_future(config, num_partitions),
            budget: iteration_budget(config),
            max_batch_tokens,
            chunk_end_alignment: chunk_end_quantum.map(ChunkEndAlignment::on_blocks),
            decode_rows: match config.batch_policy {
                BatchPolicy::Mix => 1,
                BatchPolicy::SeparatePrefillPriority => 0,
            },
            max_running_requests,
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
        tally: config
            .microbatch_budget
            .varies()
            .then(|| BudgetTally::new(id.0)),
        external_decode: config.external_decode.then(ExternalDecode::default),
        back,
        batch_plan: IterBatchPlan::default(),
        input: UnifiedArchInput::default(),
        iterations: 0,
        compute_end: None,
    };
    ChunkedPrefillParts {
        engine,
        allocation_base: essentials.allocation_base,
        num_attn_shards,
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Mutex;

    use super::*;
    use common::{RequestId, SessionInput, Time};
    use contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision};
    use crate::test_helpers::{shared_with, test_cluster, FakeModel};
    use kernel::LeafMetrics;
    use crate::worker::iter_worker::IterWorker;
    use crate::worker::kv::{TierSpec, TierWrites, DRAM_TIER};
    use crate::worker::types::WorkerMsgCommon;

    /// Records its inputs; `rank_bytes` KV bytes per token on each of two ranks.
    struct ReplicatedModel {
        rank_bytes: u64,
        redistribution: PrefixRedistribution,
        steps: Mutex<Vec<UnifiedArchInput>>,
    }

    impl ReplicatedModel {
        fn new(redistribution: PrefixRedistribution) -> Arc<Self> {
            Arc::new(Self {
                rank_bytes: 1,
                redistribution,
                steps: Mutex::default(),
            })
        }
    }

    impl IterwiseUnifiedModel for ReplicatedModel {
        fn prefix_redistribution(&self) -> PrefixRedistribution {
            self.redistribution
        }

        fn eval_iter(
            &self,
            batch: &UnifiedArchInput,
            slots: &mut Vec<LeafMetrics>,
            scratch: &mut Vec<LeafMetrics>,
        ) -> LeafMetrics {
            self.steps.lock().unwrap().push(batch.clone());
            FakeModel::for_ms(1.0).eval_iter(batch, slots, scratch)
        }

        fn gpus_per_replica(&self) -> u16 {
            2
        }

        fn kv_cache_layout(&self) -> KvCacheLayout {
            KvCacheLayout::new().with_part(
                KvCachePart::per_token("kv", self.rank_bytes, KvPrecision::FP8_E4M3).replicated(2),
            )
        }
    }

    fn worker(
        model: &Arc<ReplicatedModel>,
        requests: &SharedRequests,
        config: WorkerConfig,
    ) -> ChunkedPrefillWorker<ReplicatedModel> {
        build_chunked_prefill_worker(
            WorkerId(0),
            "unified",
            Arc::clone(model),
            Rc::clone(requests),
            config,
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        )
    }

    /// Request 0 prefills 10 tokens after a 100-token resident prefix in
    /// three chunks, request 1 two tokens after 8 beside its last chunk: each
    /// prefix is broadcast once, with the request's first chunk.
    #[test]
    fn a_resident_prefix_is_broadcast_with_the_first_chunk_only() {
        for redistribution in EVERY {
            let store = shared_with(&[(0, 10, 1), (1, 2, 1)]);
            for (id, prefix_tokens) in [(0, 100), (1, 8)] {
                store.borrow_mut()[RequestId(id)].request.definition.session =
                    SessionInput::PinnedPrefix { prefix_tokens };
            }
            let model = ReplicatedModel::new(redistribution);
            let mut worker = worker(&model, &store, worker_config());
            let mut events = Vec::new();
            for id in 0..2 {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
            }
            for ms in 0..4 {
                worker.tick(Time::from_ms(f64::from(ms)), &mut events);
            }
            let steps = model.steps.lock().unwrap();
            let chunks: Vec<_> = steps
                .iter()
                .map(|s| s.groups[0].prefill_chunk_pairs.clone())
                .collect();
            assert_eq!(
                chunks,
                [vec![(100, 4)], vec![(104, 4)], vec![(108, 2), (8, 2)]]
            );
            let broadcast: Vec<_> = steps
                .iter()
                .map(|s| s.redistributed_prefix_tokens.clone())
                .collect();
            // Nothing was read from a tier: only the whole-prefix rule moves any.
            if redistribution == PrefixRedistribution::WholePrefix {
                assert_eq!(broadcast, [vec![100], vec![], vec![8]]);
            } else {
                assert!(broadcast.iter().all(Vec::is_empty));
            }
        }
    }

    /// Each rank has 10 bytes. An active 4-token prompt takes 4 on both; two
    /// earlier 4-token contexts, stored once between the ranks, take 4 more,
    /// so three sessions stay cached. Replicated retention keeps fewer.
    #[test]
    fn a_retained_context_costs_one_of_the_replicas() {
        let session = |session_id, declared_prefix_tokens| SessionInput::Session {
            prefix_source: None,
            session_id,
            declared_prefix_tokens,
            session_start_time: Time::ZERO,
        };
        let cached = |redistribution| -> usize {
            let store = shared_with(&[(0, 4, 1), (1, 4, 1), (2, 4, 1)]);
            for id in 0..3 {
                store.borrow_mut()[RequestId(id)].request.definition.session =
                    session(id.into(), 0);
            }
            let config = WorkerConfig {
                attn_kv_bytes: 10,
                ..worker_config()
            };
            let mut worker = worker(&ReplicatedModel::new(redistribution), &store, config);
            let mut events = Vec::new();
            for id in 0..3 {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
                for ms in [2 * id, 2 * id + 1] {
                    worker.tick(Time::from_ms(f64::from(ms)), &mut events);
                }
            }
            assert_eq!(events.len(), 3);
            (0..3u32)
                .filter(|&id| worker.retained_prefix_tokens(session(id.into(), 4)) == 4)
                .count()
        };
        assert_eq!(cached(PrefixRedistribution::WholePrefix), 3);
        assert!(cached(PrefixRedistribution::None) < 3);
        assert_eq!(
            cached(PrefixRedistribution::TierReads),
            cached(PrefixRedistribution::None)
        );
    }

    /// Session 0's 40-token context (2 bytes a token on both ranks) leaves HBM
    /// for DRAM when session 1 needs the room, and its next round reads it
    /// back at 1 byte per ms and link. Stored once, each rank holds and reads
    /// one byte a token: half the time and half the space of whole replicas.
    /// The read is redistributed once, with the round's first chunk.
    #[test]
    fn a_tier_stored_once_is_read_over_every_link_and_redistributed_once() {
        for redistribution in EVERY {
            let store = shared_with(&[(0, 40, 1), (1, 40, 1), (2, 6, 1)]);
            for (id, session_id, declared_prefix_tokens) in [(0, 0, 0), (1, 1, 0), (2, 0, 40)] {
                store.borrow_mut()[RequestId(id)].request.definition.session =
                    SessionInput::Session {
                        prefix_source: None,
                        session_id,
                        declared_prefix_tokens,
                        session_start_time: Time::ZERO,
                    };
            }
            let model = Arc::new(ReplicatedModel {
                rank_bytes: 2,
                redistribution,
                steps: Mutex::default(),
            });
            let config = WorkerConfig {
                attn_kv_bytes: 100,
                prefix_tiers: vec![TierSpec {
                    name: DRAM_TIER,
                    capacity_gb: 1e-6,
                    read_gb_per_s: 1e-6,
                    writes: TierWrites::EvictionsExclusive,
                    policy: crate::worker::PrefixCachePolicy::Lru,
                }],
                ..worker_config()
            };
            let mut worker = worker(&model, &store, config);
            let mut events = Vec::new();
            for id in 0..2 {
                worker.enqueue(WorkerMsgCommon::Request(RequestId(id)));
                for ms in 0..20 {
                    worker.tick(Time::from_ms(f64::from(20 * id + ms)), &mut events);
                }
            }
            worker.enqueue(WorkerMsgCommon::Request(RequestId(2)));
            let (mut first, mut before) = (None, model.steps.lock().unwrap().len());
            let start = before;
            for ms in 40..200 {
                worker.tick(Time::from_ms(f64::from(ms)), &mut events);
                let steps = model.steps.lock().unwrap().len();
                if first.is_none() && steps > before {
                    first = Some(ms - 40);
                }
                before = steps;
            }
            let steps = model.steps.lock().unwrap();
            let round: Vec<_> = steps[start..]
                .iter()
                .map(|s| {
                    (
                        s.groups[0].prefill_chunk_pairs.clone(),
                        s.redistributed_prefix_tokens.clone(),
                    )
                })
                .collect();
            let (ms, moved) = match redistribution {
                PrefixRedistribution::None => (80, vec![]),
                _ => (40, vec![40]),
            };
            assert_eq!(first, Some(ms), "{redistribution:?}");
            assert_eq!(
                round,
                [(vec![(40, 4)], moved), (vec![(44, 2)], vec![])],
                "{redistribution:?}"
            );
        }
    }

    const EVERY: [PrefixRedistribution; 3] = [
        PrefixRedistribution::None,
        PrefixRedistribution::WholePrefix,
        PrefixRedistribution::TierReads,
    ];

    fn worker_config() -> WorkerConfig {
        WorkerConfig {
            max_batch_tokens: Some(4),
            ..WorkerConfig::default()
        }
    }
}
