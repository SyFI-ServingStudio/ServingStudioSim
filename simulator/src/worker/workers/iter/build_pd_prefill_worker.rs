//! PD-prefill whole-iteration worker recipe.

use std::path::PathBuf;
use std::sync::Arc;

use crate::arch::contract::IterwiseUnifiedModel;
use crate::common::{PoolId, SharedRequests, WorkerId};
use crate::log::PrefixCacheLogger;
use crate::worker::admission::{PendingOrder, PrefillHandoffAdmission};
use crate::worker::execution::UnifiedIterExecution;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::RetainedScale;
use crate::worker::types::WorkerConfig;

use super::iter_batch_worker::{IterBatchWorker, PdPrefillWorker};
use crate::worker::workers::iter_build_essentials::{
    kv_cache_store_with_retained_scale, prepare_iter_build_essentials, resolve_kv_accounting,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pd_prefill_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> PdPrefillWorker<M> {
    let prefix_cache_logger = PrefixCacheLogger::open_opt(cost_log_dir.as_deref(), pool_tag, id);
    let num_attn_shards = model.num_attn_shards().max(1);
    let kv_accounting =
        resolve_kv_accounting(&model.kv_cache_layout(), model.num_attn_shards(), &config);
    let essentials = prepare_iter_build_essentials(
        id,
        pool_tag,
        requests,
        &config,
        cost_log_dir,
        pool,
        gpu_name,
        &cluster,
        model.gpus_per_replica(),
        model.cost_log_manifest(),
        &kv_accounting,
        1,
    );
    let send_group_id = cluster.borrow_mut().register_comm_group(
        essentials.allocation_base,
        num_attn_shards,
        pool_tag,
        id.0,
    );
    // A CP request broadcasts its cold owner copy on the first chunk. Peers
    // release their replicas after the handoff; the source owner retains one.
    let retained_scale = if model.broadcasts_prefill_prefix() {
        RetainedScale::one_of(num_attn_shards)
    } else {
        RetainedScale::ONE
    };
    let kv_store = kv_cache_store_with_retained_scale(
        kv_accounting,
        1,
        model.num_attn_shards(),
        &config,
        essentials.sampler,
        prefix_cache_logger,
        retained_scale,
    );
    let admission = PrefillHandoffAdmission::new(
        PendingOrder::new(config.pending_order),
        (),
        send_group_id,
        config.max_batch_tokens,
    );

    IterBatchWorker::from_components(
        essentials.context,
        kv_store,
        admission,
        UnifiedIterExecution::new(model, essentials.cost),
    )
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::rc::Rc;

    use arrow_array::{StringArray, UInt32Array, UInt64Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::tempdir;

    use super::*;
    use crate::common::{RequestId, SessionInput, Time};
    use crate::test_helpers::{shared_with, test_cluster, FakeModel};
    use crate::worker::types::{PdPrefillEvent, PdPrefillMsg};

    /// Capture the actual L4 inputs for a request spanning three iterations.
    #[derive(Default)]
    struct RecordingModel(std::sync::Mutex<Vec<crate::arch::contract::UnifiedArchInput>>);

    impl IterwiseUnifiedModel for RecordingModel {
        fn broadcasts_prefill_prefix(&self) -> bool {
            true
        }

        fn eval_iter(
            &self,
            batch: &crate::arch::contract::UnifiedArchInput,
            slots: &mut Vec<crate::timing::LeafMetrics>,
            scratch: &mut Vec<crate::timing::LeafMetrics>,
        ) -> crate::timing::LeafMetrics {
            self.0.lock().unwrap().push(batch.clone());
            FakeModel::for_ms(1.0).eval_iter(batch, slots, scratch)
        }

        fn gpus_per_replica(&self) -> u16 {
            2
        }

        fn kv_cache_layout(&self) -> crate::arch::kv_layout::KvCacheLayout {
            use crate::arch::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision};
            KvCacheLayout::new()
                .with_part(KvCachePart::per_token("kv", 1, KvPrecision::FP8_E4M3).replicated(2))
        }
    }

    #[test]
    fn pd_prefill_chunks_once_broadcasts_each_cached_prefix_and_packs_the_tail() {
        let store = shared_with(&[(0, 10, 2), (1, 2, 2)]);
        for (request, prefix_tokens) in [(0, 100), (1, 8)] {
            store.borrow_mut()[RequestId(request)]
                .request
                .definition
                .session = SessionInput::PinnedPrefix { prefix_tokens };
        }
        let model = Arc::new(RecordingModel::default());
        let mut worker = build_pd_prefill_worker(
            WorkerId(0),
            "prefill",
            Arc::clone(&model),
            Rc::clone(&store),
            WorkerConfig {
                max_batch_tokens: Some(4),
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(PdPrefillMsg::Request(RequestId(0)));
        worker.enqueue(PdPrefillMsg::Request(RequestId(1)));
        let mut events = Vec::new();
        for ms in 0..3 {
            worker.tick(Time::from_ms(ms as f64), &mut events);
            assert!(events.is_empty());
        }
        worker.tick(Time::from_ms(3.0), &mut events);
        let steps = model.0.lock().unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].groups[0].prefill_chunk_pairs, [(100, 4)]);
        assert_eq!(steps[1].groups[0].prefill_chunk_pairs, [(104, 4)]);
        assert_eq!(steps[2].groups[0].prefill_chunk_pairs, [(108, 2), (8, 2)]);
        assert_eq!(steps[0].cp_prefix_broadcast_tokens, [100]);
        assert!(steps[1].cp_prefix_broadcast_tokens.is_empty());
        assert_eq!(steps[2].cp_prefix_broadcast_tokens, [8]);
        let handed_off: Vec<_> = events
            .iter()
            .map(|e| match e {
                PdPrefillEvent::PrefillDone { req, kv_tokens, .. } => (req.0, *kv_tokens),
                _ => panic!("request still needs decode"),
            })
            .collect();
        assert_eq!(handed_off, [(0, 110), (1, 10)]);
    }

    #[test]
    fn completed_cp_sessions_retain_one_owner_copy() {
        use crate::worker::iter_worker::IterWorker;
        let session = |session_id, declared_prefix_tokens| SessionInput::Session {
            prefix_source: None,
            session_id,
            declared_prefix_tokens,
            session_start_time: Time::ZERO,
        };
        let store = shared_with(&[(0, 4, 1), (1, 4, 1), (2, 4, 1)]);
        for id in 0..3 {
            store.borrow_mut()[RequestId(id)].request.definition.session = session(id, 0);
        }
        // Each rank has 10 bytes. A live 4-token prompt costs 8 across the pair;
        // two prior 4-token owners together cost 8, so all three sessions fit.
        let mut worker = build_pd_prefill_worker(
            WorkerId(0),
            "prefill",
            Arc::new(RecordingModel::default()),
            store,
            WorkerConfig {
                attn_kv_bytes: 10,
                ..WorkerConfig::default()
            },
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        let mut events = Vec::new();
        for id in 0..3 {
            worker.enqueue(PdPrefillMsg::Request(RequestId(id)));
            worker.tick(Time::from_ms(f64::from(2 * id)), &mut events);
            worker.tick(Time::from_ms(f64::from(2 * id + 1)), &mut events);
        }
        assert_eq!(events.len(), 3);
        for id in 0..3 {
            assert_eq!(worker.retained_prefix_tokens(session(id, 4)), 4);
        }
    }

    #[test]
    fn prefill_emits_handoff() {
        let store = shared_with(&[(0, 16, 3)]);
        let mut worker = build_pd_prefill_worker(
            WorkerId(0),
            "prefill",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(PdPrefillMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        for step in 0..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(
            events,
            vec![PdPrefillEvent::PrefillDone {
                worker: WorkerId(0),
                req: RequestId(0),
                send_gid: 0,
                kv_tokens: 16,
            }]
        );
        assert_eq!(
            store.borrow()[RequestId(0)].progress.output_tokens_emitted,
            1
        );
    }

    #[test]
    fn cold_prefix_is_recomputed_and_handoff_carries_the_full_context() {
        let store = shared_with(&[(0, 16, 3)]);
        store.borrow_mut()[RequestId(0)].request.definition.session = SessionInput::Session {
            session_id: 7,
            session_start_time: Time::ZERO,
            declared_prefix_tokens: 100,
            prefix_source: None,
        };
        let mut worker = build_pd_prefill_worker(
            WorkerId(0),
            "prefill",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(PdPrefillMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        for step in 0..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }

        assert_eq!(
            events,
            vec![PdPrefillEvent::PrefillDone {
                worker: WorkerId(0),
                req: RequestId(0),
                send_gid: 0,
                kv_tokens: 116,
            }]
        );
        assert_eq!(
            store.borrow()[RequestId(0)]
                .progress
                .prefill_tokens_processed,
            116
        );
    }

    #[test]
    fn pinned_prefix_is_not_computed_but_the_handoff_carries_it() {
        let store = shared_with(&[(0, 16, 3)]);
        store.borrow_mut()[RequestId(0)].request.definition.session =
            SessionInput::PinnedPrefix { prefix_tokens: 100 };
        let mut worker = build_pd_prefill_worker(
            WorkerId(0),
            "prefill",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(PdPrefillMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        for step in 0..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }

        assert_eq!(
            events,
            vec![PdPrefillEvent::PrefillDone {
                worker: WorkerId(0),
                req: RequestId(0),
                send_gid: 0,
                kv_tokens: 116,
            }]
        );
        let requests = store.borrow();
        assert_eq!(requests[RequestId(0)].progress.prefill_tokens_processed, 16);
        assert_eq!(
            requests[RequestId(0)].telemetry.prefix_cache_hit_tokens,
            Some(100)
        );
    }

    #[test]
    fn handoff_ack_returns_session_kv_to_the_prefill_cache() {
        let log_directory = tempdir().unwrap();
        let store = shared_with(&[(0, 16, 3), (1, 20, 3)]);
        {
            let mut requests = store.borrow_mut();
            for request in [RequestId(0), RequestId(1)] {
                requests[request].request.definition.session = SessionInput::Session {
                    session_id: 7,
                    session_start_time: Time::ZERO,
                    declared_prefix_tokens: 100,
                    prefix_source: None,
                };
            }
        }
        let config = WorkerConfig {
            attn_kv_bytes: 1_000,
            ..WorkerConfig::default()
        };
        let mut worker = build_pd_prefill_worker(
            WorkerId(0),
            "prefill",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            config,
            Some(log_directory.path().to_path_buf()),
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        let mut events = Vec::new();

        worker.enqueue(PdPrefillMsg::Request(RequestId(0)));
        for step in 0..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        worker.enqueue(PdPrefillMsg::ReleaseKv {
            req: RequestId(0),
            at: Time::from_ms(20.0),
        });
        worker.enqueue(PdPrefillMsg::Request(RequestId(1)));
        for step in 20..40 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }

        assert_eq!(
            events,
            vec![
                PdPrefillEvent::PrefillDone {
                    worker: WorkerId(0),
                    req: RequestId(0),
                    send_gid: 0,
                    kv_tokens: 116,
                },
                PdPrefillEvent::PrefillDone {
                    worker: WorkerId(0),
                    req: RequestId(1),
                    send_gid: 0,
                    kv_tokens: 120,
                },
            ]
        );
        assert_eq!(
            store.borrow()[RequestId(1)]
                .progress
                .prefill_tokens_processed,
            20
        );
        assert_eq!(
            store.borrow()[RequestId(0)]
                .telemetry
                .prefix_cache_hit_tokens,
            Some(0)
        );
        assert_eq!(
            store.borrow()[RequestId(1)]
                .telemetry
                .prefix_cache_hit_tokens,
            Some(100)
        );

        drop(worker);
        let path = log_directory
            .path()
            .join("raw/prefix_cache_event/worker_prefill_0.parquet");
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert_eq!(batch.num_rows(), 3);

        let operations = batch
            .column_by_name("operation")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let reasons = batch
            .column_by_name("reason")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let requests = batch
            .column_by_name("request_id")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let sequence = batch
            .column_by_name("sequence")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(
            (0..3).map(|row| operations.value(row)).collect::<Vec<_>>(),
            ["activate", "retain", "activate"]
        );
        assert_eq!(
            (0..3).map(|row| reasons.value(row)).collect::<Vec<_>>(),
            ["miss", "handoff-complete", "hit"]
        );
        assert_eq!(
            (0..3).map(|row| requests.value(row)).collect::<Vec<_>>(),
            [0, 0, 1]
        );
        assert_eq!(
            (0..3).map(|row| sequence.value(row)).collect::<Vec<_>>(),
            [0, 1, 2]
        );
    }

    #[test]
    fn one_token_request_completes_at_prefill() {
        let store = shared_with(&[(0, 16, 1)]);
        let mut worker = build_pd_prefill_worker(
            WorkerId(0),
            "prefill",
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            PoolId(0),
            "test-gpu",
            test_cluster(),
        );
        worker.enqueue(PdPrefillMsg::Request(RequestId(0)));
        let mut events = Vec::new();
        for step in 0..20 {
            worker.tick(Time::from_ms(step as f64), &mut events);
        }
        assert_eq!(
            events,
            vec![PdPrefillEvent::RequestComplete {
                worker: WorkerId(0),
                req: RequestId(0),
            }]
        );
        assert!(store.borrow()[RequestId(0)].lifecycle.completed);
    }
}
