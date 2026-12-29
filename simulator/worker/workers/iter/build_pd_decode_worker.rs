//! Builds the PD decode worker of a model that does not speculate: the engine
//! `build_chunked_prefill_worker` builds, with `Handoffs` beside it. See
//! `build_pd_speculative_decode_worker` for the speculating one.

use std::path::PathBuf;
use std::sync::Arc;

use common::{PoolId, SharedRequests, WorkerId};
use contract::IterwiseUnifiedModel;
use crate::worker::admission::request_steps::LifecycleStages;
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::types::WorkerConfig;

use super::build_chunked_prefill_worker::chunked_prefill_parts;
use super::build_pd_speculative_decode_worker::pd_handoffs;
use super::chunked_prefill_worker::PdDecodeWorker;

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pd_decode_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> PdDecodeWorker<M> {
    assert!(
        !config.external_decode,
        "external_decode models a decode outside the simulation; a pd decode pool is the decode"
    );
    let parts = chunked_prefill_parts(
        id,
        pool_tag,
        model,
        requests,
        &config,
        cost_log_dir,
        pool,
        gpu_name,
        &cluster,
        LifecycleStages::PD,
    );
    let handoffs = pd_handoffs(
        id,
        pool_tag,
        &config,
        cluster,
        parts.engine.kv_store.num_partitions() as u16,
        parts.allocation_base,
        parts.num_attn_shards,
        // One token per decode.
        parts.engine.prompts.max_batch_tokens,
        parts.engine.prompts.max_running_requests,
    );
    PdDecodeWorker {
        engine: parts.engine,
        handoffs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{prefilled_store, FakeModel};
    use crate::worker::{CostSource, GpuCluster, IterWorker, PdDecodeEvent, PdDecodeMsg};
    use common::{RequestId, Time};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Catches a decode rank that pulls in more requests than its step's token
    /// budget holds: every resident decode takes one token of every step.
    #[test]
    fn a_rank_takes_in_no_more_decodes_than_one_step_holds() {
        let cluster = Rc::new(RefCell::new(GpuCluster::new(CostSource::analytic(1.0))));
        let mut worker = build_pd_decode_worker(
            WorkerId(0),
            "decode",
            Arc::new(FakeModel::for_ms(1.0)),
            prefilled_store(&[(0, 10, 20), (1, 10, 20), (2, 10, 20)]),
            WorkerConfig {
                max_batch_tokens: Some(2),
                ..WorkerConfig::default()
            },
            None,
            PoolId(1),
            "test-gpu",
            Rc::clone(&cluster),
        );
        let sender = cluster
            .borrow_mut()
            .register_comm_group(1_000, 1, "prefill", 9);
        for req in 0..3 {
            worker.enqueue(PdDecodeMsg::Handoff {
                req: RequestId(req),
                source: [(sender, 10)].into(),
                tokens: 10,
                prefill_worker: WorkerId(9),
            });
        }
        let mut events = Vec::new();
        for step in 0..100 {
            worker.tick(Time::from_ms(f64::from(step)), &mut events);
        }
        let position = |wanted: &dyn Fn(&PdDecodeEvent) -> bool| {
            events.iter().position(wanted).expect("the event happens")
        };
        let third_pulled = position(
            &|e| matches!(e, PdDecodeEvent::PullComplete { req, .. } if *req == RequestId(2)),
        );
        let first_done = position(&|e| matches!(e, PdDecodeEvent::RequestComplete { .. }));
        assert!(first_done < third_pulled);
    }
}
