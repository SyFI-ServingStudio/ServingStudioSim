//! PD prefill on a speculating attention-DP model: the colocated
//! `speculative` worker with a PD prefill ingress.
//!
//! Every axis is the `speculative` recipe's (`speculative_parts`, then the
//! same `with_prefill_gates`): the KV store with its prefix cache and per-rank
//! host tiers, `ChunkedPrefillAdmission` with the same placement, per-rank
//! queues, chunking and scheduling options, `SpeculativeIterExecution`, and
//! the whole-iteration shell. Only the lifecycle's ingress differs:
//! `PdPrefillIngress` instead of `LocalIngress`, so the worker speaks the PD
//! prefill protocol (`PdPrefillMsg` / `PdPrefillEvent`), reserves each
//! request's prompt and first token, and holds a finished prompt's context on
//! its rank for the decode pool's pull instead of decoding it. A colocated
//! run and a PD prefill pool therefore prefill alike.
//!
//! Each attention DP rank sends on its own comm group, over its own
//! `num_attn_shards` GPUs (rank `r` holds GPUs `r * num_attn_shards ..` of the
//! worker's block): a hand-off's source is that group's one slice, sized by
//! this side's layout (`StageHandoffBytes` of the rank's layout), and a
//! write-back (`pd_writeback` with `pd_writeback_dram`: it lands in the rank's
//! DRAM tier) is received there. An HBM landing is not wired: it would need a
//! pipeline head's pending cap per rank.

use std::path::PathBuf;
use std::sync::Arc;

use crate::arch::contract::SpeculativeUnifiedModel;
use crate::common::{PoolId, SharedRequests, WorkerId};
use crate::worker::admission::{PdHandoff, PdPrefillIngress};
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::StageHandoffBytes;
use crate::worker::types::WorkerConfig;

use super::build_chunked_prefill_worker::with_prefill_gates;
use super::build_speculative_worker::speculative_parts;
use super::iter_batch_worker::{IterBatchWorker, PdSpeculativePrefillWorker};

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pd_speculative_prefill_worker<M: SpeculativeUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
) -> PdSpeculativePrefillWorker<M> {
    let release = config
        .pd_handoff
        .expect("a PD prefill worker hands its requests off (pd_handoff)");
    assert!(
        model.kv_budget_reserved_bytes() == 0 && model.phase_switch_kv().is_none(),
        "a PD prefill worker prefills each prompt on its rank; a phase-switched arch \
         prefills under TP"
    );
    assert!(
        config.back_batching.is_none(),
        "a PD prefill worker hands requests off at their prompt's end; back batching \
         defers it"
    );
    assert!(
        !config.pd_writeback_pool && config.shared_dram_pool.is_none(),
        "a PD prefill worker's write-back lands on its own rank, not a shared pool"
    );
    assert!(
        !config.pd_writeback_dram || config.pd_writeback,
        "a DRAM-landing write-back is a sticky write-back"
    );
    // A write-back landing in HBM waits on HBM's loading area and needs the
    // pending cap a pipeline head keeps (`admission/pd_handoff.rs`); one
    // landing in DRAM waits on nothing here.
    assert!(
        config.pd_max_pending_kv_fraction.is_none()
            && (!config.pd_writeback || config.pd_writeback_dram),
        "a PD prefill worker's write-back lands in its rank's DRAM tier \
         (writeback_landing: dram); it keeps no pending cap"
    );
    let default_max_running = config.max_batch_tokens.map(|max_batch_tokens| {
        max_batch_tokens
            / (config.speculative_draft_tokens + 1 + model.drafting_slots_per_request())
    });
    let num_partitions = model.num_attn_dp_groups().max(1) as usize;
    let rank_layout = model.kv_cache_layout();
    let delayer_log_dir = cost_log_dir.clone();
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
    );
    let send_group_ids = (0..parts.kv_store.num_partitions() as u16)
        .map(|rank| {
            cluster.borrow_mut().register_comm_group(
                parts.allocation_base + rank * parts.num_attn_shards,
                parts.num_attn_shards,
                pool_tag,
                id.0,
            )
        })
        .collect();
    let handoff = PdHandoff::new(release, StageHandoffBytes::of_stages([&rank_layout]));
    let handoff = match config.pd_writeback {
        true => handoff.with_dram_writeback(cluster),
        false => handoff,
    };
    let admission = with_prefill_gates(
        parts.admission,
        &config,
        default_max_running,
        num_partitions,
        (delayer_log_dir.as_deref(), pool_tag, id),
    )
    .with_ingress(PdPrefillIngress::new(handoff, send_group_ids));
    IterBatchWorker::from_components(parts.context, parts.kv_store, admission, parts.execution)
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use super::*;
    use crate::arch::glm53_flash_vllm_nvfp4_dflash2::Glm53FlashDflash2Model;
    use crate::common::{PdStage, RequestId, SessionInput, Time};
    use crate::test_helpers::{shared_with, test_cluster, FakeSpeculativeModel};
    use crate::worker::config::{DpPlacement, PdRelease};
    use crate::worker::gpu_cluster::KvSource;
    use crate::worker::iter_worker::IterWorker;
    use crate::worker::kv::{TierSpec, TierWrites, DRAM_TIER};
    use crate::worker::types::{DecodeWriteback, PdPrefillEvent, PdPrefillMsg};

    const DRAFT_TOKENS: u32 = 3;

    #[test]
    fn the_recipe_speaks_the_pd_prefill_protocol() {
        // Compile-time proof: `PdFlow`'s prefill bound accepts the tuple, for
        // the fake and for the GLM-5.3-Flash DFlash2 arch it deploys.
        fn assert_pd_prefill<W: IterWorker<Msg = PdPrefillMsg, Event = PdPrefillEvent>>() {}
        assert_pd_prefill::<PdSpeculativePrefillWorker<FakeSpeculativeModel>>();
        assert_pd_prefill::<PdSpeculativePrefillWorker<Glm53FlashDflash2Model>>();
    }

    /// Two attention DP ranks of one GPU each, `attn_kv_bytes` per GPU (one
    /// byte per token), round-robin placement.
    fn config(attn_kv_bytes: u64) -> WorkerConfig {
        WorkerConfig {
            attn_kv_bytes,
            max_batch_tokens: Some(256),
            speculative_draft_tokens: DRAFT_TOKENS,
            speculative_acceptance_seed: Some(3),
            dp_placement: DpPlacement::RoundRobin,
            pd_handoff: Some(PdRelease::Retain),
            ..WorkerConfig::default()
        }
    }

    fn build(
        requests: SharedRequests,
        config: WorkerConfig,
        cluster: &SharedGpuCluster,
    ) -> PdSpeculativePrefillWorker<FakeSpeculativeModel> {
        build_pd_speculative_prefill_worker(
            WorkerId(0),
            "prefill",
            Arc::new(FakeSpeculativeModel {
                ms: 1.0,
                dp_groups: 2,
                draft_tokens: DRAFT_TOKENS,
            }),
            requests,
            config,
            None,
            PoolId(0),
            "test-gpu",
            Rc::clone(cluster),
        )
    }

    /// Tick every 0.5 ms in `[from, to)`, logging each event with its time.
    fn run(
        worker: &mut PdSpeculativePrefillWorker<FakeSpeculativeModel>,
        from: f64,
        to: f64,
        log: &mut Vec<(Time, PdPrefillEvent)>,
    ) {
        let mut events = Vec::new();
        let mut at = from;
        while at < to {
            let now = Time::from_ms(at);
            worker.tick(now, &mut events);
            log.extend(events.drain(..).map(|event| (now, event)));
            at += 0.5;
        }
    }

    fn handed_off_at(log: &[(Time, PdPrefillEvent)], req: u32) -> (Time, KvSource) {
        log.iter()
            .find_map(|(at, event)| match event {
                PdPrefillEvent::PrefillDone { req: r, source, .. } if *r == RequestId(req) => {
                    Some((*at, source.clone()))
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("request {req} was never handed off"))
    }

    fn slice(gid: u16, bytes: u64) -> KvSource {
        KvSource::Slices(Rc::from([(gid, bytes)]))
    }

    #[test]
    fn a_finished_prompt_is_held_on_its_rank_until_the_pull_releases_it() {
        // 24 B per rank holds one 16-token prompt and its first token (the
        // decode side reserves the rest): request 2, on rank 0 behind 0,
        // prefills only once the pull of 0 released rank 0. Request 1 on rank
        // 1 does not wait.
        let cluster = test_cluster();
        let store = shared_with(&[(0, 16, 9), (1, 16, 9), (2, 16, 9)]);
        let mut worker = build(Rc::clone(&store), config(24), &cluster);
        let groups: Vec<_> = cluster
            .borrow()
            .comm_groups()
            .filter(|&(.., tag, owner)| tag == "prefill" && owner == 0)
            .map(|(gid, base, count, ..)| (gid, base, count))
            .collect();
        assert_eq!(
            groups,
            vec![(0, 0, 1), (1, 1, 1)],
            "one send group per rank"
        );
        for req in 0..3 {
            worker.enqueue(PdPrefillMsg::Request(RequestId(req)));
        }
        let mut log = Vec::new();
        run(&mut worker, 0.0, 20.0, &mut log);
        let (zero_at, zero_source) = handed_off_at(&log, 0);
        let (_, one_source) = handed_off_at(&log, 1);
        // Each rank sends its own slice: the whole 16-token context.
        assert_eq!(zero_source, slice(0, 16));
        assert_eq!(one_source, slice(1, 16));
        assert!(
            !log.iter().any(|(_, event)| matches!(
                event,
                PdPrefillEvent::PrefillDone { req, .. } if *req == RequestId(2)
            )),
            "request 2 waits for rank 0's held context"
        );
        {
            let store = store.borrow();
            let record = &store[RequestId(0)];
            // The prefill emitted the first token and decoded nothing.
            assert_eq!(record.progress.output_tokens_emitted, 1);
            assert!(!record.lifecycle.completed);
            assert!(record
                .lifecycle
                .stage_log
                .iter()
                .any(|stage| stage.code == PdStage::PrefillDoneAwaitPull as u16
                    && stage.time == zero_at));
        }
        // No decode iterations: with both ranks held the worker is idle.
        assert_eq!(worker.status().active_requests, 0);

        worker.enqueue(PdPrefillMsg::ReleaseKv {
            req: RequestId(0),
            at: Time::from_ms(20.0),
        });
        run(&mut worker, 20.0, 40.0, &mut log);
        let (two_at, two_source) = handed_off_at(&log, 2);
        assert!(two_at > Time::from_ms(20.0));
        assert_eq!(two_source, slice(0, 16), "request 2 ran on rank 0");
    }

    #[test]
    fn a_one_token_request_completes_at_its_prefill() {
        let cluster = test_cluster();
        let store = shared_with(&[(0, 16, 1)]);
        let mut worker = build(Rc::clone(&store), config(1_000), &cluster);
        worker.enqueue(PdPrefillMsg::Request(RequestId(0)));
        let mut log = Vec::new();
        run(&mut worker, 0.0, 10.0, &mut log);
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0].1,
            PdPrefillEvent::RequestComplete { req, .. } if req == RequestId(0)
        ));
        assert!(store.borrow()[RequestId(0)].lifecycle.completed);
    }

    #[test]
    fn a_write_back_lands_in_the_dram_of_the_rank_that_prefilled_the_round() {
        // Session 7's round 0 goes to rank 1 (a standalone request takes rank
        // 0 first). The decode writes back the prompt and 8 of its 9 outputs;
        // the round lands in rank 1's DRAM, and round 1, which stays on rank 1,
        // reads all 40 tokens and computes only the last output and its input.
        let cluster = test_cluster();
        let store = shared_with(&[(0, 32, 9), (1, 32, 9), (2, 8, 9)]);
        {
            let mut requests = store.borrow_mut();
            for (req, declared) in [(1, 0), (2, 41)] {
                requests[RequestId(req)].request.definition.session = SessionInput::Session {
                    session_id: 7,
                    session_start_time: Time::ZERO,
                    declared_prefix_tokens: declared,
                    prefix_source: None,
                };
            }
        }
        let mut worker = build(
            Rc::clone(&store),
            WorkerConfig {
                pd_writeback: true,
                pd_writeback_dram: true,
                prefix_tiers: vec![TierSpec {
                    name: DRAM_TIER,
                    capacity_gb: 1e-6,
                    read_gb_per_s: 1.0,
                    writes: TierWrites::EvictionsExclusive,
                }],
                ..config(1_000)
            },
            &cluster,
        );
        // The prefill's ranks send on groups 0 and 1; a decode rank's group.
        let decode_group = cluster
            .borrow_mut()
            .register_comm_group(100, 1, "decode", 0);
        worker.enqueue(PdPrefillMsg::Request(RequestId(0)));
        worker.enqueue(PdPrefillMsg::Request(RequestId(1)));
        let mut log = Vec::new();
        run(&mut worker, 0.0, 10.0, &mut log);
        assert_eq!(handed_off_at(&log, 1).1, slice(1, 32), "round 0 on rank 1");
        for req in [0, 1] {
            worker.enqueue(PdPrefillMsg::ReleaseKv {
                req: RequestId(req),
                at: Time::from_ms(10.0),
            });
        }
        worker.enqueue(PdPrefillMsg::Writeback(DecodeWriteback {
            req: RequestId(1),
            kv_tokens: 32 + 8,
            source_gid: decode_group,
            stage_groups: Rc::from([]),
            decode_worker: WorkerId(3),
            at: Time::from_ms(12.0),
        }));
        run(&mut worker, 10.0, 200.0, &mut log);
        let landed = log
            .iter()
            .find_map(|(_, event)| match event {
                PdPrefillEvent::WritebackLanded {
                    req,
                    decode_worker,
                    at,
                    ..
                } if *req == RequestId(1) => Some((*decode_worker, *at)),
                _ => None,
            })
            .expect("the write-back landed");
        assert_eq!(
            landed.0,
            WorkerId(3),
            "acknowledged to the decode holding it"
        );
        // 40 B over the 1 GB/s test link: it lands after it started.
        assert!(landed.1 > Time::from_ms(12.0));

        worker.enqueue(PdPrefillMsg::Request(RequestId(2)));
        run(&mut worker, 200.0, 400.0, &mut log);
        assert_eq!(
            handed_off_at(&log, 2).1,
            slice(1, 49),
            "round 1 stayed on rank 1"
        );
        let store = store.borrow();
        assert_eq!(
            store[RequestId(2)].telemetry.prefix_cache_hit_tokens,
            Some(40),
            "round 1 read the written-back prompt and outputs"
        );
        assert_eq!(store[RequestId(2)].progress.prefill_tokens_processed, 1 + 8);
    }
}
