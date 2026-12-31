//! `pd` deployment — prefill/decode disaggregation. A pool of prefill
//! pipelines hands each request off at its first token (`PrefillDone`) to a
//! pool of decode workers, which pull its KV over the shared `GpuCluster` and
//! decode it to completion ([`PdFlow`]).
//!
//! The prefill pool runs `pipeline_chunked_prefill`: the stages of a
//! pipeline-parallel arch, or any other arch whole, as a pipeline of one stage.
//! The decode pool runs `speculative` on a speculating arch (GLM-5.3-Flash's
//! `glm53_flash_*_dflash2`) or `chunked_prefill` on one that does not
//! speculate. Both pools serve one model, on one GPU type. Every transfer is
//! priced by NVLink domain (`network`,
//! [`NetworkSpec`](crate::deployment::config::NetworkSpec)): stage activations
//! and KV pulls inside a domain on NVLink, across domains on the inter fabric.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, ensure, Context};

use crate::arch_selector::config::IterArchSel;
use crate::arch_selector::programs;
use common::SharedRequests;
use contract::kv_layout::KvCacheLayout;
use contract::{IterwiseUnifiedModel, SpeculativeUnifiedModel};
use crate::deployment::config::PdConfig;
use crate::orchestrator::common::WorkerBuildFn;
use crate::orchestrator::config::{GroupSpec, PoolSpec};
use crate::orchestrator::{
    DpPlacementPolicy, Flow, PdFlow, PlacementPolicy, PpPlacement, PpStagePoolConfig,
    SimpleDpPoolConfig, UnifiedWorkerFactory, PD_DECODE_POOL, PD_PREFILL_POOL,
};
use kernel::PerfApiBridge;
use crate::worker::config::{PdDecodeSelect, PdEarlyHandoff, WritebackTarget};
use crate::worker::kv::{check_handoff_layouts, DRAM_TIER};
use crate::worker::{
    build_pd_decode_worker, build_pd_speculative_decode_worker, build_pipeline_head_worker,
    build_pipeline_stage_worker, IterWorker, IterWorkerSel, PdDecodeEvent, PdDecodeMsg,
    WorkerConfig,
};

use super::pp::BuiltPipeline;
use super::Deployment;

pub struct PdDeployment;

/// Both pools' models share this dotted-leaf prefix (e.g. `pd.embedding`).
const MODEL_NAME: &str = "pd";

impl Deployment for PdDeployment {
    const NAME: &'static str = "pd";
    type Config = PdConfig;

    fn build(
        cfg: &PdConfig,
        bridge: &PerfApiBridge,
        store: SharedRequests,
    ) -> anyhow::Result<Box<dyn Flow>> {
        let pg = single_group(&cfg.pools.prefill, "prefill")?;
        let dg = single_group(&cfg.pools.decode, "decode")?;

        build_pd(cfg, pg, dg, bridge, store)
    }
}

/// Pool tag on a prefill pipeline's stages; the decode pool's is `decode`.
const PREFILL_POOL_TAG: &str = "prefill";
const DECODE_POOL_TAG: &str = "decode";

/// A pd deployment whose prefill pool is `replicas` pipelines of
/// `pipeline_chunked_prefill` stages ([`super::pp::build_pipeline`]). A pairing
/// is accepted when both archs share a `model_config` and the decode's receiver
/// layout takes the stages' cache (same per-token bytes, every sent state kept).
///
/// The head holds a handed-off context until the decode side's pull lands
/// (`pd_release`: retain it as the session's prefix, or drop it). The pull
/// gathers each stage's slice of the context into the decode rank, sized by
/// the stages' layouts; [`check_handoff_layouts`] refuses a pairing whose two
/// sides do not cache the same per-token bytes. One `ClusterNetwork` from
/// `network` (default: packed placement, infiniband between domains) prices
/// both the stage activations and the pulls. With `writeback_target:
/// sticky-prefill` the decode sends each finished session round's whole
/// context back into the DRAM tier of the pipeline that prefilled it (a
/// scatter from the decode rank to the stages on the same network).
fn build_pd(
    cfg: &PdConfig,
    pg: &GroupSpec<IterArchSel, IterWorkerSel>,
    dg: &GroupSpec<IterArchSel, IterWorkerSel>,
    bridge: &PerfApiBridge,
    store: SharedRequests,
) -> anyhow::Result<Box<dyn Flow>> {
    ensure!(
        pg.arch.model().model_config == dg.arch.model().model_config,
        "pd: prefill and decode pools must share a model_config \
         (prefill={:?}, decode={:?})",
        pg.arch.model().model_config,
        dg.arch.model().model_config,
    );
    // One network prices the stages' NVLink hops and the pulls; its profiled
    // curves are one GPU type's.
    ensure!(
        pg.gpu == dg.gpu,
        "pd: the prefill and decode pools share one GPU type \
         (prefill={}, decode={})",
        pg.gpu,
        dg.gpu
    );
    let IterWorkerSel::PipelineChunkedPrefill {
        pd_release,
        writeback_target,
        writeback_payload,
        ..
    } = &pg.worker
    else {
        bail!(
            "pd: the prefill pool requires worker `pipeline_chunked_prefill`, got {:?}",
            pg.worker
        );
    };
    let writeback = writeback_target.unwrap_or_default() == WritebackTarget::StickyPrefill;
    // Balanced retention prices its pull on the prefill GPU's copy engine.
    let mut prefill_wc = super::pp::worker_config(
        &cfg.io,
        &pg.worker,
        pg.arch.max_model_len().ok(),
        &pg.gpu,
        bridge,
    )?;
    ensure!(
        !prefill_wc.external_decode,
        "pd: a prefill pipeline hands its requests to the decode pool; external_decode \
         models a decode outside the simulation"
    );
    ensure!(
        prefill_wc.back_batching.is_none(),
        "pd: a prefill pipeline hands each request off at its prompt's exit, which \
         back batching defers"
    );
    prefill_wc.pd_handoff = Some(pd_release.unwrap_or_default());
    prefill_wc.pd_writeback = writeback;
    prefill_wc.pd_writeback_payload = writeback_payload.unwrap_or_default();
    ensure!(
        writeback || writeback_payload.is_none(),
        "pd: writeback_payload shapes a write-back; set writeback_target: sticky-prefill"
    );
    if writeback {
        ensure!(
            prefill_wc
                .prefix_tiers
                .first()
                .is_some_and(|tier| tier.name == DRAM_TIER),
            "pd: writeback_target: sticky-prefill lands each round in the prefill \
             pipeline's DRAM tier; set dram_tier_gb"
        );
    }
    let Some(options) = dg.worker.pd_decode() else {
        bail!(
            "pd: the decode pool requires worker `speculative` or `chunked_prefill`, got {:?}",
            dg.worker
        );
    };
    super::unified::ensure_prompts_run_beside_decodes("pd decode", &dg.arch)?;
    super::unified::ensure_batch_policy("pd decode", &dg.arch, &dg.worker)?;
    let mut decode_wc = super::unified::colocated_worker_config(
        "pd decode",
        &dg.worker,
        dg.arch.max_model_len().ok(),
        &cfg.io,
    )?;
    validate_decode(&decode_wc)?;
    decode_wc.pd_writeback = writeback;
    ensure!(
        options.pd_early_handoff.is_some() || options.pd_decode_select.is_none(),
        "pd: pd_decode_select chooses the decode worker of an early hand-off; set \
         pd_early_handoff"
    );
    ensure!(
        options.pd_decode_rank_cap.is_none_or(|cap| cap > 0),
        "pd: pd_decode_rank_cap must be positive"
    );
    let early = options
        .pd_early_handoff
        .map(|trigger| (trigger, options.pd_decode_select.unwrap_or_default()));
    prefill_wc.pd_early_handoff = early.is_some();
    decode_wc.pd_handoff_queue = options.pd_handoff_queue.unwrap_or_default();
    decode_wc.pd_decode_rank_cap = options.pd_decode_rank_cap;
    // Checked again now that the PD options are set.
    super::pp::validate_late_binding("pd", &prefill_wc)?;
    let pipeline = {
        let _scope =
            bridge.with_backend_overrides(PREFILL_POOL_TAG, cfg.backends.get(PREFILL_POOL_TAG));
        // The stages' host-tier bytes follow the prefill config's tier options.
        super::pp::build_pipeline(&pg.arch, &pg.gpu, MODEL_NAME, bridge, &prefill_wc)?
    };
    if let Some((PdEarlyHandoff::AfterStage(stage), _)) = early {
        let depth = pipeline.layout.depth;
        ensure!(
            stage < depth.saturating_sub(1),
            "pd: pd_early_handoff after-stage:{stage} must name a stage before the \
             pipeline's last (depth {depth})"
        );
    }
    let pools = Pools {
        cfg,
        pg,
        dg,
        bridge,
        store,
        pipeline,
        prefill_wc,
        decode_wc,
        early,
    };
    // The decode model builds under its own pool's backend overrides.
    let overrides =
        || bridge.with_backend_overrides(DECODE_POOL_TAG, cfg.backends.get(DECODE_POOL_TAG));
    if let IterWorkerSel::Speculative { draft_tokens, .. } = &dg.worker {
        let compiled = dg.arch.draft_tokens().ok_or_else(|| {
            anyhow::anyhow!(
                "pd: worker `speculative` needs a speculative decode arch; {:?} has no \
                 speculative model (use `chunked_prefill`)",
                dg.arch
            )
        })?;
        ensure!(
            *draft_tokens == compiled,
            "pd: decode worker draft_tokens={draft_tokens} must match the arch's \
             draft_tokens={compiled}"
        );
        let model = {
            let _scope = overrides();
            Arc::new(programs::speculative(
                &dg.arch, &dg.gpu, MODEL_NAME, bridge,
            )?)
        };
        let (receiver, gpus) = (model.handoff_receiver_layout(), model.gpus_per_replica());
        pools.assemble(model, &receiver, gpus, build_pd_speculative_decode_worker)
    } else {
        ensure!(
            !dg.arch.is_pipeline(),
            "pd: the decode pool runs no pipeline arch, got {:?}",
            dg.arch
        );
        let model = {
            let _scope = overrides();
            Arc::new(programs::iterwise(&dg.arch, &dg.gpu, MODEL_NAME, bridge)?)
        };
        let (receiver, gpus) = (model.kv_cache_layout(), model.gpus_per_replica());
        pools.assemble(model, &receiver, gpus, build_pd_decode_worker)
    }
}

/// A checked pd deployment, short of the decode worker its arch runs.
struct Pools<'a> {
    cfg: &'a PdConfig,
    pg: &'a GroupSpec<IterArchSel, IterWorkerSel>,
    dg: &'a GroupSpec<IterArchSel, IterWorkerSel>,
    bridge: &'a PerfApiBridge,
    store: SharedRequests,
    pipeline: BuiltPipeline,
    prefill_wc: WorkerConfig,
    decode_wc: WorkerConfig,
    early: Option<(PdEarlyHandoff, PdDecodeSelect)>,
}

impl Pools<'_> {
    /// Put the pools on one network. `receiver` is the cache a decode rank
    /// takes a context into; `build_decode` stamps the decode workers.
    fn assemble<M: 'static, WD>(
        self,
        decode_model: Arc<M>,
        receiver: &KvCacheLayout,
        decode_gpus: u16,
        build_decode: WorkerBuildFn<M, WD>,
    ) -> anyhow::Result<Box<dyn Flow>>
    where
        WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent> + 'static,
    {
        let Self {
            cfg,
            pg,
            dg,
            bridge,
            store,
            pipeline,
            prefill_wc,
            decode_wc,
            early,
        } = self;
        let BuiltPipeline {
            stages,
            layout,
            stage_layouts,
            kv_cache_layout,
            kv_shares,
            back_probe,
        } = pipeline;
        // What crosses the wire is the stages' own cache; the decode must keep
        // the same per-token bytes and every state sent.
        let check = check_handoff_layouts(&stage_layouts, receiver)
            .context("pd: the prefill's KV does not fit the decode layout")?;
        tracing::info!(
            "pd hand-off: {} B per context token on both sides; {} B of per-request state \
             sent per request, {} B kept by the decode (decode-only parts: {:?})",
            check.per_token_bytes,
            check.sent_state_bytes,
            check.received_state_bytes,
            check.receiver_only_parts
        );
        let gpus = deployment_gpus(
            (pg.replicas, layout.depth, stages[0].gpus_per_replica()),
            (dg.replicas, decode_gpus),
        );
        let network = cfg.network.clone().unwrap_or_default().cluster_network(
            "pd_kv_transfer",
            &dg.gpu,
            gpus,
            bridge,
        )?;
        let prefill_cfg = PpStagePoolConfig {
            replicas: pg.replicas,
            depth: layout.depth,
            placement: match cfg.pools.prefill.placement {
                PlacementPolicy::LeastQueued => PpPlacement::LeastQueued,
                PlacementPolicy::RoundRobin => PpPlacement::RoundRobin,
                PlacementPolicy::LeastWorkAhead => PpPlacement::LeastWorkAhead,
            },
        };
        let decode_cfg = pool_cfg(PD_DECODE_POOL, dg.replicas, cfg.pools.decode.placement)?;
        let log_dir: Option<PathBuf> = Some(cfg.io.log_dir.clone());
        let decode_factory: UnifiedWorkerFactory<M, WD> = UnifiedWorkerFactory::new(
            decode_model,
            std::rc::Rc::clone(&store),
            decode_wc,
            log_dir.clone(),
            dg.gpu.clone(),
            DECODE_POOL_TAG,
            build_decode,
        );
        let mut flow = PdFlow::new(
            std::rc::Rc::clone(&store),
            &prefill_cfg,
            |id, cluster| {
                build_pipeline_head_worker(
                    id,
                    PREFILL_POOL_TAG,
                    Arc::clone(&stages[0]),
                    layout,
                    &kv_cache_layout,
                    &kv_shares,
                    std::rc::Rc::clone(&store),
                    prefill_wc.clone(),
                    log_dir.clone(),
                    PD_PREFILL_POOL,
                    &pg.gpu,
                    std::rc::Rc::clone(cluster),
                    back_probe.clone(),
                )
            },
            |id, stage, cluster| {
                build_pipeline_stage_worker(
                    id,
                    PREFILL_POOL_TAG,
                    Arc::clone(&stages[usize::from(stage)]),
                    std::rc::Rc::clone(&store),
                    prefill_wc.clone(),
                    log_dir.clone(),
                    PD_PREFILL_POOL,
                    &pg.gpu,
                    std::rc::Rc::clone(cluster),
                )
            },
            &decode_cfg,
            &decode_factory,
            network,
        );
        if let Some((trigger, select)) = early {
            flow = flow.with_early_handoff(trigger, select);
        }
        // Stage activations and KV pulls both go to `raw/gpu_cluster.parquet`.
        if let Some(dir) = log_dir.as_deref() {
            flow.cluster().borrow_mut().attach_logger(dir);
        }
        Ok(Box::new(flow))
    }
}

// ── per-pool helpers ───────────────────────────────────────────────────────────

fn single_group<'a>(
    pool: &'a PoolSpec<IterArchSel, IterWorkerSel>,
    role: &str,
) -> anyhow::Result<&'a GroupSpec<IterArchSel, IterWorkerSel>> {
    ensure!(
        pool.groups.len() == 1,
        "pd: {role} pool supports a single homogeneous group (got {})",
        pool.groups.len()
    );
    Ok(&pool.groups[0])
}

/// Colocated options a decode pool cannot take.
fn validate_decode(config: &WorkerConfig) -> anyhow::Result<()> {
    ensure!(
        !config.external_decode,
        "pd: the decode pool is the decode; external_decode models one outside the simulation"
    );
    ensure!(
        config.dsa_cp.is_none(),
        "pd: dsa_cp places prefill chunks; set it on a pool that prefills"
    );
    Ok(())
}

/// The GPUs of the deployment: `(replicas, stages, GPUs per stage)` of
/// prefill, which come first, stage by stage, then `(replicas, GPUs per
/// replica)` of decode.
fn deployment_gpus(prefill: (u16, u16, u16), decode: (u16, u16)) -> usize {
    let (pipelines, depth, stage_gpus) = prefill;
    let (decodes, decode_gpus) = decode;
    usize::from(pipelines) * usize::from(depth) * usize::from(stage_gpus)
        + usize::from(decodes) * usize::from(decode_gpus)
}

fn pool_cfg(
    pool: common::PoolId,
    replicas: u16,
    placement: PlacementPolicy,
) -> anyhow::Result<SimpleDpPoolConfig> {
    Ok(SimpleDpPoolConfig {
        pool,
        num_workers: replicas,
        placement: placement_into(placement)?,
        // PD pools place by message (`admit_msg`), never by session.
        sticky_sessions: false,
    })
}

fn placement_into(p: PlacementPolicy) -> anyhow::Result<DpPlacementPolicy> {
    Ok(match p {
        PlacementPolicy::LeastQueued => DpPlacementPolicy::LeastQueued,
        PlacementPolicy::RoundRobin => DpPlacementPolicy::RoundRobin,
        PlacementPolicy::LeastWorkAhead => {
            bail!("pd: placement least-work-ahead is implemented only for the pp deployment")
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches a decode pool that takes an option only a prefilling worker
    /// has, which would stop the run while its workers are built.
    #[test]
    fn a_decode_pool_refuses_prefill_options() {
        let refusal = |config: WorkerConfig| {
            validate_decode(&config)
                .err()
                .map(|error| error.to_string())
        };
        assert_eq!(refusal(WorkerConfig::default()), None);
        let external = refusal(WorkerConfig {
            external_decode: true,
            ..WorkerConfig::default()
        });
        assert!(external.unwrap().contains("external_decode"));
        let context_parallel = refusal(WorkerConfig {
            dsa_cp: Some(crate::worker::admission::DsaCpConfig {
                threshold_append: 512,
                small_max_iterations: 0,
                copy_reserve_ppm: 0,
                scope: contract::DsaCpScope::Dsa,
            }),
            ..WorkerConfig::default()
        });
        assert!(context_parallel.unwrap().contains("dsa_cp"));
    }

    /// SGLang runs a step of prefills or of decodes, so its decode pool must not mix them either: the whole deployment is built up to
    /// the decode pool, which refuses the policy and accepts the other one.
    #[test]
    fn a_decode_pool_that_never_mixes_refuses_the_mix_policy() {
        let build = |batch_policy: &str| {
            let cfg: PdConfig = serde_yaml::from_str(&format!(
                "workload: {{ trace_files: [t.csv], input_file_format: text-generation-independent, arrival_mode: trace_timed, \
                 duration_ms: 1000.0, run_to_end: true, request_rate: 1.0, input_file_tags: [speculative] }}
io: {{ log_dir: logs, log_level: info, log_output_token_times: false }}
pools:
  prefill:
    placement: least-queued
    groups:
      - gpu: NVIDIA RTX PRO 6000 Blackwell Server Edition
        replicas: 1
        arch: {{ type: deepseek_v41_vllm_pp, model_config: m.json, fp8: true, routing: uniform, pp_size: 4, cudagraph_capture_sizes: [] }}
        worker: {{ type: pipeline_chunked_prefill, attn_gpu_memory_gb: 80, max_batch_tokens: 2048, max_num_seqs: 16 }}
  decode:
    placement: least-queued
    groups:
      - gpu: NVIDIA RTX PRO 6000 Blackwell Server Edition
        replicas: 1
        arch: {{ type: deepseek_v41_sglang_dspark, model_config: m.json, fp8: true, routing: corpus, draft_routing: popularity, \
                 draft_tokens: 3, engram_placement: host_shared, fabric: pcie }}
        worker: {{ type: speculative, attn_gpu_memory_gb: 80, draft_tokens: 3, max_batch_tokens: 2048, max_num_seqs: 16, \
                   batch_policy: {batch_policy} }}
"
            ))
            .expect("the config parses");
            let flow = PdDeployment::build(&cfg, &PerfApiBridge::structure_only(), SharedRequests::default());
            flow.err().expect("m.json does not exist").to_string()
        };
        assert!(build("mix").contains("pd decode: this arch's engine never mixes"), "{}", build("mix"));
        assert!(build("separate-prefill-priority").contains("loading exact DeepSeek-V4.1-Flash model config"), "{}", build("separate-prefill-priority"));
    }

    /// The Trainium2 engine runs one whole prompt alone, which no worker schedules. An arch without a pipeline form passes as one stage, so
    /// neither a pipeline nor a pool of this deployment may take it.
    #[test]
    fn an_arch_that_runs_prompts_alone_is_refused_in_pp_and_in_both_pools() {
        const NEURON: &str = "{ type: llama3_vllm_neuron_tp, model_config: m.json, fp8: false, tp_size: 4, block_size: 32, \
                              prefill_token_buckets: [512], decode_request_buckets: [1, 8], kv_blocks: 6782 }";
        const OTHER: &str = "{ type: llama3_dense, model_config: m.json, fp8: false }";
        const RUN: &str = "workload: { trace_files: [t.csv], input_file_format: text-generation-independent, arrival_mode: trace_timed, \
                           duration_ms: 1000.0, run_to_end: true, request_rate: 1.0 }
io: { log_dir: logs, log_level: info, log_output_token_times: false }
pools:";
        const PIPELINE: &str = "{ type: pipeline_chunked_prefill, attn_gpu_memory_gb: 80, max_batch_tokens: 2048, max_num_seqs: 16 }";
        const CHUNKED: &str = "{ type: chunked_prefill, attn_gpu_memory_gb: 80, batch_policy: mix, max_batch_tokens: 2048, max_num_seqs: 16 }";
        let pool = |name: &str, arch: &str, worker: &str| {
            format!("\n  {name}: {{ placement: least-queued, groups: [{{ gpu: AWS Trainium2 LNC2, replicas: 1, arch: {arch}, worker: {worker} }}] }}")
        };
        let bridge = PerfApiBridge::structure_only();
        let pp = |arch: &str| {
            let cfg = serde_yaml::from_str(&format!("{RUN}{}", pool("stage", arch, PIPELINE))).expect("the config parses");
            crate::deployment::pp::PpDeployment::build(&cfg, &bridge, SharedRequests::default()).err().expect("m.json does not exist").to_string()
        };
        let pd = |prefill: &str, decode: &str| {
            let cfg = serde_yaml::from_str(&format!("{RUN}{}{}", pool("prefill", prefill, PIPELINE), pool("decode", decode, CHUNKED))).expect("the config parses");
            PdDeployment::build(&cfg, &bridge, SharedRequests::default()).err().expect("m.json does not exist").to_string()
        };
        for (error, refused) in [(pp(NEURON), true), (pp(OTHER), false), (pd(NEURON, OTHER), true), (pd(OTHER, NEURON), true), (pd(OTHER, OTHER), false)] {
            assert_eq!(error.contains("one prompt alone"), refused, "{error}");
        }
    }

    /// Catches a stage of several GPUs (attention DP or TP) counted as one,
    /// which refuses the deployment's own `nvl_domains` list.
    #[test]
    fn every_gpu_of_a_prefill_stage_counts() {
        // One PP2 x DP4 pipeline and an 8-GPU decode.
        assert_eq!(deployment_gpus((1, 2, 4), (1, 8)), 16);
        // Two of them, and two 64-GPU decodes.
        assert_eq!(deployment_gpus((2, 2, 4), (2, 64)), 144);
        // One-GPU stages: a PP4 pipeline and an EP4 decode.
        assert_eq!(deployment_gpus((1, 4, 1), (1, 4)), 8);
    }
}
