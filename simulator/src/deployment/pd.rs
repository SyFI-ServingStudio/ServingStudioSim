//! `pd` deployment — prefill/decode disaggregation. Two pools: a prefill pool of
//! `PdPrefillWorker`s and a decode pool of `PdDecodeWorker`s, wired into a
//! [`PdFlow`]. A prefill worker prefills then hands off (`PrefillDone`); the flow
//! resolves physical GPU endpoints, builds a `TransferPlan`, and the decode pool
//! pulls the KV across the shared `GpuCluster` before decoding to completion.
//!
//! The KV transfer cost comes from the `p2p_inter` L1 kernel (per-link bandwidth
//! profiled vs message size); `build_transfer_cost` wires it. Wired pairings are
//! `llama3_dense_tp` → `llama3_dense_tp` and `llama3_dense_tp` →
//! `llama3_dp_attn_tp_ffn`; other pairings bail until a concrete experiment
//! needs them.
//!
//! A prefill pool of `pipeline_chunked_prefill` workers is a pool of prefill
//! pipelines ([`build_pipeline_prefill`]): any pipeline-parallel arch handing
//! off to a speculative decode pool of the same model (`speculative` worker),
//! for example GLM-5.3-Flash's `glm53_flash_*_pp_kda_dsa_moe` stages and its
//! `glm53_flash_*_dflash2` decode, in a [`PpPdFlow`]. It prices every transfer by NVLink domain
//! (`network`, [`NetworkSpec`](crate::deployment::config::NetworkSpec)): stage activations and KV pulls inside a
//! domain on NVLink, across domains on the inter fabric.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context};

use crate::arch::build as arch_build;
use crate::arch::contract::{IterwiseUnifiedModel, SpeculativeUnifiedModel};
use crate::arch::IterArchSel;
use crate::common::{Fabric, SharedRequests};
use crate::deployment::config::PdConfig;
use crate::orchestrator::common::WorkerBuildFn;
use crate::orchestrator::config::{GroupSpec, PoolSpec};
use crate::orchestrator::{
    DpPlacementPolicy, Flow, PdFlow, PlacementPolicy, PpPdFlow, PpPlacement, PpStagePoolConfig,
    SimpleDpPoolConfig, UnifiedWorkerFactory, PD_DECODE_POOL, PD_PREFILL_POOL,
};
use crate::timing::kernels::{P2pInterKernel, P2pInterKernelConfig};
use crate::timing::PerfApiBridge;
use crate::worker::config::{PdDecodeSelect, PdEarlyHandoff, WritebackTarget};
use crate::worker::kv::{check_handoff_layouts, DRAM_TIER};
use crate::worker::workers::iter::build_pd_speculative_decode_worker;
use crate::worker::{
    build_pd_decode_worker, build_pd_prefill_worker, build_pipeline_head_worker,
    build_pipeline_stage_worker, resolve_prefix_cache_config, CostSource, IterWorker,
    IterWorkerSel, PdDecodeEvent, PdDecodeMsg, PdDecodeWorker, PdPrefillWorker,
    PdSpeculativeDecodeWorker, PrefixCacheMode, PrefixCachePolicy, WorkerConfig,
};

use super::pp::{BuiltPipeline, PipelineVisitor};
use super::unified::SpeculativeVisitor;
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

        if let IterWorkerSel::PipelineChunkedPrefill { .. } = &pg.worker {
            return build_pipeline_prefill(cfg, pg, dg, bridge, store);
        }
        ensure!(
            cfg.network.is_none(),
            "pd: `network` is wired for a pipeline prefill pool (pipeline_chunked_prefill) only"
        );
        ensure_pd_prefill(&pg.worker)?;
        ensure_pd_decode(&dg.worker)?;

        // Prefill and decode must point at the same model config path for the
        // handed-off KV to be meaningful. The arch match below decides which
        // parallel layouts are supported; it is the only cross-arch gate here.
        ensure!(
            pg.arch.model().model_config == dg.arch.model().model_config,
            "pd: prefill and decode pools must share a model_config \
             (prefill={:?}, decode={:?})",
            pg.arch.model().model_config,
            dg.arch.model().model_config,
        );

        let prefill_cfg = pool_cfg(PD_PREFILL_POOL, pg.replicas, cfg.pools.prefill.placement)?;
        let decode_cfg = pool_cfg(PD_DECODE_POOL, dg.replicas, cfg.pools.decode.placement)?;

        let prefill_wc = worker_config(
            &pg.worker,
            pg.arch.max_model_len().ok(),
            &cfg.io.log_dir,
            cfg.io.log_output_token_times,
            cfg.io.log_stage_transitions,
            cfg.io.kv_log_stride,
            cfg.io.cost_log_policy()?,
        )?;
        let decode_wc = worker_config(
            &dg.worker,
            dg.arch.max_model_len().ok(),
            &cfg.io.log_dir,
            cfg.io.log_output_token_times,
            cfg.io.log_stage_transitions,
            cfg.io.kv_log_stride,
            cfg.io.cost_log_policy()?,
        )?;
        let log_dir: Option<PathBuf> = Some(cfg.io.log_dir.clone());

        // The KV-transfer cost source: the profiled inter-node p2p curve, keyed
        // on the decode GPU (receiver). Built once here (the bridge lives at L7)
        // and handed to the flow's shared `GpuCluster`.
        let cost = build_transfer_cost(&dg.gpu, bridge)?;

        // Only the pairs actually exercised are wired (add a new arm when a new
        // pairing is needed). Each arm builds both pools' concrete models (own
        // dims/TP) then assembles the flow. Today: tp→tp and tp→dp_attn.
        match (&pg.arch, &dg.arch) {
            (
                IterArchSel::Llama3DenseTp { tp_size: ptp, .. },
                IterArchSel::Llama3DenseTp { tp_size: dtp, .. },
            ) => {
                let prefill_model = {
                    let _scope =
                        bridge.with_backend_overrides("prefill", cfg.backends.get("prefill"));
                    Arc::new(arch_build::dense_tp(
                        pg.arch.model(),
                        *ptp,
                        &pg.gpu,
                        MODEL_NAME,
                        bridge,
                    )?)
                };
                let decode_model = {
                    let _scope =
                        bridge.with_backend_overrides("decode", cfg.backends.get("decode"));
                    Arc::new(arch_build::dense_tp(
                        dg.arch.model(),
                        *dtp,
                        &dg.gpu,
                        MODEL_NAME,
                        bridge,
                    )?)
                };
                Ok(assemble_pd_flow(
                    prefill_model,
                    decode_model,
                    build_pd_decode_worker as WorkerBuildFn<_, PdDecodeWorker<_>>,
                    store,
                    prefill_wc,
                    decode_wc,
                    log_dir,
                    pg.gpu.clone(),
                    dg.gpu.clone(),
                    prefill_cfg,
                    decode_cfg,
                    cost,
                ))
            }
            // Cross-arch PD: TP prefill hands off to a DP-attention decode. Same
            // llama3 weights, only the parallel layout differs (the KV is logically
            // one tensor, re-sharded across the handoff), so it is a valid pair.
            (
                IterArchSel::Llama3DenseTp { tp_size: ptp, .. },
                IterArchSel::Llama3DpAttnTpFfn {
                    attn_tp_size,
                    ffn_tp_size,
                    ..
                },
            ) => {
                let prefill_model = {
                    let _scope =
                        bridge.with_backend_overrides("prefill", cfg.backends.get("prefill"));
                    Arc::new(arch_build::dense_tp(
                        pg.arch.model(),
                        *ptp,
                        &pg.gpu,
                        MODEL_NAME,
                        bridge,
                    )?)
                };
                let decode_model = {
                    let _scope =
                        bridge.with_backend_overrides("decode", cfg.backends.get("decode"));
                    Arc::new(arch_build::dp_attn_tp_ffn(
                        dg.arch.model(),
                        *attn_tp_size,
                        *ffn_tp_size,
                        &dg.gpu,
                        MODEL_NAME,
                        bridge,
                    )?)
                };
                Ok(assemble_pd_flow(
                    prefill_model,
                    decode_model,
                    build_pd_decode_worker as WorkerBuildFn<_, PdDecodeWorker<_>>,
                    store,
                    prefill_wc,
                    decode_wc,
                    log_dir,
                    pg.gpu.clone(),
                    dg.gpu.clone(),
                    prefill_cfg,
                    decode_cfg,
                    cost,
                ))
            }
            (
                IterArchSel::ErgoVllmMxfp4TpAttnEpMoe { .. },
                IterArchSel::ErgoVllmMxfp4TpAttnEpMoe { .. },
            ) => {
                let prefill_model = {
                    let _scope =
                        bridge.with_backend_overrides("prefill", cfg.backends.get("prefill"));
                    Arc::new(arch_build::ergo_vllm_mxfp4_tp_attn_ep_moe(
                        &pg.arch, &pg.gpu, MODEL_NAME, bridge,
                    )?)
                };
                let decode_model = {
                    let _scope =
                        bridge.with_backend_overrides("decode", cfg.backends.get("decode"));
                    Arc::new(arch_build::ergo_vllm_mxfp4_tp_attn_ep_moe(
                        &dg.arch, &dg.gpu, MODEL_NAME, bridge,
                    )?)
                };
                Ok(assemble_pd_flow(
                    prefill_model,
                    decode_model,
                    build_pd_decode_worker as WorkerBuildFn<_, PdDecodeWorker<_>>,
                    store,
                    prefill_wc,
                    decode_wc,
                    log_dir,
                    pg.gpu.clone(),
                    dg.gpu.clone(),
                    prefill_cfg,
                    decode_cfg,
                    cost,
                ))
            }
            (p, d) => bail!(
                "pd: unsupported prefill/decode arch pairing \
                 (got prefill={p:?}, decode={d:?}); wired pairs: \
                 dense_tp→dense_tp, dense_tp→dp_attn_tp_ffn, \
                 ergo_vllm_mxfp4_tp_attn_ep_moe→ergo_vllm_mxfp4_tp_attn_ep_moe"
            ),
        }
    }
}

// ── pipeline prefill ───────────────────────────────────────────────────────────

/// Pool tag on a prefill pipeline's stages; the decode pool's is `decode`.
const PREFILL_POOL_TAG: &str = "prefill";
const DECODE_POOL_TAG: &str = "decode";

/// A pd deployment whose prefill pool is `replicas` pipelines of
/// `pipeline_chunked_prefill` stages and whose decode pool runs the
/// speculative worker. Any pairing of an arch with a pipeline-parallel stage
/// model (the ones a `pp` deployment builds, [`super::pp::build_pipeline`])
/// and a speculative arch ([`super::unified::build_speculative_model`]) is
/// accepted when both share a `model_config` and the decode's
/// `handoff_receiver_layout` takes the stages' cache (same per-token bytes,
/// every sent state kept).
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
fn build_pipeline_prefill(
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
        "pd: a pipeline prefill pool and its decode pool share one GPU type \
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
        unreachable!("routed here on the prefill worker");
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
    let IterWorkerSel::Speculative { draft_tokens, .. } = &dg.worker else {
        bail!(
            "pd: a pipeline prefill pool pairs with a speculative decode pool (worker \
             `speculative`), got {:?}",
            dg.worker
        );
    };
    let mut decode_wc = super::unified::colocated_worker_config(
        "pd decode",
        &dg.worker,
        dg.arch.max_model_len().ok(),
        &cfg.io,
    )?;
    decode_wc.pd_writeback = writeback;
    let mut early = None;
    if let IterWorkerSel::Speculative {
        pd_decode_rank_cap,
        pd_handoff_queue,
        pd_early_handoff,
        pd_decode_select,
        ..
    } = &dg.worker
    {
        ensure!(
            pd_early_handoff.is_some() || pd_decode_select.is_none(),
            "pd: pd_decode_select chooses the decode worker of an early hand-off; set \
             pd_early_handoff"
        );
        early = pd_early_handoff.map(|trigger| (trigger, pd_decode_select.unwrap_or_default()));
        prefill_wc.pd_early_handoff = early.is_some();
        decode_wc.pd_handoff_queue = pd_handoff_queue.unwrap_or_default();
        ensure!(
            pd_decode_rank_cap.is_none_or(|cap| cap > 0),
            "pd: pd_decode_rank_cap must be positive"
        );
        decode_wc.pd_decode_rank_cap = *pd_decode_rank_cap;
    }
    // Late binding hands off per rank, but takes no write-back or early hand-off.
    super::pp::validate_late_binding("pd", &prefill_wc)?;
    let decode_draft_tokens = super::unified::arch_draft_tokens(&dg.arch).ok_or_else(|| {
        anyhow::anyhow!(
            "pd: a pipeline prefill pool hands off to a speculative decode arch; decode arch \
             {:?} has no speculative model",
            dg.arch
        )
    })?;
    ensure!(
        *draft_tokens == decode_draft_tokens,
        "pd: decode worker draft_tokens={draft_tokens} must match the arch's \
         draft_tokens={decode_draft_tokens}"
    );
    let side = PipelinePdSide {
        cfg,
        pg,
        dg,
        bridge,
        store,
        prefill_wc,
        decode_wc,
        early,
    };
    // The stages' host-tier bytes follow the prefill config's tier options.
    let stage_config = side.prefill_wc.clone();
    super::pp::build_pipeline(
        &pg.arch,
        &pg.gpu,
        MODEL_NAME,
        bridge,
        &stage_config,
        || bridge.with_backend_overrides(PREFILL_POOL_TAG, cfg.backends.get(PREFILL_POOL_TAG)),
        WithDecodeModel { side },
    )
}

/// What [`build_pipeline_prefill`] resolved before building the models: the
/// deployment, both groups and both pools' worker configs.
struct PipelinePdSide<'a> {
    cfg: &'a PdConfig,
    pg: &'a GroupSpec<IterArchSel, IterWorkerSel>,
    dg: &'a GroupSpec<IterArchSel, IterWorkerSel>,
    bridge: &'a PerfApiBridge,
    store: SharedRequests,
    prefill_wc: WorkerConfig,
    decode_wc: WorkerConfig,
    /// `pd_early_handoff` and `pd_decode_select`, if on.
    early: Option<(PdEarlyHandoff, PdDecodeSelect)>,
}

/// With the prefill pipeline built, build the decode pool's speculative model.
struct WithDecodeModel<'a> {
    side: PipelinePdSide<'a>,
}

impl PipelineVisitor for WithDecodeModel<'_> {
    type Out = Box<dyn Flow>;

    fn visit<S: IterwiseUnifiedModel + 'static>(
        self,
        pipeline: BuiltPipeline<S>,
    ) -> anyhow::Result<Box<dyn Flow>> {
        let PipelinePdSide {
            cfg, dg, bridge, ..
        } = self.side;
        super::unified::build_speculative_model(
            &dg.arch,
            &dg.gpu,
            MODEL_NAME,
            bridge,
            || bridge.with_backend_overrides(DECODE_POOL_TAG, cfg.backends.get(DECODE_POOL_TAG)),
            FinishPipelinePrefill {
                side: self.side,
                pipeline,
            },
        )
    }
}

/// Both models built: wire the pd flow.
struct FinishPipelinePrefill<'a, S> {
    side: PipelinePdSide<'a>,
    pipeline: BuiltPipeline<S>,
}

impl<S: IterwiseUnifiedModel + 'static> SpeculativeVisitor for FinishPipelinePrefill<'_, S> {
    type Out = Box<dyn Flow>;

    fn visit<D: SpeculativeUnifiedModel + 'static>(
        self,
        decode_model: Arc<D>,
    ) -> anyhow::Result<Box<dyn Flow>> {
        finish_pipeline_prefill(self.side, self.pipeline, decode_model)
    }
}

/// Check the hand-off layouts, then wire the prefill pipelines, the decode
/// pool and the network into a [`PpPdFlow`]. Shared by every pipeline
/// prefill / speculative decode arch pair.
fn finish_pipeline_prefill<S, D>(
    side: PipelinePdSide<'_>,
    pipeline: BuiltPipeline<S>,
    decode_model: Arc<D>,
) -> anyhow::Result<Box<dyn Flow>>
where
    S: IterwiseUnifiedModel + 'static,
    D: SpeculativeUnifiedModel + 'static,
{
    let PipelinePdSide {
        cfg,
        pg,
        dg,
        bridge,
        store,
        prefill_wc,
        decode_wc,
        early,
    } = side;
    let BuiltPipeline {
        stages,
        layout,
        stage_layouts,
        kv_cache_layout,
        kv_shares,
        back_probe,
        max_hop_bytes,
    } = pipeline;
    // What crosses the wire is the stages' own cache; the decode must keep the
    // same per-token bytes and every state sent.
    let receiver = decode_model.handoff_receiver_layout();
    let check = check_handoff_layouts(&stage_layouts, &receiver)
        .context("pd: the prefill pipeline's KV does not fit the decode layout")?;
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
        (dg.replicas, decode_model.gpus_per_replica()),
    );
    let network = cfg.network.clone().unwrap_or_default().cluster_network(
        "pd_kv_transfer",
        &dg.gpu,
        gpus,
        max_hop_bytes,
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
    let decode_factory: UnifiedWorkerFactory<_, PdSpeculativeDecodeWorker<_>> =
        UnifiedWorkerFactory::new(
            decode_model,
            std::rc::Rc::clone(&store),
            decode_wc,
            log_dir.clone(),
            dg.gpu.clone(),
            DECODE_POOL_TAG,
            build_pd_speculative_decode_worker as WorkerBuildFn<_, _>,
        );
    let mut flow = PpPdFlow::new(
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
        if let PdEarlyHandoff::AfterStage(stage) = trigger {
            ensure!(
                stage + 1 < layout.depth,
                "pd: pd_early_handoff after-stage:{stage} must name a stage before the \
                 pipeline's last (depth {})",
                layout.depth
            );
        }
        flow = flow.with_early_handoff(trigger, select);
    }
    // Stage activations and KV pulls both go to `raw/gpu_cluster.parquet`.
    if let Some(dir) = log_dir.as_deref() {
        flow.cluster().borrow_mut().attach_logger(dir);
    }
    Ok(Box::new(flow))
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

fn ensure_pd_prefill(worker: &IterWorkerSel) -> anyhow::Result<()> {
    match worker {
        IterWorkerSel::PdPrefill { .. } => Ok(()),
        other => bail!("pd: prefill pool requires worker `pd_prefill`, got {other:?}"),
    }
}

fn ensure_pd_decode(worker: &IterWorkerSel) -> anyhow::Result<()> {
    match worker {
        IterWorkerSel::PdDecode { .. } => Ok(()),
        other => bail!("pd: decode pool requires worker `pd_decode`, got {other:?}"),
    }
}

fn worker_config(
    worker: &IterWorkerSel,
    max_model_len: Option<u32>,
    _log_dir: &Path,
    log_output_token_times: bool,
    log_stage_transitions: bool,
    kv_log_stride: u32,
    cost_log: crate::log::CostLogPolicy,
) -> anyhow::Result<WorkerConfig> {
    let (attn_gpu_memory_gb, gpu_time_multiplier, prefix_cache) = match worker {
        IterWorkerSel::PdPrefill {
            attn_gpu_memory_gb,
            gpu_time_multiplier,
            prefix_cache_mode,
            prefix_cache_policy,
            prefix_cache_max_gpu_memory_gb,
            ..
        } => (
            *attn_gpu_memory_gb,
            *gpu_time_multiplier,
            resolve_prefix_cache_config(
                "pd prefill",
                *prefix_cache_mode,
                *prefix_cache_policy,
                *prefix_cache_max_gpu_memory_gb,
                *attn_gpu_memory_gb,
            )?,
        ),
        IterWorkerSel::PdDecode {
            attn_gpu_memory_gb,
            gpu_time_multiplier,
            ..
        } => (
            *attn_gpu_memory_gb,
            *gpu_time_multiplier,
            resolve_prefix_cache_config(
                "pd decode",
                PrefixCacheMode::Disabled,
                PrefixCachePolicy::Lru,
                None,
                *attn_gpu_memory_gb,
            )?,
        ),
        // ensure_* gates the worker tag before this is reached.
        _ => (
            80.0,
            1.0,
            resolve_prefix_cache_config(
                "pd",
                PrefixCacheMode::Disabled,
                PrefixCachePolicy::Lru,
                None,
                80.0,
            )?,
        ),
    };
    let mut config = WorkerConfig {
        attn_kv_bytes: (attn_gpu_memory_gb * 1e9) as u64,
        log_output_token_times,
        log_stage_transitions,
        kv_log_stride,
        cost_log,
        gpu_time_multiplier,
        prefix_cache,
        max_model_len,
        ..WorkerConfig::default()
    };
    worker.kv_accounting().apply("pd", &mut config)?;
    Ok(config)
}

/// The GPUs of a pipeline-prefill deployment: `(replicas, stages, GPUs per
/// stage)` of prefill, which come first, stage by stage, then `(replicas, GPUs
/// per replica)` of decode.
fn deployment_gpus(prefill: (u16, u16, u16), decode: (u16, u16)) -> usize {
    let (pipelines, depth, stage_gpus) = prefill;
    let (decodes, decode_gpus) = decode;
    usize::from(pipelines) * usize::from(depth) * usize::from(stage_gpus)
        + usize::from(decodes) * usize::from(decode_gpus)
}

fn pool_cfg(
    pool: crate::common::PoolId,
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

/// Assemble a [`PdFlow`] from two built models. Generic over each pool's concrete
/// model type and over the decode pool's worker, stamped by `build_decode`: the
/// prefill pool stamps `PdPrefillWorker`; the decode pool `PdDecodeWorker`
/// (`build_pd_decode_worker`) or any other worker speaking the PD decode
/// protocol, such as `PdSpeculativeDecodeWorker` on a speculating model. The
/// returned `Box<dyn Flow>` is the only `dyn` erasure point.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_pd_flow<MP, MD, WD>(
    prefill_model: Arc<MP>,
    decode_model: Arc<MD>,
    build_decode: WorkerBuildFn<MD, WD>,
    store: SharedRequests,
    prefill_wc: WorkerConfig,
    decode_wc: WorkerConfig,
    log_dir: Option<PathBuf>,
    prefill_gpu_name: String,
    decode_gpu_name: String,
    prefill_cfg: SimpleDpPoolConfig,
    decode_cfg: SimpleDpPoolConfig,
    cost: CostSource,
) -> Box<dyn Flow>
where
    MP: IterwiseUnifiedModel + 'static,
    MD: 'static,
    WD: IterWorker<Msg = PdDecodeMsg, Event = PdDecodeEvent> + 'static,
{
    // Kept for the post-build `attach_logger` — `log_dir` itself is moved into the
    // two worker factories below (each opens its own per-worker `cost_log`).
    let net_log_dir = log_dir.clone();
    let prefill_factory: UnifiedWorkerFactory<MP, PdPrefillWorker<MP>> = UnifiedWorkerFactory::new(
        prefill_model,
        std::rc::Rc::clone(&store),
        prefill_wc,
        log_dir.clone(),
        prefill_gpu_name,
        "prefill",
        build_pd_prefill_worker::<MP> as WorkerBuildFn<MP, PdPrefillWorker<MP>>,
    );
    let decode_factory: UnifiedWorkerFactory<MD, WD> = UnifiedWorkerFactory::new(
        decode_model,
        store,
        decode_wc,
        log_dir,
        decode_gpu_name,
        "decode",
        build_decode,
    );
    let flow = PdFlow::new(
        &prefill_cfg,
        &prefill_factory,
        &decode_cfg,
        &decode_factory,
        cost,
    );
    // The shared cluster is built inside `PdFlow::new`; attach the `gpu_cluster`
    // log now that its workers have self-registered their comm groups (with owner
    // identity). Runs without a log dir leave the cluster logger-less.
    if let Some(dir) = net_log_dir.as_deref() {
        flow.cluster().borrow_mut().attach_logger(dir);
    }
    Box::new(flow)
}

/// Build the PD KV-transfer cost source: the profiled `p2p_inter` curve for the
/// receiver GPU. v1 assumes a cross-node (Infiniband) handoff over the `nccl`
/// backend; the curve is size-keyed (comm is modeled by message bytes, not
/// dtype), so the KV handoff cost rides on the transferred byte count. A
/// fabric-aware placement passes `ClusterNetwork::profiled` to `PdFlow::new`
/// instead (NVLink inside a domain, a chosen inter fabric across domains).
fn build_transfer_cost(gpu_name: &str, bridge: &PerfApiBridge) -> anyhow::Result<CostSource> {
    let kernel = P2pInterKernel::build(
        "pd_kv_transfer".to_string(),
        P2pInterKernelConfig {
            backends: vec!["nccl"],
            gpu_name: gpu_name.to_string(),
            fabric: Fabric::Infiniband,
        },
        bridge,
    )
    .with_context(|| format!("building p2p_inter kernel for PD KV transfer on {gpu_name}"))?;
    Ok(CostSource::Kernel(kernel))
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
