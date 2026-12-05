//! `pd` deployment — prefill/decode disaggregation. Two pools: a prefill pool of
//! `PdPrefillWorker`s and a decode pool of `PdDecodeWorker`s, wired into a
//! [`PdFlow`]. A prefill worker prefills then hands off (`PrefillDone`); the flow
//! resolves physical GPU endpoints, builds a `TransferPlan`, and the decode pool
//! pulls the KV across the shared `GpuCluster` before decoding to completion.
//!
//! The KV transfer cost comes from the `p2p_inter` L1 kernel (per-link bandwidth
//! profiled vs message size). Supported pairings include Llama TP/DP, Ergo,
//! and context-parallel MiniMax-M4 prefill with request-owned decode.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context};

use crate::arch::build as arch_build;
use crate::arch::contract::IterwiseUnifiedModel;
use crate::arch::IterArchSel;
use crate::common::{Fabric, SharedRequests};
use crate::deployment::config::PdConfig;
use crate::orchestrator::common::WorkerBuildFn;
use crate::orchestrator::config::{GroupSpec, PoolSpec};
use crate::orchestrator::{
    DpPlacementPolicy, Flow, PdFlow, PlacementPolicy, SimpleDpPoolConfig, UnifiedWorkerFactory,
    PD_DECODE_POOL, PD_PREFILL_POOL,
};
use crate::timing::kernels::{P2pInterKernel, P2pInterKernelConfig};
use crate::timing::PerfApiBridge;
use crate::worker::{
    build_pd_decode_worker, build_pd_prefill_worker, resolve_prefix_cache_config, CostSource,
    IterWorkerSel, PdDecodeWorker, PdPrefillWorker, PrefixCacheMode, PrefixCachePolicy,
    WorkerConfig,
};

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
        let IterWorkerSel::PdDecode {
            kv_transfer_profile_gpu,
            ..
        } = &dg.worker
        else {
            unreachable!("validated above")
        };
        let cost = build_transfer_cost(
            kv_transfer_profile_gpu.as_deref().unwrap_or(&dg.gpu),
            bridge,
        )?;

        // Only the pairs actually exercised are wired (add a new arm when a new
        // pairing is needed). Each arm builds both pools' concrete models (own
        // dims/TP) then assembles the flow.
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
                IterArchSel::MinimaxM4CpPrefillEpMoe { max_batch_tokens, .. },
                IterArchSel::MinimaxM4OwnerAttnEpMoeDspark { tp_size, dp_size, .. },
            ) => {
                ensure!(*tp_size >= 2 && *dp_size >= 1, "owner decode needs projection groups of at least two ranks");
                let mut prefill_wc = prefill_wc;
                let chunk = prefill_wc.max_batch_tokens.unwrap_or(*max_batch_tokens);
                ensure!(chunk > 0 && chunk <= *max_batch_tokens,
                    "PD prefill chunk budget {chunk} is outside CP's 1..={max_batch_tokens} node budget");
                prefill_wc.max_batch_tokens = Some(chunk);
                let p = {
                    let _scope = bridge.with_backend_overrides("prefill", cfg.backends.get("prefill"));
                    Arc::new(arch_build::minimax_m4_target(&pg.arch, &pg.gpu, MODEL_NAME, bridge)?)
                };
                let d = {
                    let _scope = bridge.with_backend_overrides("decode", cfg.backends.get("decode"));
                    Arc::new(arch_build::minimax_m4_target(&dg.arch, &dg.gpu, MODEL_NAME, bridge)?)
                };
                Ok(assemble_pd_flow(p, d, store, prefill_wc, decode_wc, log_dir,
                    pg.gpu.clone(), dg.gpu.clone(), prefill_cfg, decode_cfg, cost))
            }
            (p, d) => bail!(
                "pd: unsupported prefill/decode arch pairing \
                 (got prefill={p:?}, decode={d:?}); wired pairs: \
                 dense_tp→dense_tp, dense_tp→dp_attn_tp_ffn, \
                 ergo_vllm_mxfp4_tp_attn_ep_moe→ergo_vllm_mxfp4_tp_attn_ep_moe, minimax_m4_cp_prefill_ep_moe→minimax_m4_owner_attn_ep_moe_dspark"
            ),
        }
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
    match worker {
        IterWorkerSel::PdPrefill {
            max_batch_tokens, ..
        } => {
            ensure!(
                *max_batch_tokens != Some(0),
                "PD prefill max_batch_tokens must be positive"
            );
            config.max_batch_tokens = *max_batch_tokens;
        }
        IterWorkerSel::PdDecode {
            short_append_max_tokens,
            ..
        } => {
            config.short_append_max_tokens = short_append_max_tokens.filter(|&limit| limit > 0);
            if config.short_append_max_tokens.is_some() {
                config.prefix_cache = Default::default();
            }
        }
        _ => {}
    }
    worker.kv_accounting().apply("pd", &mut config)?;
    Ok(config)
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
    })
}

/// Assemble a [`PdFlow`] from two built models. Generic over each pool's concrete
/// model type; the prefill pool stamps `PdPrefillWorker`, the decode pool
/// `PdDecodeWorker`. The returned `Box<dyn Flow>` is the only `dyn` erasure point.
#[allow(clippy::too_many_arguments)]
fn assemble_pd_flow<MP, MD>(
    prefill_model: Arc<MP>,
    decode_model: Arc<MD>,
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
    MD: IterwiseUnifiedModel + 'static,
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
    let decode_factory: UnifiedWorkerFactory<MD, PdDecodeWorker<MD>> = UnifiedWorkerFactory::new(
        decode_model,
        store,
        decode_wc,
        log_dir,
        decode_gpu_name,
        "decode",
        build_pd_decode_worker::<MD> as WorkerBuildFn<MD, PdDecodeWorker<MD>>,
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
/// dtype), so the KV handoff cost rides on the transferred byte count. Fabric
/// becomes config when PD placement grows fabric awareness.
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
