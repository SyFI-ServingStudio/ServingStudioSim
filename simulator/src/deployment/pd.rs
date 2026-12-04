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
//! pipelines ([`build_pipeline_prefill`]): GLM-5.3-Flash's pipeline-parallel
//! stages (`glm53_flash_*_pp_kda_dsa_moe`) handing off to its DFlash2
//! speculative decode (`glm53_flash_*_dflash2` + `speculative`), or
//! GLM-5.3's (`glm52_vllm_nvfp4_pp_dsa_moe`, MLA latent + indexer cache, no
//! recurrent state) handing off to its attention-DP EP-MoE DFlash2 decode
//! (`glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2`), in a [`PpPdFlow`]. That pairing prices every transfer by NVLink domain
//! (`network`, [`NetworkSpec`](crate::deployment::config::NetworkSpec)): stage activations and KV pulls inside a
//! domain on NVLink, across domains on the inter fabric.
//!
//! A prefill pool of `speculative` workers on the attention-DP DFlash2 arch
//! (`glm53_flash_*_dp_attn_*_dflash2`, the colocated DP baseline's) is a pool
//! of attention-DP prefill instances ([`build_dp_prefill`]): each prefills on
//! its DP ranks exactly as the colocated worker does and hands every finished
//! prompt off from its rank to the same DFlash2 decode, in a [`PdFlow`] on
//! the same `network` (one slice per hand-off from the rank's GPUs, sized by
//! the prefill's layout, as a pipeline's stages size theirs; a sticky
//! write-back lands in the rank's DRAM tier).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context};

use crate::arch::build as arch_build;
use crate::arch::contract::{IterwiseUnifiedModel, SpeculativeUnifiedModel};
use crate::arch::kv_layout::KvCacheLayout;
use crate::arch::IterArchSel;
use crate::common::{Fabric, SharedRequests};
use crate::deployment::config::{HandoffScope, PdConfig};
use crate::orchestrator::common::WorkerBuildFn;
use crate::orchestrator::config::{GroupSpec, PoolSpec};
use crate::orchestrator::{
    DpPlacementPolicy, Flow, PdFlow, PlacementPolicy, PpPdFlow, PpPlacement, PpStagePoolConfig,
    SimpleDpPoolConfig, UnifiedWorkerFactory, PD_DECODE_POOL, PD_PREFILL_POOL,
};
use crate::timing::kernels::{P2pInterKernel, P2pInterKernelConfig};
use crate::timing::PerfApiBridge;
use crate::worker::config::{WritebackLanding, WritebackPayload, WritebackTarget};
use crate::worker::kv::{check_handoff_layouts, TierBytes};
use crate::worker::kv::{SharedTierPool, DRAM_TIER};
use crate::worker::workers::iter::{
    build_pd_speculative_decode_worker, build_pd_speculative_prefill_worker,
};
use crate::worker::{
    build_pd_decode_worker, build_pd_prefill_worker, build_pipeline_head_worker,
    build_pipeline_stage_worker, resolve_prefix_cache_config, CostSource, IterWorker,
    IterWorkerSel, PdDecodeEvent, PdDecodeMsg, PdDecodeWorker, PdPrefillWorker,
    PdSpeculativeDecodeWorker, PdSpeculativePrefillWorker, PipelineLayout, PrefixCacheMode,
    PrefixCachePolicy, WorkerConfig,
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

        if let IterWorkerSel::PipelineChunkedPrefill { .. } = &pg.worker {
            return build_pipeline_prefill(cfg, pg, dg, bridge, store);
        }
        if let IterWorkerSel::Speculative { .. } = &pg.worker {
            return build_dp_prefill(cfg, pg, dg, bridge, store);
        }
        ensure!(
            cfg.network.is_none(),
            "pd: `network` is wired for a pipeline prefill pool (pipeline_chunked_prefill) only"
        );
        ensure!(
            cfg.shared_pool.is_none(),
            "pd: `shared_pool` is wired for a pipeline prefill pool (pipeline_chunked_prefill) only"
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
/// speculative worker. Wired pairings: GLM-5.3-Flash's pipeline stages
/// (`glm53_flash_vllm_fp8_pp_kda_dsa_moe` / `glm53_flash_vllm_nvfp4_pp_kda_dsa_moe`)
/// with its DFlash2 decode (`glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2` /
/// `glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2`), and GLM-5.3's
/// (`glm52_vllm_nvfp4_pp_dsa_moe`) with `glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2`.
///
/// The head holds a handed-off context until the decode side's pull lands
/// (`pd_release`: retain it as the session's prefix, or drop it). The pull
/// gathers each stage's slice of the context into the decode rank, sized by
/// the stages' layouts; [`check_handoff_layouts`] refuses a pairing whose two
/// sides do not cache the same per-token bytes. One `ClusterNetwork` from
/// `network` (default: packed placement, infiniband between domains) prices
/// both the stage activations and the pulls. With `writeback_target:
/// sticky-prefill` the decode sends each finished session round's whole
/// context back to the pipeline that prefilled it (a scatter from the decode
/// rank to the stages on the same network).
///
/// With an enabled `shared_pool` the heads' DRAM tiers are one shared pool
/// (`SharedTierPool`): each head's DRAM tier spec becomes its segment
/// (`shared_pool.segment_gb` per GPU; the worker's `dram_tier_gb` must be 0)
/// and joins the pool as the head is built, in replica order; the flow
/// attaches it to the cluster. A remote segment is reached over the cluster
/// network's inter-domain curve, so a pool spanning NVLink domains needs the
/// GPU type's `p2p_inter` rows (built by `cluster_network`; the launcher's
/// cache build lists missing ones and aborts). `writeback_target: shared-pool` writes each finished round
/// into the pool and needs it enabled.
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
        writeback_landing,
        writeback_payload,
        pd_max_pending_kv_fraction,
        ..
    } = &pg.worker
    else {
        unreachable!("routed here on the prefill worker");
    };
    let pool = cfg.shared_pool.filter(|pool| pool.enable);
    let (writeback, pool_writeback) = match writeback_target.unwrap_or_default() {
        WritebackTarget::None => (false, false),
        WritebackTarget::StickyPrefill => (true, false),
        WritebackTarget::SharedPool => {
            ensure!(
                pool.is_some(),
                "pd: writeback_target: shared-pool writes into the shared DRAM pool; enable \
                 `shared_pool`"
            );
            (true, true)
        }
    };
    let dram_landing = match (writeback_target.unwrap_or_default(), writeback_landing) {
        (_, None) | (WritebackTarget::StickyPrefill, Some(WritebackLanding::Hbm)) => false,
        (WritebackTarget::StickyPrefill, Some(WritebackLanding::Dram)) => {
            ensure!(
                pool.is_none(),
                "pd: writeback_landing: dram lands in the head's own DRAM tier; with a shared \
                 DRAM pool use writeback_target: shared-pool"
            );
            true
        }
        (target, Some(landing)) => bail!(
            "pd: writeback_landing ({landing:?}) places a writeback_target: sticky-prefill \
             write-back; got writeback_target {target:?}"
        ),
    };
    let mut prefill_worker = pg.worker.clone();
    if let (Some(pool), IterWorkerSel::PipelineChunkedPrefill { prefix_tiers, .. }) =
        (pool, &mut prefill_worker)
    {
        *prefix_tiers = prefix_tiers.with_shared_dram("pd", pool.segment_gb, pool.writes)?;
    }
    let mut prefill_wc = super::pp::worker_config(
        &cfg.io,
        &prefill_worker,
        pg.arch.max_model_len().ok(),
        &pg.gpu,
        bridge,
    )?;
    prefill_wc.shared_dram_pool = pool.map(|_| SharedTierPool::shared());
    prefill_wc.pd_writeback_pool = pool_writeback;
    ensure!(
        !prefill_wc.external_decode,
        "pd: a prefill pipeline hands its requests to the decode pool; external_decode \
         models a decode outside the simulation"
    );
    prefill_wc.pd_handoff = Some(pd_release.unwrap_or_default());
    prefill_wc.pd_writeback = writeback;
    if dram_landing {
        ensure!(
            prefill_wc
                .prefix_tiers
                .first()
                .is_some_and(|tier| tier.name == DRAM_TIER),
            "pd: writeback_landing: dram lands in the prefill's DRAM tier; set dram_tier_gb"
        );
    }
    prefill_wc.pd_writeback_dram = dram_landing;
    prefill_wc.pd_writeback_delta = match writeback_payload.unwrap_or_default() {
        WritebackPayload::Full => false,
        WritebackPayload::Delta => {
            ensure!(
                writeback && !pool_writeback,
                "pd: writeback_payload: delta trims a writeback_target: sticky-prefill write-back"
            );
            true
        }
    };
    if let Some(fraction) = *pd_max_pending_kv_fraction {
        ensure!(
            fraction > 0.0 && fraction <= 1.0,
            "pd: pd_max_pending_kv_fraction ({fraction}) must be in (0, 1]"
        );
    }
    prefill_wc.pd_max_pending_kv_fraction = *pd_max_pending_kv_fraction;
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
    if let IterWorkerSel::Speculative {
        pd_decode_rank_cap, ..
    } = &dg.worker
    {
        ensure!(
            pd_decode_rank_cap.is_none_or(|cap| cap > 0),
            "pd: pd_decode_rank_cap must be positive"
        );
        decode_wc.pd_decode_rank_cap = *pd_decode_rank_cap;
    }
    let unsupported = || {
        anyhow::anyhow!(
            "pd: unsupported pipeline prefill/decode arch pairing (got prefill={:?}, \
             decode={:?}); wired pairs: glm53_flash_*_pp_kda_dsa_moe → glm53_flash_*_dflash2, \
             glm52_vllm_nvfp4_pp_dsa_moe → glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2",
            pg.arch,
            dg.arch
        )
    };
    let decode_draft_tokens = match &dg.arch {
        IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. }
        | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { draft_tokens, .. }
        | IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. } => *draft_tokens,
        _ => return Err(unsupported()),
    };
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
    };
    let decode_scope =
        || bridge.with_backend_overrides(DECODE_POOL_TAG, cfg.backends.get(DECODE_POOL_TAG));
    match &pg.arch {
        IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe {
            pp_size,
            max_model_len,
            routing,
            routing_seed,
            expert_popularity_file,
            token_corpus_file,
            cudagraph_capture_sizes,
            layer_partition,
            ..
        }
        | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe {
            pp_size,
            max_model_len,
            routing,
            routing_seed,
            expert_popularity_file,
            token_corpus_file,
            cudagraph_capture_sizes,
            layer_partition,
            ..
        } => {
            if !matches!(
                &dg.arch,
                IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { .. }
                    | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { .. }
            ) {
                return Err(unsupported());
            }
            let pipeline = {
                let _scope = bridge
                    .with_backend_overrides(PREFILL_POOL_TAG, cfg.backends.get(PREFILL_POOL_TAG));
                arch_build::glm53_flash_vllm_fp8_pp_kda_dsa_moe(
                    pg.arch.model(),
                    arch_build::glm53_flash_quant(&pg.arch),
                    *pp_size,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    cudagraph_capture_sizes,
                    layer_partition,
                    arch_build::glm53_flash_kernel_path(&pg.arch)?,
                    &pg.gpu,
                    MODEL_NAME,
                    bridge,
                )?
            };
            let built = BuiltPipeline {
                stages: pipeline.stages().to_vec(),
                stage_layouts: pipeline.stage_kv_cache_layouts().cloned().collect(),
                kv_cache_layout: pipeline.pipeline_kv_cache_layout(),
                kv_shares: pipeline.pipeline_kv_shares(),
                activation_bytes_per_token: pipeline.activation_bytes_per_token(),
            };
            let decode_model = {
                let _scope = decode_scope();
                Arc::new(build_dflash2_dp(&dg.arch, &dg.gpu, bridge)?)
            };
            finish_pipeline_prefill(side, built, decode_model)
        }
        // GLM-5.3 (non-Flash, the GLM-5.2 structure): EP1 NVFP4 pipeline
        // stages hand the MLA latent + indexer cache (no recurrent state) to
        // the DP-attention EP-MoE DFlash2 decode.
        IterArchSel::Glm52VllmNvfp4PpDsaMoe {
            pp_size,
            max_model_len,
            routing,
            routing_seed,
            expert_popularity_file,
            token_corpus_file,
            routed_moe,
            ..
        } => {
            if !matches!(
                &dg.arch,
                IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 { .. }
            ) {
                return Err(unsupported());
            }
            let pipeline = {
                let _scope = bridge
                    .with_backend_overrides(PREFILL_POOL_TAG, cfg.backends.get(PREFILL_POOL_TAG));
                arch_build::glm52_vllm_nvfp4_pp_dsa_moe(
                    pg.arch.model(),
                    *pp_size,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    *routed_moe,
                    &pg.gpu,
                    MODEL_NAME,
                    bridge,
                )?
            };
            let built = BuiltPipeline {
                stages: pipeline.stages().to_vec(),
                stage_layouts: pipeline.stage_kv_cache_layouts().cloned().collect(),
                kv_cache_layout: pipeline.pipeline_kv_cache_layout(),
                kv_shares: pipeline.pipeline_kv_shares(),
                activation_bytes_per_token: pipeline.activation_bytes_per_token(),
            };
            let decode_model = {
                let _scope = decode_scope();
                Arc::new(arch_build::glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2(
                    &dg.arch, &dg.gpu, MODEL_NAME, bridge,
                )?)
            };
            finish_pipeline_prefill(side, built, decode_model)
        }
        _ => Err(unsupported()),
    }
}

/// The cache a decode rank takes a hand-off into. Under a host offload
/// (GLM-5.3 HiSparse) the arch's layout keeps only the GPU side (indexer keys
/// and a per-request latent buffer); the MLA latent of every context token
/// lives in the rank's host DRAM, which is where the pull lands it, so the
/// receiver keeps it there as a per-token part of the host bytes per token.
fn handoff_receiver_layout<D: SpeculativeUnifiedModel>(decode_model: &D) -> KvCacheLayout {
    let layout = decode_model.kv_cache_layout();
    match decode_model.kv_host_offload() {
        Some(offload) => layout.with_part(crate::arch::kv_layout::KvCachePart::per_token(
            crate::arch::glm52_vllm_nvfp4_dsa_moe::MLA_LATENT_PART,
            offload.host_bytes_per_token,
            crate::arch::kv_layout::KvPrecision::FP8_E4M3,
        )),
        None => layout,
    }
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
}

/// A built prefill pipeline, independent of its arch: the stage models and
/// the caches the hand-off and the host tiers are sized by.
struct BuiltPipeline<S> {
    stages: Vec<Arc<S>>,
    stage_layouts: Vec<KvCacheLayout>,
    kv_cache_layout: KvCacheLayout,
    kv_shares: crate::arch::kv_layout::PipelineKvShares,
    activation_bytes_per_token: u64,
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
    } = side;
    // What crosses the wire is the stages' own cache; the decode must keep the
    // same per-token bytes and every state sent.
    let stage_layouts = &pipeline.stage_layouts;
    let receiver = handoff_receiver_layout(decode_model.as_ref());
    let check = check_handoff_layouts(stage_layouts, &receiver)
        .context("pd: the prefill pipeline's KV does not fit the decode layout")?;
    tracing::info!(
        "pd hand-off: {} B per context token on both sides; {} B of per-request state \
         sent per request, {} B kept by the decode (decode-only parts: {:?})",
        check.per_token_bytes,
        check.sent_state_bytes,
        check.received_state_bytes,
        check.receiver_only_parts
    );

    let layout = PipelineLayout {
        depth: pipeline.stages.len() as u16,
        activation_bytes_per_token: pipeline.activation_bytes_per_token,
        tier_bytes: super::pp::tier_bytes(
            stage_layouts.iter().map(TierBytes::of_layout).collect(),
            &pipeline.kv_shares.unique,
            &prefill_wc,
        )?,
    };
    let kv_cache_layout = pipeline.kv_cache_layout;
    let kv_shares = pipeline.kv_shares;
    // Each stage is one GPU; the prefill pipelines' GPUs come first.
    let gpus = usize::from(pg.replicas) * usize::from(layout.depth)
        + usize::from(dg.replicas) * usize::from(decode_model.gpus_per_replica());
    let network_spec = cfg.network.clone().unwrap_or_default();
    let network = network_spec.cluster_network("pd_kv_transfer", &dg.gpu, gpus, bridge)?;
    // `cache-aware`: a router in front of the pipelines places every arrival
    // (the heads' own rule is then unused; least-queued stands in).
    let router = cfg.pools.prefill.placement == PlacementPolicy::CacheAware;
    let prefill_cfg = PpStagePoolConfig {
        replicas: pg.replicas,
        depth: layout.depth,
        placement: match cfg.pools.prefill.placement {
            PlacementPolicy::LeastQueued | PlacementPolicy::CacheAware => PpPlacement::LeastQueued,
            PlacementPolicy::RoundRobin => PpPlacement::RoundRobin,
            PlacementPolicy::LeastWorkAhead => PpPlacement::LeastWorkAhead,
        },
    };
    let decode_cfg = pool_cfg(PD_DECODE_POOL, dg.replicas, cfg.pools.decode.placement)?;
    let log_dir: Option<PathBuf> = Some(cfg.io.log_dir.clone());
    let shared_pool = prefill_wc.shared_dram_pool.clone();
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
    let stages = pipeline.stages;
    let flow = PpPdFlow::new(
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
        shared_pool,
    );
    let flow = match router {
        true => flow.with_router(crate::orchestrator::CacheAwareConfig::default()),
        false => flow,
    };
    let flow = match network_spec.handoff_scope {
        HandoffScope::Cluster => flow,
        HandoffScope::Node => flow.with_node_handoff()?,
    };
    // Stage activations and KV pulls both go to `raw/gpu_cluster.parquet`.
    if let Some(dir) = log_dir.as_deref() {
        flow.cluster().borrow_mut().attach_logger(dir);
    }
    Ok(Box::new(flow))
}

// ── attention-DP prefill ───────────────────────────────────────────────────────

/// A pd deployment whose prefill pool is `replicas` attention-DP prefill
/// instances (`speculative` workers on GLM-5.3-Flash's DP-attention DFlash2
/// arch, `glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2` /
/// `glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2`) and whose decode
/// pool runs the speculative worker on either of those archs.
///
/// A prefill instance places, queues, chunks and budgets each prompt on its
/// DP ranks as the colocated worker does, with the same host tiers behind
/// each rank, and runs only prefill: a prompt that finishes with outputs left
/// is held on its rank and handed off (`build_pd_speculative_prefill_worker`).
/// The pull takes one slice from the rank's GPUs, sized by the prefill's own
/// layout ([`check_handoff_layouts`] with the rank's layout as the one
/// stage), on one `ClusterNetwork` from `network` (default: packed placement,
/// infiniband between domains), as the pipeline pairing prices its pulls.
/// `pd_release` keeps the prompt on its rank after the pull (`retain`) or
/// frees it. With `writeback_target: sticky-prefill` the decode sends each
/// finished session round back to the rank that prefilled it, landing in that
/// rank's DRAM tier (`writeback_landing: dram`, the only landing wired here);
/// sessions keep their prefill instance (session affinity) and, with tiers,
/// their rank, so the next round reads it there. Not wired: a shared DRAM
/// pool, the cache-aware router, node-local hand-offs.
fn build_dp_prefill(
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
    ensure!(
        pg.gpu == dg.gpu,
        "pd: an attention-DP prefill pool and its decode pool share one GPU type \
         (prefill={}, decode={})",
        pg.gpu,
        dg.gpu
    );
    ensure!(
        !cfg.shared_pool.is_some_and(|pool| pool.enable),
        "pd: `shared_pool` is wired for a pipeline prefill pool only"
    );
    let network_spec = cfg.network.clone().unwrap_or_default();
    ensure!(
        network_spec.handoff_scope == HandoffScope::Cluster,
        "pd: network.handoff_scope: node is wired for a pipeline prefill pool only"
    );
    let IterWorkerSel::Speculative {
        draft_tokens: prefill_draft_tokens,
        pd_release,
        writeback_target,
        writeback_landing,
        ..
    } = &pg.worker
    else {
        unreachable!("routed here on the prefill worker");
    };
    let writeback = match writeback_target.unwrap_or_default() {
        WritebackTarget::None => {
            ensure!(
                writeback_landing.is_none(),
                "pd: writeback_landing places a writeback_target: sticky-prefill write-back"
            );
            false
        }
        WritebackTarget::StickyPrefill => {
            ensure!(
                *writeback_landing == Some(WritebackLanding::Dram),
                "pd: an attention-DP prefill takes a sticky write-back into its rank's DRAM \
                 tier; set writeback_landing: dram (an HBM landing is wired for a pipeline \
                 prefill pool only)"
            );
            true
        }
        WritebackTarget::SharedPool => {
            bail!("pd: writeback_target: shared-pool is wired for a pipeline prefill pool only")
        }
    };
    // The selector's PD keys are read here; the colocated config builder
    // refuses them anywhere else.
    let mut prefill_worker = pg.worker.clone();
    if let IterWorkerSel::Speculative {
        pd_release,
        writeback_target,
        writeback_landing,
        ..
    } = &mut prefill_worker
    {
        *pd_release = None;
        *writeback_target = None;
        *writeback_landing = None;
    }
    let mut prefill_wc = super::unified::colocated_worker_config(
        "pd prefill",
        &prefill_worker,
        pg.arch.max_model_len().ok(),
        &cfg.io,
    )?;
    ensure!(
        !prefill_wc.external_decode,
        "pd: a prefill instance hands its requests to the decode pool; external_decode \
         models a decode outside the simulation"
    );
    prefill_wc.pd_handoff = Some(pd_release.unwrap_or_default());
    prefill_wc.pd_writeback = writeback;
    prefill_wc.pd_writeback_dram = writeback;
    if writeback {
        ensure!(
            prefill_wc
                .prefix_tiers
                .first()
                .is_some_and(|tier| tier.name == DRAM_TIER),
            "pd: writeback_landing: dram lands in the prefill rank's DRAM tier; set dram_tier_gb"
        );
    }
    let IterWorkerSel::Speculative {
        draft_tokens: decode_draft_tokens,
        ..
    } = &dg.worker
    else {
        bail!(
            "pd: an attention-DP prefill pool pairs with a speculative decode pool (worker \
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
    for (role, arch, worker_draft_tokens) in [
        ("prefill", &pg.arch, *prefill_draft_tokens),
        ("decode", &dg.arch, *decode_draft_tokens),
    ] {
        let arch_draft_tokens = dflash2_dp_draft_tokens(arch).ok_or_else(|| {
            anyhow::anyhow!(
                "pd: unsupported attention-DP prefill/decode arch pairing (got prefill={:?}, \
                 decode={:?}); wired pair: glm53_flash_*_dp_attn_*_dflash2 → \
                 glm53_flash_*_dp_attn_*_dflash2",
                pg.arch,
                dg.arch
            )
        })?;
        ensure!(
            worker_draft_tokens == arch_draft_tokens,
            "pd: {role} worker draft_tokens={worker_draft_tokens} must match the arch's \
             draft_tokens={arch_draft_tokens}"
        );
    }
    let prefill_model = {
        let _scope =
            bridge.with_backend_overrides(PREFILL_POOL_TAG, cfg.backends.get(PREFILL_POOL_TAG));
        Arc::new(build_dflash2_dp(&pg.arch, &pg.gpu, bridge)?)
    };
    let decode_model = {
        let _scope =
            bridge.with_backend_overrides(DECODE_POOL_TAG, cfg.backends.get(DECODE_POOL_TAG));
        Arc::new(build_dflash2_dp(&dg.arch, &dg.gpu, bridge)?)
    };

    // What crosses the wire is the prefill rank's own cache; the decode must
    // keep the same per-token bytes and every state sent.
    let sender = prefill_model.kv_cache_layout();
    let receiver = decode_model.kv_cache_layout();
    let check = check_handoff_layouts(std::slice::from_ref(&sender), &receiver)
        .context("pd: the prefill rank's KV does not fit the decode layout")?;
    tracing::info!(
        "pd hand-off (attention-DP prefill): {} B per context token on both sides; {} B of \
         per-request state sent per request, {} B kept by the decode (decode-only parts: {:?})",
        check.per_token_bytes,
        check.sent_state_bytes,
        check.received_state_bytes,
        check.receiver_only_parts
    );

    let gpus = usize::from(pg.replicas) * usize::from(prefill_model.gpus_per_replica())
        + usize::from(dg.replicas) * usize::from(decode_model.gpus_per_replica());
    let network = network_spec.cluster_network("pd_kv_transfer", &dg.gpu, gpus, bridge)?;
    let prefill_cfg = SimpleDpPoolConfig {
        pool: PD_PREFILL_POOL,
        num_workers: pg.replicas,
        placement: placement_into(cfg.pools.prefill.placement)?,
        // A session's host-tier copy lives on the instance that ran it.
        sticky_sessions: true,
    };
    let decode_cfg = pool_cfg(PD_DECODE_POOL, dg.replicas, cfg.pools.decode.placement)?;
    let log_dir: Option<PathBuf> = Some(cfg.io.log_dir.clone());
    let prefill_factory: UnifiedWorkerFactory<_, PdSpeculativePrefillWorker<_>> =
        UnifiedWorkerFactory::new(
            prefill_model,
            std::rc::Rc::clone(&store),
            prefill_wc,
            log_dir.clone(),
            pg.gpu.clone(),
            PREFILL_POOL_TAG,
            build_pd_speculative_prefill_worker as WorkerBuildFn<_, _>,
        );
    let decode_factory: UnifiedWorkerFactory<_, PdSpeculativeDecodeWorker<_>> =
        UnifiedWorkerFactory::new(
            decode_model,
            store,
            decode_wc,
            log_dir.clone(),
            dg.gpu.clone(),
            DECODE_POOL_TAG,
            build_pd_speculative_decode_worker as WorkerBuildFn<_, _>,
        );
    let flow = PdFlow::new(
        &prefill_cfg,
        &prefill_factory,
        &decode_cfg,
        &decode_factory,
        network,
    )
    .with_session_affinity();
    // KV pulls and write-backs go to `raw/gpu_cluster.parquet`.
    if let Some(dir) = log_dir.as_deref() {
        flow.cluster().borrow_mut().attach_logger(dir);
    }
    Ok(Box::new(flow))
}

/// A GLM-5.3-Flash attention-DP DFlash2 arch's `draft_tokens`; `None` for
/// any other arch.
fn dflash2_dp_draft_tokens(arch: &IterArchSel) -> Option<u32> {
    match arch {
        IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. }
        | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { draft_tokens, .. } => {
            Some(*draft_tokens)
        }
        _ => None,
    }
}

/// Build a GLM-5.3-Flash attention-DP DFlash2 arch (either selector).
fn build_dflash2_dp(
    arch: &IterArchSel,
    gpu: &str,
    bridge: &PerfApiBridge,
) -> anyhow::Result<crate::arch::glm53_flash_vllm_nvfp4_dflash2::Glm53FlashDflash2Model> {
    match arch {
        IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { .. } => {
            arch_build::glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2(arch, gpu, MODEL_NAME, bridge)
        }
        _ => arch_build::glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2(
            arch, gpu, MODEL_NAME, bridge,
        ),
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
        PlacementPolicy::CacheAware => {
            bail!("pd: placement cache-aware routes arrivals; it is implemented for a pipeline prefill pool")
        }
    })
}
