//! `pp` deployment — pipeline parallelism. One `stage` pool; each replica is one
//! pipeline whose workers are its stages, each on the stage model's
//! `gpus_per_replica` GPUs (one, except MiniMax-M4's DP-attention stages).
//! Stage 0 admits requests and owns the pipeline's KV; later stages pull
//! activations over NVLink and compute their layers.
//!
//! Wired pairs: `glm52_vllm_nvfp4_pp_dsa_moe`, the hybrid
//! `glm53_flash_vllm_fp8_pp_kda_dsa_moe` and `deepseek_v41_vllm_pp`, each with
//! `pipeline_chunked_prefill`. A stage model may size what it sends to the
//! next stage itself (`pipeline_send_bytes`); otherwise a microbatch carries
//! its tokens times the layout's activation bytes per token.
//! The arch builds every stage's model once; the stage models are shared across
//! replicas. The head sizes the pipeline's KV from the arch's
//! `pipeline_kv_cache_layout`: the most constrained stage's cache. Its host
//! tiers store per GPU what `TierBytes::of_pipeline` folds from the stages'
//! layouts.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, ensure, Context};

use crate::arch::build as arch_build;
use crate::arch::contract::IterwiseUnifiedModel;
use crate::arch::kv_layout::KvCacheLayout;
use crate::arch::IterArchSel;
use crate::common::{Fabric, SharedRequests};
use crate::deployment::config::PpConfig;
use crate::orchestrator::{
    Flow, PlacementPolicy, PpFlow, PpPlacement, PpStagePoolConfig, PP_STAGE_POOL,
};
use crate::timing::kernels::{P2pIntraKernel, P2pIntraKernelConfig};
use crate::timing::PerfApiBridge;
use crate::worker::kv::TierBytes;
use crate::worker::{
    build_pipeline_head_worker, build_pipeline_head_worker_with_back, build_pipeline_stage_worker,
    resolve_prefix_cache_config, CostSource, IterWorker, IterWorkerSel, PipelineHeadEvent,
    PipelineHeadMsg, PipelineLayout, PrefixCacheMode, PrefixCachePolicy, WorkerConfig,
};

use super::Deployment;

pub struct PpDeployment;

/// Every stage's dotted-leaf prefix (e.g. `pp.embedding`).
const MODEL_NAME: &str = "pp";
/// Pool tag on every stage's GPU and cost log.
const STAGE_POOL_TAG: &str = "stage";

impl Deployment for PpDeployment {
    const NAME: &'static str = "pp";
    type Config = PpConfig;

    fn build(
        cfg: &PpConfig,
        bridge: &PerfApiBridge,
        store: SharedRequests,
    ) -> anyhow::Result<Box<dyn Flow>> {
        let pool = &cfg.pools.stage;
        ensure!(
            pool.groups.len() == 1,
            "pp: only a single homogeneous group is supported (got {})",
            pool.groups.len()
        );
        let g = &pool.groups[0];
        let worker_config = worker_config(cfg, &g.worker, g.arch.max_model_len().ok())?;
        let gpu_name = g.gpu.clone();
        let log_dir = Some(cfg.io.log_dir.clone());
        let placement = match pool.placement {
            PlacementPolicy::LeastQueued => PpPlacement::LeastQueued,
            PlacementPolicy::RoundRobin => PpPlacement::RoundRobin,
            PlacementPolicy::LeastWorkAhead => PpPlacement::LeastWorkAhead,
        };
        let model_spec = g.arch.model();
        let _scope =
            bridge.with_backend_overrides(STAGE_POOL_TAG, cfg.backends.get(STAGE_POOL_TAG));

        match &g.arch {
            sel @ IterArchSel::MinimaxM4Pp {
                max_batch_tokens, ..
            } => {
                ensure!(
                    worker_config.external_decode,
                    "MiniMax-M4 PP requires external_decode for prefill-only operation"
                );
                ensure!(
                    worker_config.max_batch_tokens.unwrap_or(0) <= *max_batch_tokens,
                    "PP worker budget exceeds the MiniMax-M4 arch budget"
                );
                let pipeline = arch_build::minimax_m4_pp(sel, &gpu_name, MODEL_NAME, bridge)?;
                assemble_local_pipeline(
                    pipeline.stages(),
                    pipeline.activation_bytes_per_token(),
                    pipeline.pipeline_kv_cache_layout(),
                    pipeline.pipeline_kv_shares(),
                    worker_config
                        .max_batch_tokens
                        .filter(|_| pipeline.stages().len() > 1)
                        .map(|rows| u64::from(rows) * pipeline.activation_bytes_per_token()),
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    g.replicas,
                    placement,
                    bridge,
                )
            }
            sel @ IterArchSel::ErgoVllmMxfp4Pp { .. } => {
                let pipeline = arch_build::ergo_vllm_mxfp4_pp(sel, &gpu_name, MODEL_NAME, bridge)?;
                assemble_local_pipeline(
                    pipeline.stages(),
                    pipeline.activation_bytes_per_token(),
                    pipeline.pipeline_kv_cache_layout(),
                    pipeline.pipeline_kv_shares(),
                    None,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    g.replicas,
                    placement,
                    bridge,
                )
            }
            IterArchSel::Glm52VllmNvfp4PpDsaMoe {
                pp_size,
                max_model_len,
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                ..
            } => {
                let pipeline = arch_build::glm52_vllm_nvfp4_pp_dsa_moe(
                    model_spec,
                    *pp_size,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?;
                let layout = PipelineLayout {
                    depth: pipeline.pp_size(),
                    activation_bytes_per_token: pipeline.activation_bytes_per_token(),
                    tier_bytes: tier_bytes(
                        pipeline
                            .stage_kv_cache_layouts()
                            .map(TierBytes::of_layout)
                            .collect(),
                        &pipeline.pipeline_kv_shares().unique,
                        &worker_config,
                    )?,
                };
                let kv_cache_layout = pipeline.pipeline_kv_cache_layout();
                let kv_shares = pipeline.pipeline_kv_shares();
                let head_model = Arc::clone(&pipeline.stages()[0]);
                let head_store = std::rc::Rc::clone(&store);
                let head_log_dir = log_dir.clone();
                let head_gpu = gpu_name.clone();
                let head_config = worker_config.clone();
                Ok(assemble_pp_flow(
                    pipeline.stages(),
                    store,
                    worker_config,
                    log_dir,
                    gpu_name.clone(),
                    PpStagePoolConfig {
                        replicas: g.replicas,
                        depth: layout.depth,
                        placement,
                    },
                    build_activation_cost(&gpu_name, None, bridge)?,
                    move |id, cluster| {
                        build_pipeline_head_worker(
                            id,
                            STAGE_POOL_TAG,
                            Arc::clone(&head_model),
                            layout,
                            &kv_cache_layout,
                            &kv_shares,
                            std::rc::Rc::clone(&head_store),
                            head_config.clone(),
                            head_log_dir.clone(),
                            PP_STAGE_POOL,
                            &head_gpu,
                            std::rc::Rc::clone(cluster),
                        )
                    },
                ))
            }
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
                let pipeline = arch_build::glm53_flash_vllm_fp8_pp_kda_dsa_moe(
                    model_spec,
                    arch_build::glm53_flash_quant(&g.arch),
                    *pp_size,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    cudagraph_capture_sizes,
                    layer_partition,
                    arch_build::glm53_flash_kernel_path(&g.arch)?,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?;
                let layout = PipelineLayout {
                    depth: pipeline.pp_size(),
                    activation_bytes_per_token: pipeline.activation_bytes_per_token(),
                    tier_bytes: tier_bytes(
                        pipeline
                            .stage_kv_cache_layouts()
                            .map(TierBytes::of_layout)
                            .collect(),
                        &pipeline.pipeline_kv_shares().unique,
                        &worker_config,
                    )?,
                };
                let kv_cache_layout = pipeline.pipeline_kv_cache_layout();
                let kv_shares = pipeline.pipeline_kv_shares();
                let head_model = Arc::clone(&pipeline.stages()[0]);
                let head_store = std::rc::Rc::clone(&store);
                let head_log_dir = log_dir.clone();
                let head_gpu = gpu_name.clone();
                let head_config = worker_config.clone();
                Ok(assemble_pp_flow(
                    pipeline.stages(),
                    store,
                    worker_config,
                    log_dir,
                    gpu_name.clone(),
                    PpStagePoolConfig {
                        replicas: g.replicas,
                        depth: layout.depth,
                        placement,
                    },
                    build_activation_cost(&gpu_name, None, bridge)?,
                    move |id, cluster| {
                        build_pipeline_head_worker(
                            id,
                            STAGE_POOL_TAG,
                            Arc::clone(&head_model),
                            layout,
                            &kv_cache_layout,
                            &kv_shares,
                            std::rc::Rc::clone(&head_store),
                            head_config.clone(),
                            head_log_dir.clone(),
                            PP_STAGE_POOL,
                            &head_gpu,
                            std::rc::Rc::clone(cluster),
                        )
                    },
                ))
            }
            IterArchSel::DeepseekV41VllmPp {
                pp_size,
                layer_partition,
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                max_model_len,
                decoder_swa_bounded_replay,
                max_num_batched_tokens,
                cudagraph_capture_sizes,
                stage_layers,
                cut_handoff,
                engine,
                yoco_keep_tokens,
                engram_fetch,
                deepinfer_max_num_seqs,
                ..
            } => {
                let pipeline = arch_build::deepseek_v41_vllm_pp(
                    model_spec,
                    *pp_size,
                    layer_partition,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    *max_model_len,
                    *decoder_swa_bounded_replay,
                    *max_num_batched_tokens,
                    cudagraph_capture_sizes,
                    stage_layers,
                    *cut_handoff,
                    crate::arch::config::deepseek_v41_dp_engine(
                        *engine,
                        0,
                        *yoco_keep_tokens,
                        *engram_fetch,
                        false,
                        0,
                        *deepinfer_max_num_seqs,
                    )?,
                    *engram_fetch,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?;
                let pipeline = Arc::new(pipeline);
                // Each stage sizes what it sends (`pipeline_send_bytes`); the
                // per-token size is the hidden-state fallback.
                let layout = PipelineLayout {
                    depth: pipeline.pp_size(),
                    activation_bytes_per_token: pipeline.activation_bytes_per_token(),
                    tier_bytes: tier_bytes(
                        pipeline
                            .stages()
                            .iter()
                            .map(|stage| TierBytes::of_layout(&stage.kv_cache_layout()))
                            .collect(),
                        &pipeline.pipeline_kv_shares().unique,
                        &worker_config,
                    )?,
                };
                let kv_cache_layout = pipeline.pipeline_kv_cache_layout();
                let kv_shares = pipeline.pipeline_kv_shares();
                let back_probe = worker_config.back_batching.map(|_| {
                    crate::worker::shared::back_stash::model_probe(Arc::clone(&pipeline), 1)
                });
                let head_model = Arc::clone(&pipeline.stages()[0]);
                let head_store = std::rc::Rc::clone(&store);
                let head_log_dir = log_dir.clone();
                let head_gpu = gpu_name.clone();
                let head_config = worker_config.clone();
                Ok(assemble_pp_flow(
                    pipeline.stages(),
                    store,
                    worker_config,
                    log_dir,
                    gpu_name.clone(),
                    PpStagePoolConfig {
                        replicas: g.replicas,
                        depth: layout.depth,
                        placement,
                    },
                    build_activation_cost(&gpu_name, None, bridge)?,
                    move |id, cluster| {
                        build_pipeline_head_worker_with_back(
                            id,
                            STAGE_POOL_TAG,
                            Arc::clone(&head_model),
                            layout,
                            &kv_cache_layout,
                            &kv_shares,
                            std::rc::Rc::clone(&head_store),
                            head_config.clone(),
                            head_log_dir.clone(),
                            PP_STAGE_POOL,
                            &head_gpu,
                            std::rc::Rc::clone(cluster),
                            back_probe.clone(),
                        )
                    },
                ))
            }
            other => bail!("pp: arch {other:?} has no pipeline-parallel stage model"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_local_pipeline<M: IterwiseUnifiedModel>(
    stages: &[Arc<M>],
    activation_bytes_per_token: u64,
    kv_layout: KvCacheLayout,
    shares: crate::arch::kv_layout::PipelineKvShares,
    max_bytes: Option<u64>,
    store: SharedRequests,
    config: WorkerConfig,
    log_dir: Option<PathBuf>,
    gpu: String,
    replicas: u16,
    placement: PpPlacement,
    bridge: &PerfApiBridge,
) -> anyhow::Result<Box<dyn Flow>> {
    // A stage keeps one KV partition per attention-DP rank; a partition
    // spreads over its rank's attention shards, so each GPU stores and reads
    // that share of the stage's tier bytes.
    let layout = PipelineLayout {
        depth: stages.len() as u16,
        activation_bytes_per_token,
        tier_bytes: tier_bytes(
            shares.stages.iter().map(TierBytes::of_layout).collect(),
            &shares.unique,
            &config,
        )?
        .per_gpu(stages[0].num_attn_shards()),
    };
    let pool = PpStagePoolConfig {
        replicas,
        depth: layout.depth,
        placement,
    };
    let cost = build_activation_cost(&gpu, max_bytes, bridge)?;
    Ok(assemble_pp_flow(
        stages,
        store.clone(),
        config.clone(),
        log_dir.clone(),
        gpu.clone(),
        pool,
        cost,
        move |id, cluster| {
            build_pipeline_head_worker(
                id,
                STAGE_POOL_TAG,
                stages[0].clone(),
                layout,
                &kv_layout,
                &shares,
                store.clone(),
                config.clone(),
                log_dir.clone(),
                PP_STAGE_POOL,
                &gpu,
                cluster.clone(),
            )
        },
    ))
}

/// What each GPU stores in and reads from a host tier, from every stage's
/// bytes: the first stage with the most KV bytes per token, or with
/// `prefix_tier_balanced_load` the stages' means, or with
/// `prefix_tier_unique_bytes` the model's unique per-token bytes (`unique`,
/// each source once) over the stages.
fn tier_bytes(
    stages: Vec<TierBytes>,
    unique: &KvCacheLayout,
    config: &WorkerConfig,
) -> anyhow::Result<TierBytes> {
    let mut bytes = TierBytes::of_stages(&stages, config.prefix_tier_balanced_load);
    if config.prefix_tier_unique_bytes {
        ensure!(
            !config.prefix_tier_balanced_load,
            "pp: prefix_tier_unique_bytes replaces prefix_tier_balanced_load; set one"
        );
        let depth = stages.len().max(1) as u64;
        bytes.per_token = unique.per_token_bytes().div_ceil(depth);
    }
    Ok(bytes)
}
fn worker_config(
    cfg: &PpConfig,
    worker: &IterWorkerSel,
    max_model_len: Option<u32>,
) -> anyhow::Result<WorkerConfig> {
    let IterWorkerSel::PipelineChunkedPrefill {
        attn_gpu_memory_gb,
        max_batch_tokens,
        gpu_time_multiplier,
        balance_decode_microbatches,
        prefill_chunk_alignment,
        pending_order,
        external_decode,
        prefix_tiers,
        back_flush,
        back_flush_k,
        back_rows,
        back_cap,
        extra_in_flight_microbatches,
        back_dispatch,
        dp_placement,
        dp_even_rank_split,
        ..
    } = worker
    else {
        bail!("pp: the stage pool requires worker `pipeline_chunked_prefill`, got {worker:?}");
    };
    // Same default as unified `chunked_prefill`: opportunistic reuse.
    let prefix_cache = resolve_prefix_cache_config(
        "pp",
        PrefixCacheMode::Opportunistic,
        PrefixCachePolicy::Lru,
        None,
        *attn_gpu_memory_gb,
    )?;
    let mut config = WorkerConfig {
        attn_kv_bytes: (*attn_gpu_memory_gb * 1e9) as u64,
        log_output_token_times: cfg.io.log_output_token_times,
        log_stage_transitions: cfg.io.log_stage_transitions,
        kv_log_stride: cfg.io.kv_log_stride,
        cost_log: cfg.io.cost_log_policy()?,
        gpu_time_multiplier: *gpu_time_multiplier,
        max_batch_tokens: Some(*max_batch_tokens),
        pending_order: *pending_order,
        prefix_cache,
        balance_decode_microbatches: *balance_decode_microbatches,
        back_batching: crate::worker::config::back_batching_spec(
            *back_flush,
            *back_flush_k,
            *back_rows,
            *back_cap,
        ),
        pipeline_extra_in_flight: *extra_in_flight_microbatches,
        pipeline_split_back: *back_dispatch
            == crate::worker::config::BackDispatchKind::VirtualStages,
        prefill_chunk_alignment: *prefill_chunk_alignment,
        external_decode: *external_decode,
        max_model_len,
        dp_placement: *dp_placement,
        dp_even_rank_split: *dp_even_rank_split,
        ..WorkerConfig::default()
    };
    worker.kv_accounting().apply("pp", &mut config)?;
    worker.apply_chunked_scheduling("pp", &mut config)?;
    prefix_tiers.apply("pp", &mut config)?;
    config.balanced_retention = worker.balanced_retention("pp")?;
    validate_late_binding(&config)?;
    Ok(config)
}

/// Late binding's own limits: one shared queue ordered by start order or
/// shortest-remaining (no rank key, no cost-class split), and an even rank
/// split that needs it and takes its floor from the even pipeline split.
fn validate_late_binding(config: &WorkerConfig) -> anyhow::Result<()> {
    use crate::worker::admission::{HitsFirst, PrefillSplit};
    use crate::worker::config::DpPlacement;
    let late = config.dp_placement == DpPlacement::LateBinding;
    ensure!(
        !config.dp_even_rank_split || late,
        "pp: dp_even_rank_split needs dp_placement: late-binding"
    );
    ensure!(
        !config.dp_even_rank_split
            || matches!(config.microbatch_budget.split, PrefillSplit::Even { .. }),
        "pp: dp_even_rank_split takes its floor from microbatch_split: even (min_microbatch_tokens)"
    );
    if late {
        ensure!(
            config.prefill_rank.is_none(),
            "pp: dp_placement: late-binding does not support a prefill rank (StartedOrder::Ranked)"
        );
        ensure!(
            config
                .force_schedule
                .is_none_or(|schedule| schedule.hits_first == HitsFirst::Off),
            "pp: dp_placement: late-binding does not support force_schedule_hits_first"
        );
        ensure!(
            config.balanced_retention.is_none() && config.back_batching.is_none(),
            "pp: dp_placement: late-binding does not combine with balanced retention or back batching"
        );
    }
    Ok(())
}

/// Stages of one pipeline share an NVLink domain, so activations move on the
/// profiled `p2p_intra` curve.
fn build_activation_cost(
    gpu_name: &str,
    max_message_bytes: Option<u64>,
    bridge: &PerfApiBridge,
) -> anyhow::Result<CostSource> {
    let kernel = P2pIntraKernel::build(
        "pp_activation_transfer".to_string(),
        P2pIntraKernelConfig {
            backends: vec!["nccl"],
            gpu_name: gpu_name.to_string(),
            fabric: Fabric::Nvlink,
            max_message_bytes,
        },
        bridge,
    )
    .with_context(|| format!("building p2p_intra kernel for PP activations on {gpu_name}"))?;
    Ok(CostSource::IntraKernel(kernel))
}

/// One pipeline flow: `build_head` makes each replica's stage-0 head (its KV
/// store is the arch's choice); every later stage is a follower.
#[allow(clippy::too_many_arguments)]
fn assemble_pp_flow<M, H>(
    stages: &[Arc<M>],
    store: SharedRequests,
    worker_config: WorkerConfig,
    log_dir: Option<PathBuf>,
    gpu_name: String,
    pool_config: PpStagePoolConfig,
    cost: CostSource,
    build_head: impl FnMut(crate::common::WorkerId, &crate::worker::SharedGpuCluster) -> H,
) -> Box<dyn Flow>
where
    M: IterwiseUnifiedModel + 'static,
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent> + 'static,
{
    assert_eq!(stages.len(), usize::from(pool_config.depth));
    let net_log_dir = log_dir.clone();
    let flow = PpFlow::new(
        std::rc::Rc::clone(&store),
        &pool_config,
        cost,
        build_head,
        |id, stage, cluster| {
            build_pipeline_stage_worker(
                id,
                STAGE_POOL_TAG,
                Arc::clone(&stages[usize::from(stage)]),
                std::rc::Rc::clone(&store),
                worker_config.clone(),
                log_dir.clone(),
                PP_STAGE_POOL,
                &gpu_name,
                std::rc::Rc::clone(cluster),
            )
        },
    );
    // Stage-to-stage activation transfers go to `raw/gpu_cluster.parquet`, as
    // PD's KV transfers do, once the workers have registered their groups.
    if let Some(dir) = net_log_dir.as_deref() {
        flow.cluster().borrow_mut().attach_logger(dir);
    }
    Box::new(flow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::kv_layout::KvCachePart;

    #[test]
    fn unique_bytes_spread_the_models_cache_over_the_stages() {
        // Two stages of 712 B/token each (their sources and the copies the
        // other stage computes), 891 B/token unique.
        let stage = || {
            TierBytes::of_layout(&KvCacheLayout::new().with_part(KvCachePart::per_token(
                "kv",
                712,
                crate::arch::kv_layout::KvPrecision::FP8_E4M3,
            )))
        };
        let unique = KvCacheLayout::new().with_part(KvCachePart::per_token(
            "kv",
            891,
            crate::arch::kv_layout::KvPrecision::FP8_E4M3,
        ));
        let config = |unique_bytes, balanced_load| WorkerConfig {
            prefix_tier_unique_bytes: unique_bytes,
            prefix_tier_balanced_load: balanced_load,
            ..WorkerConfig::default()
        };
        let per_token = |config: &WorkerConfig| {
            tier_bytes(vec![stage(), stage()], &unique, config).map(|bytes| bytes.per_token)
        };
        assert_eq!(per_token(&config(false, false)).unwrap(), 712);
        assert_eq!(per_token(&config(true, false)).unwrap(), 446);
        assert!(per_token(&config(true, true)).is_err());
    }

    #[test]
    fn late_binding_rejects_the_options_it_does_not_compose_with() {
        use crate::worker::admission::{ForceSchedule, HitsFirst, MicrobatchBudget, PrefillSplit};
        use crate::worker::config::DpPlacement;
        let even = MicrobatchBudget {
            split: PrefillSplit::Even { min_tokens: 512 },
            ..MicrobatchBudget::default()
        };
        let late = || WorkerConfig {
            dp_placement: DpPlacement::LateBinding,
            microbatch_budget: even,
            ..WorkerConfig::default()
        };
        assert!(validate_late_binding(&late()).is_ok());
        assert!(validate_late_binding(&WorkerConfig {
            dp_even_rank_split: true,
            ..late()
        })
        .is_ok());
        // The even rank split needs late binding and the even split.
        assert!(validate_late_binding(&WorkerConfig {
            dp_even_rank_split: true,
            microbatch_budget: even,
            ..WorkerConfig::default()
        })
        .is_err());
        assert!(validate_late_binding(&WorkerConfig {
            dp_even_rank_split: true,
            microbatch_budget: MicrobatchBudget::default(),
            ..late()
        })
        .is_err());
        // Hits-first forcing reads the per-rank retained prefix late binding
        // gives up.
        assert!(validate_late_binding(&WorkerConfig {
            force_schedule: Some(ForceSchedule {
                after: crate::common::Time::from_ms(10.0),
                hits_first: HitsFirst::Always,
            }),
            ..late()
        })
        .is_err());
        assert!(validate_late_binding(&WorkerConfig {
            force_schedule: Some(ForceSchedule {
                after: crate::common::Time::from_ms(10.0),
                hits_first: HitsFirst::Off,
            }),
            ..late()
        })
        .is_ok());
    }
}
