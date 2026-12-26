//! `pp` deployment — pipeline parallelism. One `stage` pool; each replica is one
//! pipeline whose workers are its stages, each on the stage model's
//! `gpus_per_replica` GPUs. Stage 0 admits requests and owns the pipeline's KV,
//! one partition per attention-DP rank of the stage (`num_attn_dp_groups`);
//! later stages pull activations over NVLink and compute their layers.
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
use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::kv_layout::{KvCacheLayout, PipelineKvShares};
use crate::arch::IterArchSel;
use crate::common::{Fabric, SharedRequests};
use crate::deployment::config::{IoSpec, PpConfig};
use crate::orchestrator::{
    Flow, PlacementPolicy, PpFlow, PpPlacement, PpStagePoolConfig, PP_STAGE_POOL,
};
use crate::timing::kernels::{P2pIntraKernel, P2pIntraKernelConfig};
use crate::timing::PerfApiBridge;
use crate::worker::kv::TierBytes;
use crate::worker::shared::back_stash::BackProbe;
use crate::worker::{
    build_pipeline_head_worker, build_pipeline_stage_worker, resolve_prefix_cache_config,
    CostSource, IterWorker, IterWorkerSel, PipelineHeadEvent, PipelineHeadMsg, PipelineLayout,
    PrefixCacheMode, PrefixCachePolicy, WorkerConfig,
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
        if let IterWorkerSel::PipelineChunkedPrefill {
            pd_release: Some(_),
            ..
        } = &g.worker
        {
            bail!(
                "pp: pd_release applies to a pd deployment's pipeline prefill pool; a pp \
                 pipeline decodes its own requests"
            );
        }
        if let IterWorkerSel::PipelineChunkedPrefill {
            writeback_target,
            writeback_payload,
            ..
        } = &g.worker
        {
            ensure!(
                writeback_target.is_none() && writeback_payload.is_none(),
                "pp: writeback_target and writeback_payload apply to a pd deployment's \
                 pipeline prefill pool; a pp pipeline decodes its own requests"
            );
        }
        let worker_config = worker_config(
            &cfg.io,
            &g.worker,
            g.arch.max_model_len().ok(),
            &g.gpu,
            bridge,
        )?;
        let gpu_name = g.gpu.clone();
        let log_dir = Some(cfg.io.log_dir.clone());
        let placement = match pool.placement {
            PlacementPolicy::LeastQueued => PpPlacement::LeastQueued,
            PlacementPolicy::RoundRobin => PpPlacement::RoundRobin,
            PlacementPolicy::LeastWorkAhead => PpPlacement::LeastWorkAhead,
        };
        let _scope =
            bridge.with_backend_overrides(STAGE_POOL_TAG, cfg.backends.get(STAGE_POOL_TAG));
        build_pipeline(
            &g.arch,
            &gpu_name,
            MODEL_NAME,
            bridge,
            &worker_config,
            || (),
            AssemblePipelines {
                store,
                worker_config: worker_config.clone(),
                log_dir,
                gpu_name: gpu_name.clone(),
                replicas: g.replicas,
                placement,
                bridge,
            },
        )
    }
}

/// A built pipeline, whatever its arch: the stage models, the head's sizing and
/// each stage's own cache (what a PD hand-off sends).
pub(super) struct BuiltPipeline<S> {
    pub(super) stages: Vec<Arc<S>>,
    pub(super) layout: PipelineLayout,
    /// Each stage's KV cache layout, in stage order.
    pub(super) stage_layouts: Vec<KvCacheLayout>,
    /// The head's KV: the most constrained stage's cache.
    pub(super) kv_cache_layout: KvCacheLayout,
    pub(super) kv_shares: PipelineKvShares,
    /// The whole pipeline's back-pass probe, when the arch batches it.
    pub(super) back_probe: Option<BackProbe>,
    /// The most one link carries in a stage-to-stage hop ([`max_hop_bytes`]).
    pub(super) max_hop_bytes: Option<u64>,
}

/// The bytes one link carries when a stage sends on the largest microbatch the
/// worker forms: every attention-DP rank's `max_batch_tokens` filled by one
/// fresh prompt, over the busiest hop. A stage sizes its own transfer
/// (`pipeline_send_bytes`), else it sends `activation_bytes_per_token` a row,
/// and the cluster spreads it evenly over the stage's GPUs, as at run time.
/// `None` without a hop or a budget.
fn max_hop_bytes<S: IterwiseUnifiedModel>(
    stages: &[Arc<S>],
    activation_bytes_per_token: u64,
    max_batch_tokens: Option<u32>,
) -> Option<u64> {
    let tokens = max_batch_tokens?;
    let (_, senders) = stages.split_last()?;
    senders
        .iter()
        .map(|stage| {
            let ranks = usize::from(stage.num_attn_dp_groups().max(1));
            let batch = UnifiedArchInput {
                groups: vec![
                    ArchGroupInput {
                        batch_tokens: tokens,
                        prefill_tokens: tokens,
                        prefill_chunk_pairs: vec![(0, tokens)],
                        total_kv_len: tokens,
                        ..ArchGroupInput::default()
                    };
                    ranks
                ],
                ..UnifiedArchInput::default()
            };
            let bytes = stage
                .check_input(&batch)
                .ok()
                .and_then(|()| stage.pipeline_send_bytes(&batch))
                .unwrap_or(u64::from(tokens) * ranks as u64 * activation_bytes_per_token);
            bytes.div_ceil(u64::from(stage.gpus_per_replica().max(1)))
        })
        .max()
}

/// What to do with a [`BuiltPipeline`]: generic over the stage model, so a pp
/// deployment and a pd deployment's prefill pool take any pipeline arch alike.
pub(super) trait PipelineVisitor {
    type Out;
    fn visit<S: IterwiseUnifiedModel + 'static>(
        self,
        pipeline: BuiltPipeline<S>,
    ) -> anyhow::Result<Self::Out>;
}

/// Build the pipeline-parallel stage models of `arch` and hand them to
/// `visitor`. Fails for an arch with no pipeline-parallel stage model.
/// `scope` is held while the stages are built (a pool's backend overrides)
/// and dropped before `visitor` runs.
pub(super) fn build_pipeline<V: PipelineVisitor, G>(
    arch: &IterArchSel,
    gpu_name: &str,
    model_name: &str,
    bridge: &PerfApiBridge,
    worker_config: &WorkerConfig,
    scope: impl FnOnce() -> G,
    visitor: V,
) -> anyhow::Result<V::Out> {
    let model_spec = arch.model();
    let guard = scope();
    // Every arch whose stages expose `stage_kv_cache_layouts`.
    macro_rules! visit_pipeline {
        ($pipeline:expr) => {{
            let pipeline = $pipeline;
            let stage_layouts: Vec<KvCacheLayout> =
                pipeline.stage_kv_cache_layouts().cloned().collect();
            let kv_shares = pipeline.pipeline_kv_shares();
            drop(guard);
            visitor.visit(BuiltPipeline {
                max_hop_bytes: max_hop_bytes(
                    pipeline.stages(),
                    pipeline.activation_bytes_per_token(),
                    worker_config.max_batch_tokens,
                ),
                stages: pipeline.stages().to_vec(),
                layout: PipelineLayout {
                    depth: pipeline.pp_size(),
                    activation_bytes_per_token: pipeline.activation_bytes_per_token(),
                    tier_bytes: tier_bytes(
                        stage_layouts.iter().map(TierBytes::of_layout).collect(),
                        &kv_shares.unique,
                        worker_config,
                    )?,
                },
                stage_layouts,
                kv_cache_layout: pipeline.pipeline_kv_cache_layout(),
                kv_shares,
                back_probe: None,
            })
        }};
    }
    match arch {
        sel @ IterArchSel::MinimaxM4Pp { .. } => {
            visit_pipeline!(arch_build::minimax_m4_pp(
                sel, gpu_name, model_name, bridge
            )?)
        }
        sel @ IterArchSel::ErgoVllmMxfp4Pp { .. } => {
            visit_pipeline!(arch_build::ergo_vllm_mxfp4_pp(
                sel, gpu_name, model_name, bridge
            )?)
        }
        IterArchSel::Glm52VllmNvfp4PpDsaMoe {
            pp_size,
            max_model_len,
            routing,
            routing_seed,
            expert_popularity_file,
            token_corpus_file,
            ..
        } => visit_pipeline!(arch_build::glm52_vllm_nvfp4_pp_dsa_moe(
            model_spec,
            *pp_size,
            *max_model_len,
            *routing,
            *routing_seed,
            expert_popularity_file.as_deref(),
            token_corpus_file.as_deref(),
            gpu_name,
            model_name,
            bridge,
        )?),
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
        } => visit_pipeline!(arch_build::glm53_flash_vllm_fp8_pp_kda_dsa_moe(
            model_spec,
            arch_build::glm53_flash_quant(arch),
            *pp_size,
            *max_model_len,
            *routing,
            *routing_seed,
            expert_popularity_file.as_deref(),
            token_corpus_file.as_deref(),
            cudagraph_capture_sizes,
            layer_partition,
            arch_build::glm53_flash_kernel_path(arch)?,
            gpu_name,
            model_name,
            bridge,
        )?),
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
            let pipeline = Arc::new(arch_build::deepseek_v41_vllm_pp(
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
                gpu_name,
                model_name,
                bridge,
            )?);
            // Each stage sizes what it sends (`pipeline_send_bytes`); the
            // per-token size is the hidden-state fallback.
            let stage_layouts: Vec<KvCacheLayout> = pipeline
                .stages()
                .iter()
                .map(|stage| stage.kv_cache_layout())
                .collect();
            let kv_shares = pipeline.pipeline_kv_shares();
            drop(guard);
            visitor.visit(BuiltPipeline {
                max_hop_bytes: max_hop_bytes(
                    pipeline.stages(),
                    pipeline.activation_bytes_per_token(),
                    worker_config.max_batch_tokens,
                ),
                stages: pipeline.stages().to_vec(),
                layout: PipelineLayout {
                    depth: pipeline.pp_size(),
                    activation_bytes_per_token: pipeline.activation_bytes_per_token(),
                    tier_bytes: tier_bytes(
                        stage_layouts.iter().map(TierBytes::of_layout).collect(),
                        &kv_shares.unique,
                        worker_config,
                    )?,
                },
                stage_layouts,
                kv_cache_layout: pipeline.pipeline_kv_cache_layout(),
                kv_shares,
                back_probe: worker_config.back_batching.map(|_| {
                    crate::worker::shared::back_stash::model_probe(Arc::clone(&pipeline), 1)
                }),
            })
        }
        other => bail!("pp: arch {other:?} has no pipeline-parallel stage model"),
    }
}

/// A pp deployment's flow: `replicas` pipelines of the built stages, each
/// head admitting and decoding its own requests.
struct AssemblePipelines<'a> {
    store: SharedRequests,
    worker_config: WorkerConfig,
    log_dir: Option<PathBuf>,
    gpu_name: String,
    replicas: u16,
    placement: PpPlacement,
    bridge: &'a PerfApiBridge,
}

impl PipelineVisitor for AssemblePipelines<'_> {
    type Out = Box<dyn Flow>;

    fn visit<S: IterwiseUnifiedModel + 'static>(
        self,
        pipeline: BuiltPipeline<S>,
    ) -> anyhow::Result<Box<dyn Flow>> {
        let BuiltPipeline {
            stages,
            layout,
            kv_cache_layout,
            kv_shares,
            back_probe,
            max_hop_bytes,
            ..
        } = pipeline;
        let head_model = Arc::clone(&stages[0]);
        let head_store = std::rc::Rc::clone(&self.store);
        let head_log_dir = self.log_dir.clone();
        let head_gpu = self.gpu_name.clone();
        let head_config = self.worker_config.clone();
        Ok(assemble_pp_flow(
            &stages,
            self.store,
            self.worker_config,
            self.log_dir,
            self.gpu_name.clone(),
            PpStagePoolConfig {
                replicas: self.replicas,
                depth: layout.depth,
                placement: self.placement,
            },
            build_activation_cost(&self.gpu_name, max_hop_bytes, self.bridge)?,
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
                    back_probe.clone(),
                )
            },
        ))
    }
}

/// What each GPU stores in and reads from a host tier, from every stage's
/// bytes: the first stage with the most KV bytes per token, or with
/// `prefix_tier_balanced_load` the stages' means, or with
/// `prefix_tier_unique_bytes` the model's unique per-token bytes (`unique`,
/// each source once) over the stages.
pub(super) fn tier_bytes(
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
/// The stage workers' config of a `pipeline_chunked_prefill` selector: a pp
/// deployment's pipelines, or a pd deployment's prefill pipelines.
pub(super) fn worker_config(
    io: &IoSpec,
    worker: &IterWorkerSel,
    max_model_len: Option<u32>,
    gpu_name: &str,
    bridge: &PerfApiBridge,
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
        log_output_token_times: io.log_output_token_times,
        log_stage_transitions: io.log_stage_transitions,
        kv_log_stride: io.kv_log_stride,
        cost_log: io.cost_log_policy()?,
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
    // Balanced retention prices its pull on this GPU's copy engine.
    config.balanced_retention = worker.balanced_retention("pp", gpu_name, bridge)?;
    validate_late_binding("pp", &config)?;
    Ok(config)
}

/// Late binding's limits (`admission/late_binding.rs`): one shared queue
/// ordered by start order or shortest-remaining (no rank key, no cost-class
/// split), host-tier reads unstaged, and of the PD options only the hand-off
/// itself (`pd_release`). The write-back and early hand-off land a context on
/// the rank that held it, which late binding does not track, and keeping
/// prefix copies duplicates what it moves. The even rank split needs late
/// binding and takes its floor from the even pipeline split. The PD
/// deployment calls this again once it set its fields.
pub(crate) fn validate_late_binding(owner: &str, config: &WorkerConfig) -> anyhow::Result<()> {
    use crate::worker::admission::{HitsFirst, PrefillSplit};
    use crate::worker::config::DpPlacement;
    let late = config.dp_placement == DpPlacement::LateBinding;
    ensure!(
        !config.dp_even_rank_split || late,
        "{owner}: dp_even_rank_split needs dp_placement: late-binding"
    );
    ensure!(
        !config.dp_even_rank_split
            || matches!(config.microbatch_budget.split, PrefillSplit::Even { .. }),
        "{owner}: dp_even_rank_split takes its floor from microbatch_split: even \
         (min_microbatch_tokens)"
    );
    if !late {
        return Ok(());
    }
    let rejects = [
        (config.prefill_rank.is_some(), "a prefill rank"),
        (
            config
                .force_schedule
                .is_some_and(|schedule| schedule.hits_first != HitsFirst::Off),
            "force_schedule_hits_first",
        ),
        (config.balanced_retention.is_some(), "balanced retention"),
        (config.back_batching.is_some(), "back batching"),
        (
            config.prefix_tier_loading_area > 0.0,
            "staged loading (prefix_tier_loading_area)",
        ),
        (
            config.prefix_tier_keep_prefix_copies,
            "prefix_tier_keep_prefix_copies",
        ),
        (config.pd_writeback, "the PD write-back (writeback_target)"),
        (config.pd_early_handoff, "the PD early hand-off"),
    ];
    for (set, option) in rejects {
        ensure!(
            !set,
            "{owner}: dp_placement: late-binding does not combine with {option}"
        );
    }
    Ok(())
}

/// Stages of one pipeline share an NVLink domain, so activations move on the
/// profiled `p2p_intra` curve, measured up to their largest hop.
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
    H: IterWorker<Msg = PipelineHeadMsg, Event = PipelineHeadEvent>
        + crate::worker::PipelineSendGroup
        + 'static,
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
        let check = |config: WorkerConfig| validate_late_binding("pp", &config);
        assert!(check(late()).is_ok());
        assert!(check(WorkerConfig {
            dp_even_rank_split: true,
            ..late()
        })
        .is_ok());
        // The PD hand-off itself composes (`pd_release`).
        assert!(check(WorkerConfig {
            pd_handoff: Some(crate::worker::config::PdRelease::default()),
            ..late()
        })
        .is_ok());
        // The even rank split needs late binding and the even split.
        assert!(check(WorkerConfig {
            dp_even_rank_split: true,
            microbatch_budget: even,
            ..WorkerConfig::default()
        })
        .is_err());
        assert!(check(WorkerConfig {
            dp_even_rank_split: true,
            microbatch_budget: MicrobatchBudget::default(),
            ..late()
        })
        .is_err());
        let force = |hits_first| {
            Some(ForceSchedule {
                after: crate::common::Time::from_ms(10.0),
                hits_first,
            })
        };
        assert!(check(WorkerConfig {
            force_schedule: force(HitsFirst::Off),
            ..late()
        })
        .is_ok());
        let rejected = [
            WorkerConfig {
                force_schedule: force(HitsFirst::Always),
                ..late()
            },
            WorkerConfig {
                prefix_tier_loading_area: 0.25,
                ..late()
            },
            WorkerConfig {
                prefix_tier_keep_prefix_copies: true,
                ..late()
            },
            WorkerConfig {
                pd_writeback: true,
                ..late()
            },
            WorkerConfig {
                pd_early_handoff: true,
                ..late()
            },
            WorkerConfig {
                back_batching: crate::worker::config::back_batching_spec(
                    crate::worker::config::BackFlushKind::EveryStep,
                    0,
                    Default::default(),
                    Default::default(),
                ),
                ..late()
            },
        ];
        for config in rejected {
            let error = check(config).unwrap_err().to_string();
            assert!(error.contains("late-binding does not combine"), "{error}");
        }
        // Off, none of these matter here.
        assert!(check(WorkerConfig {
            pd_writeback: true,
            prefix_tier_loading_area: 0.25,
            ..WorkerConfig::default()
        })
        .is_ok());
    }

    #[test]
    fn the_largest_hop_is_a_full_microbatch_of_the_stage_before() {
        use crate::test_helpers::FakeModel;
        let stages = |n: usize| vec![Arc::new(FakeModel::for_ms(1.0)); n];
        // One GPU a stage: GLM-5.3-Flash's 32 KiB a row at a 32768-row budget.
        assert_eq!(
            max_hop_bytes(&stages(4), 32_768, Some(32_768)),
            Some(1 << 30)
        );
        // Four ranks fill their own budgets and send over a link each.
        let dp4 = vec![Arc::new(FakeModel::with_dp_groups(1.0, 4)); 2];
        assert_eq!(
            max_hop_bytes(&dp4, 3 * 2 * 7168, Some(8192)),
            Some(352_321_536)
        );
        // Nothing to size: no next stage, or no budget.
        assert_eq!(max_hop_bytes(&stages(1), 32_768, Some(32_768)), None);
        assert_eq!(max_hop_bytes(&stages(4), 32_768, None), None);
    }
}
