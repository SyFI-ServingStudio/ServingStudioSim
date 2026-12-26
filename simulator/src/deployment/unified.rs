//! `unified` deployment — one worker type runs the whole model per iteration
//! (co-located attention + FFN), in one homogeneous `main` pool.
//!
//! `build` reads the structured `UnifiedConfig`: a single pool (`main`) with one
//! homogeneous group. The arch is selected by its explicit tag (NO `tp_size`
//! dispatch; see the L4/L6 design). Wired arms are
//! `llama3_dense` + `barebone`, `llama3_dense_tp` + `barebone`,
//! `llama3_dp_attn_tp_ffn` + `hp_unified`, and `qwen3_moe_dp_attn_ep_ffn` +
//! `hp_unified`, `glm52_vllm_dsa_moe` + `hp_unified`, and
//! `glm52_vllm_nvfp4_dsa_moe` + either `hp_unified` or `chunked_prefill`,
//! `glm52_vllm_nvfp4_dsa_moe_speculative` + `speculative`, and
//! `glm52_sglang_nvfp4_tp_dsa_moe` + `chunked_prefill`, and `deepseek_v4_vllm`
//! / `deepseek_v41_vllm` + either `hp_unified` or `chunked_prefill`. GLM's TP1 local
//! attention uses one independent KV/input partition per EP rank; the worker
//! shells and mutable request/KV lifecycle are unchanged. Each wired arm
//! monomorphizes its concrete model/worker pair and
//! erases to `Box<dyn Flow>` — the single `dyn` point (the cost path is
//! `dyn`-free, L4 §4.1).
//!
//! The speculative pair is the one arm whose model does not implement
//! `IterwiseUnifiedModel` at all — it implements `SpeculativeUnifiedModel`
//! instead — which is why neither `assemble_flow` nor `UnifiedWorkerFactory`
//! names an L4 contract on `M`. The recipe each arm passes already does.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, ensure};

use crate::arch::build as arch_build;
use crate::arch::contract::{IterwiseUnifiedModel, SpeculativeUnifiedModel};
use crate::arch::{Glm52MtpMode, IterArchSel};
use crate::common::{PoolId, SharedRequests};
use crate::deployment::UnifiedConfig;
use crate::orchestrator::common::WorkerBuildFn;
use crate::orchestrator::{
    DpPlacementPolicy, Flow, PlacementPolicy, SimpleDpConfig, SimpleDpFlow, SimpleDpPoolConfig,
    UnifiedWorkerFactory,
};
use crate::timing::PerfApiBridge;
use crate::worker::config::PrefixTierSpec;
use crate::worker::{
    build_barebone_worker, build_chunked_prefill_worker, build_hp_worker, build_speculative_worker,
    resolve_prefix_cache_config, BatchPolicy, DpPlacement, IterWorker, IterWorkerSel,
    KvAdmissionConfig, PrefixCacheMode, PrefixCachePolicy, WorkerConfig,
};

use super::Deployment;

pub struct UnifiedDeployment;

impl Deployment for UnifiedDeployment {
    const NAME: &'static str = "unified";
    type Config = UnifiedConfig;

    fn build(
        cfg: &UnifiedConfig,
        bridge: &PerfApiBridge,
        store: SharedRequests,
    ) -> anyhow::Result<Box<dyn Flow>> {
        // Single homogeneous group only (heterogeneous `groups` is parse-only).
        let pool = &cfg.pools.main;
        ensure!(
            pool.groups.len() == 1,
            "unified: only a single homogeneous group is supported (got {})",
            pool.groups.len()
        );
        let g = &pool.groups[0];

        // Model dims load from JSON (arch-independent, §4); `sim_num_layers` /
        // `num_layers` truncation must apply BEFORE build_configs. Loaded per-arm
        // because dense and MoE archs deserialize different field sets — dense
        // archs read `ModelCfg`, the MoE arch reads `MoeModelCfg`.
        let model_spec = g.arch.model();

        let worker_config =
            colocated_worker_config("unified", &g.worker, g.arch.max_model_len().ok(), &cfg.io)?;

        let dp_cfg = SimpleDpConfig {
            dp_pool: SimpleDpPoolConfig {
                pool: PoolId(0),
                num_workers: g.replicas,
                placement: placement_into(pool.placement)?,
                sticky_sessions: worker_config.sticky_sessions(),
            },
        };
        let log_dir: Option<PathBuf> = Some(cfg.io.log_dir.clone());
        let gpu_name = g.gpu.clone();

        // Scope the single pool `main` over the whole arch match: one call
        // activates its backend overrides (run) and tags it for the enumerate walk
        // (emit). Every arm's `arch_build::*` threads the same `bridge`; the guard
        // restores both on drop (end of `build`, or an early `?`).
        let _scope = bridge.with_backend_overrides("main", cfg.backends.get("main"));

        // Arch selected by explicit tag; each arm builds its concrete model via
        // the shared `arch::build` builders (the same ones the `pd` deployment and
        // the offline `timing-predict` path use), validates the paired worker
        // tag, and erases via assemble_flow. dense / dense_tp run on the
        // single-group barebone worker; the DP-attn / MoE archs run on the
        // multi-group hp_unified worker (one KV partition state per DP shard).
        match &g.arch {
            // 30 GDN layers of per-request recurrent state and 10 GQA layers of
            // per-token KV share one attention budget through the arch's KV
            // layout.
            IterArchSel::Qwen36Local {
                routing,
                routing_seed,
                expert_popularity_file,
                ..
            } => {
                ensure_barebone_or_chunked_worker("Qwen3.6 local", &g.worker)?;
                let model = Arc::new(arch_build::qwen36_local(
                    model_spec,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_barebone_or_chunked_flow(
                    "Qwen3.6 local",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            // Like Qwen3.6: 34 KDA layers of per-request recurrent state (fp32
            // SSM + conv window) and 11 DSA layers of per-token MLA latent +
            // kpool index cache share one attention budget.
            IterArchSel::Glm53FlashVllmFp8KdaDsaMoe {
                tp_size,
                enable_expert_parallel,
                max_model_len,
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                cudagraph_capture_sizes,
                ..
            }
            | IterArchSel::Glm53FlashVllmNvfp4KdaDsaMoe {
                tp_size,
                enable_expert_parallel,
                max_model_len,
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                cudagraph_capture_sizes,
                ..
            } => {
                ensure_barebone_or_chunked_worker("GLM-5.3-Flash vLLM", &g.worker)?;
                let model = Arc::new(arch_build::glm53_flash_vllm_fp8_kda_dsa_moe(
                    model_spec,
                    arch_build::glm53_flash_quant(&g.arch),
                    *tp_size,
                    *enable_expert_parallel,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    cudagraph_capture_sizes,
                    arch_build::glm53_flash_kernel_path(&g.arch)?,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_barebone_or_chunked_flow(
                    "GLM-5.3-Flash vLLM",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            // Same hybrid KV as the TP arch, held per DP rank: each rank's
            // partition charges its own requests' MLA/kpool KV and KDA state.
            IterArchSel::Glm53FlashVllmFp8DpAttnEpMoe {
                ep_size,
                max_model_len,
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                cudagraph_capture_sizes,
                ..
            }
            | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoe {
                ep_size,
                max_model_len,
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                cudagraph_capture_sizes,
                ..
            } => {
                // Barebone holds one partition, not one per rank.
                ensure_chunked_prefill_worker("GLM-5.3-Flash vLLM DP-attention/EP", &g.worker)?;
                let model = Arc::new(arch_build::glm53_flash_vllm_fp8_dp_attn_ep_moe(
                    model_spec,
                    arch_build::glm53_flash_quant(&g.arch),
                    *ep_size,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    cudagraph_capture_sizes,
                    arch_build::glm53_flash_kernel_path(&g.arch)?,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_barebone_or_chunked_flow(
                    "GLM-5.3-Flash vLLM DP-attention/EP",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            IterArchSel::Llama3Dense { .. } => {
                ensure_barebone(&g.worker)?;
                let model = Arc::new(arch_build::dense(
                    model_spec, &gpu_name, MODEL_NAME, bridge,
                )?);
                Ok(assemble_flow(
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    build_barebone_worker,
                ))
            }
            IterArchSel::Llama3DenseTp { tp_size, .. } => {
                ensure_barebone(&g.worker)?;
                let model = Arc::new(arch_build::dense_tp(
                    model_spec, *tp_size, &gpu_name, MODEL_NAME, bridge,
                )?);
                Ok(assemble_flow(
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    build_barebone_worker,
                ))
            }
            IterArchSel::Llama3DpAttnTpFfn {
                attn_tp_size,
                ffn_tp_size,
                ..
            } => {
                ensure_hp_unified(&g.worker)?;
                let model = Arc::new(arch_build::dp_attn_tp_ffn(
                    model_spec,
                    *attn_tp_size,
                    *ffn_tp_size,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                Ok(assemble_flow(
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    build_hp_worker,
                ))
            }
            IterArchSel::Qwen3MoeDpAttnEpFfn {
                attn_tp_size,
                ep_size,
                hp_size,
                nvl_num_gpu,
                routing,
                routing_seed,
                expert_popularity_file,
                ..
            } => {
                ensure_hp_unified(&g.worker)?;
                let model = Arc::new(arch_build::qwen3_moe(
                    model_spec,
                    *attn_tp_size,
                    *ep_size,
                    *hp_size,
                    *nvl_num_gpu,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                Ok(assemble_flow(
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    build_hp_worker,
                ))
            }
            IterArchSel::Qwen3MoeFp8DpAttnEpFfn {
                attn_tp_size,
                ep_size,
                hp_size,
                nvl_num_gpu,
                routing,
                routing_seed,
                expert_popularity_file,
                ..
            } => {
                ensure_hp_unified(&g.worker)?;
                let model = Arc::new(arch_build::qwen3_moe_fp8(
                    model_spec,
                    *attn_tp_size,
                    *ep_size,
                    *hp_size,
                    *nvl_num_gpu,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                Ok(assemble_flow(
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    build_hp_worker,
                ))
            }
            IterArchSel::Qwen3VllmMoeDpAttnEpFfn {
                attn_tp_size,
                ep_size,
                hp_size,
                nvl_num_gpu,
                routing,
                routing_seed,
                expert_popularity_file,
                ..
            } => {
                ensure_hp_unified(&g.worker)?;
                let model = Arc::new(arch_build::qwen3_vllm_moe(
                    model_spec,
                    *attn_tp_size,
                    *ep_size,
                    *hp_size,
                    *nvl_num_gpu,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                Ok(assemble_flow(
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    build_hp_worker,
                ))
            }
            arch @ (IterArchSel::DeepseekV4Vllm {
                routing,
                routing_seed,
                expert_popularity_file,
                ..
            }
            | IterArchSel::DeepseekV4VllmSerialStreams {
                routing,
                routing_seed,
                expert_popularity_file,
                ..
            }) => {
                ensure_hp_or_chunked_worker("DeepSeek-V4", &g.worker)?;
                let serialize_streams =
                    matches!(arch, IterArchSel::DeepseekV4VllmSerialStreams { .. });
                let model = Arc::new(arch_build::deepseek_v4_vllm(
                    model_spec,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    serialize_streams,
                    chunk_tokens(&g.worker),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_hp_or_chunked_flow(
                    "DeepSeek-V4",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            arch @ (IterArchSel::DeepseekV41Vllm {
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                decoder_swa_bounded_replay,
                max_model_len,
                max_num_batched_tokens,
                cudagraph_capture_sizes,
                ..
            }
            | IterArchSel::DeepseekV41VllmSerialStreams {
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                decoder_swa_bounded_replay,
                max_model_len,
                max_num_batched_tokens,
                cudagraph_capture_sizes,
                ..
            }) => {
                // Pure TP4 attention (one attention group, four replicated KV
                // shards) like the GLM-5.2 SGLang TP4 arch.
                ensure_hp_or_chunked_worker("DeepSeek-V4.1", &g.worker)?;
                let serialize_streams =
                    matches!(arch, IterArchSel::DeepseekV41VllmSerialStreams { .. });
                let model = Arc::new(arch_build::deepseek_v41_vllm(
                    model_spec,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    serialize_streams,
                    *decoder_swa_bounded_replay,
                    *max_model_len,
                    *max_num_batched_tokens,
                    cudagraph_capture_sizes,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_hp_or_chunked_flow(
                    "DeepSeek-V4.1",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            // One KV partition and scheduler per DP rank, like the GLM DP arms.
            IterArchSel::DeepseekV41VllmDpAttnEpMoe {
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                max_model_len,
                decoder_swa_bounded_replay,
                max_num_batched_tokens,
                cudagraph_capture_sizes,
                engine,
                num_redundant_experts,
                yoco_keep_tokens,
                engram_fetch,
                dp_size,
                force_load_balance,
                prefill_chunk_tokens,
                deepinfer_max_num_seqs,
                ..
            } => {
                // Barebone holds one partition, not one per rank.
                ensure_chunked_prefill_worker("DeepSeek-V4.1 vLLM DP/EP", &g.worker)?;
                let model = Arc::new(arch_build::deepseek_v41_vllm_dp_attn_ep_moe(
                    model_spec,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    *max_model_len,
                    *decoder_swa_bounded_replay,
                    *max_num_batched_tokens,
                    cudagraph_capture_sizes,
                    crate::arch::config::deepseek_v41_dp_engine(
                        *engine,
                        *num_redundant_experts,
                        *yoco_keep_tokens,
                        *engram_fetch,
                        *force_load_balance,
                        *prefill_chunk_tokens,
                        *deepinfer_max_num_seqs,
                    )?,
                    *engram_fetch,
                    *dp_size,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_barebone_or_chunked_flow(
                    "DeepSeek-V4.1 vLLM DP4/EP4",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            IterArchSel::Glm52VllmDsaMoe {
                ep_size,
                nvl_num_gpu,
                routing,
                routing_seed,
                mtp_mode,
                expert_popularity_file,
                ..
            } => {
                ensure_hp_unified(&g.worker)?;
                let model = Arc::new(arch_build::glm52_vllm_dsa_moe(
                    model_spec,
                    *ep_size,
                    *nvl_num_gpu,
                    *routing,
                    *routing_seed,
                    *mtp_mode,
                    expert_popularity_file.as_deref(),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                Ok(assemble_flow(
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    build_hp_worker,
                ))
            }
            IterArchSel::Glm52VllmNvfp4DsaMoe {
                ep_size,
                nvl_num_gpu,
                max_model_len,
                routing,
                routing_seed,
                mtp_mode,
                expert_popularity_file,
                token_corpus_file,
                ..
            } => {
                ensure_hp_or_chunked_worker("GLM-4.5 NVFP4", &g.worker)?;
                let model = Arc::new(arch_build::glm52_vllm_nvfp4_dsa_moe(
                    model_spec,
                    *ep_size,
                    *nvl_num_gpu,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    *mtp_mode,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_hp_or_chunked_flow(
                    "GLM-4.5 NVFP4",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            IterArchSel::InklingVllmNvfp4RelAttnMoe {
                tp_size,
                enable_expert_parallel,
                max_model_len,
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                cudagraph_capture_sizes,
                ..
            } => {
                ensure_hp_or_chunked_worker("Inkling NVFP4 vLLM", &g.worker)?;
                let model = Arc::new(arch_build::inkling_vllm_nvfp4_rel_attn_moe(
                    model_spec,
                    *tp_size,
                    *enable_expert_parallel,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    cudagraph_capture_sizes,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_hp_or_chunked_flow(
                    "Inkling NVFP4 vLLM",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            IterArchSel::MimoV2VllmFp8SwaMoe {
                tp_size,
                max_model_len,
                routing,
                routing_seed,
                expert_popularity_file,
                token_corpus_file,
                cudagraph_capture_sizes,
                ..
            } => {
                ensure_hp_or_chunked_worker("MiMo-V2 FP8 vLLM", &g.worker)?;
                let model = Arc::new(arch_build::mimo_v2_vllm_fp8_swa_moe(
                    model_spec,
                    *tp_size,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    cudagraph_capture_sizes,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_hp_or_chunked_flow(
                    "MiMo-V2 FP8 vLLM",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            IterArchSel::Qwen35VllmNvfp4GdnDense {
                max_model_len,
                cudagraph_capture_sizes,
                ..
            } => {
                ensure_hp_or_chunked_worker("Qwen3.5 NVFP4 vLLM", &g.worker)?;
                let model = Arc::new(arch_build::qwen35_vllm_nvfp4_gdn_dense(
                    model_spec,
                    *max_model_len,
                    cudagraph_capture_sizes,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_hp_or_chunked_flow(
                    "Qwen3.5 NVFP4 vLLM",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            sel @ (IterArchSel::MinimaxM4TpAttnEpMoeDspark {
                draft_tokens: 0, ..
            }
            | IterArchSel::MinimaxM4DpAttnEpMoeDspark {
                draft_tokens: 0, ..
            }
            | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark {
                draft_tokens: 0, ..
            }
            | IterArchSel::MinimaxM4CpPrefillEpMoe { .. }) => {
                ensure_chunked_prefill_worker("MiniMax-M4 target", &g.worker)?;
                let model = Arc::new(arch_build::minimax_m4_target(
                    sel, &gpu_name, MODEL_NAME, bridge,
                )?);
                Ok(assemble_flow(
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    build_chunked_prefill_worker,
                ))
            }
            IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative { draft_tokens, .. }
            | IterArchSel::KimiK31VllmNvfp4TpAttnEpMoeDspark { draft_tokens, .. }
            | IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark { draft_tokens, .. }
            | IterArchSel::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative { draft_tokens, .. }
            | IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 { draft_tokens, .. }
            | IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. }
            | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. }
            | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { draft_tokens, .. }
            | IterArchSel::DeepseekV41VllmDspark { draft_tokens, .. }
            | IterArchSel::DeepseekV41VllmDpAttnEpMoeDspark { draft_tokens, .. }
            | IterArchSel::MinimaxM4TpAttnEpMoeDspark { draft_tokens, .. }
            | IterArchSel::MinimaxM4DpAttnEpMoeDspark { draft_tokens, .. }
            | IterArchSel::MinimaxM4OfficialDcp8 { draft_tokens, .. }
            | IterArchSel::MinimaxM4OfficialTp7Batch { draft_tokens, .. }
            | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark { draft_tokens, .. } => {
                ensure_speculative(&g.worker, *draft_tokens)?;
                build_speculative_model(
                    &g.arch,
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                    || (),
                    AssembleSpeculative {
                        store,
                        worker_config,
                        log_dir,
                        gpu_name: gpu_name.clone(),
                        dp_cfg,
                    },
                )
            }
            IterArchSel::ErgoVllmMxfp4TpAttnEpMoe { .. } => {
                ensure_chunked_prefill_worker("Ergo MXFP4 vLLM TP/DP/EP", &g.worker)?;
                let model = Arc::new(arch_build::ergo_vllm_mxfp4_tp_attn_ep_moe(
                    &g.arch, &gpu_name, MODEL_NAME, bridge,
                )?);
                assemble_barebone_or_chunked_flow(
                    "Ergo MXFP4 vLLM TP/DP/EP",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            sel @ IterArchSel::Glm52VllmNvfp4DpAttnDsaMoe { .. } => {
                ensure_hp_or_chunked_worker("GLM-5.2 NVFP4 DP attention", &g.worker)?;
                let model = Arc::new(arch_build::glm52_vllm_nvfp4_dp_attn_dsa_moe(
                    sel, &gpu_name, MODEL_NAME, bridge,
                )?);
                assemble_hp_or_chunked_flow(
                    "GLM-5.2 NVFP4 DP attention",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
            // A pipeline stage is its own worker cadence, so the arch is not a
            // unified worker's model.
            IterArchSel::ErgoVllmMxfp4Pp { .. } => {
                bail!("unified: ergo_vllm_mxfp4_pp runs only under deployment `pp`")
            }
            IterArchSel::Glm52VllmNvfp4PpDsaMoe { .. } => {
                bail!("unified: glm52_vllm_nvfp4_pp_dsa_moe runs only under deployment `pp`")
            }
            IterArchSel::DeepseekV41VllmPp { .. } => {
                bail!("unified: deepseek_v41_vllm_pp runs only under deployment `pp`")
            }
            IterArchSel::MinimaxM4Pp { .. } => {
                bail!("unified: minimax_m4_pp runs only under deployment `pp`")
            }
            IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe { .. }
            | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe { .. } => {
                bail!(
                    "unified: the glm53_flash_vllm_*_pp_kda_dsa_moe archs run only under deployment `pp`"
                )
            }
            IterArchSel::Glm52SglangNvfp4TpDsaMoe {
                tp_size,
                max_model_len,
                routing,
                routing_seed,
                mtp_mode,
                expert_popularity_file,
                token_corpus_file,
                ..
            } => {
                ensure_hp_or_chunked_worker("GLM-5.2 SGLang NVFP4 pure TP", &g.worker)?;
                let model = Arc::new(arch_build::glm52_sglang_nvfp4_tp_dsa_moe(
                    model_spec,
                    *tp_size,
                    *max_model_len,
                    *routing,
                    *routing_seed,
                    *mtp_mode,
                    expert_popularity_file.as_deref(),
                    token_corpus_file.as_deref(),
                    &gpu_name,
                    MODEL_NAME,
                    bridge,
                )?);
                assemble_hp_or_chunked_flow(
                    "GLM-5.2 SGLang NVFP4 pure TP",
                    model,
                    store,
                    worker_config,
                    log_dir,
                    gpu_name,
                    dp_cfg,
                    &g.worker,
                )
            }
        }
    }
}

/// The model's dotted-leaf prefix for this deployment (e.g. `unified.embedding`).
const MODEL_NAME: &str = "unified";

/// The dense / dense_tp archs run on the single-group barebone worker.
fn ensure_barebone(worker: &IterWorkerSel) -> anyhow::Result<()> {
    match worker {
        IterWorkerSel::Barebone { .. } => Ok(()),
        other => bail!("unified: this arch requires worker `barebone`, got {other:?}"),
    }
}

/// Recurrent-state archs run under either lifecycle: barebone admission or
/// hard-capped chunked prefill. Their KV layout, not the recipe, carries the
/// state.
fn ensure_barebone_or_chunked_worker(
    arch_name: &str,
    worker: &IterWorkerSel,
) -> anyhow::Result<()> {
    match worker {
        IterWorkerSel::Barebone { .. } | IterWorkerSel::ChunkedPrefill { .. } => Ok(()),
        other => bail!(
            "unified: {arch_name} requires worker `barebone` or `chunked_prefill`, got {other:?}"
        ),
    }
}

fn ensure_chunked_prefill_worker(arch_name: &str, worker: &IterWorkerSel) -> anyhow::Result<()> {
    match worker {
        IterWorkerSel::ChunkedPrefill { .. } => Ok(()),
        other => bail!("unified: {arch_name} requires worker `chunked_prefill`, got {other:?}"),
    }
}

fn assemble_barebone_or_chunked_flow<M>(
    arch_name: &str,
    model: Arc<M>,
    store: SharedRequests,
    worker_config: WorkerConfig,
    log_dir: Option<PathBuf>,
    gpu_name: String,
    dp_cfg: SimpleDpConfig,
    worker: &IterWorkerSel,
) -> anyhow::Result<Box<dyn Flow>>
where
    M: IterwiseUnifiedModel,
{
    match worker {
        IterWorkerSel::Barebone { .. } => Ok(assemble_flow(
            model,
            store,
            worker_config,
            log_dir,
            gpu_name,
            dp_cfg,
            build_barebone_worker,
        )),
        IterWorkerSel::ChunkedPrefill { .. } => Ok(assemble_flow(
            model,
            store,
            worker_config,
            log_dir,
            gpu_name,
            dp_cfg,
            build_chunked_prefill_worker,
        )),
        other => bail!("unified: unsupported {arch_name} worker {other:?}"),
    }
}

/// `chunked_prefill`'s per-rank host tiers and external decode. The tiers
/// reserve every request's whole footprint, a loading area needs a resumable
/// recurrent state (checked against the layout at build), and the stages'
/// balanced load is a pipeline what-if.
/// The worker config of a co-located selector (`barebone`, `hp_unified`,
/// `chunked_prefill`, `speculative`) under `owner`'s name: the unified
/// deployment's pool, or a PD decode pool running the speculative worker.
pub(super) fn colocated_worker_config(
    owner: &str,
    worker: &IterWorkerSel,
    max_model_len: Option<u32>,
    io: &crate::deployment::config::IoSpec,
) -> anyhow::Result<WorkerConfig> {
    // L5 worker env: `attn_kv_bytes` sizes the worker's KV partitions, and
    // `log_output_token_times` controls request_slo detail logging. The
    // worker *type* is matched against the arch in the arms below.
    let (
        attn_gpu_memory_gb,
        gpu_time_multiplier,
        max_batch_tokens,
        pending_order,
        prefix_cache_mode,
        prefix_cache_policy,
        prefix_cache_max_gpu_memory_gb,
        batch_policy,
        kv_admission,
    ) = match worker {
        IterWorkerSel::Speculative {
            pd_decode_rank_cap,
            pd_handoff_queue,
            pd_early_handoff,
            pd_decode_select,
            ..
        } if owner != "pd decode"
            && (pd_decode_rank_cap.is_some()
                || pd_handoff_queue.is_some()
                || pd_early_handoff.is_some()
                || pd_decode_select.is_some()) =>
        {
            bail!(
                "{owner}: pd_decode_rank_cap, pd_handoff_queue, pd_early_handoff and \
                 pd_decode_select apply to a pd deployment's decode pool"
            )
        }
        IterWorkerSel::Barebone {
            attn_gpu_memory_gb,
            gpu_time_multiplier,
            max_batch_tokens,
            pending_order,
            prefix_cache_mode,
            prefix_cache_policy,
            prefix_cache_max_gpu_memory_gb,
            // Read by `prefill_gpu_time_multiplier` below, so the two arms
            // keep the same bindings.
            ..
        }
        | IterWorkerSel::HpUnified {
            attn_gpu_memory_gb,
            gpu_time_multiplier,
            max_batch_tokens,
            pending_order,
            prefix_cache_mode,
            prefix_cache_policy,
            prefix_cache_max_gpu_memory_gb,
            ..
        } => (
            *attn_gpu_memory_gb,
            *gpu_time_multiplier,
            *max_batch_tokens,
            *pending_order,
            *prefix_cache_mode,
            *prefix_cache_policy,
            *prefix_cache_max_gpu_memory_gb,
            BatchPolicy::Mix,
            KvAdmissionConfig::FullFootprint,
        ),
        IterWorkerSel::ChunkedPrefill {
            attn_gpu_memory_gb,
            max_batch_tokens,
            batch_policy,
            kv_admission,
            gpu_time_multiplier,
            pending_order,
            // Read by `prefill_gpu_time_multiplier` below.
            ..
        } => (
            *attn_gpu_memory_gb,
            *gpu_time_multiplier,
            Some(*max_batch_tokens),
            *pending_order,
            PrefixCacheMode::Opportunistic,
            PrefixCachePolicy::Lru,
            None,
            *batch_policy,
            kv_admission.resolve()?,
        ),
        IterWorkerSel::Speculative {
            attn_gpu_memory_gb,
            max_batch_tokens,
            batch_policy,
            kv_admission,
            gpu_time_multiplier,
            pending_order,
            // Read by the two helpers below so this arm keeps the same
            // bindings as its siblings.
            ..
        } => (
            *attn_gpu_memory_gb,
            *gpu_time_multiplier,
            Some(*max_batch_tokens),
            *pending_order,
            PrefixCacheMode::Opportunistic,
            PrefixCachePolicy::Lru,
            None,
            *batch_policy,
            kv_admission.resolve()?,
        ),
        IterWorkerSel::PdPrefill { .. } | IterWorkerSel::PdDecode { .. } => {
            bail!("unified: pd_prefill / pd_decode workers belong to the `pd` deployment")
        }
        IterWorkerSel::PipelineChunkedPrefill { .. } => {
            bail!("unified: the pipeline_chunked_prefill worker belongs to the `pp` deployment")
        }
    };
    let prefix_cache = resolve_prefix_cache_config(
        owner,
        prefix_cache_mode,
        prefix_cache_policy,
        prefix_cache_max_gpu_memory_gb,
        attn_gpu_memory_gb,
    )?;
    let mut worker_config = WorkerConfig {
        attn_kv_bytes: (attn_gpu_memory_gb * 1e9) as u64,
        log_output_token_times: io.log_output_token_times,
        log_stage_transitions: io.log_stage_transitions,
        kv_log_stride: io.kv_log_stride,
        cost_log: io.cost_log_policy()?,
        gpu_time_multiplier,
        prefill_gpu_time_multiplier: prefill_gpu_time_multiplier(worker)?,
        max_batch_tokens,
        pending_order,
        batch_policy,
        kv_admission,
        prefix_cache,
        prefill_chunk_alignment: worker.prefill_chunk_alignment(),
        max_model_len,
        speculative_draft_tokens: speculative_draft_tokens(worker),
        speculative_acceptance_seed: speculative_acceptance_seed(worker),
        dp_placement: match worker {
            IterWorkerSel::ChunkedPrefill { dp_placement, .. }
            | IterWorkerSel::Speculative { dp_placement, .. } => {
                ensure!(
                    *dp_placement != DpPlacement::LateBinding,
                    "{owner}: dp_placement: late-binding is pipeline-only \
                     (pipeline_chunked_prefill)"
                );
                *dp_placement
            }
            _ => DpPlacement::RoundRobin,
        },
        cross_prefix_affinity_slack: match worker {
            IterWorkerSel::ChunkedPrefill {
                cross_prefix_affinity_slack_tokens,
                ..
            } => *cross_prefix_affinity_slack_tokens,
            _ => None,
        },
        back_batching: match worker {
            IterWorkerSel::ChunkedPrefill {
                back_flush,
                back_flush_k,
                back_rows,
                back_cap,
                ..
            } => crate::worker::config::back_batching_spec(
                *back_flush,
                *back_flush_k,
                *back_rows,
                *back_cap,
            ),
            _ => None,
        },
        ..WorkerConfig::default()
    };
    worker.kv_accounting().apply(owner, &mut worker_config)?;
    worker.apply_chunked_scheduling(owner, &mut worker_config)?;
    match worker {
        IterWorkerSel::ChunkedPrefill {
            external_decode,
            prefix_tiers,
            ..
        } => apply_rank_tiers(*external_decode, prefix_tiers, &mut worker_config)?,
        IterWorkerSel::Speculative {
            external_decode,
            prefix_tiers,
            ..
        } => apply_rank_tiers(*external_decode, prefix_tiers, &mut worker_config)?,
        _ => {}
    }
    Ok(worker_config)
}

fn apply_rank_tiers(
    external_decode: bool,
    prefix_tiers: &PrefixTierSpec,
    config: &mut WorkerConfig,
) -> anyhow::Result<()> {
    prefix_tiers.apply("unified", config)?;
    config.external_decode = external_decode;
    ensure!(
        !config.prefix_tier_balanced_load,
        "unified: prefix_tier_balanced_load is a pipeline what-if (pipeline_chunked_prefill)"
    );
    ensure!(
        !config.prefix_tier_unique_bytes,
        "unified: prefix_tier_unique_bytes is pipeline-only (pipeline_chunked_prefill)"
    );
    ensure!(
        config.prefix_tiers.is_empty()
            || matches!(config.kv_admission, KvAdmissionConfig::FullFootprint),
        "unified: host tiers need full-footprint KV admission"
    );
    Ok(())
}

/// Prefill-iteration multiplier of any co-located selector. The PD selectors do
/// not carry it: every PD prefill iteration schedules prefill and no PD decode
/// iteration does, so `gpu_time_multiplier` already expresses either stage.
fn prefill_gpu_time_multiplier(worker: &IterWorkerSel) -> anyhow::Result<Option<f64>> {
    let multiplier = match worker {
        IterWorkerSel::Barebone {
            prefill_gpu_time_multiplier,
            ..
        }
        | IterWorkerSel::HpUnified {
            prefill_gpu_time_multiplier,
            ..
        }
        | IterWorkerSel::ChunkedPrefill {
            prefill_gpu_time_multiplier,
            ..
        }
        | IterWorkerSel::Speculative {
            prefill_gpu_time_multiplier,
            ..
        } => *prefill_gpu_time_multiplier,
        IterWorkerSel::PdPrefill { .. }
        | IterWorkerSel::PdDecode { .. }
        | IterWorkerSel::PipelineChunkedPrefill { .. } => None,
    };
    if let Some(multiplier) = multiplier {
        ensure!(
            multiplier.is_finite() && multiplier >= 1.0,
            "unified: prefill_gpu_time_multiplier must be a finite value >= 1.0 (got {multiplier})"
        );
    }
    Ok(multiplier)
}

/// Draft candidate count, carried by the `speculative` selector only. Every other
/// worker leaves it at `0`, which is what marks it as not speculating.
fn speculative_draft_tokens(worker: &IterWorkerSel) -> u32 {
    match worker {
        IterWorkerSel::Speculative { draft_tokens, .. } => *draft_tokens,
        _ => 0,
    }
}

/// Which deterministic acceptance stream the speculative worker draws from.
fn speculative_acceptance_seed(worker: &IterWorkerSel) -> Option<u64> {
    match worker {
        IterWorkerSel::Speculative {
            acceptance_seed, ..
        } => *acceptance_seed,
        _ => None,
    }
}

/// The speculative GLM arch pairs only with the speculative worker: it builds a
/// different model type, so no other recipe can even name it.
fn ensure_speculative(worker: &IterWorkerSel, arch_draft_tokens: u32) -> anyhow::Result<()> {
    match worker {
        IterWorkerSel::Speculative { draft_tokens, .. } => {
            ensure!(
                *draft_tokens == arch_draft_tokens,
                "unified: worker draft_tokens={draft_tokens} must match the arch's \
                 draft_tokens={arch_draft_tokens} — the width selects a profiled \
                 kernel shape, so the two cannot differ"
            );
            Ok(())
        }
        other => {
            bail!("unified: this speculative arch requires worker `speculative`, got {other:?}")
        }
    }
}

/// DP-attention and MoE archs run on the multi-group hp_unified worker.
fn ensure_hp_unified(worker: &IterWorkerSel) -> anyhow::Result<()> {
    match worker {
        IterWorkerSel::HpUnified { .. } => Ok(()),
        other => {
            bail!("unified: this DP-attention/MoE arch requires worker `hp_unified`, got {other:?}")
        }
    }
}

/// The most tokens one step of `worker` runs: its chunk under chunked
/// prefill; None for a worker that runs each prompt whole.
fn chunk_tokens(worker: &IterWorkerSel) -> Option<u32> {
    match worker {
        IterWorkerSel::ChunkedPrefill {
            max_batch_tokens, ..
        } => Some(*max_batch_tokens),
        _ => None,
    }
}

/// Whole-iteration arches with a captured chunked-prefill runtime may use the
/// ordinary HP admission recipe or the dedicated hard-cap/chunking recipe.
fn ensure_hp_or_chunked_worker(arch_name: &str, worker: &IterWorkerSel) -> anyhow::Result<()> {
    match worker {
        IterWorkerSel::HpUnified { .. } | IterWorkerSel::ChunkedPrefill { .. } => Ok(()),
        other => bail!(
            "unified: {arch_name} requires worker `hp_unified` or `chunked_prefill`, got {other:?}"
        ),
    }
}

fn assemble_hp_or_chunked_flow<M>(
    arch_name: &str,
    model: Arc<M>,
    store: SharedRequests,
    worker_config: WorkerConfig,
    log_dir: Option<PathBuf>,
    gpu_name: String,
    dp_cfg: SimpleDpConfig,
    worker: &IterWorkerSel,
) -> anyhow::Result<Box<dyn Flow>>
where
    M: IterwiseUnifiedModel,
{
    match worker {
        IterWorkerSel::HpUnified { .. } => Ok(assemble_flow(
            model,
            store,
            worker_config,
            log_dir,
            gpu_name,
            dp_cfg,
            build_hp_worker,
        )),
        IterWorkerSel::ChunkedPrefill { .. } => Ok(assemble_flow(
            model,
            store,
            worker_config,
            log_dir,
            gpu_name,
            dp_cfg,
            build_chunked_prefill_worker,
        )),
        other => bail!("unified: unsupported {arch_name} worker {other:?}"),
    }
}

// ── speculative archs ──────────────────────────────────────────────────────────

/// What to do with a built speculative model: generic over it, so a unified
/// deployment's colocated pool and a pd deployment's decode pool take any
/// speculative arch alike.
pub(super) trait SpeculativeVisitor {
    type Out;
    fn visit<M: SpeculativeUnifiedModel + 'static>(
        self,
        model: Arc<M>,
    ) -> anyhow::Result<Self::Out>;
}

/// The verify width of an arch that runs on the `speculative` worker; `None`
/// for any other arch.
pub(super) fn arch_draft_tokens(arch: &IterArchSel) -> Option<u32> {
    match arch {
        IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative { draft_tokens, .. }
        | IterArchSel::KimiK31VllmNvfp4TpAttnEpMoeDspark { draft_tokens, .. }
        | IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark { draft_tokens, .. }
        | IterArchSel::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative { draft_tokens, .. }
        | IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 { draft_tokens, .. }
        | IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. }
        | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. }
        | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { draft_tokens, .. }
        | IterArchSel::DeepseekV41VllmDspark { draft_tokens, .. }
        | IterArchSel::DeepseekV41VllmDpAttnEpMoeDspark { draft_tokens, .. }
        | IterArchSel::MinimaxM4OfficialDcp8 { draft_tokens, .. }
        | IterArchSel::MinimaxM4OfficialTp7Batch { draft_tokens, .. } => Some(*draft_tokens),
        // At draft_tokens 0 the M4 archs run the target alone on the chunked worker.
        IterArchSel::MinimaxM4TpAttnEpMoeDspark { draft_tokens, .. }
        | IterArchSel::MinimaxM4DpAttnEpMoeDspark { draft_tokens, .. }
        | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark { draft_tokens, .. } => {
            (*draft_tokens > 0).then_some(*draft_tokens)
        }
        _ => None,
    }
}

/// Build the speculative model of `arch` (one [`arch_draft_tokens`]
/// recognizes) and hand it to `visitor`. `scope` is held while the model is
/// built (a pool's backend overrides) and dropped before `visitor` runs.
pub(super) fn build_speculative_model<V: SpeculativeVisitor, G>(
    arch: &IterArchSel,
    gpu_name: &str,
    model_name: &str,
    bridge: &PerfApiBridge,
    scope: impl FnOnce() -> G,
    visitor: V,
) -> anyhow::Result<V::Out> {
    let guard = scope();
    match arch {
        IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative {
            ep_size,
            nvl_num_gpu,
            max_model_len,
            routing,
            routing_seed,
            mtp_mode,
            draft_tokens,
            expert_popularity_file,
            token_corpus_file,
            ..
        } => {
            ensure!(
                *mtp_mode != Glm52MtpMode::Off,
                "unified: a speculative GLM must run its MTP layer; mtp_mode=off \
                 leaves it with nothing to draft with"
            );
            let model = Arc::new(arch_build::glm52_vllm_nvfp4_dsa_moe_speculative(
                arch.model(),
                *ep_size,
                *nvl_num_gpu,
                *max_model_len,
                *routing,
                *routing_seed,
                *mtp_mode,
                expert_popularity_file.as_deref(),
                token_corpus_file.as_deref(),
                *draft_tokens,
                gpu_name,
                model_name,
                bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::KimiK31VllmNvfp4TpAttnEpMoeDspark { .. } => {
            let model = Arc::new(arch_build::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark(
                arch, gpu_name, model_name, bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::MinimaxM4TpAttnEpMoeDspark { .. }
        | IterArchSel::MinimaxM4DpAttnEpMoeDspark { .. }
        | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark { .. } => {
            let model = Arc::new(arch_build::minimax_m4_ep_moe_dspark(
                arch, gpu_name, model_name, bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::MinimaxM4OfficialDcp8 { .. }
        | IterArchSel::MinimaxM4OfficialTp7Batch { .. } => {
            let model = Arc::new(arch_build::minimax_m4_official(
                arch, gpu_name, model_name, bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark { .. } => {
            let model = Arc::new(arch_build::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark(
                arch, gpu_name, model_name, bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative {
            max_model_len,
            draft_tokens,
            kv_cache_dtype,
            indexer_kv_dtype,
            ple_table_residency,
            routing,
            routing_seed,
            expert_popularity_file,
            token_corpus_file,
            cudagraph_capture_sizes,
            ..
        } => {
            let model = Arc::new(arch_build::qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative(
                arch.model(),
                *max_model_len,
                *draft_tokens,
                *kv_cache_dtype,
                *indexer_kv_dtype,
                *ple_table_residency,
                *routing,
                *routing_seed,
                expert_popularity_file.as_deref(),
                token_corpus_file.as_deref(),
                cudagraph_capture_sizes,
                gpu_name,
                model_name,
                bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 {
            ep_size,
            nvl_num_gpu,
            max_model_len,
            routing,
            routing_seed,
            draft_tokens,
            draft_sliding_window,
            expert_popularity_file,
            token_corpus_file,
            ..
        } => {
            let model = Arc::new(arch_build::glm53_vllm_nvfp4_dsa_moe_dflash2(
                arch.model(),
                *ep_size,
                *nvl_num_gpu,
                *max_model_len,
                *routing,
                *routing_seed,
                expert_popularity_file.as_deref(),
                token_corpus_file.as_deref(),
                *draft_tokens,
                *draft_sliding_window,
                gpu_name,
                model_name,
                bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 { .. } => {
            let model = Arc::new(arch_build::glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2(
                arch, gpu_name, model_name, bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { .. }
        | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { .. } => {
            let model = Arc::new(match arch {
                IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { .. } => {
                    arch_build::glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2(
                        arch, gpu_name, model_name, bridge,
                    )?
                }
                _ => arch_build::glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2(
                    arch, gpu_name, model_name, bridge,
                )?,
            });
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::DeepseekV41VllmDspark {
            routing,
            routing_seed,
            expert_popularity_file,
            token_corpus_file,
            max_model_len,
            draft_tokens,
            decoder_swa_bounded_replay,
            max_num_batched_tokens,
            cudagraph_capture_sizes,
            ..
        } => {
            let model = Arc::new(arch_build::deepseek_v41_vllm_dspark(
                arch.model(),
                *routing,
                *routing_seed,
                expert_popularity_file.as_deref(),
                token_corpus_file.as_deref(),
                *max_model_len,
                *draft_tokens,
                *decoder_swa_bounded_replay,
                *max_num_batched_tokens,
                cudagraph_capture_sizes,
                gpu_name,
                model_name,
                bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        IterArchSel::DeepseekV41VllmDpAttnEpMoeDspark {
            routing,
            routing_seed,
            expert_popularity_file,
            token_corpus_file,
            max_model_len,
            draft_tokens,
            decoder_swa_bounded_replay,
            max_num_batched_tokens,
            cudagraph_capture_sizes,
            engine,
            num_redundant_experts,
            draft_num_redundant_experts,
            yoco_keep_tokens,
            engram_fetch,
            deepinfer_max_num_seqs,
            deepinfer_graph_interval,
            deepinfer_draft_graph_interval,
            force_load_balance,
            sampler_top_p,
            sampler_top_k,
            sampler_top_logprobs,
            ..
        } => {
            let model = Arc::new(arch_build::deepseek_v41_vllm_dp_attn_ep_moe_dspark(
                arch.model(),
                *routing,
                *routing_seed,
                expert_popularity_file.as_deref(),
                token_corpus_file.as_deref(),
                *max_model_len,
                *draft_tokens,
                *decoder_swa_bounded_replay,
                *max_num_batched_tokens,
                cudagraph_capture_sizes,
                crate::arch::config::deepseek_v41_dp_dspark_engine(
                    *engine,
                    *num_redundant_experts,
                    *draft_num_redundant_experts,
                    *yoco_keep_tokens,
                    *engram_fetch,
                    *force_load_balance,
                    *deepinfer_max_num_seqs,
                    *deepinfer_graph_interval,
                    *deepinfer_draft_graph_interval,
                    crate::arch::deepseek_v41_deepinfer_dflash::DeepInferSampling {
                        top_p: *sampler_top_p,
                        top_k: *sampler_top_k,
                        top_logprobs: *sampler_top_logprobs,
                    },
                )?,
                *engram_fetch,
                gpu_name,
                model_name,
                bridge,
            )?);
            {
                drop(guard);
                visitor.visit(model)
            }
        }
        other => bail!("arch {other:?} has no speculative model"),
    }
}

/// A unified deployment's colocated pool on a speculative model.
struct AssembleSpeculative {
    store: SharedRequests,
    worker_config: WorkerConfig,
    log_dir: Option<PathBuf>,
    gpu_name: String,
    dp_cfg: SimpleDpConfig,
}

impl SpeculativeVisitor for AssembleSpeculative {
    type Out = Box<dyn Flow>;

    fn visit<M: SpeculativeUnifiedModel + 'static>(
        self,
        model: Arc<M>,
    ) -> anyhow::Result<Box<dyn Flow>> {
        Ok(assemble_flow(
            model,
            self.store,
            self.worker_config,
            self.log_dir,
            self.gpu_name,
            self.dp_cfg,
            build_speculative_worker,
        ))
    }
}

/// Wrap a built iter-wise model in a `simple_dp` flow. Generic over the concrete
/// model `M` and worker `W`; `build_fn` is the chosen worker's `new`. The returned
/// `Box<dyn Flow>` is the only `dyn` erasure point.
fn assemble_flow<M, W>(
    model: Arc<M>,
    store: SharedRequests,
    worker_config: WorkerConfig,
    log_dir: Option<PathBuf>,
    gpu_name: String,
    dp_cfg: SimpleDpConfig,
    build_fn: WorkerBuildFn<M, W>,
) -> Box<dyn Flow>
where
    // No L4 bound on `M`: `build_fn` already states the model contract its
    // recipe needs, and the speculative recipe's model implements
    // `SpeculativeUnifiedModel` rather than `IterwiseUnifiedModel`.
    W: IterWorker<Event = crate::worker::WorkerEventCommon> + 'static,
    W::Msg: From<crate::common::RequestId>,
{
    let factory = UnifiedWorkerFactory::new(
        model,
        store,
        worker_config,
        log_dir,
        gpu_name,
        "main",
        build_fn,
    );
    Box::new(SimpleDpFlow::new(dp_cfg, factory))
}

fn placement_into(p: PlacementPolicy) -> anyhow::Result<DpPlacementPolicy> {
    Ok(match p {
        PlacementPolicy::LeastQueued => DpPlacementPolicy::LeastQueued,
        PlacementPolicy::RoundRobin => DpPlacementPolicy::RoundRobin,
        PlacementPolicy::LeastWorkAhead => {
            bail!("unified: placement least-work-ahead is implemented only for the pp deployment")
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{
        Glm52VllmDsaMoeModel, Glm52VllmNvfp4DsaMoeModel, Glm52VllmNvfp4DsaMoeSpeculativeModel,
        Glm53FlashVllmModel, Qwen36LocalModel,
    };
    use crate::common::RequestId;
    use crate::worker::{BareboneWorker, ChunkedPrefillWorker, HpUnifiedWorker, WorkerEventCommon};

    fn hp_worker() -> IterWorkerSel {
        IterWorkerSel::HpUnified {
            attn_gpu_memory_gb: 80.0,
            gpu_time_multiplier: 1.0,
            max_batch_tokens: None,
            pending_order: crate::worker::PendingOrderKind::SessionStart,
            prefix_cache_mode: crate::worker::PrefixCacheMode::Opportunistic,
            prefix_cache_policy: crate::worker::PrefixCachePolicy::Lru,
            prefix_cache_max_gpu_memory_gb: None,
            prefill_gpu_time_multiplier: None,
            kv_accounting: Default::default(),
        }
    }

    fn barebone_worker() -> IterWorkerSel {
        IterWorkerSel::Barebone {
            attn_gpu_memory_gb: 80.0,
            gpu_time_multiplier: 1.0,
            max_batch_tokens: None,
            pending_order: crate::worker::PendingOrderKind::SessionStart,
            prefix_cache_mode: crate::worker::PrefixCacheMode::Opportunistic,
            prefix_cache_policy: crate::worker::PrefixCachePolicy::Lru,
            prefix_cache_max_gpu_memory_gb: None,
            prefill_gpu_time_multiplier: None,
            kv_accounting: Default::default(),
        }
    }

    fn chunked_prefill_worker() -> IterWorkerSel {
        IterWorkerSel::ChunkedPrefill {
            attn_gpu_memory_gb: 120.0,
            max_batch_tokens: 2048,
            batch_policy: BatchPolicy::Mix,
            kv_admission: crate::worker::config::KvAdmissionSpec::default(),
            gpu_time_multiplier: 1.0,
            prefill_gpu_time_multiplier: None,
            dp_placement: DpPlacement::RoundRobin,
            cross_prefix_affinity_slack_tokens: None,
            back_flush: Default::default(),
            back_flush_k: 16,
            back_rows: Default::default(),
            back_cap: Default::default(),
            prefill_chunk_alignment: None,
            kv_accounting: Default::default(),
            pending_order: crate::worker::PendingOrderKind::Fifo,
            srpt: false,
            microbatch_budget: Default::default(),
            force_schedule: Default::default(),
            external_decode: false,
            state_retention: Default::default(),
            prefix_tiers: Default::default(),
            square_cost: Default::default(),
        }
    }

    fn assert_iter_worker_contract<W>()
    where
        W: IterWorker<Event = WorkerEventCommon> + 'static,
        W::Msg: From<RequestId>,
    {
    }

    #[test]
    fn glm52_hp_unified_pair_satisfies_the_iter_worker_contract() {
        assert_iter_worker_contract::<HpUnifiedWorker<Glm52VllmDsaMoeModel>>();
        ensure_hp_unified(&hp_worker()).expect("GLM accepts hp_unified");
    }

    #[test]
    fn glm52_nvfp4_chunked_prefill_pair_satisfies_the_iter_worker_contract() {
        assert_iter_worker_contract::<ChunkedPrefillWorker<Glm52VllmNvfp4DsaMoeModel>>();
        ensure_hp_or_chunked_worker("GLM-4.5 NVFP4", &chunked_prefill_worker())
            .expect("GLM NVFP4 accepts the dedicated chunked-prefill worker");
    }

    #[test]
    fn qwen36_local_barebone_pair_satisfies_the_iter_worker_contract() {
        assert_iter_worker_contract::<BareboneWorker<Qwen36LocalModel>>();
        ensure_barebone(&barebone_worker()).expect("Qwen3.6 local accepts barebone");
        let error = ensure_barebone(&hp_worker()).unwrap_err().to_string();
        assert!(error.contains("requires worker `barebone`"));
    }

    /// Both recurrent-state archs run under either lifecycle.
    #[test]
    fn recurrent_state_archs_pair_with_barebone_or_chunked_prefill() {
        assert_iter_worker_contract::<BareboneWorker<Glm53FlashVllmModel>>();
        assert_iter_worker_contract::<ChunkedPrefillWorker<Glm53FlashVllmModel>>();
        assert_iter_worker_contract::<ChunkedPrefillWorker<Qwen36LocalModel>>();
        for worker in [barebone_worker(), chunked_prefill_worker()] {
            ensure_barebone_or_chunked_worker("GLM-5.3-Flash", &worker).expect("hybrid lifecycle");
        }
        let error = ensure_barebone_or_chunked_worker("GLM-5.3-Flash", &hp_worker())
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires worker `barebone` or `chunked_prefill`"));
    }

    #[test]
    fn every_co_located_selector_carries_a_prefill_multiplier_of_at_least_one() {
        let with = |mut worker: IterWorkerSel, multiplier: f64| {
            match &mut worker {
                IterWorkerSel::Barebone {
                    prefill_gpu_time_multiplier,
                    ..
                }
                | IterWorkerSel::HpUnified {
                    prefill_gpu_time_multiplier,
                    ..
                }
                | IterWorkerSel::ChunkedPrefill {
                    prefill_gpu_time_multiplier,
                    ..
                }
                | IterWorkerSel::Speculative {
                    prefill_gpu_time_multiplier,
                    ..
                } => *prefill_gpu_time_multiplier = Some(multiplier),
                other => panic!("not a co-located selector: {other:?}"),
            }
            worker
        };
        for worker in [
            barebone_worker(),
            hp_worker(),
            chunked_prefill_worker(),
            speculative_worker(3),
        ] {
            assert_eq!(prefill_gpu_time_multiplier(&worker).unwrap(), None);
            assert_eq!(
                prefill_gpu_time_multiplier(&with(worker.clone(), 1.2)).unwrap(),
                Some(1.2)
            );
            let error = prefill_gpu_time_multiplier(&with(worker, 0.9))
                .unwrap_err()
                .to_string();
            assert!(error.contains("prefill_gpu_time_multiplier must be a finite value >= 1.0"));
        }
    }

    #[test]
    fn glm52_rejects_non_hp_iter_workers_with_an_actionable_error() {
        let error = ensure_hp_unified(&barebone_worker())
            .unwrap_err()
            .to_string();
        assert!(error.contains("DP-attention/MoE arch requires worker `hp_unified`"));
        assert!(error.contains("Barebone"));

        let pd_prefill = IterWorkerSel::PdPrefill {
            attn_gpu_memory_gb: 80.0,
            gpu_time_multiplier: 1.0,
            prefix_cache_mode: crate::worker::PrefixCacheMode::Opportunistic,
            prefix_cache_policy: crate::worker::PrefixCachePolicy::Lru,
            prefix_cache_max_gpu_memory_gb: None,
            kv_accounting: Default::default(),
        };
        let error = ensure_hp_unified(&pd_prefill).unwrap_err().to_string();
        assert!(error.contains("worker `hp_unified`"));
        assert!(error.contains("PdPrefill"));
    }

    #[test]
    fn least_work_ahead_placement_is_rejected_outside_pp() {
        let error = placement_into(PlacementPolicy::LeastWorkAhead).unwrap_err();
        assert!(
            error.to_string().contains("only for the pp deployment"),
            "{error}"
        );
        assert!(placement_into(PlacementPolicy::RoundRobin).is_ok());
    }

    #[test]
    fn glm52_unified_config_preserves_ep8_hp_pairing() {
        let yaml = r#"
deployment: unified
workload: { trace_files: ["trace/smoke.csv"], input_file_format: text-generation-independent, arrival_mode: trace_timed, duration_ms: 1000.0, run_to_end: true, request_rate: 1.0 }
io: { log_dir: "logs/test", log_level: info, quiet: true, force_cache_build: false, log_output_token_times: false }
pools:
  main:
    placement: least-queued
    groups:
      - gpu: "NVIDIA H200"
        replicas: 1
        arch:
          type: glm52_vllm_dsa_moe
          model_config: model/config/glm52.json
          fp8: false
          ep_size: 8
          nvl_num_gpu: 8
          routing: uniform
          mtp_mode: off
        worker:
          type: hp_unified
          attn_gpu_memory_gb: 80.0
          gpu_time_multiplier: 1.0
"#;
        let cfg: crate::deployment::RunConfig =
            serde_yaml::from_str(yaml).expect("GLM hp_unified config parses");
        let crate::deployment::RunConfig::Unified(cfg) = cfg else {
            panic!("expected unified config")
        };
        let group = &cfg.pools.main.groups[0];
        let IterArchSel::Glm52VllmDsaMoe {
            ep_size,
            nvl_num_gpu,
            mtp_mode,
            ..
        } = &group.arch
        else {
            panic!("expected GLM arch")
        };
        assert_eq!((*ep_size, *nvl_num_gpu), (8, 8));
        assert_eq!(*mtp_mode, crate::arch::Glm52MtpMode::Off);
        ensure_hp_unified(&group.worker).expect("GLM hp_unified pairing is accepted");
    }

    fn speculative_worker(draft_tokens: u32) -> IterWorkerSel {
        IterWorkerSel::Speculative {
            attn_gpu_memory_gb: 180.0,
            max_batch_tokens: 8192,
            draft_tokens,
            acceptance_seed: Some(7),
            batch_policy: BatchPolicy::Mix,
            kv_admission: Default::default(),
            gpu_time_multiplier: 1.0,
            prefill_gpu_time_multiplier: None,
            kv_accounting: Default::default(),
            prefill_chunk_alignment: None,
            dp_placement: DpPlacement::RoundRobin,
            pending_order: crate::worker::PendingOrderKind::Fifo,
            srpt: false,
            microbatch_budget: Default::default(),
            force_schedule: Default::default(),
            state_retention: Default::default(),
            prefix_tiers: Default::default(),
            square_cost: Default::default(),
            dsa_cp: Default::default(),
            pd_decode_rank_cap: None,
            pd_handoff_queue: None,
            pd_early_handoff: None,
            pd_decode_select: None,
            external_decode: false,
        }
    }

    #[test]
    fn the_speculative_pair_satisfies_the_iter_worker_contract() {
        assert_iter_worker_contract::<
            crate::worker::SpeculativeWorker<Glm52VllmNvfp4DsaMoeSpeculativeModel>,
        >();
        ensure_speculative(&speculative_worker(3), 3).expect("matching widths pair");
    }

    #[test]
    fn a_verify_width_that_disagrees_with_the_arch_is_rejected_before_anything_is_built() {
        // The defect this catches: the arch compiles a tree for k=3 while the
        // worker submits k=5 rows. The model would reject the batch at runtime,
        // deep inside an iteration, instead of at configuration time.
        let error = ensure_speculative(&speculative_worker(5), 3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("draft_tokens=5"));
        assert!(error.contains("draft_tokens=3"));

        let error = ensure_speculative(&chunked_prefill_worker(), 3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires worker `speculative`"));
    }

    #[test]
    fn a_speculative_preset_parses_into_the_paired_arch_and_worker() {
        // Both selectors are new serde surfaces. This is the shape a preset
        // author actually writes, so a rename or a missing `serde(default)`
        // shows up here rather than at run time.
        let yaml = r#"
deployment: unified
workload: { trace_files: ["trace/smoke.csv"], input_file_format: text-generation-independent, arrival_mode: trace_timed, duration_ms: 1000.0, run_to_end: true, request_rate: 1.0 }
io: { log_dir: "logs/test", log_level: info, quiet: true, force_cache_build: false, log_output_token_times: false }
pools:
  main:
    placement: least-queued
    groups:
      - gpu: "NVIDIA B200"
        replicas: 1
        arch:
          type: glm52_vllm_nvfp4_dsa_moe_speculative
          model_config: model/config/glm52.json
          fp8: false
          ep_size: 4
          nvl_num_gpu: 4
          max_model_len: 8192
          draft_tokens: 3
        worker:
          type: speculative
          attn_gpu_memory_gb: 180.0
          max_batch_tokens: 8192
          draft_tokens: 3
"#;
        let cfg: crate::deployment::RunConfig =
            serde_yaml::from_str(yaml).expect("speculative config parses");
        let crate::deployment::RunConfig::Unified(cfg) = cfg else {
            panic!("expected unified config")
        };
        let group = &cfg.pools.main.groups[0];
        let IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative {
            draft_tokens,
            mtp_mode,
            max_model_len,
            ..
        } = &group.arch
        else {
            panic!("expected the speculative GLM arch")
        };
        assert_eq!((*draft_tokens, *max_model_len), (3, 8192));
        // A speculative arch has to run its drafter, so unlike the ordinary
        // selector it does not default `mtp_mode` to `off`.
        assert_eq!(*mtp_mode, Glm52MtpMode::IndexShare);
        ensure_speculative(&group.worker, *draft_tokens).expect("the pair is accepted");
        assert_eq!(speculative_draft_tokens(&group.worker), 3);
        assert_eq!(speculative_acceptance_seed(&group.worker), None);
    }

    #[test]
    fn a_colocated_speculative_pool_refuses_the_pd_decode_rank_cap() {
        let mut worker = speculative_worker(3);
        let IterWorkerSel::Speculative {
            pd_decode_rank_cap, ..
        } = &mut worker
        else {
            unreachable!()
        };
        *pd_decode_rank_cap = Some(8);
        let io: crate::deployment::config::IoSpec = serde_yaml::from_str(
            "{ log_dir: logs, log_level: info, quiet: true, force_cache_build: false, \
                 log_output_token_times: false }",
        )
        .expect("io parses");
        let error = colocated_worker_config("unified", &worker, None, &io)
            .unwrap_err()
            .to_string();
        assert!(error.contains("pd_decode_rank_cap"), "{error}");
        assert!(colocated_worker_config("pd decode", &worker, None, &io).is_ok());
    }

    /// Catches a speculative worker that drops `external_decode` (a
    /// prefill-only run would then decode in place).
    #[test]
    fn a_speculative_worker_carries_external_decode() {
        let io: crate::deployment::config::IoSpec = serde_yaml::from_str(
            "{ log_dir: logs, log_level: info, quiet: true, force_cache_build: false, \
                 log_output_token_times: false }",
        )
        .expect("io parses");
        let mut worker = speculative_worker(3);
        let config = colocated_worker_config("unified", &worker, None, &io).unwrap();
        assert!(!config.external_decode);
        let IterWorkerSel::Speculative {
            external_decode, ..
        } = &mut worker
        else {
            unreachable!()
        };
        *external_decode = true;
        let config = colocated_worker_config("unified", &worker, None, &io).unwrap();
        assert!(config.external_decode);
    }

    #[test]
    fn only_the_speculative_selector_carries_a_verify_width_or_an_acceptance_seed() {
        // Every other worker must read as "not speculating"; a nonzero default
        // would silently turn an ordinary recipe's assertion into a live width.
        assert_eq!(speculative_draft_tokens(&speculative_worker(5)), 5);
        assert_eq!(speculative_acceptance_seed(&speculative_worker(5)), Some(7));
        for worker in [barebone_worker(), hp_worker(), chunked_prefill_worker()] {
            assert_eq!(speculative_draft_tokens(&worker), 0);
            assert_eq!(speculative_acceptance_seed(&worker), None);
        }
    }

    #[test]
    fn rank_tiers_reject_pipeline_and_bounded_future_options() {
        let tiers = |yaml: &str| -> PrefixTierSpec { serde_yaml::from_str(yaml).unwrap() };
        let mut config = WorkerConfig::default();
        apply_rank_tiers(true, &tiers("dram_tier_gb: 50.0"), &mut config).unwrap();
        assert_eq!(config.prefix_tiers.len(), 1);
        assert!(config.external_decode);
        let error = apply_rank_tiers(
            false,
            &tiers("{dram_tier_gb: 50.0, prefix_tier_balanced_load: true}"),
            &mut WorkerConfig::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("pipeline what-if"), "{error}");
        let mut bounded = WorkerConfig {
            kv_admission: KvAdmissionConfig::BoundedFuture(
                crate::worker::config::BoundedFutureKvAdmissionConfig {
                    page_size: 1,
                    max_future_tokens: 4_096,
                    initial_new_token_ratio: 0.7,
                    minimum_new_token_ratio: 0.1,
                    new_token_ratio_decay_steps: 600,
                    retract_decode_steps: 20,
                    retraction_policy: crate::worker::DecodeRetractionPolicy::Length,
                },
            ),
            ..WorkerConfig::default()
        };
        let error =
            apply_rank_tiers(false, &tiers("dram_tier_gb: 50.0"), &mut bounded).unwrap_err();
        assert!(error.to_string().contains("full-footprint"), "{error}");
        // Without tiers bounded-future admission stays legal.
        apply_rank_tiers(false, &tiers("{}"), &mut bounded).unwrap();
    }

    #[test]
    fn a_speculative_selector_without_the_new_keys_resolves_to_todays_scheduler() {
        // The deployment path the `speculative` arm takes. With none of the
        // chunked scheduling or tier keys set, the worker must get the
        // defaults it was built with before the selector carried them.
        let worker: IterWorkerSel = serde_yaml::from_str(
            "type: speculative\nattn_gpu_memory_gb: 80.0\nmax_batch_tokens: 8192\n\
             draft_tokens: 3\nbatch_policy: mix\n",
        )
        .expect("parse speculative worker");
        let IterWorkerSel::Speculative {
            pending_order,
            prefix_tiers,
            ..
        } = &worker
        else {
            unreachable!()
        };
        assert_eq!(*pending_order, crate::worker::PendingOrderKind::Fifo);
        let mut config = WorkerConfig::default();
        worker
            .apply_chunked_scheduling("unified", &mut config)
            .unwrap();
        apply_rank_tiers(false, prefix_tiers, &mut config).unwrap();
        let resolved = |c: &WorkerConfig| {
            format!(
                "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
                c.microbatch_budget,
                c.started_order,
                c.force_schedule,
                c.prefill_rank,
                c.state_retention,
                c.recurrent_state_anchors_in_place,
                c.prefix_tiers,
                c.prefix_tier_read_wait,
                c.prefix_tier_warm_start,
                c.external_decode,
            )
        };
        assert_eq!(resolved(&config), resolved(&WorkerConfig::default()));
    }
}
