//! What an arch selector resolves to: `<family>_inputs` gives the model config, the parallel layout, the expert demand and the
//! weights a builder takes.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

use crate::arch_selector::config::{
    IterArchSel, ModelSpec, RoutingKind,
};
use crate::model::routing::{resolve_routing_source, ExpertDemandSource};
use crate::common::Fabric;
use crate::contract::weight_layout::WeightLayout;
use crate::timing::routing::RoutingDistribution;
use crate::timing::ExpertDemand;

/// What an arch selector expands to before any kernel is priced.
pub(crate) struct ArchInputs<Model, Parallel, Demand = ()> {
    /// The model config, with the drafter's beside it for a drafting arch.
    pub model: Model,
    pub parallel: Parallel,
    pub demand: Demand,
    /// The weights it keeps, for an arch whose builder does not derive them.
    pub weights: Option<WeightLayout>,
}

/// What an official decode selector expands to (cf. [`ArchInputs`]).
pub(crate) struct MinimaxM4OfficialInputs {
    pub target_config: String,
    pub draft_config: String,
    pub plan: crate::model::minimax_m4::official::config::Plan,
    pub draft_tokens: u32,
}

pub(crate) fn minimax_m4_official_inputs(sel: &IterArchSel) -> Result<MinimaxM4OfficialInputs> {
    use crate::model::minimax_m4::official::config::{OfficialStack, Plan};
    let (model, draft, draft_tokens, plan) = match sel {
        IterArchSel::MinimaxM4OfficialDcp8 {
            model,
            draft_config,
            draft_tokens,
            max_model_len,
            request_block_popularity_file,
        } => (
            model,
            draft_config,
            *draft_tokens,
            Plan {
                stack: OfficialStack::Dcp8,
                max_context: *max_model_len,
                max_requests: 1,
                pool_pages: None,
                request_block_popularity_file: request_block_popularity_file
                    .as_ref()
                    .map(Into::into),
                router_bias: None,
            },
        ),
        IterArchSel::MinimaxM4OfficialTp7Batch {
            model,
            draft_config,
            draft_tokens,
            max_model_len,
            request_block_popularity_file,
            max_requests,
            kv_pool_pages,
            router_bias_scale,
        } => (
            model,
            draft_config,
            *draft_tokens,
            Plan {
                stack: OfficialStack::Tp7Batch,
                max_context: *max_model_len,
                max_requests: *max_requests,
                pool_pages: Some(*kv_pool_pages),
                request_block_popularity_file: request_block_popularity_file
                    .as_ref()
                    .map(Into::into),
                router_bias: Some(*router_bias_scale),
            },
        ),
        _ => bail!("expected an official DCP8 or TP7-batch decode selector"),
    };
    anyhow::ensure!(
        model.num_layers.is_none() && model.sim_num_layers.is_none(),
        "the official graphs run the full checkpoint depth"
    );
    Ok(MinimaxM4OfficialInputs {
        target_config: model.model_config.clone(),
        draft_config: draft.clone(),
        plan,
        draft_tokens,
    })
}

pub(crate) fn kimi_k31_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        (
            crate::model::kimi_k31::config::KimiK31ModelCfg,
            crate::model::kimi_k31::config::KimiDsparkCfg,
        ),
        crate::model::kimi_k31::config::KimiK31Parallel,
        ExpertDemand,
    >,
> {
    use crate::model::kimi_k31::config as kimi;
    let IterArchSel::KimiK31VllmNvfp4TpAttnEpMoeDspark {
        model: model_spec,
        draft_config,
        tp_size,
        dp_size,
        ep_fabric,
        max_model_len,
        draft_tokens,
        sparse_mla_shard_q_min_tokens,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
    } = sel
    else {
        bail!("{sel:?} is not kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!(
            "Kimi-K3.1 rejects num_layers/sim_num_layers overrides: the hybrid schedule is fixed"
        );
    }
    let model = kimi::KimiK31ModelCfg::from_json(Path::new(&model_spec.model_config))?;
    let draft = kimi::KimiDsparkCfg::from_json(Path::new(
        draft_config
            .as_deref()
            .unwrap_or("model/config/kimi_k31_pro_dspark.json"),
    ))?;
    anyhow::ensure!(
        *draft_tokens == draft.block_size,
        "DSpark drafts its whole block: draft_tokens must be {}, got {draft_tokens}",
        draft.block_size
    );
    anyhow::ensure!(
        *sparse_mla_shard_q_min_tokens >= 1,
        "sparse_mla_shard_q_min_tokens must be >= 1"
    );
    let ep_fabric: Fabric = match ep_fabric.as_deref().unwrap_or("nvlink") {
        "nvlink" => Fabric::Nvlink,
        "infiniband" => Fabric::Infiniband,
        other => bail!("ep_fabric must be nvlink or infiniband, got {other:?}"),
    };
    let ep_size = tp_size * dp_size;
    let routed_layers = model.num_moe_layers();
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts,
        experts_per_token: model.experts_per_token,
        ep_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: routed_layers,
    };
    let demand = source.demand(0..routed_layers as usize, draft_tokens + 1)?;
    let parallel = kimi::KimiK31Parallel {
        tp_size: *tp_size,
        dp_size: *dp_size,
        gpu_name: gpu.to_string(),
        ep_fabric,
        max_model_len: *max_model_len,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        draft_tokens: *draft_tokens,
        shard_q_min_tokens: *sparse_mla_shard_q_min_tokens,
        backends: Default::default(),
    };
    Ok(ArchInputs {
        model: (model, draft),
        parallel,
        demand,
        weights: None,
    })
}

/// GPUs of a MiniMax-M4 context-parallel prefill group: one NVLink board.
const MINIMAX_M4_CP_RANKS: u16 = 8;

pub(crate) fn minimax_m4_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        (
            crate::model::minimax_m4::config::MinimaxM4ModelCfg,
            crate::model::dspark_draft::DsparkConfig,
        ),
        crate::model::minimax_m4::config::MinimaxM4Parallel,
        ExpertDemand,
    >,
> {
    use crate::model::dspark_draft::DsparkConfig;
    use crate::model::minimax_m4::attention::IndexerSplit;
    use crate::model::minimax_m4::config as m4;
    let mut parallel = m4::MinimaxM4Parallel {
        tp_size: 1,
        dp_size: 1,
        gpu_name: gpu.to_string(),
        max_model_len: 0,
        max_batch_tokens: 0,
        cudagraph_capture_sizes: Vec::new(),
        draft_tokens: 0,
        fused_ag_min_rows: u32::MAX,
        fused_rs_min_rows: u32::MAX,
        attention_prologue: m4::AttentionPrologue::Fused,
        indexer_split: IndexerSplit::Replicated,
        attention: m4::AttentionPlacement::HeadParallel,
        draft_nccl_all_reduce: false,
        expert_placement: m4::expert_placement(0, false),
        backends: Default::default(),
    };
    let (model_spec, draft_config, routing, routing_seed, expert_popularity_file) = match sel {
        IterArchSel::MinimaxM4TpAttnEpMoeDspark {
            model,
            draft_config,
            tp_size,
            dp_size,
            fused_ag_min_rows,
            fused_rs_min_rows,
            indexer_split,
            attention_prologue,
            max_model_len,
            max_batch_tokens,
            draft_tokens,
            routing,
            routing_seed,
            expert_popularity_file,
            num_redundant_experts,
            force_load_balance,
            cudagraph_capture_sizes,
            ..
        } => {
            parallel = m4::MinimaxM4Parallel {
                tp_size: *tp_size,
                dp_size: *dp_size,
                max_model_len: *max_model_len,
                max_batch_tokens: *max_batch_tokens,
                cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
                draft_tokens: *draft_tokens,
                fused_ag_min_rows: *fused_ag_min_rows,
                fused_rs_min_rows: *fused_rs_min_rows,
                attention_prologue: m4::AttentionPrologue::parse(attention_prologue)?,
                indexer_split: IndexerSplit::parse(indexer_split)?,
                expert_placement: m4::expert_placement(*num_redundant_experts, *force_load_balance),
                ..parallel
            };
            (
                model,
                draft_config,
                routing,
                routing_seed,
                expert_popularity_file,
            )
        }
        IterArchSel::MinimaxM4DpAttnEpMoeDspark {
            model,
            draft_config,
            dp_size,
            max_model_len,
            max_batch_tokens,
            draft_tokens,
            routing,
            routing_seed,
            expert_popularity_file,
            num_redundant_experts,
            force_load_balance,
            cudagraph_capture_sizes,
            ..
        } => {
            parallel = m4::MinimaxM4Parallel {
                dp_size: *dp_size,
                max_model_len: *max_model_len,
                max_batch_tokens: *max_batch_tokens,
                cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
                draft_tokens: *draft_tokens,
                expert_placement: m4::expert_placement(*num_redundant_experts, *force_load_balance),
                ..parallel
            };
            (
                model,
                draft_config,
                routing,
                routing_seed,
                expert_popularity_file,
            )
        }
        IterArchSel::MinimaxM4OwnerAttnEpMoeDspark {
            model,
            draft_config,
            tp_size,
            dp_size,
            attention_placement,
            dcp_exchange,
            dcp_exchange_sync_us,
            attention_prologue,
            max_model_len,
            max_batch_tokens,
            draft_tokens,
            draft_nccl_all_reduce,
            routing,
            routing_seed,
            expert_popularity_file,
            num_redundant_experts,
            force_load_balance,
            cudagraph_capture_sizes,
            ..
        } => {
            parallel = m4::MinimaxM4Parallel {
                tp_size: *tp_size,
                dp_size: *dp_size,
                max_model_len: *max_model_len,
                max_batch_tokens: *max_batch_tokens,
                cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
                draft_tokens: *draft_tokens,
                attention_prologue: m4::AttentionPrologue::parse(attention_prologue)?,
                attention: m4::AttentionPlacement::parse(
                    attention_placement,
                    dcp_exchange,
                    *dcp_exchange_sync_us,
                )?,
                draft_nccl_all_reduce: *draft_nccl_all_reduce,
                expert_placement: m4::expert_placement(*num_redundant_experts, *force_load_balance),
                ..parallel
            };
            (
                model,
                draft_config,
                routing,
                routing_seed,
                expert_popularity_file,
            )
        }
        IterArchSel::MinimaxM4Pp {
            model,
            dp_size,
            max_model_len,
            max_batch_tokens,
            routing,
            routing_seed,
            expert_popularity_file,
            num_redundant_experts,
            force_load_balance,
            ..
        } => {
            parallel = m4::MinimaxM4Parallel {
                dp_size: *dp_size,
                max_model_len: *max_model_len,
                max_batch_tokens: *max_batch_tokens,
                expert_placement: m4::expert_placement(*num_redundant_experts, *force_load_balance),
                ..parallel
            };
            (model, &None, routing, routing_seed, expert_popularity_file)
        }
        IterArchSel::MinimaxM4CpPrefillEpMoe {
            model,
            tp_size,
            attention_prologue,
            max_model_len,
            max_batch_tokens,
            routing,
            routing_seed,
            expert_popularity_file,
            num_redundant_experts,
            force_load_balance,
        } => {
            ensure!(
                *tp_size > 0 && MINIMAX_M4_CP_RANKS % *tp_size == 0,
                "tp_size {tp_size} must be 1, 2, 4 or 8: projection groups of the \
                 {MINIMAX_M4_CP_RANKS} context-parallel ranks"
            );
            parallel = m4::MinimaxM4Parallel {
                tp_size: *tp_size,
                dp_size: MINIMAX_M4_CP_RANKS / *tp_size,
                max_model_len: *max_model_len,
                max_batch_tokens: *max_batch_tokens,
                attention_prologue: m4::AttentionPrologue::parse(attention_prologue)?,
                attention: m4::AttentionPlacement::ContextParallel,
                expert_placement: m4::expert_placement(*num_redundant_experts, *force_load_balance),
                ..parallel
            };
            (model, &None, routing, routing_seed, expert_popularity_file)
        }
        other => bail!("{other:?} is not a MiniMax-M4 arch"),
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!("MiniMax-M4 rejects num_layers/sim_num_layers overrides: the dense/MoE schedule is fixed");
    }
    let model = m4::MinimaxM4ModelCfg::from_json(Path::new(&model_spec.model_config))?;
    let draft = DsparkConfig::from_json(Path::new(
        draft_config
            .as_deref()
            .unwrap_or("model/config/minimax_m4_dspark.json"),
    ))?;
    let routed_layers = model.num_moe_layers();
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.n_routed_experts,
        experts_per_token: model.num_experts_per_tok,
        ep_size: parallel.ep_size(),
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: None,
        num_routed_layers: routed_layers,
    };
    let demand = source.demand(0..routed_layers as usize, parallel.draft_tokens + 1)?;
    Ok(ArchInputs {
        model: (model, draft),
        parallel,
        demand,
        weights: None,
    })
}

