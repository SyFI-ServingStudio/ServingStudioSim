//! What an arch selector resolves to: `<family>_inputs` gives the model config, the parallel layout, the expert demand and the
//! weights a builder takes. The DSL programs and the hand-written builders start from the same function.

use std::path::Path;

use crate::unison::model::deepseek_v41::engram_fetch::EngramFetch;
use anyhow::{bail, ensure, Context, Result};

use crate::arch_selector::config::{
    AttnArchSel, DsaGluePricing, FfnArchSel, IterArchSel, ModelSpec, RoutingKind,
};
use crate::arch_selector::config::{DsaHiddenGemmMode, DsaQLoraGemmMode, KdaStateDtype};
use crate::arch_selector::routing::{resolve_routing, resolve_routing_source, ExpertDemandSource};
use crate::common::Fabric;
use crate::contract::weight_layout::WeightLayout;
use crate::timing::bridge::DType;
use crate::timing::routing::RoutingDistribution;
use crate::timing::ExpertDemand;
use crate::unison::model::deepseek_v4::config::{DeepseekV4ModelCfg, DeepseekV4VllmParallel};
use crate::unison::model::deepseek_v41::config as deepseek_v41_config;
use crate::unison::model::deepseek_v41::config::{DeepseekV41ModelCfg, DeepseekV41VllmParallel};
use crate::unison::model::deepseek_v41::data_parallel;
use crate::unison::model::deepseek_v41::deepinfer_dflash;
use crate::unison::model::deepseek_v41::dspark::DsparkCfg;
use crate::unison::model::deepseek_v41::stages;
use crate::unison::model::dflash2_draft::checkpoint::{
    Dflash2Checkpoint, GLM53_DFLASH2, GLM53_FLASH_DFLASH2,
};
use crate::unison::model::dflash2_draft::Dflash2DraftChain;
use crate::unison::model::dflash2_draft::{DraftAttention, DraftTopk};
use crate::unison::model::expert_exchange::ExpertExchange;
use crate::unison::model::glm52::all_to_all_rules::Glm52VllmDsaMoeParallel;
use crate::unison::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::unison::model::glm52::data_parallel_rules::Glm52VllmNvfp4DpAttnParallel;
use crate::unison::model::glm52::pipeline::Glm52VllmNvfp4PpParallel;
use crate::unison::model::glm52::sglang_rules::Glm52SglangNvfp4TpDsaMoeParallel;
use crate::unison::model::glm52::vllm_rules::Glm52VllmNvfp4DsaMoeParallel;
use crate::unison::model::glm53_flash_config::Glm53DsaFront;
use crate::unison::model::glm53_flash_config::Glm53FlashWeightPlacement;
use crate::unison::model::glm53_flash_config::KdaSpecVerify;
use crate::unison::model::glm53_flash_config::{
    Glm53FlashKernelPath, Glm53FlashModelCfg, Glm53FlashQuant, Glm53FlashVllmParallel,
};
use crate::unison::model::glm53_flash_dp_ep::config as glm53_flash_dp_ep_config;
use crate::unison::model::glm53_flash_dp_ep::config::Glm53FlashDflash2Kernels;
use crate::unison::model::glm53_flash_tp::pipeline;
use crate::unison::model::glm53_flash_tp::pipeline::Glm53FlashVllmFp8PpParallel;
use crate::unison::model::inkling::config::{InklingExpertDemand, InklingVllmParallel};
use crate::unison::model::inkling::config::{InklingExpertPrecision, InklingModelCfg};
use crate::unison::model::llama3_config::DenseParallel;
use crate::unison::model::llama3_config::DenseTpParallel;
use crate::unison::model::llama3_config::DpAttnTpFfnParallel;
use crate::unison::model::llama3_config::{DenseWeightPlacement, ModelCfg};
use crate::unison::model::mimo_v2::config::MimoV2ModelCfg;
use crate::unison::model::mimo_v2::config::MimoV2VllmParallel;
use crate::unison::model::qwen35::config::Qwen35ModelCfg;
use crate::unison::model::qwen35::config::Qwen35VllmParallel;
use crate::unison::model::qwen36_local::config::{Qwen36LocalParallel, Qwen36ModelCfg};
use crate::unison::model::qwen3_moe::config::MoeModelCfg;
use crate::unison::model::qwen3_moe::config::Qwen3AttnParallel;
use crate::unison::model::qwen3_moe::config::Qwen3FfnMoeParallel;
use crate::unison::model::qwen3_moe::config::Qwen3Fp8FfnMoeParallel;
use crate::unison::model::qwen3_moe::config::Qwen3MoeFp8Parallel;
use crate::unison::model::qwen3_moe::config::Qwen3MoeParallel;
use crate::unison::model::qwen3_moe::config::Qwen3VllmMoeParallel;
use crate::unison::model::qwen4_exp::config as qwen4_exp_config;
use crate::unison::model::qwen4_exp::config::Qwen4ExpModelCfg;
use crate::unison::model::qwen4_exp::config::Qwen4ExpVllmParallel;
use crate::unison::op::hisparse::HisparseConfig;

/// `ModelSpec` → dense [`ModelCfg`], applying the `sim_num_layers` / `num_layers`
/// override that truncates layer COUNT before `build_configs` (per-layer shape
/// is unchanged, so it is not a cache key).
pub fn dense_model_cfg(model_spec: &ModelSpec) -> Result<ModelCfg> {
    let mut cfg = ModelCfg::from_json(Path::new(&model_spec.model_config))?;
    if let Some(n) = model_spec.sim_num_layers.or(model_spec.num_layers) {
        cfg.num_layers = n;
    }
    Ok(cfg)
}

/// `ModelSpec` → [`MoeModelCfg`] (separate from [`dense_model_cfg`]: MoE configs
/// add `num_experts` / `num_experts_per_tok` / `moe_intermediate_size`).
pub fn moe_model_cfg(model_spec: &ModelSpec) -> Result<MoeModelCfg> {
    let mut cfg = MoeModelCfg::from_json(Path::new(&model_spec.model_config))?;
    if let Some(n) = model_spec.sim_num_layers.or(model_spec.num_layers) {
        cfg.num_layers = n;
    }
    // Fold the `fp8` selector in here — the single choke point every MoE builder
    // (unified + both AFD sides) passes through — so FP8 backend/dtype selection
    // is uniform across archs.
    Ok(cfg.with_fp8(model_spec.fp8))
}

/// `ModelSpec` → exact heterogeneous GLM-5.2 model identity. Unlike the
/// homogeneous dense/MoE helpers, this architecture cannot truncate or scale a
/// representative subset of layers: its full-index and dense/sparse schedules
/// are tied to exact layer numbers.
/// Sparse (MoE) decoder layers, read off the checkpoint's own layer schedule
/// rather than assumed. An expert-popularity profile is keyed by this count.
fn num_sparse_layers(model_cfg: &Glm52ModelCfg) -> u32 {
    model_cfg
        .mlp_layer_types
        .iter()
        .filter(|kind| kind.as_str() == "sparse")
        .count() as u32
}

pub fn glm52_model_cfg(model_spec: &ModelSpec) -> Result<Glm52ModelCfg> {
    ensure_glm52_model_spec(model_spec)?;
    Glm52ModelCfg::from_json(Path::new(&model_spec.model_config))
}

fn ensure_glm52_model_spec(model_spec: &ModelSpec) -> Result<()> {
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!(
            "GLM-5.2 architecture rejects num_layers/sim_num_layers overrides; the exact heterogeneous 78-layer schedule is required"
        );
    }
    Ok(())
}

/// What an arch selector expands to before any kernel is priced: the
/// hand-written arch and its Unison program (`unison::deployment`) are built
/// from the same one.
pub(crate) struct ArchInputs<Model, Parallel, Demand = ()> {
    /// The model config, with the drafter's beside it for a drafting arch.
    pub model: Model,
    pub parallel: Parallel,
    pub demand: Demand,
    /// The weights it keeps, for an arch whose builder does not derive them.
    pub weights: Option<WeightLayout>,
}

pub(crate) fn dense_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<ModelCfg, DenseParallel>> {
    let IterArchSel::Llama3Dense { model: model_spec } = sel else {
        bail!("{sel:?} is not llama3_dense");
    };
    let model = dense_model_cfg(model_spec)?;
    let weights = Some(model.weight_layout(DenseWeightPlacement {
        attn_tp: 1,
        attn_dp: 1,
    }));
    let parallel = DenseParallel {
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand: (),
        weights,
    })
}

pub(crate) fn dense_tp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<ModelCfg, DenseTpParallel>> {
    let IterArchSel::Llama3DenseTp {
        model: model_spec,
        tp_size,
    } = sel
    else {
        bail!("{sel:?} is not llama3_dense_tp");
    };
    let model = dense_model_cfg(model_spec)?;
    let weights = Some(model.weight_layout(DenseWeightPlacement {
        attn_tp: u32::from(*tp_size),
        attn_dp: 1,
    }));
    let parallel = DenseTpParallel {
        tp_size: *tp_size,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand: (),
        weights,
    })
}

pub(crate) fn qwen36_local_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<Qwen36ModelCfg, Qwen36LocalParallel, RoutingDistribution>> {
    let IterArchSel::Qwen36Local {
        model: model_spec,
        routing,
        routing_seed,
        expert_popularity_file,
    } = sel
    else {
        bail!("{sel:?} is not qwen36_local");
    };
    let model = Qwen36ModelCfg::from_json(Path::new(&model_spec.model_config), model_spec)
        .context("loading exact Qwen3.6-35B-A3B FP8 model config")?;
    // EP1: the single rank owns every expert, so the "local" shard the grouped
    // GEMM sees is the whole global distribution.
    let demand = resolve_routing_source(
        *routing,
        *routing_seed,
        model.num_experts.get(),
        1,
        model.num_layers,
        model.top_k,
        expert_popularity_file.as_deref(),
    )?;
    let parallel = Qwen36LocalParallel {
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

pub(crate) fn dp_attn_tp_ffn_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<ModelCfg, DpAttnTpFfnParallel>> {
    let IterArchSel::Llama3DpAttnTpFfn {
        model: model_spec,
        attn_tp_size,
        ffn_tp_size,
    } = sel
    else {
        bail!("{sel:?} is not llama3_dp_attn_tp_ffn");
    };
    let model = dense_model_cfg(model_spec)?;
    let weights = Some(model.weight_layout(DenseWeightPlacement {
        attn_tp: u32::from(*attn_tp_size),
        attn_dp: u32::from(ffn_tp_size / attn_tp_size),
    }));
    let parallel = DpAttnTpFfnParallel {
        attn_tp_size: *attn_tp_size,
        ffn_tp_size: *ffn_tp_size,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand: (),
        weights,
    })
}

pub(crate) fn qwen3_moe_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<MoeModelCfg, Qwen3MoeParallel, RoutingDistribution>> {
    let IterArchSel::Qwen3MoeDpAttnEpFfn {
        model: model_spec,
        attn_tp_size,
        ep_size,
        hp_size,
        nvl_num_gpu,
        routing,
        routing_seed,
        expert_popularity_file,
    } = sel
    else {
        bail!("{sel:?} is not qwen3_moe_dp_attn_ep_ffn");
    };
    let model = moe_model_cfg(model_spec)?;
    let demand = resolve_routing_source(
        *routing,
        *routing_seed,
        model.num_experts.get(),
        *ep_size,
        model.num_layers,
        model.top_k,
        expert_popularity_file.as_deref(),
    )?;
    let parallel = Qwen3MoeParallel {
        attn_tp_size: *attn_tp_size,
        ep_size: *ep_size,
        hp_size: *hp_size,
        nvl_num_gpu: *nvl_num_gpu,
        gpu_name: gpu.to_string(),
    };
    let weights = Some(model.weight_layout(u32::from(*attn_tp_size), u32::from(*ep_size)));
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights,
    })
}

pub(crate) fn qwen3_moe_fp8_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<MoeModelCfg, Qwen3MoeFp8Parallel, RoutingDistribution>> {
    let IterArchSel::Qwen3MoeFp8DpAttnEpFfn {
        model: model_spec,
        attn_tp_size,
        ep_size,
        hp_size,
        nvl_num_gpu,
        routing,
        routing_seed,
        expert_popularity_file,
    } = sel
    else {
        bail!("{sel:?} is not qwen3_moe_fp8_dp_attn_ep_ffn");
    };
    let model = moe_model_cfg(model_spec)?;
    let demand = resolve_routing_source(
        *routing,
        *routing_seed,
        model.num_experts.get(),
        *ep_size,
        model.num_layers,
        model.top_k,
        expert_popularity_file.as_deref(),
    )?;
    let parallel = Qwen3MoeFp8Parallel {
        attn_tp_size: *attn_tp_size,
        ep_size: *ep_size,
        hp_size: *hp_size,
        nvl_num_gpu: *nvl_num_gpu,
        gpu_name: gpu.to_string(),
    };
    let weights = Some(model.weight_layout(u32::from(*attn_tp_size), u32::from(*ep_size)));
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights,
    })
}

pub(crate) fn qwen3_vllm_moe_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<MoeModelCfg, Qwen3VllmMoeParallel, RoutingDistribution>> {
    let IterArchSel::Qwen3VllmMoeDpAttnEpFfn {
        model: model_spec,
        attn_tp_size,
        ep_size,
        hp_size,
        nvl_num_gpu,
        routing,
        routing_seed,
        expert_popularity_file,
    } = sel
    else {
        bail!("{sel:?} is not qwen3_vllm_moe_dp_attn_ep_ffn");
    };
    let model = moe_model_cfg(model_spec)?;
    let demand = resolve_routing_source(
        *routing,
        *routing_seed,
        model.num_experts.get(),
        *ep_size,
        model.num_layers,
        model.top_k,
        expert_popularity_file.as_deref(),
    )?;
    // Without attention DP the attention group is the EP group.
    ensure!(
        attn_tp_size == ep_size && *hp_size == 1,
        "qwen3_vllm_moe_dp_attn_ep_ffn needs attn_tp_size == ep_size and hp_size 1, got \
         attn_tp_size {attn_tp_size}, ep_size {ep_size}, hp_size {hp_size}"
    );
    let parallel = Qwen3VllmMoeParallel {
        attn_tp_size: *attn_tp_size,
        ep_size: *ep_size,
        hp_size: *hp_size,
        nvl_num_gpu: *nvl_num_gpu,
        gpu_name: gpu.to_string(),
    };
    let weights = Some(model.weight_layout(u32::from(*attn_tp_size), u32::from(*ep_size)));
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights,
    })
}

/// The one expert-parallel width the DeepSeek V4 selectors model, over one
/// NVLink domain of as many GPUs: the selectors take no `ep_size`, and routing
/// and the parallel layout both read it from here.
const DEEPSEEK_V4_EP_SIZE: u16 = 4;

/// Routing goes through the same profile loader Qwen and GLM use.
pub(crate) fn deepseek_v4_inputs(
    sel: &IterArchSel,
    step_tokens: Option<u32>,
    gpu: &str,
) -> Result<ArchInputs<DeepseekV4ModelCfg, DeepseekV4VllmParallel, RoutingDistribution>> {
    let (IterArchSel::DeepseekV4Vllm {
        model: model_spec,
        routing,
        routing_seed,
        expert_popularity_file,
    }
    | IterArchSel::DeepseekV4VllmSerialStreams {
        model: model_spec,
        routing,
        routing_seed,
        expert_popularity_file,
    }) = sel
    else {
        bail!("{sel:?} is not a DeepSeek V4 arch");
    };
    let model = DeepseekV4ModelCfg::from_json(Path::new(&model_spec.model_config), model_spec)
        .context("loading exact DeepSeek V4 model config")?;
    let demand = resolve_routing_source(
        *routing,
        *routing_seed,
        model.num_experts.get(),
        DEEPSEEK_V4_EP_SIZE,
        model.num_layers,
        model.top_k,
        expert_popularity_file.as_deref(),
    )?;
    let parallel = DeepseekV4VllmParallel {
        ep_size: DEEPSEEK_V4_EP_SIZE,
        nvl_num_gpu: DEEPSEEK_V4_EP_SIZE,
        gpu_name: gpu.to_string(),
        serialize_streams: matches!(sel, IterArchSel::DeepseekV4VllmSerialStreams { .. }),
        max_num_batched_tokens: step_tokens.unwrap_or(model.max_model_len),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

/// Routed demand resolves through the shared [`ExpertDemandSource`]: one
/// binding over all 40 routed layers. The routed kernel is profiled on the
/// capture's token corpus, so `routing = corpus` is the production choice.
pub(crate) fn deepseek_v41_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<DeepseekV41ModelCfg, DeepseekV41VllmParallel, ExpertDemand>> {
    let (IterArchSel::DeepseekV41Vllm {
        model: model_spec,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        decoder_swa_bounded_replay,
        max_model_len,
        max_num_batched_tokens,
        cudagraph_capture_sizes,
    }
    | IterArchSel::DeepseekV41VllmSerialStreams {
        model: model_spec,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        decoder_swa_bounded_replay,
        max_model_len,
        max_num_batched_tokens,
        cudagraph_capture_sizes,
    }) = sel
    else {
        bail!("{sel:?} is not a DeepSeek-V4.1 TP arch");
    };
    let model = deepseek_v41_model_cfg(model_spec)?;
    let parallel = DeepseekV41VllmParallel {
        tp_size: deepseek_v41_config::TP_SIZE,
        ep_size: deepseek_v41_config::EP_SIZE,
        gpu_name: gpu.to_string(),
        serialize_streams: matches!(sel, IterArchSel::DeepseekV41VllmSerialStreams { .. }),
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_model_len: deepseek_v41_config::resolve_max_model_len(
            *max_model_len,
            model.max_position_embeddings,
        )?,
        max_num_batched_tokens: *max_num_batched_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
    };
    let demand = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts,
        experts_per_token: model.top_k,
        ep_size: parallel.ep_size as u16,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: model.num_layers,
    }
    .demand(0..model.num_layers as usize, 1)?;
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

fn deepseek_v41_model_cfg(model_spec: &ModelSpec) -> Result<DeepseekV41ModelCfg> {
    DeepseekV41ModelCfg::from_json(Path::new(&model_spec.model_config), model_spec)
        .context("loading exact DeepSeek-V4.1-Flash model config")
}

pub(crate) fn deepseek_v41_dspark_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<(DeepseekV41ModelCfg, DsparkDraft), DeepseekV41VllmParallel, ExpertDemand>> {
    let IterArchSel::DeepseekV41VllmDspark {
        model: model_spec,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        max_model_len,
        draft_tokens,
        decoder_swa_bounded_replay,
        max_num_batched_tokens,
        cudagraph_capture_sizes,
    } = sel
    else {
        bail!("{sel:?} is not deepseek_v41_vllm_dspark");
    };
    let model = deepseek_v41_model_cfg(model_spec)?;
    let parallel = DeepseekV41VllmParallel {
        tp_size: deepseek_v41_config::TP_SIZE,
        ep_size: deepseek_v41_config::EP_SIZE,
        gpu_name: gpu.to_string(),
        serialize_streams: false,
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_model_len: deepseek_v41_config::resolve_max_model_len(
            *max_model_len,
            model.max_position_embeddings,
        )?,
        max_num_batched_tokens: *max_num_batched_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
    };
    let (demand, dspark) = deepseek_v41_dspark_demand(
        &model,
        model_spec,
        parallel.ep_size as u16,
        *routing,
        *routing_seed,
        expert_popularity_file.as_deref(),
        token_corpus_file.as_deref(),
        *draft_tokens,
    )?;
    Ok(ArchInputs {
        model: (model, dspark),
        parallel,
        demand,
        weights: None,
    })
}

/// Routed demand resolves as for [`deepseek_v41_inputs`]: one binding over all
/// 40 routed layers, verify width 1.
pub(crate) fn deepseek_v41_dp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        DeepseekV41ModelCfg,
        (data_parallel::DeepseekV41VllmDpParallel, EngramFetch),
        ExpertDemand,
    >,
> {
    let IterArchSel::DeepseekV41VllmDpAttnEpMoe {
        model: model_spec,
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
    } = sel
    else {
        bail!("{sel:?} is not deepseek_v41_vllm_dp_attn_ep_moe");
    };
    let model = deepseek_v41_model_cfg(model_spec)?;
    let parallel = data_parallel::DeepseekV41VllmDpParallel {
        gpu_name: gpu.to_string(),
        max_model_len: deepseek_v41_config::resolve_max_model_len(
            *max_model_len,
            model.max_position_embeddings,
        )?,
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_num_batched_tokens: *max_num_batched_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        deepinfer: crate::arch_selector::config::deepseek_v41_dp_engine(
            *engine,
            *num_redundant_experts,
            *yoco_keep_tokens,
            *engram_fetch,
            *force_load_balance,
            *prefill_chunk_tokens,
            *deepinfer_max_num_seqs,
        )?,
        dp_size: *dp_size,
    };
    let demand = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts,
        experts_per_token: model.top_k,
        ep_size: *dp_size as u16,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: model.num_layers,
    }
    .demand(0..model.num_layers as usize, 1)?;
    Ok(ArchInputs {
        model,
        parallel: (parallel, *engram_fetch),
        demand,
        weights: None,
    })
}

/// Routed demand is one binding over all 40 routed layers at EP1, verify
/// width 1.
pub(crate) fn deepseek_v41_pp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<DeepseekV41ModelCfg, (stages::DeepseekV41VllmPpParallel, EngramFetch), ExpertDemand>,
> {
    let IterArchSel::DeepseekV41VllmPp {
        model: model_spec,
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
    } = sel
    else {
        bail!("{sel:?} is not deepseek_v41_vllm_pp");
    };
    let model = deepseek_v41_model_cfg(model_spec)?;
    let parallel = stages::DeepseekV41VllmPpParallel {
        pp_size: *pp_size,
        layer_partition: layer_partition.clone(),
        gpu_name: gpu.to_string(),
        max_model_len: deepseek_v41_config::resolve_max_model_len(
            *max_model_len,
            model.max_position_embeddings,
        )?,
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_num_batched_tokens: *max_num_batched_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        stage_layers: stages::parse_stage_layers(stage_layers)?,
        cut_handoff: *cut_handoff,
        deepinfer: crate::arch_selector::config::deepseek_v41_dp_engine(
            *engine,
            0,
            *yoco_keep_tokens,
            *engram_fetch,
            false,
            0,
            *deepinfer_max_num_seqs,
        )?,
    };
    let demand = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts,
        experts_per_token: model.top_k,
        ep_size: 1,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: model.num_layers,
    }
    .demand(0..model.num_layers as usize, 1)?;
    Ok(ArchInputs {
        model,
        parallel: (parallel, *engram_fetch),
        demand,
        weights: None,
    })
}

/// How a `deepseek_v41_vllm_dp_attn_ep_moe_dspark` deployment runs.
pub(crate) struct DeepseekV41DpDsparkParallel {
    pub target: data_parallel::DeepseekV41VllmDpParallel,
    pub engram_fetch: EngramFetch,
    /// The proposer's DeepInfer options; None under vLLM.
    pub dflash: Option<deepinfer_dflash::DflashDeepInfer>,
}

pub(crate) fn deepseek_v41_dp_dspark_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<(DeepseekV41ModelCfg, DsparkDraft), DeepseekV41DpDsparkParallel, ExpertDemand>>
{
    let IterArchSel::DeepseekV41VllmDpAttnEpMoeDspark {
        model: model_spec,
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
    } = sel
    else {
        bail!("{sel:?} is not deepseek_v41_vllm_dp_attn_ep_moe_dspark");
    };
    let model = deepseek_v41_model_cfg(model_spec)?;
    let (deepinfer, dflash) = crate::arch_selector::config::deepseek_v41_dp_dspark_engine(
        *engine,
        *num_redundant_experts,
        *draft_num_redundant_experts,
        *yoco_keep_tokens,
        *engram_fetch,
        *force_load_balance,
        *deepinfer_max_num_seqs,
        *deepinfer_graph_interval,
        *deepinfer_draft_graph_interval,
        crate::unison::model::deepseek_v41::deepinfer_dflash::DeepInferSampling {
            top_p: *sampler_top_p,
            top_k: *sampler_top_k,
            top_logprobs: *sampler_top_logprobs,
        },
    )?
    .unzip();
    let target = data_parallel::DeepseekV41VllmDpParallel {
        gpu_name: gpu.to_string(),
        max_model_len: deepseek_v41_config::resolve_max_model_len(
            *max_model_len,
            model.max_position_embeddings,
        )?,
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_num_batched_tokens: *max_num_batched_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        deepinfer,
        dp_size: data_parallel::DP_SIZE,
    };
    let (demand, dspark) = deepseek_v41_dspark_demand(
        &model,
        model_spec,
        target.dp_size as u16,
        *routing,
        *routing_seed,
        expert_popularity_file.as_deref(),
        token_corpus_file.as_deref(),
        *draft_tokens,
    )?;
    Ok(ArchInputs {
        model: (model, dspark),
        parallel: DeepseekV41DpDsparkParallel {
            target,
            engram_fetch: *engram_fetch,
            dflash,
        },
        demand,
        weights: None,
    })
}

/// The DSpark proposer of a DeepSeek-V4.1 deployment.
pub(crate) struct DsparkDraft {
    pub cfg: DsparkCfg,
    /// The draft MoE's demand, uniform: draft routes are not captured (design
    /// D1).
    pub demand: ExpertDemand,
    pub draft_tokens: u32,
}

/// The target's routed demand at the verify width, and the proposer.
#[allow(clippy::too_many_arguments)]
fn deepseek_v41_dspark_demand(
    model_cfg: &DeepseekV41ModelCfg,
    model_spec: &ModelSpec,
    ep_size: u16,
    routing_kind: RoutingKind,
    routing_seed: Option<u64>,
    expert_popularity_file: Option<&str>,
    token_corpus_file: Option<&str>,
    draft_tokens: u32,
) -> Result<(ExpertDemand, DsparkDraft)> {
    let cfg = DsparkCfg::from_json(Path::new(&model_spec.model_config))
        .context("loading the DSpark config")?;
    let verify_width = draft_tokens
        .checked_add(1)
        .context("speculative draft_tokens + 1 overflows u32")?;
    let target = ExpertDemandSource {
        kind: routing_kind,
        seed: routing_seed,
        num_experts: model_cfg.num_experts,
        experts_per_token: model_cfg.top_k,
        ep_size,
        expert_popularity_file,
        token_corpus_file,
        num_routed_layers: model_cfg.num_layers,
    }
    .demand(0..model_cfg.num_layers as usize, verify_width)?;
    let demand = ExpertDemandSource {
        kind: RoutingKind::Uniform,
        seed: None,
        num_experts: cfg.num_experts,
        experts_per_token: cfg.top_k,
        ep_size,
        expert_popularity_file: None,
        token_corpus_file: None,
        num_routed_layers: 1,
    }
    .demand(0..1, 1)?;
    Ok((
        target,
        DsparkDraft {
            cfg,
            demand,
            draft_tokens,
        },
    ))
}

pub(crate) fn glm52_all_to_all_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<(Glm52ModelCfg, Glm52MtpMode), Glm52VllmDsaMoeParallel, RoutingDistribution>>
{
    let IterArchSel::Glm52VllmDsaMoe {
        model: model_spec,
        ep_size,
        nvl_num_gpu,
        routing,
        routing_seed,
        mtp_mode,
        expert_popularity_file,
    } = sel
    else {
        bail!("{sel:?} is not glm52_vllm_dsa_moe");
    };
    let model = glm52_model_cfg(model_spec).context("loading exact GLM-5.2 model config")?;
    let demand = resolve_routing_source(
        *routing,
        *routing_seed,
        model.num_experts.get(),
        *ep_size,
        // GLM's first three decoder layers are dense, so the MoE-layer count a
        // popularity profile is keyed by is NOT `num_layers` (unlike Qwen,
        // where every layer is sparse).
        num_sparse_layers(&model),
        model.router_top_k,
        expert_popularity_file.as_deref(),
    )?;
    let parallel = Glm52VllmDsaMoeParallel {
        ep_size: *ep_size,
        nvl_num_gpu: *nvl_num_gpu,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model: (model, *mtp_mode),
        parallel,
        demand,
        weights: None,
    })
}

/// The routed demand of a `glm52_vllm_nvfp4_dsa_moe` deployment.
pub(crate) struct Glm52Nvfp4Demand {
    pub body: ExpertDemand,
    pub mtp_mode: Glm52MtpMode,
    /// Only when the layer exists: a marginal has no layer axis left to slice,
    /// so resolving one for an `mtp_mode: off` build could only fail on
    /// evidence that build never reads.
    pub mtp: Option<ExpertDemand>,
}

pub(crate) fn glm52_nvfp4_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<Glm52ModelCfg, Glm52VllmNvfp4DsaMoeParallel, Glm52Nvfp4Demand>> {
    let IterArchSel::Glm52VllmNvfp4DsaMoe {
        model: model_spec,
        ep_size,
        nvl_num_gpu,
        max_model_len,
        routing,
        routing_seed,
        mtp_mode,
        expert_popularity_file,
        token_corpus_file,
    } = sel
    else {
        bail!("{sel:?} is not glm52_vllm_nvfp4_dsa_moe");
    };
    let model = glm52_nvfp4_model_cfg(model_spec)?;
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts.get(),
        experts_per_token: model.router_top_k,
        ep_size: *ep_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: num_sparse_layers(&model),
    };
    // Ordinary decode submits one row per request, so a verify block is one
    // token wide and a contiguous draw is a single draw.
    let body = num_sparse_layers(&model) as usize;
    let demand = Glm52Nvfp4Demand {
        body: source.demand(0..body, 1)?,
        mtp_mode: *mtp_mode,
        mtp: (*mtp_mode != Glm52MtpMode::Off)
            .then(|| source.demand(body..body + 1, 1))
            .transpose()?,
    };
    let parallel = Glm52VllmNvfp4DsaMoeParallel {
        ep_size: *ep_size,
        nvl_num_gpu: *nvl_num_gpu,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

/// [`glm52_model_cfg`] of an NVFP4 arch: the arch encodes the routed weights'
/// quantization itself, so `fp8` must be off.
fn glm52_nvfp4_model_cfg(model_spec: &ModelSpec) -> Result<Glm52ModelCfg> {
    ensure!(
        !model_spec.fp8,
        "a GLM NVFP4 arch requires fp8=false; it encodes the routed weights itself"
    );
    glm52_model_cfg(model_spec).context("loading exact GLM NVFP4 config")
}

/// Routing is folded over `ep_size` ranks, so a popularity profile must have
/// been captured at that `expert_parallel_size`.
pub(crate) fn glm52_dp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<Glm52ModelCfg, (Glm52VllmNvfp4DpAttnParallel, Option<HisparseConfig>), ExpertDemand>,
> {
    let (IterArchSel::Glm52VllmNvfp4DpAttnDsaMoe {
        model: model_spec,
        ep_size,
        nvl_num_gpu,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
        expert_exchange,
        dsa_topk_decode,
        indexer_shard_min_context,
        indexer_shard_candidates,
        ..
    }
    | IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 {
        model: model_spec,
        ep_size,
        nvl_num_gpu,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
        expert_exchange,
        dsa_topk_decode,
        indexer_shard_min_context,
        indexer_shard_candidates,
        ..
    }) = sel
    else {
        bail!("{sel:?} is not a GLM-5.2/5.3 NVFP4 DP-attention selector");
    };
    let model = glm52_nvfp4_model_cfg(model_spec)?;
    let verify_width = sel
        .draft_tokens()
        .unwrap_or(0)
        .checked_add(1)
        .context("speculative draft_tokens + 1 overflows u32")?;
    let demand = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts.get(),
        experts_per_token: model.router_top_k,
        ep_size: *ep_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: num_sparse_layers(&model),
    }
    .demand(0..num_sparse_layers(&model) as usize, verify_width)?;
    let parallel = Glm52VllmNvfp4DpAttnParallel {
        ep_size: *ep_size,
        nvl_num_gpu: *nvl_num_gpu,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
        cudagraph_capture_sizes: {
            let mut sizes = cudagraph_capture_sizes.to_vec();
            sizes.sort_unstable();
            sizes.dedup();
            sizes
        },
        expert_exchange: *expert_exchange,
        dsa_topk_decode: *dsa_topk_decode,
        indexer_shard_min_context: *indexer_shard_min_context,
        indexer_shard_candidates: indexer_shard_candidates.unwrap_or(2_048),
    };
    let hisparse = sel.hisparse().map_err(anyhow::Error::msg)?;
    Ok(ArchInputs {
        model,
        parallel: (parallel, hisparse),
        demand,
        weights: None,
    })
}

/// The GLM-5.3 DFlash2 proposer of a deployment.
pub(crate) struct Glm53Dflash2Draft {
    pub draft_tokens: u32,
    pub sliding_window: u32,
    pub chain: Dflash2DraftChain,
}

pub(crate) fn glm53_dflash2_draft(sel: &IterArchSel) -> Result<Glm53Dflash2Draft> {
    match sel {
        // vLLM's draft chain, no option of it a param.
        IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 {
            draft_tokens,
            draft_sliding_window,
            ..
        } => Ok(Glm53Dflash2Draft {
            draft_tokens: *draft_tokens,
            sliding_window: *draft_sliding_window,
            chain: Dflash2DraftChain::default(),
        }),
        IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 {
            draft_tokens,
            draft_sliding_window,
            draft_attention,
            draft_topk,
            draft_context_kv_store,
            draft_qk_norm_rope_kv_write,
            draft_conv_residual_norm,
            ..
        } => {
            ensure_dflash2_depth(&GLM53_DFLASH2, *draft_tokens)?;
            Ok(Glm53Dflash2Draft {
                draft_tokens: *draft_tokens,
                sliding_window: *draft_sliding_window,
                chain: Dflash2DraftChain {
                    attention: *draft_attention,
                    topk: *draft_topk,
                    context_kv_store: *draft_context_kv_store,
                    qk_norm_rope_kv_write: *draft_qk_norm_rope_kv_write,
                    conv_residual_norm: *draft_conv_residual_norm,
                },
            })
        }
        other => bail!("{other:?} does not draft with the GLM-5.3 DFlash2 checkpoint"),
    }
}

fn ensure_dflash2_depth(checkpoint: &Dflash2Checkpoint, draft_tokens: u32) -> Result<()> {
    ensure!(
        (1..=checkpoint.draft_tokens()).contains(&draft_tokens),
        "the {} draft has block_size {} and drafts 1..={} tokens, not {draft_tokens}",
        checkpoint.name,
        checkpoint.block_size,
        checkpoint.draft_tokens()
    );
    Ok(())
}

/// Routing is resolved at EP1 because one GPU owns all experts, so a
/// popularity profile must have been captured with `expert_parallel_size == 1`.
pub(crate) fn glm52_pp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<Glm52ModelCfg, Glm52VllmNvfp4PpParallel, ExpertDemand>> {
    let IterArchSel::Glm52VllmNvfp4PpDsaMoe {
        model: model_spec,
        pp_size,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
    } = sel
    else {
        bail!("{sel:?} is not glm52_vllm_nvfp4_pp_dsa_moe");
    };
    let model = glm52_nvfp4_model_cfg(model_spec)?;
    let demand = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts.get(),
        experts_per_token: model.router_top_k,
        ep_size: 1,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: num_sparse_layers(&model),
    }
    .demand(0..num_sparse_layers(&model) as usize, 1)?;
    let parallel = Glm52VllmNvfp4PpParallel {
        pp_size: *pp_size,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

/// The MTP proposer of a `glm52_vllm_nvfp4_dsa_moe_speculative` deployment.
pub(crate) struct Glm52MtpDraft {
    pub mode: Glm52MtpMode,
    pub draft_tokens: u32,
    /// The proposer's first call forwards the target's verify rows through the
    /// MTP layer; only its later calls submit one row per request.
    pub first_demand: ExpertDemand,
    pub recurrent_demand: ExpertDemand,
}

pub(crate) fn glm52_mtp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<(Glm52ModelCfg, Glm52MtpDraft), Glm52VllmNvfp4DsaMoeParallel, ExpertDemand>>
{
    let IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative {
        model: model_spec,
        ep_size,
        nvl_num_gpu,
        max_model_len,
        routing,
        routing_seed,
        mtp_mode,
        draft_tokens,
        expert_popularity_file,
        token_corpus_file,
    } = sel
    else {
        bail!("{sel:?} is not glm52_vllm_nvfp4_dsa_moe_speculative");
    };
    ensure!(
        *mtp_mode != Glm52MtpMode::Off,
        "a speculative GLM must run its MTP layer; mtp_mode=off leaves it with nothing to \
         draft with"
    );
    let model = glm52_nvfp4_model_cfg(model_spec)?;
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts.get(),
        experts_per_token: model.router_top_k,
        ep_size: *ep_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: num_sparse_layers(&model),
    };
    // The target verifies the drafted positions plus the token they extend, so
    // one request contributes `draft_tokens + 1` consecutive rows to a body
    // step.
    let verify_width = draft_tokens
        .checked_add(1)
        .context("speculative draft_tokens + 1 overflows u32")?;
    let body = num_sparse_layers(&model) as usize;
    let demand = source.demand(0..body, verify_width)?;
    let mtp = Glm52MtpDraft {
        mode: *mtp_mode,
        draft_tokens: *draft_tokens,
        first_demand: source.demand(body..body + 1, verify_width)?,
        recurrent_demand: source.demand(body..body + 1, 1)?,
    };
    let parallel = Glm52VllmNvfp4DsaMoeParallel {
        ep_size: *ep_size,
        nvl_num_gpu: *nvl_num_gpu,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model: (model, mtp),
        parallel,
        demand,
        weights: None,
    })
}

pub(crate) fn glm53_flash_tp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<Glm53FlashModelCfg, Glm53FlashVllmParallel, ExpertDemand>> {
    let (IterArchSel::Glm53FlashVllmFp8KdaDsaMoe {
        model: model_spec,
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
        model: model_spec,
        tp_size,
        enable_expert_parallel,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
        ..
    }) = sel
    else {
        bail!("{sel:?} is not a GLM-5.3-Flash tensor-parallel arch");
    };
    let (model, demand) = glm53_flash_model_and_demand(
        model_spec,
        glm53_flash_quant(sel),
        if *enable_expert_parallel { *tp_size } else { 1 },
        *routing,
        *routing_seed,
        expert_popularity_file.as_deref(),
        token_corpus_file.as_deref(),
    )?;
    let parallel = Glm53FlashVllmParallel {
        tp_size: *tp_size,
        enable_expert_parallel: *enable_expert_parallel,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
        cudagraph_capture_sizes: cudagraph_capture_sizes.to_vec(),
        kernel_path: glm53_flash_kernel_path(sel)?,
    };
    let weights = Some(
        model.weight_layout(&Glm53FlashWeightPlacement::tensor_parallel(
            u32::from(*tp_size),
            *enable_expert_parallel,
        )),
    );
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights,
    })
}

/// The exact GLM-5.3-Flash config, which must declare the arch tag's
/// quantization (`fp8: true` exactly for the FP8 block checkpoint).
fn glm53_flash_model_cfg(
    model_spec: &ModelSpec,
    quant: Glm53FlashQuant,
) -> Result<Glm53FlashModelCfg> {
    let model_cfg = Glm53FlashModelCfg::from_json(Path::new(&model_spec.model_config))
        .context("loading GLM-5.3-Flash config")?;
    anyhow::ensure!(
        model_cfg.quant == quant,
        "{} declares a {} checkpoint, but the arch is the {} one",
        model_spec.model_config,
        model_cfg.quant.tag(),
        quant.tag()
    );
    anyhow::ensure!(
        model_spec.fp8 == (quant == Glm53FlashQuant::Fp8Block),
        "GLM-5.3-Flash {}: set fp8: {}",
        quant.tag(),
        quant == Glm53FlashQuant::Fp8Block
    );
    Ok(model_cfg)
}

/// The exact GLM-5.3-Flash config and its routed demand folded to `ep_size`
/// ranks. Routing is resolved over the 42 routed layers; a corpus captured with
/// MTP off records exactly those.
fn glm53_flash_model_and_demand(
    model_spec: &ModelSpec,
    quant: Glm53FlashQuant,
    ep_size: u16,
    routing_kind: RoutingKind,
    routing_seed: Option<u64>,
    expert_popularity_file: Option<&str>,
    token_corpus_file: Option<&str>,
) -> Result<(
    Glm53FlashModelCfg,
    crate::timing::expert_demand::ExpertDemand,
)> {
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!(
            "GLM-5.3-Flash architecture rejects num_layers/sim_num_layers overrides; the exact hybrid 45-layer schedule is required"
        );
    }
    let model_cfg = glm53_flash_model_cfg(model_spec, quant)?;
    let routed_layers = model_cfg.num_moe_layers();
    let source = ExpertDemandSource {
        kind: routing_kind,
        seed: routing_seed,
        num_experts: model_cfg.n_routed_experts,
        experts_per_token: model_cfg.num_experts_per_tok,
        ep_size,
        expert_popularity_file,
        token_corpus_file,
        num_routed_layers: routed_layers,
    };
    // Ordinary decode: one row per request, so a verify block is one token.
    let demand = source.demand(0..routed_layers as usize, 1)?;
    Ok((model_cfg, demand))
}

pub(crate) fn inkling_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<InklingModelCfg, InklingVllmParallel, InklingExpertDemand>> {
    let IterArchSel::InklingVllmNvfp4RelAttnMoe {
        model: model_spec,
        tp_size,
        enable_expert_parallel,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
    } = sel
    else {
        bail!("{sel:?} is not inkling_vllm_nvfp4_rel_attn_moe");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!(
            "Inkling architecture rejects num_layers/sim_num_layers overrides; the exact \
             local/global and dense/MoE layer schedule is required"
        );
    }
    anyhow::ensure!(
        !model_spec.fp8,
        "Inkling NVFP4: set fp8: false (the checkpoint is ModelOpt NVFP4)"
    );
    let model_cfg = InklingModelCfg::from_json(Path::new(&model_spec.model_config))
        .context("loading Inkling config")?;
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model_cfg.n_routed_experts,
        experts_per_token: model_cfg.num_experts_per_tok,
        ep_size: if *enable_expert_parallel { *tp_size } else { 1 },
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: model_cfg.num_moe_layers(),
    };
    // Ordinary decode: one row per request, so a verify block is one token.
    let demand_for = |precision: InklingExpertPrecision| -> Result<Option<ExpertDemand>> {
        model_cfg
            .moe_layer_range(precision)?
            .map(|layers| source.demand(layers, 1))
            .transpose()
    };
    let demand = InklingExpertDemand {
        nvfp4: demand_for(InklingExpertPrecision::Nvfp4)?,
        bf16: demand_for(InklingExpertPrecision::Bf16)?,
    };
    let parallel = InklingVllmParallel {
        tp_size: *tp_size,
        enable_expert_parallel: *enable_expert_parallel,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
        cudagraph_capture_sizes: cudagraph_capture_sizes.to_vec(),
    };
    Ok(ArchInputs {
        model: model_cfg,
        parallel,
        demand,
        weights: None,
    })
}

pub(crate) fn mimo_v2_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<MimoV2ModelCfg, MimoV2VllmParallel, ExpertDemand>> {
    let IterArchSel::MimoV2VllmFp8SwaMoe {
        model: model_spec,
        tp_size,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
    } = sel
    else {
        bail!("{sel:?} is not mimo_v2_vllm_fp8_swa_moe");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!(
            "MiMo-V2 architecture rejects num_layers/sim_num_layers overrides; the exact \
             global/sliding-window and dense/MoE layer schedule is required"
        );
    }
    anyhow::ensure!(
        model_spec.fp8,
        "MiMo-V2: set fp8: true (the checkpoint's linears are block FP8)"
    );
    let model_cfg = MimoV2ModelCfg::from_json(Path::new(&model_spec.model_config))
        .context("loading MiMo-V2 config")?;
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model_cfg.n_routed_experts,
        experts_per_token: model_cfg.num_experts_per_tok,
        ep_size: *tp_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: model_cfg.num_moe_layers(),
    };
    // Ordinary decode: one row per request, so a verify block is one token.
    let demand = source.demand(0..model_cfg.num_moe_layers() as usize, 1)?;
    let parallel = MimoV2VllmParallel {
        tp_size: *tp_size,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
        cudagraph_capture_sizes: cudagraph_capture_sizes.to_vec(),
    };
    Ok(ArchInputs {
        model: model_cfg,
        parallel,
        demand,
        weights: None,
    })
}

pub(crate) fn qwen35_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<Qwen35ModelCfg, Qwen35VllmParallel>> {
    let IterArchSel::Qwen35VllmNvfp4GdnDense {
        model: model_spec,
        max_model_len,
        cudagraph_capture_sizes,
    } = sel
    else {
        bail!("{sel:?} is not qwen35_vllm_nvfp4_gdn_dense");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!(
            "Qwen3.5 GDN architecture rejects num_layers/sim_num_layers overrides; the exact \
             GDN/GQA layer schedule is required"
        );
    }
    let model_cfg = Qwen35ModelCfg::from_json(Path::new(&model_spec.model_config))
        .context("loading Qwen3.5 config")?;
    let parallel = Qwen35VllmParallel {
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
        cudagraph_capture_sizes: cudagraph_capture_sizes.to_vec(),
    };
    Ok(ArchInputs {
        model: model_cfg,
        parallel,
        demand: (),
        weights: None,
    })
}

/// The checkpoint's layer schedule is exact, so layer-count overrides are
/// rejected. Routing is resolved over the body's routed layers; a corpus
/// captured with MTP on records the MTP layer as one more.
pub(crate) fn qwen4_exp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<Qwen4ExpModelCfg, Qwen4ExpVllmParallel, qwen4_exp_config::Qwen4ExpDemand>> {
    let IterArchSel::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative {
        model: model_spec,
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
    } = sel
    else {
        bail!("{sel:?} is not qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!(
            "Qwen4Exp architecture rejects num_layers/sim_num_layers overrides; the exact \
             GDN/QSA layer schedule is required"
        );
    }
    let model = Qwen4ExpModelCfg::from_json(Path::new(&model_spec.model_config))
        .context("loading Qwen4Exp config")?;
    let routed_layers = model.num_layers();
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts,
        experts_per_token: model.experts_per_token,
        ep_size: 1,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: routed_layers,
    };
    // A verify step carries `draft_tokens + 1` rows per request, as does the
    // MTP's first pass; its later passes carry one.
    let verify_width = draft_tokens
        .checked_add(1)
        .context("speculative draft_tokens + 1 overflows u32")?;
    let body = routed_layers as usize;
    let demand = qwen4_exp_config::Qwen4ExpDemand {
        body: source.demand(0..body, verify_width)?,
        mtp: source.demand(body..body + 1, verify_width)?,
        mtp_recurrent: source.demand(body..body + 1, 1)?,
    };
    let parallel = Qwen4ExpVllmParallel {
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        draft_tokens: *draft_tokens,
        kv_cache_dtype: *kv_cache_dtype,
        indexer_kv_dtype: *indexer_kv_dtype,
        ple_table_residency: *ple_table_residency,
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

/// Routing is resolved at EP1 because one GPU owns all 288 experts.
pub(crate) fn glm53_flash_pp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<Glm53FlashModelCfg, Glm53FlashVllmFp8PpParallel, ExpertDemand>> {
    let (IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe {
        model: model_spec,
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
        model: model_spec,
        pp_size,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
        layer_partition,
        ..
    }) = sel
    else {
        bail!("{sel:?} is not a GLM-5.3-Flash pipeline arch");
    };
    let (model, demand) = glm53_flash_model_and_demand(
        model_spec,
        glm53_flash_quant(sel),
        1,
        *routing,
        *routing_seed,
        expert_popularity_file.as_deref(),
        token_corpus_file.as_deref(),
    )?;
    let parallel = Glm53FlashVllmFp8PpParallel {
        pp_size: *pp_size,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        layer_partition: layer_partition.clone(),
        kernel_path: glm53_flash_kernel_path(sel)?,
    };
    let mut layer_stages = Vec::new();
    for (stage, (start, end)) in pipeline::stage_ranges(model.num_layers, &parallel)?
        .into_iter()
        .enumerate()
    {
        layer_stages.extend((start..end).map(|_| stage as u32));
    }
    let weights = Some(model.weight_layout(&Glm53FlashWeightPlacement::pipeline(layer_stages)));
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights,
    })
}

pub(crate) fn glm53_flash_dp_ep_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        Glm53FlashModelCfg,
        glm53_flash_dp_ep_config::Glm53FlashDpAttnEpParallel,
        ExpertDemand,
    >,
> {
    let (IterArchSel::Glm53FlashVllmFp8DpAttnEpMoe {
        model: model_spec,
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
        model: model_spec,
        ep_size,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
        ..
    }) = sel
    else {
        bail!("{sel:?} is not a GLM-5.3-Flash DP-attention/EP arch");
    };
    let (model, demand) = glm53_flash_model_and_demand(
        model_spec,
        glm53_flash_quant(sel),
        *ep_size,
        *routing,
        *routing_seed,
        expert_popularity_file.as_deref(),
        token_corpus_file.as_deref(),
    )?;
    let parallel = glm53_flash_dp_ep_config::Glm53FlashDpAttnEpParallel::new(
        *ep_size,
        *max_model_len,
        gpu.to_string(),
        cudagraph_capture_sizes.to_vec(),
        glm53_flash_kernel_path(sel)?,
    );
    let weights = Some(
        model.weight_layout(&Glm53FlashWeightPlacement::data_parallel(
            u32::from(*ep_size),
            1,
        )),
    );
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights,
    })
}

/// How a GLM-5.3-Flash NVFP4 + DFlash2 deployment runs: the target's layout
/// and what its verify, its DSA chain and its draft run on.
pub(crate) struct Glm53FlashDflash2Parallel {
    pub target: glm53_flash_dp_ep_config::Glm53FlashDpAttnEpParallel,
    pub draft_tokens: u32,
    pub kda_state_dtype: DType,
    pub kda_spec_verify: KdaSpecVerify,
    pub dsa_glue: DsaGluePricing,
    pub dsa_front: Glm53DsaFront,
    pub draft_chain: Dflash2DraftChain,
    pub kernels: Glm53FlashDflash2Kernels,
}

pub(crate) type Glm53FlashDflash2Inputs =
    ArchInputs<Glm53FlashModelCfg, Glm53FlashDflash2Parallel, ExpertDemand>;

/// Of either GLM-5.3-Flash DFlash2 tag.
pub(crate) fn glm53_flash_dflash2_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<Glm53FlashDflash2Inputs> {
    use crate::unison::model::glm53_flash_dp_ep::config::design_kernels;
    let IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { draft_tokens, .. } = sel else {
        let kernels = glm53_flash_dp_ep_config::VLLM_FORK_KERNELS;
        return glm53_flash_dflash2_knobs(sel, kernels, gpu);
    };
    glm53_flash_dflash2_knobs(&target_selector(sel)?, design_kernels(*draft_tokens), gpu)
}

/// [`IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2`]'s knobs on `kernels`.
pub(crate) fn glm53_flash_dflash2_knobs(
    sel: &IterArchSel,
    kernels: Glm53FlashDflash2Kernels,
    gpu: &str,
) -> Result<Glm53FlashDflash2Inputs> {
    use crate::arch_selector::config::{DsaHiddenGemmMode, DsaQLoraGemmMode};
    use crate::timing::bridge::intern_backend;
    let IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 {
        model: model_spec,
        ep_size,
        kda_tp_gpus,
        rank_token_budget,
        kda_gate_b_merged,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
        mla_layout_copies: _,
        kda_qkv_copies: _,
        indexer_max_logits_mb: _,
        draft_tokens,
        kda_state_dtype,
        kda_spec_verify,
        expert_exchange,
        mhc_fused_saving_us,
        dsa_glue,
        dsa_hidden_gemm,
        dsa_hidden_gemm_backend,
        dsa_q_lora_gemm,
        dsa_q_lora_gemm_backend,
        dsa_q_absorb_fp8_backend,
        dsa_topk_page_table_backend,
        router_gate_once,
        moe_input_copy,
        moe_combine_add_in_mhc_post,
        draft_attention,
        draft_topk,
        draft_context_kv_store,
        draft_qk_norm_rope_kv_write,
        draft_conv_residual_norm,
        dsa_context_parallel,
        layer_context_parallel,
    } = sel
    else {
        bail!("{sel:?} is not glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!(
            "GLM-5.3-Flash architecture rejects num_layers/sim_num_layers overrides; the exact \
             hybrid 45-layer schedule is required"
        );
    }
    let checkpoint = &GLM53_FLASH_DFLASH2;
    ensure_dflash2_depth(checkpoint, *draft_tokens)?;
    let verify_width = draft_tokens + 1;
    if let Some(us) = mhc_fused_saving_us {
        anyhow::ensure!(*us >= 0.0, "mhc_fused_saving_us must be >= 0, got {us}");
        anyhow::ensure!(
            !(*moe_combine_add_in_mhc_post && *us > 0.0),
            "moe_combine_add_in_mhc_post with a {us} us per-boundary saving: that saving was \
             measured as the one-launch kernel (with the shared add) against vLLM's add + \
             TileLang, so its after-MoE share already removes this add; use the saving only \
             where it is 0"
        );
    }
    let backend = |param: &str, backend: &Option<String>| match backend.as_deref() {
        Some("") => bail!("{param}: empty backend name"),
        other => Ok(other.map(intern_backend)),
    };
    let front_cut = |param: &str, on: bool, value: &Option<String>| match (
        on,
        backend(&format!("{param}_backend"), value)?,
    ) {
        (true, Some(b)) => Ok(Some(b)),
        (false, None) => Ok(None),
        (true, None) => bail!("{param} needs {param}_backend (the backend whose rows price it)"),
        (false, Some(_)) => bail!("{param}_backend is for a fused {param} mode"),
    };
    let front = Glm53DsaFront {
        hidden_split_state_writer: front_cut(
            "dsa_hidden_gemm",
            *dsa_hidden_gemm == DsaHiddenGemmMode::Fp32SplitStateWriter,
            dsa_hidden_gemm_backend,
        )?,
        q_lora_hadamard_epilogue: front_cut(
            "dsa_q_lora_gemm",
            *dsa_q_lora_gemm == DsaQLoraGemmMode::ConcatHadamardEpilogue,
            dsa_q_lora_gemm_backend,
        )?,
        q_absorb_fp8: backend("dsa_q_absorb_fp8_backend", dsa_q_absorb_fp8_backend)?,
        topk_page_table: backend("dsa_topk_page_table_backend", dsa_topk_page_table_backend)?,
    };
    let chain = Dflash2DraftChain {
        attention: *draft_attention,
        topk: *draft_topk,
        context_kv_store: *draft_context_kv_store,
        qk_norm_rope_kv_write: *draft_qk_norm_rope_kv_write,
        conv_residual_norm: *draft_conv_residual_norm,
    };

    let quant = Glm53FlashQuant::Nvfp4;
    let model = glm53_flash_model_cfg(model_spec, quant)?;
    let routed_layers = model.num_moe_layers();
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.n_routed_experts,
        experts_per_token: model.num_experts_per_tok,
        ep_size: *ep_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: routed_layers,
    };
    let demand = source.demand(0..routed_layers as usize, verify_width)?;
    let mut parallel = glm53_flash_dp_ep_config::Glm53FlashDpAttnEpParallel::new(
        *ep_size,
        *max_model_len,
        gpu.to_string(),
        cudagraph_capture_sizes.clone(),
        glm53_flash_kernel_path(sel)?,
    );
    parallel.expert_exchange = *expert_exchange;
    parallel.kda_tp_gpus = *kda_tp_gpus;
    parallel.rank_token_budget = *rank_token_budget;
    parallel.kda_gate_b_merged = *kda_gate_b_merged;
    parallel.mhc_fused_saving_us = *mhc_fused_saving_us;
    parallel.router_gate_once = *router_gate_once;
    parallel.moe_input_copy = *moe_input_copy;
    parallel.moe_combine_add_in_mhc_post = *moe_combine_add_in_mhc_post;
    parallel.dsa_context_parallel = *dsa_context_parallel;
    parallel.layer_context_parallel = *layer_context_parallel;
    parallel.moe_shared_overlap = kernels.moe_shared_overlap;
    let target_weights = model.weight_layout(&Glm53FlashWeightPlacement {
        kda_state_dtype: kda_state_dtype.dtype().as_str(),
        ..Glm53FlashWeightPlacement::data_parallel(u32::from(*ep_size), u32::from(*kda_tp_gpus))
    });
    let draft_weights = crate::unison::model::glm53_flash_config::dflash2_draft_weights(
        checkpoint,
        u32::from(*ep_size),
        "fp8_e4m3",
    );
    Ok(ArchInputs {
        model,
        parallel: Glm53FlashDflash2Parallel {
            target: parallel,
            draft_tokens: *draft_tokens,
            kda_state_dtype: kda_state_dtype.dtype(),
            kda_spec_verify: *kda_spec_verify,
            dsa_glue: *dsa_glue,
            dsa_front: front,
            draft_chain: chain,
            kernels,
        },
        demand,
        weights: Some(target_weights.with_draft(draft_weights)),
    })
}

pub(crate) fn glm53_dflash2_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<(Glm52ModelCfg, Glm53Dflash2Draft), Glm52VllmNvfp4DsaMoeParallel, ExpertDemand>,
> {
    let IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 {
        model: model_spec,
        ep_size,
        nvl_num_gpu,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        ..
    } = sel
    else {
        bail!("{sel:?} is not glm53_vllm_nvfp4_dsa_moe_dflash2");
    };
    let model = glm52_nvfp4_model_cfg(model_spec)?;
    let proposer = glm53_dflash2_draft(sel)?;
    let verify_width = proposer
        .draft_tokens
        .checked_add(1)
        .context("speculative draft_tokens + 1 overflows u32")?;
    let demand = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts.get(),
        experts_per_token: model.router_top_k,
        ep_size: *ep_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: num_sparse_layers(&model),
    }
    .demand(0..num_sparse_layers(&model) as usize, verify_width)?;
    let parallel = Glm52VllmNvfp4DsaMoeParallel {
        ep_size: *ep_size,
        nvl_num_gpu: *nvl_num_gpu,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model: (model, proposer),
        parallel,
        demand,
        weights: None,
    })
}

/// Routing is resolved at EP1 because every TP rank owns all experts.
pub(crate) fn glm52_sglang_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<ArchInputs<(Glm52ModelCfg, Glm52MtpMode), Glm52SglangNvfp4TpDsaMoeParallel, ExpertDemand>>
{
    let IterArchSel::Glm52SglangNvfp4TpDsaMoe {
        model: model_spec,
        tp_size,
        max_model_len,
        routing,
        routing_seed,
        mtp_mode,
        expert_popularity_file,
        token_corpus_file,
    } = sel
    else {
        bail!("{sel:?} is not glm52_sglang_nvfp4_tp_dsa_moe");
    };
    let model = glm52_nvfp4_model_cfg(model_spec)?;
    let demand = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts.get(),
        experts_per_token: model.router_top_k,
        ep_size: 1,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: num_sparse_layers(&model),
    }
    .demand(0..num_sparse_layers(&model) as usize, 1)?;
    let parallel = Glm52SglangNvfp4TpDsaMoeParallel {
        tp_size: *tp_size,
        max_model_len: *max_model_len,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model: (model, *mtp_mode),
        parallel,
        demand,
        weights: None,
    })
}

pub(crate) fn qwen3_attn_inputs(
    sel: &AttnArchSel,
    gpu: &str,
) -> Result<ArchInputs<MoeModelCfg, Qwen3AttnParallel>> {
    let AttnArchSel::Qwen3AttnTp {
        model: model_spec,
        attn_tp_size,
    } = sel;
    Ok(ArchInputs {
        model: moe_model_cfg(model_spec)?,
        parallel: Qwen3AttnParallel {
            attn_tp_size: *attn_tp_size,
            gpu_name: gpu.to_string(),
        },
        demand: (),
        weights: None,
    })
}

pub(crate) fn qwen3_ffn_moe_inputs(
    sel: &FfnArchSel,
    gpu: &str,
) -> Result<ArchInputs<MoeModelCfg, Qwen3FfnMoeParallel, RoutingDistribution>> {
    let FfnArchSel::Qwen3FfnMoe {
        model: model_spec,
        attn_tp_size,
        ep_size,
        nvl_num_gpu,
        routing,
        routing_seed,
    } = sel
    else {
        bail!("{sel:?} is not qwen3_ffn_moe");
    };
    let model = moe_model_cfg(model_spec)?;
    let demand = resolve_routing(*routing, *routing_seed, model.num_experts.get())?;
    let parallel = Qwen3FfnMoeParallel {
        attn_tp_size: *attn_tp_size,
        ep_size: *ep_size,
        nvl_num_gpu: *nvl_num_gpu,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

pub(crate) fn qwen3_fp8_ffn_moe_inputs(
    sel: &FfnArchSel,
    gpu: &str,
) -> Result<ArchInputs<MoeModelCfg, Qwen3Fp8FfnMoeParallel, RoutingDistribution>> {
    let FfnArchSel::Qwen3Fp8FfnMoe {
        model: model_spec,
        attn_tp_size,
        ep_size,
        nvl_num_gpu,
        routing,
        routing_seed,
    } = sel
    else {
        bail!("{sel:?} is not qwen3_fp8_ffn_moe");
    };
    let model = moe_model_cfg(model_spec)?;
    let demand = resolve_routing(*routing, *routing_seed, model.num_experts.get())?;
    let parallel = Qwen3Fp8FfnMoeParallel {
        attn_tp_size: *attn_tp_size,
        ep_size: *ep_size,
        nvl_num_gpu: *nvl_num_gpu,
        gpu_name: gpu.to_string(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

/// The vLLM code path a GLM-5.3-Flash arch tag's layers follow.
pub fn glm53_flash_kernel_path(sel: &IterArchSel) -> Result<Glm53FlashKernelPath> {
    let (mla_layout_copies, kda_qkv_copies, indexer_max_logits_mb) = match sel {
        IterArchSel::Glm53FlashVllmFp8KdaDsaMoe {
            mla_layout_copies,
            kda_qkv_copies,
            indexer_max_logits_mb,
            ..
        }
        | IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe {
            mla_layout_copies,
            kda_qkv_copies,
            indexer_max_logits_mb,
            ..
        }
        | IterArchSel::Glm53FlashVllmFp8DpAttnEpMoe {
            mla_layout_copies,
            kda_qkv_copies,
            indexer_max_logits_mb,
            ..
        }
        | IterArchSel::Glm53FlashVllmNvfp4KdaDsaMoe {
            mla_layout_copies,
            kda_qkv_copies,
            indexer_max_logits_mb,
            ..
        }
        | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe {
            mla_layout_copies,
            kda_qkv_copies,
            indexer_max_logits_mb,
            ..
        }
        | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoe {
            mla_layout_copies,
            kda_qkv_copies,
            indexer_max_logits_mb,
            ..
        }
        | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 {
            mla_layout_copies,
            kda_qkv_copies,
            indexer_max_logits_mb,
            ..
        } => (*mla_layout_copies, *kda_qkv_copies, *indexer_max_logits_mb),
        other => unreachable!("{other:?} is not a GLM-5.3-Flash arch tag"),
    };
    if indexer_max_logits_mb == 0 {
        bail!("indexer_max_logits_mb must be positive");
    }
    Ok(Glm53FlashKernelPath {
        mla_layout_copies,
        kda_qkv_copies,
        indexer_max_logits_mb,
    })
}

/// The checkpoint quantization a GLM-5.3-Flash arch tag is for.
pub fn glm53_flash_quant(sel: &IterArchSel) -> Glm53FlashQuant {
    match sel {
        IterArchSel::Glm53FlashVllmNvfp4KdaDsaMoe { .. }
        | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe { .. }
        | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoe { .. }
        | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { .. } => Glm53FlashQuant::Nvfp4,
        IterArchSel::Glm53FlashVllmFp8KdaDsaMoe { .. }
        | IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe { .. }
        | IterArchSel::Glm53FlashVllmFp8DpAttnEpMoe { .. } => Glm53FlashQuant::Fp8Block,
        other => unreachable!("{other:?} is not a GLM-5.3-Flash arch tag"),
    }
}

/// What an official decode selector expands to (cf. [`ArchInputs`]).
pub(crate) struct MinimaxM4OfficialInputs {
    pub target_config: String,
    pub draft_config: String,
    pub plan: crate::unison::model::minimax_m4::official::config::Plan,
    pub draft_tokens: u32,
}

pub(crate) fn minimax_m4_official_inputs(sel: &IterArchSel) -> Result<MinimaxM4OfficialInputs> {
    use crate::unison::model::minimax_m4::official::config::{OfficialStack, Plan};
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

#[cfg(test)]
mod tests {
    use crate::arch_selector::build::build_iter_model;
    use crate::timing::PerfApiBridge;

    use crate::arch_selector::inputs::*;

    #[test]
    fn glm53_flash_kernel_path_reads_the_layout_params() {
        // Kernel backends are no longer arch params (the run config's
        // `backends` override picks them); only the layout params remain.
        let sel = |extra: &str| -> IterArchSel {
            serde_json::from_str(&format!(
                r#"{{"type": "glm53_flash_vllm_nvfp4_pp_kda_dsa_moe",
        "model_config": "model/config/glm53_flash_nvfp4.json", "fp8": false,
        "pp_size": 8, "routing": "uniform"{extra}}}"#
            ))
            .unwrap()
        };
        assert_eq!(
            glm53_flash_kernel_path(&sel("")).unwrap(),
            Glm53FlashKernelPath::default()
        );
        let current = glm53_flash_kernel_path(&sel(r#", "mla_layout_copies": false"#)).unwrap();
        assert!(!current.mla_layout_copies);
        let copying = glm53_flash_kernel_path(&sel(r#", "kda_qkv_copies": true"#)).unwrap();
        assert!(copying.kda_qkv_copies && !current.kda_qkv_copies);
        assert!(glm53_flash_kernel_path(&sel(r#", "indexer_max_logits_mb": 0"#)).is_err());
    }

    /// A GLM-5.3-Flash arch builds only the checkpoint whose precision its tag
    /// names: the FP8 and NVFP4 tags share one graph, so a mismatch would
    /// otherwise build silently at the wrong precision.
    #[test]
    fn glm53_flash_tags_reject_the_other_checkpoint() {
        let build = |arch: &str, config: &str, fp8: bool| {
            let raw = format!(
                r#"{{"type":"{arch}","model_config":"{}","fp8":{fp8},"unison":true}}"#,
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join(format!("model/config/{config}.json"))
                    .display()
            );
            let selector: IterArchSel = serde_json::from_str(&raw).unwrap();
            let bridge = PerfApiBridge::new_uninit_for_test();
            bridge.enable_enumerate();
            build_iter_model(&selector, "NVIDIA B200", "test", &bridge).map(|_| ())
        };
        let nvfp4 = "glm53_flash_vllm_nvfp4_kda_dsa_moe";
        let fp8 = "glm53_flash_vllm_fp8_kda_dsa_moe";
        build(nvfp4, "glm53_flash_nvfp4", false).unwrap();
        build(fp8, "glm53_flash", true).unwrap();
        let wrong = build(nvfp4, "glm53_flash", false).unwrap_err().to_string();
        assert!(wrong.contains("declares a fp8 checkpoint"), "{wrong}");
        assert!(build(fp8, "glm53_flash_nvfp4", true).is_err());
        assert!(build(nvfp4, "glm53_flash_nvfp4", true).is_err());
    }

    fn glm52_model_spec() -> ModelSpec {
        ModelSpec {
            model_config: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("model/config/glm52.json")
                .to_string_lossy()
                .into_owned(),
            num_layers: None,
            sim_num_layers: None,
            fp8: false,
            unison: false,
        }
    }

    #[test]
    fn glm52_sparse_layer_count_matches_the_checkpoint_schedule() {
        // A popularity profile is keyed by MoE layers, not decoder layers.
        // GLM's first three are dense, so these must differ by exactly three.
        let model = glm52_model_cfg(&glm52_model_spec()).unwrap();
        assert_eq!(model.num_layers, 78);
        assert_eq!(num_sparse_layers(&model), 75);
    }

    #[test]
    fn glm52_model_spec_loads_exact_identity_and_rejects_layer_overrides() {
        let model = glm52_model_cfg(&glm52_model_spec()).unwrap();
        assert_eq!(model.num_layers, 78);
        assert_eq!(model.num_experts.get(), 256);
        assert_eq!(model.full_index_layers.len(), 21);

        let mut fp8 = glm52_model_spec();
        fp8.fp8 = true;
        assert_eq!(glm52_model_cfg(&fp8).unwrap().dtype, model.dtype);
        for (num_layers, sim_num_layers) in [(Some(78), None), (None, Some(78))] {
            let mut overridden = glm52_model_spec();
            overridden.num_layers = num_layers;
            overridden.sim_num_layers = sim_num_layers;
            assert!(glm52_model_cfg(&overridden)
                .unwrap_err()
                .to_string()
                .contains("rejects num_layers/sim_num_layers"));
        }
    }

    /// Catches a group size the EP group cannot split into and a tag with no
    /// routing (it has no synthetic default).
    #[test]
    fn the_tag_rejects_what_it_cannot_build() {
        let selector = |kda_tp_gpus: u16| {
            serde_json::json!({
                "type": ARCH_TAG,
                "model_config": Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("model/config/glm53_flash_nvfp4.json"),
                "fp8": false,
                "kda_tp_gpus": kda_tp_gpus,
                "routing": "uniform",
            })
        };
        let sel: IterArchSel = serde_json::from_value(selector(3)).unwrap();
        assert!(target_selector(&sel)
            .unwrap_err()
            .to_string()
            .contains("must divide ep_size 8"));
        let mut no_routing = selector(8);
        no_routing.as_object_mut().unwrap().remove("routing");
        assert!(serde_json::from_value::<IterArchSel>(no_routing).is_err());
    }
}

pub(crate) fn kimi_k31_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        (
            crate::unison::model::kimi_k31::config::KimiK31ModelCfg,
            crate::unison::model::kimi_k31::config::KimiDsparkCfg,
        ),
        crate::unison::model::kimi_k31::config::KimiK31Parallel,
        ExpertDemand,
    >,
> {
    use crate::unison::model::kimi_k31::config as kimi;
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

pub(crate) fn ergo_dspark_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        (
            crate::unison::model::ergo::config::ErgoModelCfg,
            crate::unison::model::dspark_draft::DsparkConfig,
        ),
        crate::unison::model::ergo::config::ErgoParallel,
        ExpertDemand,
    >,
> {
    use crate::unison::model::ergo::config as ergo;
    let IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark {
        model: model_spec,
        draft_config,
        tp_size,
        dp_size,
        ep_fabric,
        max_model_len,
        max_batch_tokens,
        draft_tokens,
        fused_ag_min_rows,
        fused_rs_min_rows,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
    } = sel
    else {
        bail!("{sel:?} is not ergo_vllm_mxfp4_tp_attn_ep_moe_dspark");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!("Ergo rejects num_layers/sim_num_layers overrides: the hybrid schedule is fixed");
    }
    let model = ergo::ErgoModelCfg::from_json(Path::new(&model_spec.model_config))?;
    let draft = crate::unison::model::dspark_draft::DsparkConfig::from_json(Path::new(
        draft_config
            .as_deref()
            .unwrap_or("model/config/ergo_dspark.json"),
    ))?;
    anyhow::ensure!(
        *draft_tokens == draft.block_size,
        "DSpark drafts its whole block: draft_tokens must be {}, got {draft_tokens}",
        draft.block_size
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
        experts_per_token: model.num_experts_per_tok,
        ep_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: routed_layers,
    };
    let demand = source.demand(0..routed_layers as usize, draft_tokens + 1)?;
    let parallel = ergo::ErgoParallel {
        tp_size: *tp_size,
        dp_size: *dp_size,
        gpu_name: gpu.to_string(),
        ep_fabric,
        max_model_len: *max_model_len,
        max_batch_tokens: *max_batch_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        draft_tokens: *draft_tokens,
        fused_ag_min_rows: *fused_ag_min_rows,
        fused_rs_min_rows: *fused_rs_min_rows,
        backends: Default::default(),
    };
    Ok(ArchInputs {
        model: (model, draft),
        parallel,
        demand,
        weights: None,
    })
}

pub(crate) fn ergo_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        crate::unison::model::ergo::config::ErgoModelCfg,
        crate::unison::model::ergo::config::ErgoParallel,
        ExpertDemand,
    >,
> {
    use crate::unison::model::ergo::config as ergo;
    let IterArchSel::ErgoVllmMxfp4TpAttnEpMoe {
        model: model_spec,
        tp_size,
        dp_size,
        ep_fabric,
        max_model_len,
        max_batch_tokens,
        fused_ag_min_rows,
        fused_rs_min_rows,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
    } = sel
    else {
        bail!("{sel:?} is not ergo_vllm_mxfp4_tp_attn_ep_moe");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!("Ergo rejects num_layers/sim_num_layers overrides: the hybrid schedule is fixed");
    }
    let model = ergo::ErgoModelCfg::from_json(Path::new(&model_spec.model_config))?;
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
        experts_per_token: model.num_experts_per_tok,
        ep_size,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: routed_layers,
    };
    let demand = source.demand(0..routed_layers as usize, 1)?;
    let parallel = ergo::ErgoParallel {
        tp_size: *tp_size,
        dp_size: *dp_size,
        gpu_name: gpu.to_string(),
        ep_fabric,
        max_model_len: *max_model_len,
        max_batch_tokens: *max_batch_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        draft_tokens: 0,
        fused_ag_min_rows: *fused_ag_min_rows,
        fused_rs_min_rows: *fused_rs_min_rows,
        backends: Default::default(),
    };
    Ok(ArchInputs {
        model,
        parallel,
        demand,
        weights: None,
    })
}

pub(crate) fn ergo_pp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        crate::unison::model::ergo::config::ErgoModelCfg,
        crate::unison::model::ergo::pipeline::ErgoPpParallel,
        ExpertDemand,
    >,
> {
    use crate::unison::model::ergo::config::ErgoModelCfg;
    use crate::unison::model::ergo::pipeline as ergo_pp;
    let IterArchSel::ErgoVllmMxfp4Pp {
        model: model_spec,
        pp_size,
        max_model_len,
        max_batch_tokens,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
    } = sel
    else {
        bail!("{sel:?} is not ergo_vllm_mxfp4_pp");
    };
    if model_spec.num_layers.is_some() || model_spec.sim_num_layers.is_some() {
        bail!("Ergo rejects num_layers/sim_num_layers overrides: the hybrid schedule is fixed");
    }
    let model = ErgoModelCfg::from_json(Path::new(&model_spec.model_config))?;
    let routed_layers = model.num_moe_layers();
    let source = ExpertDemandSource {
        kind: *routing,
        seed: *routing_seed,
        num_experts: model.num_experts,
        experts_per_token: model.num_experts_per_tok,
        ep_size: 1,
        expert_popularity_file: expert_popularity_file.as_deref(),
        token_corpus_file: token_corpus_file.as_deref(),
        num_routed_layers: routed_layers,
    };
    let demand = source.demand(0..routed_layers as usize, 1)?;
    let parallel = ergo_pp::ErgoPpParallel {
        pp_size: *pp_size,
        gpu_name: gpu.to_string(),
        max_model_len: *max_model_len,
        max_batch_tokens: *max_batch_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        backends: Default::default(),
    };
    Ok(ArchInputs {
        model,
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
            crate::unison::model::minimax_m4::config::MinimaxM4ModelCfg,
            crate::unison::model::dspark_draft::DsparkConfig,
        ),
        crate::unison::model::minimax_m4::config::MinimaxM4Parallel,
        ExpertDemand,
    >,
> {
    use crate::unison::model::dspark_draft::DsparkConfig;
    use crate::unison::model::minimax_m4::attention::IndexerSplit;
    use crate::unison::model::minimax_m4::config as m4;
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

/// The selector tag.
pub const ARCH_TAG: &str = "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2";

/// `sel` (this tag) as the `glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2`
/// selector it fixes (module doc).
pub fn target_selector(sel: &IterArchSel) -> Result<IterArchSel> {
    let IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 {
        model,
        ep_size,
        kda_tp_gpus,
        rank_token_budget,
        max_model_len,
        routing,
        routing_seed,
        expert_popularity_file,
        token_corpus_file,
        cudagraph_capture_sizes,
        indexer_max_logits_mb,
        draft_tokens,
        expert_exchange,
        dsa_context_parallel,
        layer_context_parallel,
    } = sel
    else {
        bail!("{sel:?} is not {ARCH_TAG}");
    };
    ensure!(
        matches!(
            expert_exchange,
            ExpertExchange::FixedPattern | ExpertExchange::MegaMoe
        ),
        "{ARCH_TAG}: expert_exchange is fixed_pattern or mega_moe, not {expert_exchange:?}"
    );
    ensure!(
        *kda_tp_gpus >= 1 && ep_size % kda_tp_gpus == 0,
        "{ARCH_TAG}: kda_tp_gpus {kda_tp_gpus} must divide ep_size {ep_size}"
    );
    Ok(IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 {
        model: model.clone(),
        ep_size: *ep_size,
        kda_tp_gpus: *kda_tp_gpus,
        rank_token_budget: *rank_token_budget,
        kda_gate_b_merged: true,
        max_model_len: *max_model_len,
        routing: *routing,
        routing_seed: *routing_seed,
        expert_popularity_file: expert_popularity_file.clone(),
        token_corpus_file: token_corpus_file.clone(),
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        mla_layout_copies: false,
        kda_qkv_copies: false,
        indexer_max_logits_mb: *indexer_max_logits_mb,
        draft_tokens: *draft_tokens,
        kda_state_dtype: KdaStateDtype::Bf16,
        kda_spec_verify: KdaSpecVerify::Recoverssm,
        expert_exchange: *expert_exchange,
        mhc_fused_saving_us: None,
        dsa_glue: DsaGluePricing::ForkLaunchList,
        dsa_hidden_gemm: DsaHiddenGemmMode::Fp32SplitStateWriter,
        dsa_hidden_gemm_backend: Some("triton".into()),
        dsa_q_lora_gemm: DsaQLoraGemmMode::ConcatHadamardEpilogue,
        dsa_q_lora_gemm_backend: Some("triton".into()),
        dsa_q_absorb_fp8_backend: Some("cuda_tcgen05".into()),
        dsa_topk_page_table_backend: Some("cuda_row_scan_compact".into()),
        router_gate_once: true,
        moe_input_copy: false,
        moe_combine_add_in_mhc_post: true,
        draft_attention: DraftAttention::Fa4Fp8NosplitFrom16,
        draft_topk: DraftTopk::ThresholdSmallRows,
        draft_context_kv_store: true,
        draft_qk_norm_rope_kv_write: true,
        draft_conv_residual_norm: true,
        dsa_context_parallel: *dsa_context_parallel,
        layer_context_parallel: *layer_context_parallel,
    })
}
