//! Builders of the hand-written models: each turns the selector's [`crate::arch_selector::inputs`] into a compiled model.

use crate::arch::glm53_flash_vllm_nvfp4_dflash2::Glm53FlashDflash2Model;
use crate::arch::{
    deepseek_v41_vllm, deepseek_v41_vllm_dp_attn_ep_moe, deepseek_v41_vllm_dp_attn_ep_moe_dspark,
    deepseek_v41_vllm_dspark, deepseek_v41_vllm_pp, deepseek_v4_vllm,
    glm52_sglang_nvfp4_tp_dsa_moe, glm52_vllm_dsa_moe, glm52_vllm_nvfp4_dp_attn_dsa_moe,
    glm52_vllm_nvfp4_dsa_moe, glm52_vllm_nvfp4_pp_dsa_moe, glm53_flash_vllm_fp8_dp_attn_ep_moe,
    glm53_flash_vllm_fp8_kda_dsa_moe, glm53_flash_vllm_fp8_pp_kda_dsa_moe,
    glm53_flash_vllm_nvfp4_dflash2, glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2,
    glm53_vllm_nvfp4_dsa_moe_dflash2, inkling_vllm_nvfp4_rel_attn_moe, llama3_dense,
    llama3_dense_tp, llama3_dp_attn_tp_ffn, mimo_v2_vllm_fp8_swa_moe, qwen35_vllm_nvfp4_gdn_dense,
    qwen36_local, qwen3_attn_layerwise, qwen3_ffn_moe_layerwise, qwen3_fp8_ffn_moe_layerwise,
    qwen3_moe_dp_attn_ep_ffn, qwen3_moe_fp8_dp_attn_ep_ffn, qwen3_vllm_moe_dp_attn_ep_ffn,
    qwen4_exp_vllm_nvfp4_gdn_qsa_moe,
};
use crate::arch::{
    DeepseekV41VllmDpDsparkModel, DeepseekV41VllmDsparkModel, DeepseekV41VllmModel,
    DeepseekV4VllmModel, Dflash2DraftResolved, Glm52SglangNvfp4TpDsaMoeModel, Glm52VllmDsaMoeModel,
    Glm52VllmNvfp4DpAttnDsaMoeModel, Glm52VllmNvfp4DsaMoeModel,
    Glm52VllmNvfp4DsaMoeSpeculativeModel, Glm52VllmNvfp4PpDsaMoeModel, Glm53FlashVllmFp8PpModel,
    Glm53FlashVllmModel, Glm53VllmNvfp4DsaMoeDflash2Model, InklingVllmModel, Llama3DenseModel,
    Llama3DenseTpModel, Llama3DpAttnTpFfnModel, MimoV2VllmModel, Qwen35VllmModel, Qwen36LocalModel,
    Qwen3AttnLayerwiseModel, Qwen3FfnMoeLayerwiseModel, Qwen3Fp8FfnMoeLayerwiseModel,
    Qwen3MoeDpAttnEpFfnModel, Qwen3MoeFp8DpAttnEpFfnModel, Qwen3VllmMoeDpAttnEpFfnModel,
    Qwen4ExpVllmSpeculativeModel,
};
use crate::arch_selector::config::{AttnArchSel, DsaGluePricing, FfnArchSel, IterArchSel};
use crate::arch_selector::inputs::{
    deepseek_v41_dp_dspark_inputs, deepseek_v41_dp_inputs, deepseek_v41_dspark_inputs,
    deepseek_v41_inputs, deepseek_v41_pp_inputs, deepseek_v4_inputs, dense_inputs, dense_tp_inputs,
    dp_attn_tp_ffn_inputs, ergo_dspark_inputs, ergo_inputs, ergo_pp_inputs,
    glm52_all_to_all_inputs, glm52_dp_inputs, glm52_mtp_inputs, glm52_nvfp4_inputs,
    glm52_pp_inputs, glm52_sglang_inputs, glm53_dflash2_draft, glm53_dflash2_inputs,
    glm53_flash_dflash2_inputs, glm53_flash_dflash2_knobs, glm53_flash_dp_ep_inputs,
    glm53_flash_pp_inputs, glm53_flash_tp_inputs, inkling_inputs, kimi_k31_inputs, mimo_v2_inputs,
    minimax_m4_inputs, minimax_m4_official_inputs, qwen35_inputs, qwen36_local_inputs,
    qwen3_attn_inputs, qwen3_ffn_moe_inputs, qwen3_fp8_ffn_moe_inputs, qwen3_moe_fp8_inputs,
    qwen3_moe_inputs, qwen3_vllm_moe_inputs, qwen4_exp_inputs, ArchInputs, Glm53FlashDflash2Inputs,
};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::AllReduceKernelConfig;
use crate::timing::{Dim, PerfApiBridge};
use crate::unison::model::deepseek_v41::engram_fetch::EngramFetch;
use crate::unison::model::dflash2_draft::checkpoint::{
    Dflash2Checkpoint, GLM53_DFLASH2, GLM53_FLASH_DFLASH2,
};
use crate::unison::model::dflash2_draft::Dflash2DraftChain;
use crate::unison::model::glm53_flash_dp_ep::config::Glm53FlashDflash2Kernels;
use crate::worklet::{
    Dflash2ContextKvLocalWorklet, Dflash2ContextKvLocalWorkletConfig, Dflash2DraftAttnLocalWorklet,
    Dflash2DraftFfnLocalWorklet, Dflash2DraftLayerLocalWorkletConfig, Dflash2SelectorLocalWorklet,
    Dflash2SelectorLocalWorkletConfig,
};
use anyhow::{bail, Context, Result};
use std::path::Path;

/// Build the dense (single-GPU) Llama3 model.
pub fn dense(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Llama3DenseModel> {
    let inputs = dense_inputs(sel, gpu)?;
    let resolved = llama3_dense::resolve_configs(&llama3_dense::build_configs(
        &inputs.model,
        &inputs.parallel,
    ));
    let mut model = llama3_dense::build(name.to_string(), resolved, bridge)
        .context("building Llama3-dense model (often a missing profile.db row)")?;
    model.weights = inputs.weights;
    Ok(model)
}

/// Build the tensor-parallel dense Llama3 model.
pub fn dense_tp(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Llama3DenseTpModel> {
    let inputs = dense_tp_inputs(sel, gpu)?;
    let resolved = llama3_dense_tp::resolve_configs(&llama3_dense_tp::build_configs(
        &inputs.model,
        &inputs.parallel,
    ));
    let mut model = llama3_dense_tp::build(name.to_string(), resolved, bridge)
        .context("building Llama3-dense-TP model (often a missing profile.db row)")?;
    model.weights = inputs.weights;
    Ok(model)
}

/// Build the exact local TP1/EP1 Qwen3.6 heterogeneous model. The nested
/// checkpoint parser validates the pinned identity before applying the
/// `ModelSpec` layer controls.
pub fn qwen36_local(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen36LocalModel> {
    let inputs = qwen36_local_inputs(sel, gpu)?;
    let configs = qwen36_local::build_configs(&inputs.model, &inputs.parallel, &inputs.demand);
    let resolved = qwen36_local::resolve_configs(&configs);
    qwen36_local::build(name.to_string(), resolved, bridge)
        .context("building local Qwen3.6 TP1/EP1 model (often a missing profile.db row)")
}

/// Build the DP-attention + TP-FFN dense Llama3 model.
pub fn dp_attn_tp_ffn(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Llama3DpAttnTpFfnModel> {
    let inputs = dp_attn_tp_ffn_inputs(sel, gpu)?;
    let resolved = llama3_dp_attn_tp_ffn::resolve_configs(&llama3_dp_attn_tp_ffn::build_configs(
        &inputs.model,
        &inputs.parallel,
    ));
    let mut model = llama3_dp_attn_tp_ffn::build(name.to_string(), resolved, bridge)
        .context("building Llama3 DP-attn TP-ffn model (often a missing profile.db row)")?;
    model.weights = inputs.weights;
    Ok(model)
}

/// Build the Qwen3-MoE DP-attention + EP-FFN model.
pub fn qwen3_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen3MoeDpAttnEpFfnModel> {
    let inputs = qwen3_moe_inputs(sel, gpu)?;
    let resolved = qwen3_moe_dp_attn_ep_ffn::resolve_configs(
        &qwen3_moe_dp_attn_ep_ffn::build_configs(&inputs.model, &inputs.parallel, &inputs.demand),
    );
    let mut model = qwen3_moe_dp_attn_ep_ffn::build(name.to_string(), resolved, bridge)
        .context("building native BF16 Qwen3-MoE model")?;
    model.weights = inputs.weights;
    Ok(model)
}

pub fn qwen3_moe_fp8(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen3MoeFp8DpAttnEpFfnModel> {
    let inputs = qwen3_moe_fp8_inputs(sel, gpu)?;
    let resolved = qwen3_moe_fp8_dp_attn_ep_ffn::resolve_configs(
        &qwen3_moe_fp8_dp_attn_ep_ffn::build_configs(
            &inputs.model,
            &inputs.parallel,
            &inputs.demand,
        ),
    );
    let mut model = qwen3_moe_fp8_dp_attn_ep_ffn::build(name.to_string(), resolved, bridge)
        .context("building native FP8 Qwen3-MoE model")?;
    model.weights = inputs.weights;
    Ok(model)
}

/// Build the vLLM-alignment Qwen recipe while sharing model dimensions and
/// partitioning with the generic Qwen arch.
pub fn qwen3_vllm_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen3VllmMoeDpAttnEpFfnModel> {
    let inputs = qwen3_vllm_moe_inputs(sel, gpu)?;
    let resolved = qwen3_vllm_moe_dp_attn_ep_ffn::resolve_configs(
        &qwen3_vllm_moe_dp_attn_ep_ffn::build_configs(
            &inputs.model,
            &inputs.parallel,
            &inputs.demand,
        ),
    );
    let mut model = qwen3_vllm_moe_dp_attn_ep_ffn::build(name.to_string(), resolved, bridge)
        .context("building vLLM-aligned FP8 Qwen3-MoE model")?;
    model.weights = inputs.weights;
    Ok(model)
}

/// Build DeepSeek V4 (`deepseek_v4_vllm`, or `_serial_streams`, which changes
/// only CostTree composition; kernel inputs and profile identities remain
/// identical). `step_tokens` is the most tokens one step runs: a
/// chunked-prefill worker's chunk, or None when steps are not chunked, where a
/// whole prompt runs at once and vLLM sizes for max_model_len.
pub fn deepseek_v4_vllm(
    sel: &IterArchSel,
    step_tokens: Option<u32>,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<DeepseekV4VllmModel> {
    let inputs = deepseek_v4_inputs(sel, step_tokens, gpu)?;
    let configs = deepseek_v4_vllm::build_configs(&inputs.model, &inputs.parallel, &inputs.demand)
        .context("expanding DeepSeek V4 architecture configs")?;
    let resolved = deepseek_v4_vllm::resolve_configs(&configs);
    deepseek_v4_vllm::build(name.to_string(), resolved, bridge)
        .context("building DeepSeek V4 vLLM model (often a missing profile.db row)")
}

/// Build DeepSeek-V4.1-Flash (B200, TP4 attention + EP4 experts):
/// `deepseek_v41_vllm`, or `_serial_streams`, which changes only CostTree
/// composition. `decoder_swa_bounded_replay` (vLLM's default, see
/// [`deepseek_v41_vllm::BoundedReplay`]) adds the replay boundary and runs the
/// layers from the cut on the replay batch.
pub fn deepseek_v41_vllm(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<DeepseekV41VllmModel> {
    let inputs = deepseek_v41_inputs(sel, gpu)?;
    let configs = deepseek_v41_vllm::build_configs(&inputs.model, &inputs.parallel, &inputs.demand)
        .context("expanding DeepSeek-V4.1-Flash architecture configs")?;
    let resolved = deepseek_v41_vllm::resolve_configs(&configs);
    deepseek_v41_vllm::build(name.to_string(), resolved, bridge)
        .context("building DeepSeek-V4.1-Flash vLLM model (often a missing profile.db row)")
}

/// Build DeepSeek-V4.1-Flash + DSpark: the TP4/EP4 target priced at verify
/// width `draft_tokens + 1`, plus the DSpark proposer.
pub fn deepseek_v41_vllm_dspark(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<DeepseekV41VllmDsparkModel> {
    let ArchInputs {
        model: (model_cfg, dspark),
        parallel,
        demand,
        ..
    } = deepseek_v41_dspark_inputs(sel, gpu)?;
    let target = deepseek_v41_vllm::build_configs(&model_cfg, &parallel, &demand)
        .context("expanding DeepSeek-V4.1-Flash target configs")?;
    let configs = deepseek_v41_vllm_dspark::build_configs(
        &model_cfg,
        &dspark.cfg,
        &parallel,
        target,
        &dspark.demand,
        dspark.draft_tokens,
    )
    .context("expanding the DSpark proposer configs")?;
    let resolved = deepseek_v41_vllm_dspark::resolve_configs(configs);
    deepseek_v41_vllm_dspark::build(name.to_string(), resolved, bridge)
        .context("building DeepSeek-V4.1-Flash + DSpark (often a missing profile.db row)")
}

/// Build DeepSeek-V4.1-Flash under vLLM DP attention + EP experts (B200, TP1
/// per rank).
pub fn deepseek_v41_vllm_dp_attn_ep_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<deepseek_v41_vllm_dp_attn_ep_moe::DeepseekV41VllmDpModel> {
    let ArchInputs {
        model,
        parallel: (parallel, engram_fetch),
        demand,
        ..
    } = deepseek_v41_dp_inputs(sel, gpu)?;
    let mut configs = deepseek_v41_vllm_dp_attn_ep_moe::build_configs(&model, &parallel, &demand)
        .context("expanding DeepSeek-V4.1-Flash DP/EP architecture configs")?;
    apply_engram_fetch(&mut configs, engram_fetch);
    let resolved = deepseek_v41_vllm_dp_attn_ep_moe::resolve_configs(&configs);
    deepseek_v41_vllm_dp_attn_ep_moe::build(name.to_string(), resolved, bridge)
        .context("building DeepSeek-V4.1-Flash DP4/EP4 model (often a missing profile.db row)")
}

/// Build DeepSeek-V4.1-Flash under plain pipeline parallelism (B200, one
/// TP1/EP1 GPU per stage).
pub fn deepseek_v41_vllm_pp(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<deepseek_v41_vllm_pp::DeepseekV41VllmPpModel> {
    let ArchInputs {
        model,
        parallel: (parallel, engram_fetch),
        demand,
        ..
    } = deepseek_v41_pp_inputs(sel, gpu)?;
    let mut configs = deepseek_v41_vllm_pp::build_configs(&model, &parallel, &demand)
        .context("expanding DeepSeek-V4.1-Flash PP architecture configs")?;
    if !engram_fetch.fetches() {
        configs.engram_prefetch = None;
    }
    if engram_fetch == EngramFetch::None {
        for stage in &mut configs.stages {
            let layers = stage.layer0.iter_mut().chain(stage.bodies.iter_mut());
            for engram in layers.filter_map(|layer| layer.engram.as_mut()) {
                engram.consumer = false;
            }
        }
    }
    let resolved = deepseek_v41_vllm_pp::resolve_configs(&configs);
    deepseek_v41_vllm_pp::build(name.to_string(), resolved, bridge)
        .context("building DeepSeek-V4.1-Flash PP model (often a missing profile.db row)")
}

/// Build DeepSeek-V4.1-Flash + DSpark under DP4 attention + EP4 experts: the
/// DP target priced at verify width `draft_tokens + 1`, plus the proposer with
/// its EP-sharded draft MoE.
pub fn deepseek_v41_vllm_dp_attn_ep_moe_dspark(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<DeepseekV41VllmDpDsparkModel> {
    let ArchInputs {
        model: (model_cfg, dspark),
        parallel,
        demand,
        ..
    } = deepseek_v41_dp_dspark_inputs(sel, gpu)?;
    let mut target =
        deepseek_v41_vllm_dp_attn_ep_moe::build_configs(&model_cfg, &parallel.target, &demand)
            .context("expanding DeepSeek-V4.1-Flash DP4/EP4 target configs")?;
    apply_engram_fetch(&mut target, parallel.engram_fetch);
    let configs = deepseek_v41_vllm_dp_attn_ep_moe_dspark::build_configs(
        &model_cfg,
        &dspark.cfg,
        &parallel.target,
        target,
        &dspark.demand,
        dspark.draft_tokens,
        parallel.dflash,
    )
    .context("expanding the DP DSpark proposer configs")?;
    let resolved = deepseek_v41_vllm_dp_attn_ep_moe_dspark::resolve_configs(configs);
    deepseek_v41_vllm_dp_attn_ep_moe_dspark::build(name.to_string(), resolved, bridge)
        .context("building DeepSeek-V4.1-Flash DP4 + DSpark (often a missing profile.db row)")
}

/// Build the GLM-5.2 model in aligned vLLM kernel granularity.
pub fn glm52_vllm_dsa_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm52VllmDsaMoeModel> {
    let ArchInputs {
        model: (model, mtp_mode),
        parallel,
        demand,
        ..
    } = glm52_all_to_all_inputs(sel, gpu)?;
    let configs =
        glm52_vllm_dsa_moe::build_configs(&model, &parallel, &demand, sel.model().fp8, mtp_mode)
            .context("expanding vLLM-granularity GLM-5.2 architecture configs")?;
    let resolved = glm52_vllm_dsa_moe::resolve_configs(&configs);
    glm52_vllm_dsa_moe::build(name.to_string(), resolved, bridge)
        .context("building vLLM-granularity GLM-5.2 model (often a missing profile.db row)")
}

/// Build the B200 GLM-5.2 NVFP4 graph. `ep_size` is also the tensor-parallel
/// degree; the architecture derives each rank-local workload from one global
/// routing sample.
pub fn glm52_vllm_nvfp4_dsa_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm52VllmNvfp4DsaMoeModel> {
    let ArchInputs {
        model,
        parallel,
        demand,
        ..
    } = glm52_nvfp4_inputs(sel, gpu)?;
    let configs = glm52_vllm_nvfp4_dsa_moe::build_configs(
        &model,
        &parallel,
        &demand.body,
        demand.mtp.as_ref(),
        false,
        demand.mtp_mode,
    )
    .context("expanding B200 GLM-5.2 NVFP4 architecture configs")?;
    let resolved = glm52_vllm_nvfp4_dsa_moe::resolve_configs(&configs);
    glm52_vllm_nvfp4_dsa_moe::build(name.to_string(), resolved, bridge)
        .context("building B200 GLM-5.2 NVFP4 model (often a missing profile.db row)")
}

/// Build the B200 GLM-5.2/5.3 NVFP4 graph under data-parallel attention and
/// expert-parallel MoE: `ep_size` GPUs, each its own attention rank at TP1,
/// sharing the routed experts. `sel` is
/// [`IterArchSel::Glm52VllmNvfp4DpAttnDsaMoe`], or the
/// [`IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2`] whose target this is
/// (compiled at verify width `draft_tokens + 1`, the routed demand grouping
/// that many consecutive rows). Its `hisparse_*` params serve the cache
/// through SGLang HiSparse
/// ([`Glm52VllmNvfp4DpAttnDsaMoeModel::with_hisparse`]).
pub fn glm52_vllm_nvfp4_dp_attn_dsa_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm52VllmNvfp4DpAttnDsaMoeModel> {
    let ArchInputs {
        model,
        parallel: (parallel, hisparse),
        demand,
        ..
    } = glm52_dp_inputs(sel, gpu)?;
    let configs = match sel.draft_tokens() {
        None => glm52_vllm_nvfp4_dp_attn_dsa_moe::build_configs(&model, &parallel, &demand, false),
        Some(draft_tokens) => glm52_vllm_nvfp4_dp_attn_dsa_moe::build_verify_configs(
            &model,
            &parallel,
            &demand,
            false,
            draft_tokens,
        ),
    }
    .context("expanding B200 GLM-5.2 NVFP4 DP-attention + EP architecture configs")?;
    let resolved = glm52_vllm_nvfp4_dp_attn_dsa_moe::resolve_configs(&configs);
    let model = glm52_vllm_nvfp4_dp_attn_dsa_moe::build(name.to_string(), resolved, bridge)
        .context(
            "building B200 GLM-5.2 NVFP4 DP-attention + EP model (often a missing profile.db row)",
        )?;
    match hisparse {
        None => Ok(model),
        Some(config) => Ok(model.with_hisparse(config, parallel.nvl_num_gpu)?),
    }
}

/// GLM-5.3 NVFP4 (DP-attention/EP graph) verifying the GLM-5.3 DFlash2
/// proposer: one TP1 draft per attention DP rank. The target is
/// [`glm52_vllm_nvfp4_dp_attn_dsa_moe`] compiled at verify width
/// `draft_tokens + 1`; the draft is the one
/// [`glm53_vllm_nvfp4_dsa_moe_dflash2`] runs, at TP1, with the selector's
/// draft-chain options.
pub fn glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2::Glm53VllmNvfp4DpAttnDflash2Model> {
    let proposer = glm53_dflash2_draft(sel)?;
    let target = glm52_vllm_nvfp4_dp_attn_dsa_moe(sel, gpu, name, bridge)?;
    let draft = dflash2_draft_resolved(
        &GLM53_DFLASH2,
        1,
        gpu,
        proposer.draft_tokens,
        proposer.sliding_window,
        &proposer.chain,
    )
    .context("expanding the DFlash2 draft configs")?;
    glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2::build(
        name,
        target,
        proposer.draft_tokens,
        &draft,
        bridge,
    )
    .context("building GLM-5.3 NVFP4 DP + DFlash2 (often a missing profile.db row)")
}

/// Build the B200 GLM-5.2/5.3 NVFP4 graph under pure pipeline parallelism:
/// `pp_size` one-GPU stages at EP1, as the whole-pipeline view over them.
/// A deployment shares the built stages with its workers through
/// [`Glm52VllmNvfp4PpDsaMoeModel::stages`].
pub fn glm52_vllm_nvfp4_pp_dsa_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm52VllmNvfp4PpDsaMoeModel> {
    let inputs = glm52_pp_inputs(sel, gpu)?;
    let configs = glm52_vllm_nvfp4_pp_dsa_moe::build_configs(
        &inputs.model,
        &inputs.parallel,
        &inputs.demand,
        false,
    )
    .context("expanding B200 GLM-5.2 NVFP4 pipeline-parallel architecture configs")?;
    let resolved = glm52_vllm_nvfp4_pp_dsa_moe::resolve_configs(&configs);
    glm52_vllm_nvfp4_pp_dsa_moe::build(name.to_string(), resolved, bridge).context(
        "building B200 GLM-5.2 NVFP4 pipeline-parallel model (often a missing profile.db row)",
    )
}

/// Build the B200 GLM-5.2 NVFP4 target-verify graph with its MTP proposer.
///
/// The result is a different type from [`glm52_vllm_nvfp4_dsa_moe`]'s, not the
/// same one with speculation switched on, so a deployment that binds it has
/// committed to speculating.
pub fn glm52_vllm_nvfp4_dsa_moe_speculative(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm52VllmNvfp4DsaMoeSpeculativeModel> {
    let ArchInputs {
        model: (model, mtp),
        parallel,
        demand,
        ..
    } = glm52_mtp_inputs(sel, gpu)?;
    let configs = glm52_vllm_nvfp4_dsa_moe::build_speculative_configs(
        &model,
        &parallel,
        &demand,
        &mtp.first_demand,
        &mtp.recurrent_demand,
        false,
        mtp.mode,
        mtp.draft_tokens,
    )
    .context("expanding speculative B200 GLM-5.2 NVFP4 architecture configs")?;
    let resolved = glm52_vllm_nvfp4_dsa_moe::resolve_configs(&configs);
    glm52_vllm_nvfp4_dsa_moe::build_speculative(name.to_string(), resolved, bridge)
        .context("building speculative B200 GLM-5.2 NVFP4 model (often a missing profile.db row)")
}

/// Build the B200 GLM-5.3-Flash FP8 KDA/DSA/MoE model (vLLM fork; routed
/// experts EP = TP, or TP-sliced without `--enable-expert-parallel`).
///
/// The checkpoint's layer schedule is exact, so layer-count overrides are
/// rejected. Routing is resolved over the 42 routed layers; a corpus captured
/// with MTP off records exactly those.
pub fn glm53_flash_vllm_fp8_kda_dsa_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm53FlashVllmModel> {
    let inputs = glm53_flash_tp_inputs(sel, gpu)?;
    let configs = glm53_flash_vllm_fp8_kda_dsa_moe::build_configs(
        &inputs.model,
        &inputs.parallel,
        &inputs.demand,
    )
    .context("expanding GLM-5.3-Flash architecture configs")?;
    let resolved = glm53_flash_vllm_fp8_kda_dsa_moe::resolve_configs(&configs);
    let mut model = glm53_flash_vllm_fp8_kda_dsa_moe::build(name.to_string(), resolved, bridge)
        .context("building GLM-5.3-Flash model (often a missing profile.db row)")?;
    model.weights = inputs.weights;
    Ok(model)
}

/// Build an Inkling ModelOpt NVFP4 checkpoint's graph under one vLLM TP group
/// (routed experts EP = TP, or MoE TP).
///
/// The checkpoint's layer schedule is exact, so layer-count overrides are
/// rejected. Routing is resolved per expert precision over that precision's
/// slice of the MoE layer axis (Inkling-Small: layer 2's BF16 experts are
/// corpus layer 0, the NVFP4 layers 3..41 are corpus layers 1..40); a corpus
/// captured with MTP off records exactly the MoE layers.
pub fn inkling_vllm_nvfp4_rel_attn_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<InklingVllmModel> {
    let inputs = inkling_inputs(sel, gpu)?;
    let configs = inkling_vllm_nvfp4_rel_attn_moe::build_configs(
        &inputs.model,
        &inputs.parallel,
        &inputs.demand,
    )
    .context("expanding Inkling architecture configs")?;
    let resolved = inkling_vllm_nvfp4_rel_attn_moe::resolve_configs(&configs);
    inkling_vllm_nvfp4_rel_attn_moe::build(name.to_string(), resolved, bridge)
        .context("building Inkling model (often a missing profile.db row)")
}

/// Build a MiMo-V2 FP8 checkpoint's graph under one vLLM TP group with the
/// routed experts EP = TP.
///
/// The checkpoint's global / sliding-window and dense / MoE layer schedule is
/// exact, so layer-count overrides are rejected. Routing is resolved over the
/// MoE layers (a corpus captured with MTP off records exactly those).
pub fn mimo_v2_vllm_fp8_swa_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<MimoV2VllmModel> {
    let inputs = mimo_v2_inputs(sel, gpu)?;
    let configs =
        mimo_v2_vllm_fp8_swa_moe::build_configs(&inputs.model, &inputs.parallel, &inputs.demand)
            .context("expanding MiMo-V2 architecture configs")?;
    let resolved = mimo_v2_vllm_fp8_swa_moe::resolve_configs(&configs);
    mimo_v2_vllm_fp8_swa_moe::build(name.to_string(), resolved, bridge)
        .context("building MiMo-V2 model (often a missing profile.db row)")
}

/// Build a Qwen3.5-family ModelOpt mixed-precision checkpoint on one GPU under
/// vLLM. The exact GDN / GQA layer schedule is the checkpoint's, so
/// layer-count overrides are rejected; the linears' precisions come from its
/// `quantization_config`.
pub fn qwen35_vllm_nvfp4_gdn_dense(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen35VllmModel> {
    let inputs = qwen35_inputs(sel, gpu)?;
    let configs = qwen35_vllm_nvfp4_gdn_dense::build_configs(&inputs.model, &inputs.parallel)
        .context("expanding Qwen3.5 architecture configs")?;
    let resolved = qwen35_vllm_nvfp4_gdn_dense::resolve_configs(&configs);
    qwen35_vllm_nvfp4_gdn_dense::build(name.to_string(), resolved, bridge)
        .context("building Qwen3.5 model (often a missing profile.db row)")
}

/// Build the one-GPU Qwen4Exp (Qwen3.8-Flash-Next) NVFP4 model with its MTP
/// layer drafting `draft_tokens` per request.
pub fn qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen4ExpVllmSpeculativeModel> {
    let ArchInputs {
        model,
        parallel,
        demand,
        ..
    } = qwen4_exp_inputs(sel, gpu)?;
    let configs = qwen4_exp_vllm_nvfp4_gdn_qsa_moe::build_configs(&model, &parallel, demand)
        .context("expanding Qwen4Exp architecture configs")?;
    let resolved = qwen4_exp_vllm_nvfp4_gdn_qsa_moe::resolve_configs(&configs);
    qwen4_exp_vllm_nvfp4_gdn_qsa_moe::build(name.to_string(), resolved, bridge)
        .context("building Qwen4Exp model (often a missing profile.db row)")
}

/// Build the B200 GLM-5.3-Flash FP8 or NVFP4 graph under pure pipeline
/// parallelism: `pp_size` one-GPU stages at TP1 / EP1, as the whole-pipeline
/// view over them. A deployment shares the built stages with its workers
/// through [`Glm53FlashVllmFp8PpModel::stages`].
pub fn glm53_flash_vllm_fp8_pp_kda_dsa_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm53FlashVllmFp8PpModel> {
    let inputs = glm53_flash_pp_inputs(sel, gpu)?;
    let configs = glm53_flash_vllm_fp8_pp_kda_dsa_moe::build_configs(
        &inputs.model,
        &inputs.parallel,
        &inputs.demand,
    )
    .context("expanding GLM-5.3-Flash pipeline-parallel architecture configs")?;
    let resolved = glm53_flash_vllm_fp8_pp_kda_dsa_moe::resolve_configs(&configs);
    let mut model = glm53_flash_vllm_fp8_pp_kda_dsa_moe::build(name.to_string(), resolved, bridge)
        .context(
            "building GLM-5.3-Flash pipeline-parallel model (often a missing profile.db row)",
        )?;
    model.weights = inputs.weights;
    Ok(model)
}

/// Build the B200 GLM-5.3-Flash FP8 model under data-parallel attention and
/// expert-parallel MoE (vLLM `--data-parallel-size ep_size
/// --enable-expert-parallel`, TP1).
pub fn glm53_flash_vllm_fp8_dp_attn_ep_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<glm53_flash_vllm_fp8_dp_attn_ep_moe::Glm53FlashDpAttnEpModel> {
    let inputs = glm53_flash_dp_ep_inputs(sel, gpu)?;
    let configs = glm53_flash_vllm_fp8_dp_attn_ep_moe::build_configs(
        &inputs.model,
        &inputs.parallel,
        &inputs.demand,
    )
    .context("expanding GLM-5.3-Flash DP-attention/EP architecture configs")?;
    let resolved = glm53_flash_vllm_fp8_dp_attn_ep_moe::resolve_configs(&configs);
    let mut model = glm53_flash_vllm_fp8_dp_attn_ep_moe::build(name.to_string(), resolved, bridge)
        .context("building GLM-5.3-Flash DP-attention/EP model (often a missing profile.db row)")?;
    model.weights = inputs.weights;
    Ok(model)
}

/// GLM-5.3-Flash NVFP4 (DP-attention/EP graph) verifying the
/// `incoai/GLM-5.3-Flash-DFlash2` proposer: one TP1 draft per attention DP
/// rank, the target compiled at verify width `draft_tokens + 1`. `sel` is the
/// vLLM fork's tag, on the kernels the fork calls, or the
/// `glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2` design, the
/// knob-by-knob selector it fixes on its own kernels
/// (`arch::glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2`).
pub fn glm53_flash_nvfp4_dflash2(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm53FlashDflash2Model> {
    glm53_flash_dflash2_from(glm53_flash_dflash2_inputs(sel, gpu)?, name, bridge)
}

/// The vLLM fork's DFlash2 selector built on
/// `kernels`.
pub fn glm53_flash_nvfp4_dflash2_on(
    sel: &IterArchSel,
    kernels: &Glm53FlashDflash2Kernels,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm53FlashDflash2Model> {
    glm53_flash_dflash2_from(glm53_flash_dflash2_knobs(sel, *kernels, gpu)?, name, bridge)
}

pub(crate) fn glm53_flash_dflash2_from(
    inputs: Glm53FlashDflash2Inputs,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm53FlashDflash2Model> {
    use crate::worklet::{DsaDecodeIndexer, DsaGlue};
    let ArchInputs {
        model: model_cfg,
        parallel,
        demand,
        weights,
    } = inputs;
    let verify_width = parallel.draft_tokens + 1;
    let mut configs =
        glm53_flash_vllm_fp8_dp_attn_ep_moe::build_configs(&model_cfg, &parallel.target, &demand)
            .context("expanding GLM-5.3-Flash DP-attention/EP architecture configs")?;
    glm53_flash_vllm_nvfp4_dflash2::apply_kernels(&parallel.kernels, &mut configs);
    // The verify: every decode request presents `verify_width` rows to DSA and
    // KDA, on the KDA pool's dtype and verify mode.
    for kda in [&mut configs.local.kda, &mut configs.kda_tp1] {
        kda.decode_query_len = verify_width;
        kda.ssm_state_dtype = parallel.kda_state_dtype;
        kda.spec_verify = parallel.kda_spec_verify;
    }
    // The vLLM fork's decode-indexer path at verify widths: its cooperative
    // top-k, each request's indexer priced by its own context.
    let dsa = &mut configs.local.dsa;
    dsa.decode_next_n = verify_width;
    dsa.decode_indexer = DsaDecodeIndexer::PerRequest;
    dsa.cooperative_topk_backends = vec!["vllm_cuda_cooperative"];
    dsa.glue = match parallel.dsa_glue {
        DsaGluePricing::Placeholder => DsaGlue::Placeholder,
        DsaGluePricing::ForkLaunchList => DsaGlue::ForkLaunchList,
    };
    dsa.front = parallel.dsa_front;
    let resolved = glm53_flash_vllm_fp8_dp_attn_ep_moe::resolve_configs(&configs);
    let target = glm53_flash_vllm_fp8_dp_attn_ep_moe::build(name.to_string(), resolved, bridge)
        .context("building GLM-5.3-Flash DP-attention/EP model (often a missing profile.db row)")?;
    // Each DP rank drafts its own requests at TP1; the query block's own K/V
    // goes through the same insert as the context rows.
    let draft = dflash2_draft_resolved(
        &GLM53_FLASH_DFLASH2,
        1,
        &parallel.target.gpu_name,
        parallel.draft_tokens,
        GLM53_FLASH_DFLASH2.sliding_window,
        &parallel.draft_chain,
    )
    .context("expanding the DFlash2 draft configs")?;
    let mut model =
        glm53_flash_vllm_nvfp4_dflash2::build(name, target, parallel.draft_tokens, &draft, bridge)
            .context(
                "building GLM-5.3-Flash NVFP4 DP + DFlash2 (often a missing profile.db row)",
            )?;
    model.weights = weights;
    Ok(model)
}

/// Build the GLM target graph driven by a DFlash2 block-parallel proposer.
///
/// The draft is a separate dense checkpoint, so its dimensions come from that
/// checkpoint rather than from the GLM config expansion, and it routes nothing:
/// six GQA layers with a plain SwiGLU MLP.
pub fn glm53_vllm_nvfp4_dsa_moe_dflash2(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm53VllmNvfp4DsaMoeDflash2Model> {
    let ArchInputs {
        model: (model, proposer),
        parallel,
        demand,
        ..
    } = glm53_dflash2_inputs(sel, gpu)?;
    // The GLM-5.3 checkpoint does carry `num_nextn_predict_layers: 1`, but
    // `--speculative-config {"method": "dflash", ...}` never instantiates it --
    // the capture's server log mentions no MTP or nextn layer at all.
    let configs = glm52_vllm_nvfp4_dsa_moe::build_verify_configs(
        &model,
        &parallel,
        &demand,
        false,
        proposer.draft_tokens,
    )
    .context("expanding GLM NVFP4 target configs for a DFlash2 deployment")?;
    let resolved = glm52_vllm_nvfp4_dsa_moe::resolve_configs(&configs);
    let draft = dflash2_draft_resolved(
        &GLM53_DFLASH2,
        parallel.ep_size,
        &parallel.gpu_name,
        proposer.draft_tokens,
        proposer.sliding_window,
        &proposer.chain,
    )
    .context("expanding the DFlash2 draft configs")?;
    glm53_vllm_nvfp4_dsa_moe_dflash2::build_dflash2(name.to_string(), resolved, draft, bridge)
        .context("building GLM-5.3 NVFP4 + DFlash2 (often a missing profile.db row)")
}

/// One DFlash2 draft checkpoint's worklet configs at `tp_size`, every shape
/// taken from the checkpoint's own `config.json` (see [`Dflash2Checkpoint`]).
/// Each draft layer's attention writes its own query block's K/V into the
/// draft cache ahead of the call (vLLM `Attention.forward` ->
/// `unified_kv_cache_update`), the same insert the context rows go through.
pub(crate) fn dflash2_draft_resolved(
    checkpoint: &Dflash2Checkpoint,
    tp_size: u16,
    gpu: &str,
    draft_tokens: u32,
    sliding_window: u32,
    chain: &Dflash2DraftChain,
) -> Result<Dflash2DraftResolved> {
    chain.validate()?;
    anyhow::ensure!(draft_tokens > 0, "DFlash2 draft_tokens must be positive");
    anyhow::ensure!(
        sliding_window > 0,
        "DFlash2 draft_sliding_window must be positive"
    );
    let gpu_name = gpu.to_string();
    // The fork's FlashAttention-layout draft cache pages 16 tokens.
    const DRAFT_PAGE_SIZE: u32 = 16;
    let context_kv_cfg = Dflash2ContextKvLocalWorkletConfig {
        norm_backends: vec!["flashinfer"],
        gemm_backends: vec!["torch_linear"],
        elementwise_backends: vec!["triton"],
        kv_cache_append_backends: vec!["vllm_cuda"],
        tp_size,
        gpu_name: gpu_name.clone(),
        hidden_dim: Dim::param("dflash2_hidden", checkpoint.hidden_dim),
        num_draft_layers: checkpoint.num_draft_layers,
        num_aux_layers: checkpoint.num_aux_layers,
        num_kv_heads: Dim::param("dflash2_kv_heads", checkpoint.num_kv_heads),
        head_dim: Dim::param("dflash2_head_dim", checkpoint.head_dim),
        kv_cache_block_size: 64,
        kv_cache_layout: "NHD".to_string(),
        kv_scale_granularity: "tensor".to_string(),
        dtype: DType::Bf16,
        gemm_dtype: DType::Bf16,
        kv_dtype: DType::Fp8E4m3,
        layered_store: chain
            .context_kv_store
            .then(|| (vec!["vllm_triton"], DRAFT_PAGE_SIZE)),
    };
    let context_kv = Dflash2ContextKvLocalWorklet::resolve_config(&context_kv_cfg);
    let layer_cfg = Dflash2DraftLayerLocalWorkletConfig {
        residual_norm_backends: vec!["vllm_cuda"],
        norm_backends: vec!["flashinfer"],
        gemm_backends: vec!["torch_linear"],
        elementwise_backends: vec!["triton"],
        // `fa2_bf16` (the default) is measured in bf16 while the engine runs
        // fp8 -- see the worklet's note; the FA4 choices are the engine's call.
        attention_backends: chain.attention.backends(),
        attention_large_batch: chain.attention.large_batch(),
        tp_size,
        gpu_name: gpu_name.clone(),
        hidden_dim: Dim::param("dflash2_hidden", checkpoint.hidden_dim),
        intermediate_dim: Dim::param("dflash2_intermediate", checkpoint.intermediate_dim),
        num_qo_heads: Dim::param("dflash2_qo_heads", checkpoint.num_qo_heads),
        num_kv_heads: Dim::param("dflash2_kv_heads", checkpoint.num_kv_heads),
        head_dim: Dim::param("dflash2_head_dim", checkpoint.head_dim),
        conv_taps: checkpoint.conv_taps,
        conv_group_size: checkpoint.conv_group_size,
        dtype: DType::Bf16,
        gemm_dtype: DType::Bf16,
        attn_q_dtype: chain.attention.dtype(),
        attn_kv_dtype: chain.attention.dtype(),
        query_kv_append: Some(context_kv.context_kv_append.clone()),
        qk_norm_rope_kv_write: chain
            .qk_norm_rope_kv_write
            .then(|| (vec!["triton"], DRAFT_PAGE_SIZE)),
        conv_residual_norm: chain
            .conv_residual_norm
            .then(|| (vec!["vllm_triton"], draft_tokens + 1)),
    };
    let selector_cfg = Dflash2SelectorLocalWorkletConfig {
        gemm_backends: vec!["torch_linear"],
        elementwise_backends: vec!["triton"],
        // The capture runs flashinfer's radix select
        // (`RadixTopKKernel_Unified` and the filtered/finalize pair), so that
        // is the identity to price against; `torch` stays behind it as the
        // semantic fallback the kernel kind also registers.
        topk_backends: vec!["flashinfer", "torch"],
        topk_small_rows: chain.topk.small_rows(),
        tp_size,
        gpu_name: gpu_name.clone(),
        hidden_dim: Dim::param("dflash2_hidden", checkpoint.hidden_dim),
        vocab_size: Dim::param("dflash2_vocab", checkpoint.vocab_size),
        selector_rank: checkpoint.selector_rank,
        selector_top_k: checkpoint.selector_top_k,
        dtype: DType::Bf16,
        gemm_dtype: DType::Bf16,
    };
    Ok(Dflash2DraftResolved {
        sliding_window,
        context_kv,
        draft_attn: Dflash2DraftAttnLocalWorklet::resolve_config(&layer_cfg),
        draft_ffn: Dflash2DraftFfnLocalWorklet::resolve_config(&layer_cfg),
        selector: Dflash2SelectorLocalWorklet::resolve_config(&selector_cfg),
        tp_allreduce: AllReduceKernelConfig {
            backends: vec!["nccl", "nvshmem"],
            gpu_name,
            num_gpus: u32::from(tp_size),
            fabric: Fabric::Nvlink,
        },
    })
}

/// Build SGLang's B200 GLM-5.2 NVFP4 graph under pure tensor parallelism.
pub fn glm52_sglang_nvfp4_tp_dsa_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Glm52SglangNvfp4TpDsaMoeModel> {
    let ArchInputs {
        model: (model, mtp_mode),
        parallel,
        demand,
        ..
    } = glm52_sglang_inputs(sel, gpu)?;
    let configs =
        glm52_sglang_nvfp4_tp_dsa_moe::build_configs(&model, &parallel, &demand, false, mtp_mode)
            .context("expanding B200 GLM-5.2 NVFP4 pure-TP architecture configs")?;
    let resolved = glm52_sglang_nvfp4_tp_dsa_moe::resolve_configs(&configs);
    glm52_sglang_nvfp4_tp_dsa_moe::build(name.to_string(), resolved, bridge)
        .context("building B200 GLM-5.2 NVFP4 pure-TP model (often a missing profile.db row)")
}

/// Build the AFD attn-side (layer-wise) Qwen3-MoE model — attention only, for ONE
/// DP shard (`attn_tp_size` head-parallel ranks). The attn pool runs one of these
/// per DP shard (its `replicas`). Pairs with [`qwen3_ffn_moe`].
pub fn qwen3_attn(
    sel: &AttnArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen3AttnLayerwiseModel> {
    let inputs = qwen3_attn_inputs(sel, gpu)?;
    let resolved = qwen3_attn_layerwise::resolve_configs(&qwen3_attn_layerwise::build_configs(
        &inputs.model,
        &inputs.parallel,
    ));
    qwen3_attn_layerwise::build(name.to_string(), resolved, bridge)
        .context("building Qwen3 AFD attn-side model (often a missing profile.db row)")
}

/// Build the AFD ffn-side (layer-wise) Qwen3-MoE model — qkv / o_proj / router /
/// EP MoE / embed / lm_head. Reuses the iter-wise arch's `build_configs` +
/// `resolve_configs` (so the split conserves every leaf). Pairs with [`qwen3_attn`].
pub fn qwen3_ffn_moe(
    sel: &FfnArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen3FfnMoeLayerwiseModel> {
    let inputs = qwen3_ffn_moe_inputs(sel, gpu)?;
    let resolved = qwen3_ffn_moe_layerwise::resolve_configs(
        &qwen3_ffn_moe_layerwise::build_configs(&inputs.model, &inputs.parallel, &inputs.demand),
    );
    qwen3_ffn_moe_layerwise::build(name.to_string(), resolved, bridge)
        .context("building Qwen3 AFD ffn-side model (often a missing profile.db row)")
}

pub fn qwen3_fp8_ffn_moe(
    sel: &FfnArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Qwen3Fp8FfnMoeLayerwiseModel> {
    let inputs = qwen3_fp8_ffn_moe_inputs(sel, gpu)?;
    let resolved =
        qwen3_fp8_ffn_moe_layerwise::resolve_configs(&qwen3_fp8_ffn_moe_layerwise::build_configs(
            &inputs.model,
            &inputs.parallel,
            &inputs.demand,
        ));
    qwen3_fp8_ffn_moe_layerwise::build(name.to_string(), resolved, bridge)
        .context("building native FP8 Qwen3 AFD ffn-side model")
}

/// MiniMax's DCP8 or TP7-batch decode plan, as its selector describes it
/// (`arch::minimax_m4_official`).
pub fn minimax_m4_official(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::minimax_m4_official::OfficialModel> {
    let inputs = minimax_m4_official_inputs(sel)?;
    crate::arch::minimax_m4_official::build(
        name,
        gpu,
        Path::new(&inputs.target_config),
        Path::new(&inputs.draft_config),
        inputs.plan,
        inputs.draft_tokens,
        bridge,
    )
}

/// Kimi-K3.1-Pro NVFP4 with TP attention, EP routed experts and the DSpark
/// proposer (`arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark`).
pub fn kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::KimiK31Model> {
    use crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark as kimi;
    let inputs = kimi_k31_inputs(sel, gpu)?;
    let (model, draft) = &inputs.model;
    kimi::build(
        name.to_string(),
        model,
        draft,
        inputs.parallel,
        &inputs.demand,
        bridge,
    )
    .context("building Kimi-K3.1 TP-attention/EP + DSpark (often a missing profile.db row)")
}

/// Amazon Ergo MXFP4 (`ErgoForCausalLM`) under vLLM (`deep_gemm_mega_moe`,
/// sequence-parallel residual, FlashInfer + TRT-LLM attention) with DSpark
/// proposer (`arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark`).
pub fn ergo_vllm_mxfp4_tp_attn_ep_moe_dspark(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoModel> {
    use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark as ergo;
    let inputs = ergo_dspark_inputs(sel, gpu)?;
    let (model, draft) = &inputs.model;
    ergo::build(
        name.to_string(),
        model,
        draft,
        inputs.parallel,
        &inputs.demand,
        bridge,
    )
    .context(
        "building Ergo MXFP4 TP-attention/EP-MegaMoE + DSpark (often a missing profile.db row)",
    )
}

/// Amazon Ergo MXFP4 (`ErgoForCausalLM`) under vLLM WITHOUT speculative
/// decoding (`k=0`, `IterwiseUnifiedModel`): supports `TP{8,4,2,1} x DP{1,2,4,8}`
/// with `EP = TP * DP` and `deployment: pd`.
pub fn ergo_vllm_mxfp4_tp_attn_ep_moe(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoNoSpecModel> {
    use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark as ergo;
    let inputs = ergo_inputs(sel, gpu)?;
    ergo::build_nospec(
        name.to_string(),
        &inputs.model,
        inputs.parallel,
        &inputs.demand,
        bridge,
    )
    .context("building Ergo MXFP4 TP-attention/EP-MegaMoE non-speculative (often a missing profile.db row)")
}

pub fn ergo_vllm_mxfp4_pp(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::ergo_vllm_mxfp4_pp::ErgoVllmMxfp4PpModel> {
    use crate::arch::ergo_vllm_mxfp4_pp as ergo_pp;
    let inputs = ergo_pp_inputs(sel, gpu)?;
    ergo_pp::build(
        name.to_string(),
        &inputs.model,
        inputs.parallel,
        &inputs.demand,
        bridge,
    )
    .context("building Ergo MXFP4 PP (often a missing profile.db row)")
}

/// MiniMax-M4 verifying its DSpark block proposer
/// (`arch::minimax_m4_ep_moe_dspark`): `minimax_m4_tp_attn_ep_moe_dspark`
/// (TP attention over `dp_size` groups, EP = TP x DP),
/// `minimax_m4_dp_attn_ep_moe_dspark` (DP attention, EP = DP),
/// `minimax_m4_owner_attn_ep_moe_dspark` (request-owned attention, projection
/// groups of `tp_size`, EP = TP x DP), `minimax_m4_cp_prefill_ep_moe`
/// (context-parallel prefill over [`MINIMAX_M4_CP_RANKS`] ranks), or the target
/// graph a `minimax_m4_pp` stage runs (DP attention, no draft).
pub fn minimax_m4_ep_moe_dspark(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::minimax_m4_ep_moe_dspark::MinimaxM4Model> {
    use crate::arch::minimax_m4_ep_moe_dspark as m4;
    let inputs = minimax_m4_inputs(sel, gpu)?;
    let (model, draft) = &inputs.model;
    let built = m4::build(
        name.to_string(),
        model,
        draft,
        inputs.parallel,
        &inputs.demand,
        bridge,
    )
    .context(
        "building MiniMax-M4 TP/DP-attention + EP-MegaMoE + DSpark (often a missing profile.db row)",
    )?;
    match sel.minimax_m4_hisparse().map_err(anyhow::Error::msg)? {
        None => Ok(built),
        Some(config) => Ok(built.with_hisparse(model, config)?),
    }
}

/// `minimax_m4_pp`: `pp_size` stages of the DP-attention target graph.
pub fn minimax_m4_pp(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::minimax_m4_ep_moe_dspark::pp::Pipeline> {
    use crate::arch::minimax_m4_ep_moe_dspark::pp::Pipeline;
    use crate::unison::model::minimax_m4::config::MinimaxM4ModelCfg;
    let IterArchSel::MinimaxM4Pp { pp_size, model, .. } = sel else {
        bail!("{sel:?} is not minimax_m4_pp");
    };
    let cfg = MinimaxM4ModelCfg::from_json(Path::new(&model.model_config))?;
    Pipeline::new(
        minimax_m4_ep_moe_dspark(sel, gpu, name, bridge)?,
        &cfg,
        *pp_size,
    )
}

/// The TP/DP/owner arch at `draft_tokens: 0`, or the CP prefill arch: the target
/// alone, one decode row per request (the chunked-prefill worker's model).
pub fn minimax_m4_target(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::minimax_m4_ep_moe_dspark::MinimaxM4TargetModel> {
    anyhow::ensure!(
        matches!(
            sel,
            IterArchSel::MinimaxM4TpAttnEpMoeDspark {
                draft_tokens: 0,
                ..
            } | IterArchSel::MinimaxM4DpAttnEpMoeDspark {
                draft_tokens: 0,
                ..
            } | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark {
                draft_tokens: 0,
                ..
            } | IterArchSel::MinimaxM4CpPrefillEpMoe { .. }
        ),
        "the MiniMax-M4 target alone is the CP prefill arch, or the TP/DP/owner arch at \
         draft_tokens 0"
    );
    Ok(crate::arch::minimax_m4_ep_moe_dspark::MinimaxM4TargetModel(
        minimax_m4_ep_moe_dspark(sel, gpu, name, bridge)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::SpeculativeUnifiedModel;
    use crate::unison::model::glm52::all_to_all_rules::Glm52VllmDsaMoeParallel;
    use crate::unison::model::glm52::vllm_rules::Glm52VllmNvfp4DsaMoeParallel;
    use crate::unison::model::qwen3_moe::config::Qwen3AttnParallel;

    use crate::arch_selector::build::build_iter_model;
    use crate::arch_selector::config::{ModelSpec, RoutingKind};
    use crate::arch_selector::inputs::glm52_model_cfg;
    use crate::arch_selector::routing::resolve_routing;

    use crate::unison::model::glm52::config::Glm52MtpMode;
    use crate::unison::model::qwen3_moe::config::MoeModelCfg;

    #[test]
    fn qwen36_local_uniform_builder_loads_the_pinned_nested_config() {
        let model = ModelSpec {
            model_config: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("model/config/qwen3_6_35b_a3b_fp8.json")
                .to_string_lossy()
                .into_owned(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
            unison: false,
        };
        let selector = IterArchSel::Qwen36Local {
            model,
            routing: RoutingKind::Uniform,
            routing_seed: None,
            expert_popularity_file: None,
        };
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let built = build_iter_model(&selector, "NVIDIA H200", "test", &bridge)
            .expect("build exact local Qwen3.6 model");
        assert_eq!(built.gpus_per_replica(), 1);
        assert_eq!(built.kv_cache_layout().per_token_bytes(), 20_480);
        assert_eq!(built.cost_log_manifest().slots.len(), 72);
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
    fn glm52_nvfp4_selector_builds_through_the_shared_iter_dispatch() {
        let selector = IterArchSel::Glm52VllmNvfp4DsaMoe {
            model: ModelSpec {
                model_config: Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("model/config/glm52_nvfp4.json")
                    .to_string_lossy()
                    .into_owned(),
                num_layers: None,
                sim_num_layers: None,
                fp8: false,
                unison: false,
            },
            ep_size: 4,
            nvl_num_gpu: 4,
            max_model_len: 8_192,
            routing: RoutingKind::Uniform,
            routing_seed: None,
            mtp_mode: Glm52MtpMode::Off,
            expert_popularity_file: None,
            token_corpus_file: None,
        };
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let built = build_iter_model(&selector, "NVIDIA B200", "test", &bridge)
            .expect("build NVFP4 GLM through shared iter dispatch");
        assert_eq!(built.gpus_per_replica(), 4);
        assert_eq!(built.num_attn_dp_groups(), 1);
        assert_eq!(built.num_attn_shards(), 4);
        // 3 sparse sections x 4 ranks x 3 leaves for the serial shared expert.
        assert_eq!(built.cost_log_manifest().slots.len(), 474 + 36);
    }

    #[test]
    fn dflash2_necessary_work_map_covers_the_compiled_locations() {
        use std::collections::BTreeSet;
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let mut spec = glm52_model_spec();
        spec.model_config = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("model/config/glm52_nvfp4.json")
            .to_string_lossy()
            .into_owned();
        let map: serde_json::Value = serde_json::from_str(include_str!(
            "../../../model/work/location_maps/glm53_vllm_nvfp4_dsa_moe_dflash2.json"
        ))
        .unwrap();
        let mapped: BTreeSet<_> = map["locations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["location"].as_str().unwrap())
            .collect();
        for ep in [4, 8] {
            let selector = IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 {
                model: spec.clone(),
                ep_size: ep,
                nvl_num_gpu: ep,
                max_model_len: 8192,
                routing: RoutingKind::Uniform,
                routing_seed: None,
                draft_tokens: 7,
                draft_sliding_window: 2048,
                expert_popularity_file: None,
                token_corpus_file: None,
            };
            let built =
                glm53_vllm_nvfp4_dsa_moe_dflash2(&selector, "NVIDIA B200", "unified", &bridge)
                    .unwrap();
            let manifest = built.cost_log_manifest();
            let actual: BTreeSet<_> = manifest
                .slots
                .iter()
                .filter(|slot| {
                    !matches!(
                        slot.kind.as_str(),
                        "all_reduce" | "all_reduce_fusion" | "all_reduce_residual_rms_norm"
                    )
                })
                .map(|slot| slot.name.as_str())
                .collect();
            assert_eq!(actual, mapped, "EP={ep}");
        }
    }

    /// Catches the GLM-5.3 DP DFlash2 wrapper compiling its target at plain
    /// decode width, sharing one proposer across the DP ranks, or leaving the
    /// draft's per-token KV out of the layout.
    #[test]
    fn glm53_dp_dflash2_verifies_at_its_width_with_one_draft_per_rank() {
        use crate::contract::{
            SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput,
            SpeculativeUnifiedModel,
        };
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm52_nvfp4.json");
        let sel: IterArchSel = serde_json::from_value(serde_json::json!({
            "type": "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2",
            "model_config": config.to_string_lossy(),
            "ep_size": 4,
            "nvl_num_gpu": 4,
            "max_model_len": 131072,
            "fp8": false,
            "routing": "uniform",
            "draft_tokens": 7,
        }))
        .unwrap();
        let model =
            glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2(&sel, "NVIDIA B200", "unified", &bridge)
                .unwrap();
        assert_eq!(model.num_attn_dp_groups(), 4);
        let manifest = model.cost_log_manifest();
        let drafts: std::collections::BTreeSet<_> = manifest
            .slots
            .iter()
            .filter(|slot| slot.name.contains(".dflash2."))
            .map(|slot| slot.name.as_str())
            .collect();
        let per_rank = manifest
            .slots
            .iter()
            .filter(|slot| slot.name.contains(".dflash2."))
            .count();
        assert_eq!(per_rank, 4 * drafts.len(), "one proposer per DP rank");
        // The target's per-token parts plus the draft's, held by the draft.
        let layout = model.kv_cache_layout();
        let draft = layout
            .parts
            .iter()
            .find(|part| part.name == "dflash2_draft")
            .unwrap();
        assert!(matches!(
            draft.growth,
            crate::contract::kv_layout::KvGrowth::PerToken { .. }
        ));
        let request = |query_len| SpeculativeDecodeInput {
            kv_len: 4_096,
            query_len,
            committed_rows: 1,
        };
        let step = |query_len| {
            let busy = SpeculativeArchGroupInput {
                batch_tokens: query_len,
                prefill_tokens: 0,
                decode_tokens: query_len,
                prefill_chunk_pairs: Vec::new(),
                decode_requests: vec![request(query_len)],
                total_kv_len: 4_096 - query_len,
            };
            let idle = SpeculativeArchGroupInput {
                batch_tokens: 0,
                prefill_tokens: 0,
                decode_tokens: 0,
                prefill_chunk_pairs: Vec::new(),
                decode_requests: Vec::new(),
                total_kv_len: 0,
            };
            SpeculativeArchInput {
                dsa_cp: Vec::new(),
                draft_tokens: 7,
                groups: vec![busy, idle.clone(), idle.clone(), idle],
                tokens_per_source_rank: vec![query_len, 0, 0, 0],
            }
        };
        assert!(model.check_input(&step(8)).is_ok());
        // A plain-decode row is not a verify at width 8.
        assert!(model.check_input(&step(1)).is_err());
        let (mut slots, mut scratch) = (Vec::new(), Vec::new());
        model.eval_speculative_iter(&step(8), &mut slots, &mut scratch);
        assert_eq!(slots.len(), manifest.slots.len());
    }

    /// Catches HiSparse leaving the draft's KV per token, a PD hand-off
    /// receiver that drops the host-held latent (so the prefill's `mla` part
    /// would have nowhere to land), or the offload facts not reaching the
    /// speculative model.
    #[test]
    fn glm53_dp_dflash2_under_hisparse_windows_the_draft_and_receives_the_latent() {
        use crate::contract::kv_layout::KvGrowth;
        use crate::contract::SpeculativeUnifiedModel;
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm52_nvfp4.json");
        let sel = |hisparse: Option<u32>| -> IterArchSel {
            serde_json::from_value(serde_json::json!({
                "type": "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2",
                "model_config": config.to_string_lossy(),
                "fp8": false,
                "ep_size": 8,
                "nvl_num_gpu": 8,
                "max_model_len": 131072,
                "routing": "uniform",
                "draft_tokens": 7,
                "hisparse_buffer_tokens": hisparse,
            }))
            .unwrap()
        };
        let build = |hisparse| {
            glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2(
                &sel(hisparse),
                "NVIDIA B200",
                "unified",
                &bridge,
            )
            .unwrap()
        };
        let plain = build(None);
        let offloaded = build(Some(65_536));
        assert!(plain.kv_host_offload().is_none());
        let offload = offloaded.kv_host_offload().unwrap();
        let part = |layout: &crate::contract::kv_layout::KvCacheLayout, name: &str| {
            layout.parts.iter().find(|part| part.name == name).cloned()
        };
        let plain_draft = part(&plain.kv_cache_layout(), "dflash2_draft").unwrap();
        let windowed = part(&offloaded.kv_cache_layout(), "dflash2_draft").unwrap();
        assert!(matches!(plain_draft.growth, KvGrowth::PerToken { .. }));
        assert_eq!(windowed.growth, KvGrowth::PerRequest);
        assert_eq!(
            windowed.bytes_per_entry,
            plain_draft.bytes_per_entry * 2_048
        );
        // The GPU layout has no latent; the receiver takes it per token.
        assert!(part(&offloaded.kv_cache_layout(), "mla").is_none());
        let latent = part(&offloaded.handoff_receiver_layout(), "mla").unwrap();
        assert_eq!(latent.bytes_per_entry, offload.host_bytes_per_token);
        assert_eq!(
            plain.handoff_receiver_layout().parts.len(),
            plain.kv_cache_layout().parts.len()
        );
    }

    #[test]
    fn glm52_selector_values_resolve_to_exact_parallel_routing_and_mtp_configs() {
        let model = glm52_model_cfg(&glm52_model_spec()).unwrap();
        for mode in [
            Glm52MtpMode::Off,
            Glm52MtpMode::FullIndex,
            Glm52MtpMode::IndexShare,
        ] {
            let parallel = Glm52VllmDsaMoeParallel {
                ep_size: 16,
                nvl_num_gpu: 8,
                gpu_name: "NVIDIA H200".to_string(),
            };
            let routing = resolve_routing(RoutingKind::Random, Some(19), 256).unwrap();
            let configs =
                glm52_vllm_dsa_moe::build_configs(&model, &parallel, &routing, false, mode)
                    .unwrap();
            assert_eq!(configs.parallel.ep_size, 16);
            assert_eq!(configs.parallel.nvl_num_gpu, 8);
            assert_eq!(configs.mtp_mode, mode);
            assert_eq!(configs.mtp_attention.is_some(), mode != Glm52MtpMode::Off);
            assert_eq!(
                configs
                    .mtp_attention
                    .as_ref()
                    .map(|attention| attention.include_indexer),
                match mode {
                    Glm52MtpMode::Off => None,
                    Glm52MtpMode::FullIndex => Some(true),
                    Glm52MtpMode::IndexShare => Some(false),
                }
            );
        }
    }

    /// The moesim-faithful comm sizes (`ref/moesim-rs/.../standard_moe.rs`): attn→ffn
    /// is the attention output `q_dim·bpe`; ffn→attn is the QKV projection
    /// `(q_dim + 2·kv_dim)·bpe`. Pure arithmetic on the model dims — no bridge.
    #[test]
    fn afd_comm_bytes_match_moesim_formulas() {
        let model = MoeModelCfg::qwen3_235b();
        let bpe = model.dtype.size_bytes() as u64;
        let q_dim = model.num_qo_heads.get() as u64 * model.head_dim.get() as u64;
        let kv_dim = model.num_kv_heads.get() as u64 * model.head_dim.get() as u64;

        let attn_cfgs = crate::arch::qwen3_attn_layerwise::build_configs(
            &model,
            &Qwen3AttnParallel {
                attn_tp_size: 4,
                gpu_name: "H200".to_string(),
            },
        );
        // attn→ffn outgoing bytes: the attention output, q_dim·bpe.
        assert_eq!(
            attn_cfgs.attn_to_ffn_bytes_per_token.get() as u64,
            q_dim * bpe
        );
        // total KV bytes: 2 (k+v) × kv_heads × head_dim × kv_dtype × layers.
        assert_eq!(
            attn_cfgs.kv_cache_part.bytes_per_entry,
            2 * model.num_kv_heads.get() as u64
                * model.head_dim.get() as u64
                * model.kv_dtype.size_bytes() as u64
                * model.num_layers as u64
        );
        // ffn→attn outgoing bytes (QKV projection) is the symmetric `(q+2kv)·bpe`,
        // computed in `qwen3_ffn_moe_layerwise::build` from the same model dims.
        let _ffn_to_attn = (q_dim + 2 * kv_dim) * bpe;
    }

    /// FP8 AFD end-to-end config wiring: every GEMM/handoff/KV role goes fp8
    /// (`bpe = 1`, `deepgemm` backend, `compute_dtype = Fp8E4m3`) while the RMSNorm
    /// ops and the model's base `dtype` stay bf16 (`bpe = 2`). Mirrors ref's
    /// `bytes_per_element(p.fp8)` — the attn↔ffn handoffs and KV cache are all
    /// 1 byte/elem in fp8.
    #[test]
    fn fp8_afd_configs_are_one_byte_per_element_and_deepgemm() {
        use crate::timing::bridge::DType;
        use crate::timing::routing::RoutingDistribution;

        let model = MoeModelCfg::qwen3_235b().with_fp8(true);
        // Base dtype is untouched (bf16); only the derived compute/kv dtypes flip.
        assert_eq!(model.dtype, DType::Bf16);
        assert_eq!(model.compute_dtype(), DType::Fp8E4m3);
        assert_eq!(model.kv_dtype, DType::Fp8E4m3);
        assert_eq!(model.single_gemm_backends(), vec!["deepgemm"]);
        assert_eq!(model.grouped_gemm_backends(), vec!["deepgemm"]);

        let q_dim = model.num_qo_heads.get() as u64 * model.head_dim.get() as u64;
        let kv_dim = model.num_kv_heads.get() as u64 * model.head_dim.get() as u64;

        // --- attn side ---
        let attn_cfgs = crate::arch::qwen3_attn_layerwise::build_configs(
            &model,
            &Qwen3AttnParallel {
                attn_tp_size: 4,
                gpu_name: "H200".to_string(),
            },
        );
        // Handoff + KV at fp8 = 1 byte/elem.
        assert_eq!(
            attn_cfgs.attn_to_ffn_bytes_per_token.get() as u64,
            q_dim * 1
        );
        assert_eq!(
            attn_cfgs.kv_cache_part.bytes_per_entry,
            2 * model.num_kv_heads.get() as u64
                * model.head_dim.get() as u64
                * 1
                * model.num_layers as u64
        );
        assert_eq!(attn_cfgs.attn.dtype, DType::Bf16);
        assert!(attn_cfgs.attn.fp8);
        assert_eq!(attn_cfgs.attn.kv_dtype(), DType::Fp8E4m3);

        // --- ffn side ---
        let routing = RoutingDistribution::uniform(model.num_experts.get());
        let ffn_cfgs = crate::arch::qwen3_fp8_ffn_moe_layerwise::build_configs(
            &model,
            &crate::unison::model::qwen3_moe::config::Qwen3Fp8FfnMoeParallel {
                attn_tp_size: 4,
                ep_size: 8,
                nvl_num_gpu: 8,
                gpu_name: "H200".to_string(),
            },
            &routing,
        );
        let ffn_resolved = crate::arch::qwen3_fp8_ffn_moe_layerwise::resolve_configs(&ffn_cfgs);
        // Symmetric QKV-projection handoff at fp8.
        assert_eq!(
            ffn_cfgs.ffn_to_attn_bytes_per_token.get() as u64,
            (q_dim + 2 * kv_dim) * 1
        );
        // GEMM roles fp8+deepgemm; RMSNorm roles stay bf16.
        assert_eq!(ffn_cfgs.pre_attn.activation_dtype, DType::Bf16);
        assert_eq!(ffn_cfgs.pre_attn.gemm_backends, vec!["deepgemm"]);
        assert_eq!(ffn_resolved.pre_attn.qkv.gemm.dtype, DType::Fp8E4m3);
        assert_eq!(ffn_cfgs.post_attn.activation_dtype, DType::Bf16);
        assert_eq!(ffn_resolved.post_attn.o_proj.gemm.dtype, DType::Fp8E4m3);
        assert_eq!(ffn_cfgs.moe_expert_compute.dtype, DType::Fp8E4m3); // no norm inside
        assert_eq!(
            ffn_cfgs.moe_expert_compute.grouped_gemm_backends,
            vec!["deepgemm"]
        );
        assert_eq!(ffn_cfgs.lm_head.gemm.dtype, DType::Fp8E4m3);
        assert_eq!(ffn_cfgs.lm_head.gemm.backends, vec!["deepgemm"]);
        assert_eq!(ffn_cfgs.lm_head.quant.hidden_size, 4096);
        assert_eq!(ffn_cfgs.final_norm.dtype, DType::Bf16); // final_norm stays bf16
                                                            // dispatch/combine ship the hidden activation fp8.
        assert_eq!(ffn_cfgs.moe_dispatch.dtype, DType::Fp8E4m3);
        assert_eq!(ffn_cfgs.moe_combine.dtype, DType::Fp8E4m3);
    }

    /// The bf16 negative: no fp8 anywhere — dense GEMMs choose the faster Torch
    /// layout, grouped GEMMs stay `torch`, and handoffs/KV are 2 bytes/elem.
    #[test]
    fn bf16_afd_configs_keep_torch_and_two_bytes_per_element() {
        use crate::timing::bridge::DType;

        let model = MoeModelCfg::qwen3_235b(); // fp8: false
        assert_eq!(model.compute_dtype(), DType::Bf16);
        assert_eq!(model.single_gemm_backends(), vec!["torch", "torch_linear"]);
        assert_eq!(model.grouped_gemm_backends(), vec!["torch"]);

        let q_dim = model.num_qo_heads.get() as u64 * model.head_dim.get() as u64;
        let attn_cfgs = crate::arch::qwen3_attn_layerwise::build_configs(
            &model,
            &Qwen3AttnParallel {
                attn_tp_size: 4,
                gpu_name: "H200".to_string(),
            },
        );
        assert_eq!(
            attn_cfgs.attn_to_ffn_bytes_per_token.get() as u64,
            q_dim * 2
        );
        assert!(!attn_cfgs.attn.fp8);
        assert_eq!(attn_cfgs.attn.kv_dtype(), DType::Bf16);
    }

    #[test]
    fn the_dflash2_draft_kv_addend_ignores_the_sliding_window() {
        // The window bounds what the draft attends to, not what it stores: vLLM
        // cannot unify the draft's page size with the MLA latent's, so it
        // allocates the draft layers "as full attention for cache allocation".
        // Billing a window would under-count the pool by context / window,
        // which at 131072 tokens is 64x.
        let parallel = Glm52VllmNvfp4DsaMoeParallel {
            ep_size: 4,
            nvl_num_gpu: 4,
            max_model_len: 8192,
            gpu_name: "NVIDIA B200".to_string(),
        };
        let narrow = dflash2_draft_resolved(
            &GLM53_DFLASH2,
            parallel.ep_size,
            &parallel.gpu_name,
            7,
            512,
            &Dflash2DraftChain::default(),
        )
        .unwrap();
        let wide = dflash2_draft_resolved(
            &GLM53_DFLASH2,
            parallel.ep_size,
            &parallel.gpu_name,
            7,
            131_072,
            &Dflash2DraftChain::default(),
        )
        .unwrap();
        let narrow_bytes =
            glm53_vllm_nvfp4_dsa_moe_dflash2::draft_kv_bytes_per_token(&narrow).unwrap();
        assert_eq!(
            narrow_bytes,
            glm53_vllm_nvfp4_dsa_moe_dflash2::draft_kv_bytes_per_token(&wide).unwrap(),
        );
        // 6 layers * 8 KV heads * 128 * 2 (K and V) * 1 byte, summed over the
        // four attention ranks the heads are sharded across.
        assert_eq!(narrow_bytes, 6 * 8 * 128 * 2);

        // With the target's 78 latents and 21 index keys, the pool matches the
        // fork's GLM-5.3 DFlash2 logs at 131072 tokens: "GPU KV cache size:
        // 779,136 tokens ... 5.94x" at 36.84 GiB, 912,832 / 6.96x at 43.17.
        use crate::contract::kv_layout::KvCachePart;
        use crate::unison::model::glm52::config::Glm52MtpMode;
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let layout = crate::unison::model::glm52::vllm_rules::kv_cache_layout(4, Glm52MtpMode::Off)
            .with_part(KvCachePart::per_token(
                "dflash2_draft",
                narrow_bytes,
                crate::contract::kv_layout::KvPrecision::FP8_E4M3,
            ));
        assert_eq!(
            layout.per_token_bytes(),
            4 * (78 * 576 + 21 * 132 + 6 * 8 * 128 * 2 / 4)
        );
        for (gib_per_rank, logged_tokens, logged) in
            [(36.84, 779_136, 5.94), (43.17, 912_832, 6.96)]
        {
            let budget = (gib_per_rank * f64::from(1u32 << 30)) as u64 * 4;
            let tokens = budget / layout.per_token_bytes();
            assert!(
                (tokens as f64 / f64::from(logged_tokens) - 1.0).abs() < 0.005,
                "{tokens}"
            );
            let options = KvAccountingOptions {
                prefix_caching: true,
                ..Default::default()
            };
            let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
            let concurrency = accounting.concurrency_at(131_072);
            assert!(
                (concurrency / logged - 1.0).abs() < 0.005,
                "{concurrency} vs {logged}"
            );
        }
    }
}

/// Drop the Engram work `fetch` leaves out of a DP graph.
pub(crate) fn apply_engram_fetch(
    configs: &mut deepseek_v41_vllm_dp_attn_ep_moe::DeepseekV41VllmDpConfigs,
    fetch: EngramFetch,
) {
    if !fetch.fetches() {
        configs.engram_prefetch = None;
    }
    if fetch == EngramFetch::None {
        let layers = std::iter::once(&mut configs.layer0).chain(configs.bodies.iter_mut());
        for engram in layers.filter_map(|layer| layer.engram.as_mut()) {
            engram.consumer = false;
        }
    }
}
