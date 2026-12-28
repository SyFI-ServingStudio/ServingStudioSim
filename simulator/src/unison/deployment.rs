//! From an arch selector to its Unison model. The mapping from tag to build function is only here.
//!
//! To add an arch, add a line to the `match` of its contract. The model only implements the worker's contract ([`IterwiseUnifiedModel`] /
//! [`SpeculativeUnifiedModel`]); deployment, worker and selector need no change. A tag or option without a program is a build error.
//!
//! The inputs (model config, parallel layout, expert popularity, weight layout) come from the `*_inputs` functions of
//! `arch_selector::inputs`. The Unison model does its own batch check (`check_input`) and gives its own KV layout.

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};

use crate::arch_selector::inputs as arch_build;
use crate::arch_selector::inputs::{ArchInputs, Glm53Dflash2Draft};
use crate::arch_selector::config::{AttnArchSel, FfnArchSel, IterArchSel};
use crate::contract::{DsaCpScope, IterwiseUnifiedModel, SpeculativeUnifiedModel};
use crate::unison::model::expert_exchange::ExpertExchange;
use crate::unison::model::glm53_flash_dp_ep::config::Glm53FlashDpAttnEpParallel;
use crate::contract::kv_layout::{KvCacheLayout, PipelineKvShares};
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::config_constants::ConfigConstants;
use crate::unison::model::deepseek_v4::{self, DeepseekV4Model};
use crate::unison::model::deepseek_v41::{self, model::{DeepseekV41Model, DeepseekV41SpeculativeModel}};
use crate::unison::model::glm53_flash_dp_ep::moe::{MoeExchange, MoeKernelPath};
use crate::unison::model::iterwise::UnisonIterwiseModel;
use crate::unison::model::qwen3_moe::layerwise::{UnisonQwen3AttnLayerwiseModel, UnisonQwen3FfnLayerwiseModel};
use crate::unison::model::{
    ergo, glm52, glm53_flash_dp_ep, glm53_flash_tp, inkling, kimi_k31, llama3_dense, llama3_dense_tp, mimo_v2, minimax_m4, qwen35, qwen36_local, qwen3_moe,
    qwen4_exp,
};

/// Non-adjacent identical layers also merge into one group: the fewest slots.
const FOLDING: LayerFolding = LayerFolding::AllIdentical;

const BUILD_CONTEXT: &str = "building the Unison model (often a missing profile.db row)";

/// A model of plain iterations (one row per decode request). For a pipeline arch it is one iteration run through all stages in turn, for
/// offline prediction. `step_tokens` is the most tokens the scheduler runs in a step (None: no chunking); only programs that size a
/// buffer by it use it (DeepSeek V4's mega MoE).
pub fn iterwise(sel: &IterArchSel, step_tokens: Option<u32>, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<Arc<dyn IterwiseUnifiedModel>> {
    let name = name.to_string();
    let with_weights = |model: UnisonIterwiseModel, weight_layout| Arc::new(UnisonIterwiseModel { weight_layout, ..model });
    Ok(match sel {
        IterArchSel::Llama3Dense { .. } => {
            let ArchInputs { model, parallel, weights, .. } = arch_build::dense_inputs(sel, gpu)?;
            with_weights(llama3_dense::build_local(name, &model, &parallel, bridge).context(BUILD_CONTEXT)?, weights)
        }
        IterArchSel::Llama3DenseTp { .. } => {
            let ArchInputs { model, parallel, weights, .. } = arch_build::dense_tp_inputs(sel, gpu)?;
            with_weights(llama3_dense_tp::build(name, &model, &parallel, bridge).context(BUILD_CONTEXT)?, weights)
        }
        IterArchSel::Llama3DpAttnTpFfn { .. } => {
            let ArchInputs { model, parallel, weights, .. } = arch_build::dp_attn_tp_ffn_inputs(sel, gpu)?;
            with_weights(llama3_dense::build_dp_attention_tp_ffn(name, &model, &parallel, bridge).context(BUILD_CONTEXT)?, weights)
        }
        IterArchSel::Qwen3MoeDpAttnEpFfn { .. } => {
            let ArchInputs { model, parallel, demand, weights } = arch_build::qwen3_moe_inputs(sel, gpu)?;
            with_weights(qwen3_moe::iterwise::build_bf16(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?, weights)
        }
        IterArchSel::Qwen3MoeFp8DpAttnEpFfn { .. } => {
            let ArchInputs { model, parallel, demand, weights } = arch_build::qwen3_moe_fp8_inputs(sel, gpu)?;
            with_weights(qwen3_moe::iterwise::build_fp8(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?, weights)
        }
        IterArchSel::Qwen3VllmMoeDpAttnEpFfn { .. } => {
            let ArchInputs { model, parallel, demand, weights } = arch_build::qwen3_vllm_moe_inputs(sel, gpu)?;
            with_weights(qwen3_moe::iterwise::build_vllm_fp8(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?, weights)
        }
        IterArchSel::Qwen36Local { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::qwen36_local_inputs(sel, gpu)?;
            Arc::new(qwen36_local::build(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Qwen35VllmNvfp4GdnDense { .. } => {
            let ArchInputs { model, parallel, .. } = arch_build::qwen35_inputs(sel, gpu)?;
            Arc::new(qwen35::build(name, &model, &parallel, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::InklingVllmNvfp4RelAttnMoe { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::inkling_inputs(sel, gpu)?;
            ensure!(parallel.tp_size >= 2, "Inkling needs tp_size >= 2: only its fused tensor-parallel boundaries are modelled");
            Arc::new(inkling::build(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::MimoV2VllmFp8SwaMoe { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::mimo_v2_inputs(sel, gpu)?;
            Arc::new(mimo_v2::build(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Glm53FlashVllmFp8KdaDsaMoe { .. } | IterArchSel::Glm53FlashVllmNvfp4KdaDsaMoe { .. } => {
            let ArchInputs { model, parallel, demand, weights } = arch_build::glm53_flash_tp_inputs(sel, gpu)?;
            let mut built = glm53_flash_tp::build(name, &model, &parallel, &demand, &constants(sel)?, FOLDING, bridge).context(BUILD_CONTEXT)?;
            built.weight_layout = weights;
            Arc::new(built)
        }
        IterArchSel::Glm53FlashVllmFp8DpAttnEpMoe { .. } | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoe { .. } => {
            let ArchInputs { model, parallel, demand, weights } = arch_build::glm53_flash_dp_ep_inputs(sel, gpu)?;
            let mut built = glm53_flash_dp_ep::build(name, &model, &parallel, &demand, &constants(sel)?, FOLDING, bridge).context(BUILD_CONTEXT)?;
            built.weight_layout = weights;
            Arc::new(built)
        }
        IterArchSel::ErgoVllmMxfp4TpAttnEpMoe { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::ergo_inputs(sel, gpu)?;
            Arc::new(ergo::build(name, &model, None, parallel, &demand, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::DeepseekV4Vllm { .. } | IterArchSel::DeepseekV4VllmSerialStreams { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::deepseek_v4_inputs(sel, step_tokens, gpu)?;
            Arc::new(DeepseekV4Model::build(&name, deepseek_v4::Deployment::new(&model, &parallel, &demand)?.with_constants(constants(sel)?), bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::DeepseekV41Vllm { .. } | IterArchSel::DeepseekV41VllmSerialStreams { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::deepseek_v41_inputs(sel, gpu)?;
            Arc::new(DeepseekV41Model::build(&name, deepseek_v41::model::Deployment::tensor_parallel(&model, &parallel, &demand)?.with_constants(constants(sel)?), bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::DeepseekV41VllmDpAttnEpMoe { .. } => {
            let ArchInputs { model, parallel: (parallel, engram_fetch), demand, .. } = arch_build::deepseek_v41_dp_inputs(sel, gpu)?;
            Arc::new(DeepseekV41Model::build(&name, deepseek_v41::model::Deployment::data_parallel(&model, &parallel, &demand, engram_fetch)?.with_constants(constants(sel)?), bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Glm52VllmDsaMoe { .. } => {
            let ArchInputs { model: (model, mtp_mode), parallel, demand, .. } = arch_build::glm52_all_to_all_inputs(sel, gpu)?;
            Arc::new(glm52::all_to_all::build(name, &model, &parallel, &demand, sel.model().fp8, mtp_mode, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Glm52VllmNvfp4DsaMoe { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::glm52_nvfp4_inputs(sel, gpu)?;
            Arc::new(glm52::tensor_parallel::build(name, &model, &parallel, &demand, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Glm52VllmNvfp4DpAttnDsaMoe { .. } => Arc::new(glm52_data_parallel(sel, None, gpu, name, bridge)?),
        IterArchSel::Glm52SglangNvfp4TpDsaMoe { .. } => {
            let ArchInputs { model: (model, mtp_mode), parallel, demand, .. } = arch_build::glm52_sglang_inputs(sel, gpu)?;
            Arc::new(glm52::sglang_tensor_parallel::build(name, &model, &parallel, &demand, mtp_mode, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::MinimaxM4Pp { .. } => Arc::new(minimax_m4_whole_pipeline(sel, gpu, name, bridge)?),
        IterArchSel::ErgoVllmMxfp4Pp { .. }
        | IterArchSel::Glm52VllmNvfp4PpDsaMoe { .. }
        | IterArchSel::DeepseekV41VllmPp { .. }
        | IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe { .. }
        | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe { .. } => pipeline(sel, gpu, &name, bridge)?.whole.expect("these pipelines run their own stages in turn"),
        IterArchSel::MinimaxM4TpAttnEpMoeDspark { draft_tokens: 0, .. }
        | IterArchSel::MinimaxM4DpAttnEpMoeDspark { draft_tokens: 0, .. }
        | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark { draft_tokens: 0, .. }
        | IterArchSel::MinimaxM4CpPrefillEpMoe { .. } => Arc::new(minimax_m4(sel, gpu, name, bridge)?),
        other => bail!(not_built(other, "iter-wise model (one that drafts builds as a speculative model)")),
    })
}

/// Constants of the model config that are only recorded and do not affect the price.
fn constants(sel: &IterArchSel) -> Result<ConfigConstants> {
    ConfigConstants::from_json(Path::new(&sel.model().model_config))
}

/// A speculative decoding model: the target model's verify pass plus the draft.
pub fn speculative(sel: &IterArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<Arc<dyn SpeculativeUnifiedModel>> {
    let name = name.to_string();
    Ok(match sel {
        IterArchSel::KimiK31VllmNvfp4TpAttnEpMoeDspark { .. } => {
            let ArchInputs { model: (model, draft), parallel, demand, .. } = arch_build::kimi_k31_inputs(sel, gpu)?;
            Arc::new(kimi_k31::build(name, &model, &draft, &parallel, &demand, &constants(sel)?, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark { .. } => {
            let ArchInputs { model: (model, draft), parallel, demand, .. } = arch_build::ergo_dspark_inputs(sel, gpu)?;
            Arc::new(ergo::build(name, &model, Some(&draft), parallel, &demand, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::MinimaxM4TpAttnEpMoeDspark { draft_tokens: 1.., .. }
        | IterArchSel::MinimaxM4DpAttnEpMoeDspark { draft_tokens: 1.., .. }
        | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark { draft_tokens: 1.., .. } => Arc::new(minimax_m4(sel, gpu, name, bridge)?),
        IterArchSel::MinimaxM4OfficialDcp8 { .. } | IterArchSel::MinimaxM4OfficialTp7Batch { .. } => {
            let inputs = arch_build::minimax_m4_official_inputs(sel)?;
            Arc::new(minimax_m4::official::build(&name, gpu, inputs.target_config.as_ref(), inputs.draft_config.as_ref(), inputs.plan, inputs.draft_tokens, bridge)?)
        }
        IterArchSel::DeepseekV41VllmDspark { .. } => {
            let ArchInputs { model: (model, dspark), parallel, demand, .. } = arch_build::deepseek_v41_dspark_inputs(sel, gpu)?;
            let deployment = deepseek_v41::model::Deployment::tensor_parallel_dspark(&model, &parallel, &demand, &dspark.cfg, &dspark.demand, dspark.draft_tokens)?;
            Arc::new(DeepseekV41SpeculativeModel::build(&name, deployment.with_constants(constants(sel)?), bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::DeepseekV41VllmDpAttnEpMoeDspark { .. } => {
            let ArchInputs { model: (model, dspark), parallel, demand, .. } = arch_build::deepseek_v41_dp_dspark_inputs(sel, gpu)?;
            let deployment = deepseek_v41::model::Deployment::data_parallel_dspark(
                &model, &parallel.target, &demand, parallel.engram_fetch, &dspark.cfg, &dspark.demand, dspark.draft_tokens, parallel.dflash)?;
            Arc::new(DeepseekV41SpeculativeModel::build(&name, deployment.with_constants(constants(sel)?), bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative { .. } => {
            let ArchInputs { model: (model, mtp), parallel, demand, .. } = arch_build::glm52_mtp_inputs(sel, gpu)?;
            let mtp = glm52::tensor_parallel::MtpDeployment {
                draft_tokens: mtp.draft_tokens,
                mode: mtp.mode,
                first_demand: mtp.first_demand,
                recurrent_demand: mtp.recurrent_demand,
            };
            Arc::new(glm52::tensor_parallel::build_speculative(name, &model, &parallel, &demand, &mtp, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 { .. } => {
            let ArchInputs { model: (model, draft), parallel, demand, .. } = arch_build::glm53_dflash2_inputs(sel, gpu)?;
            Arc::new(glm52::tensor_parallel::build_dflash2(name, &model, &parallel, &demand, &dflash2_deployment(draft), FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 { .. } => {
            let draft = dflash2_deployment(arch_build::glm53_dflash2_draft(sel)?);
            Arc::new(glm52_data_parallel(sel, Some(draft), gpu, name, bridge)?)
        }
        IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { .. } | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { .. } => {
            Arc::new(glm53_flash_dflash2(sel, gpu, name, bridge)?)
        }
        IterArchSel::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::qwen4_exp_inputs(sel, gpu)?;
            Arc::new(qwen4_exp::build(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)?)
        }
        other => bail!(not_built(other, "speculative model")),
    })
}

/// A pipeline-parallel model, split into what a `pp` deployment needs.
pub struct UnisonPipeline {
    pub stages: Vec<Arc<dyn IterwiseUnifiedModel>>,
    /// The cache of the tightest stage, which the head of the pipeline sizes its capacity by.
    pub kv_cache_layout: KvCacheLayout,
    pub kv_shares: PipelineKvShares,
    /// Bytes per token sent to the next stage, when the stages do not report it themselves (`pipeline_send_bytes`).
    pub activation_bytes_per_token: u64,
    /// One iteration through all stages in turn. None for MiniMax-M4: it takes a program of its own, which [`iterwise`] compiles.
    pub whole: Option<Arc<dyn IterwiseUnifiedModel>>,
}

pub fn pipeline(sel: &IterArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<UnisonPipeline> {
    let name = name.to_string();
    macro_rules! parts {
        ($pipeline:expr) => {
            parts!($pipeline, |pipeline| Some(Arc::new(pipeline) as Arc<dyn IterwiseUnifiedModel>))
        };
        ($pipeline:expr, $whole:expr) => {{
            let pipeline = $pipeline;
            UnisonPipeline {
                stages: pipeline.stages().iter().map(|stage| Arc::clone(stage) as Arc<dyn IterwiseUnifiedModel>).collect(),
                kv_cache_layout: pipeline.pipeline_kv_cache_layout(),
                kv_shares: pipeline.pipeline_kv_shares(),
                activation_bytes_per_token: pipeline.activation_bytes_per_token(),
                whole: $whole(pipeline),
            }
        }};
    }
    Ok(match sel {
        IterArchSel::ErgoVllmMxfp4Pp { .. } => parts!(ergo_pipeline(sel, gpu, name, bridge)?),
        IterArchSel::MinimaxM4Pp { .. } => parts!(minimax_m4_pipeline(sel, gpu, name, bridge)?, |_| None),
        IterArchSel::Glm52VllmNvfp4PpDsaMoe { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::glm52_pp_inputs(sel, gpu)?;
            parts!(glm52::pipeline::build(name, &model, &parallel, &demand, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::DeepseekV41VllmPp { .. } => {
            let ArchInputs { model, parallel: (parallel, engram_fetch), demand, .. } = arch_build::deepseek_v41_pp_inputs(sel, gpu)?;
            parts!(deepseek_v41::pipeline::Pipeline::build(&name, &model, &parallel, &demand, &constants(sel)?, engram_fetch, bridge).context(BUILD_CONTEXT)?)
        }
        IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe { .. } | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::glm53_flash_pp_inputs(sel, gpu)?;
            parts!(glm53_flash_tp::pipeline::build(name, &model, &parallel, &demand, &constants(sel)?, FOLDING, bridge).context(BUILD_CONTEXT)?)
        }
        other => bail!(not_built(other, "pipeline-parallel stage model")),
    })
}

/// The attention side of a deployment that separates attention and FFN (AFD).
pub fn attention_side(sel: &AttnArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<UnisonQwen3AttnLayerwiseModel> {
    let AttnArchSel::Qwen3AttnTp { .. } = sel;
    let ArchInputs { model, parallel, .. } = arch_build::qwen3_attn_inputs(sel, gpu)?;
    qwen3_moe::layerwise::build_attention(name.to_string(), &model, &parallel, bridge).context(BUILD_CONTEXT)
}

/// The FFN side of AFD.
pub fn ffn_side(sel: &FfnArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<UnisonQwen3FfnLayerwiseModel> {
    let name = name.to_string();
    match sel {
        FfnArchSel::Qwen3FfnMoe { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::qwen3_ffn_moe_inputs(sel, gpu)?;
            qwen3_moe::layerwise::build_ffn_bf16(name, &model, &parallel, &demand, bridge)
        }
        FfnArchSel::Qwen3Fp8FfnMoe { .. } => {
            let ArchInputs { model, parallel, demand, .. } = arch_build::qwen3_fp8_ffn_moe_inputs(sel, gpu)?;
            qwen3_moe::layerwise::build_ffn_fp8(name, &model, &parallel, &demand, bridge)
        }
    }
    .context(BUILD_CONTEXT)
}

fn minimax_m4(sel: &IterArchSel, gpu: &str, name: String, bridge: &PerfApiBridge) -> Result<minimax_m4::UnisonMinimaxM4Model> {
    let hisparse = sel.minimax_m4_hisparse().map_err(anyhow::Error::msg)?;
    let ArchInputs { model: (model, draft), parallel, demand, .. } = arch_build::minimax_m4_inputs(sel, gpu)?;
    minimax_m4::build(name, &model, &draft, parallel, &demand, hisparse, FOLDING, bridge).context(BUILD_CONTEXT)
}

fn minimax_m4_pipeline(sel: &IterArchSel, gpu: &str, name: String, bridge: &PerfApiBridge) -> Result<minimax_m4::pipeline::Pipeline> {
    let IterArchSel::MinimaxM4Pp { pp_size, .. } = sel else { bail!(not_built(sel, "pipeline-parallel stage model")) };
    let ArchInputs { model: (model, draft), parallel, demand, .. } = arch_build::minimax_m4_inputs(sel, gpu)?;
    minimax_m4::pipeline::Pipeline::build(name, &model, &draft, parallel, &demand, *pp_size, FOLDING, bridge).context(BUILD_CONTEXT)
}

fn minimax_m4_whole_pipeline(sel: &IterArchSel, gpu: &str, name: String, bridge: &PerfApiBridge) -> Result<minimax_m4::pipeline::PipelineModel> {
    let IterArchSel::MinimaxM4Pp { pp_size, .. } = sel else { bail!(not_built(sel, "pipeline-parallel stage model")) };
    let ArchInputs { model: (model, draft), parallel, demand, .. } = arch_build::minimax_m4_inputs(sel, gpu)?;
    minimax_m4::pipeline::build_whole(name, &model, &draft, parallel, &demand, *pp_size, FOLDING, bridge).context(BUILD_CONTEXT)
}

fn ergo_pipeline(sel: &IterArchSel, gpu: &str, name: String, bridge: &PerfApiBridge) -> Result<ergo::pipeline::Pipeline> {
    let ArchInputs { model, parallel, demand, .. } = arch_build::ergo_pp_inputs(sel, gpu)?;
    ergo::pipeline::Pipeline::build(name, &model, parallel, &demand, FOLDING, bridge).context(BUILD_CONTEXT)
}

/// GLM-5.2 / 5.3 with DP attention: plain decoding or with a DFlash2 draft; the selector decides on HiSparse.
fn glm52_data_parallel(sel: &IterArchSel, dflash2: Option<glm52::tensor_parallel::Dflash2Deployment>, gpu: &str, name: String, bridge: &PerfApiBridge) -> Result<glm52::data_parallel::UnisonGlm52DpModel> {
    let ArchInputs { model, parallel: (parallel, hisparse), demand, .. } = arch_build::glm52_dp_inputs(sel, gpu)?;
    let options = glm52::data_parallel::DataParallelOptions { hisparse, dflash2 };
    glm52::data_parallel::build(name, &model, &parallel, &demand, &options, FOLDING, bridge).context(BUILD_CONTEXT)
}

fn dflash2_deployment(draft: Glm53Dflash2Draft) -> glm52::tensor_parallel::Dflash2Deployment {
    glm52::tensor_parallel::Dflash2Deployment { draft_tokens: draft.draft_tokens, sliding_window: draft.sliding_window, chain: draft.chain }
}

fn glm53_flash_dflash2(sel: &IterArchSel, gpu: &str, name: String, bridge: &PerfApiBridge) -> Result<glm53_flash_dp_ep::speculative::UnisonGlm53FlashDflash2Model> {
    let ArchInputs { model, parallel, demand, weights } = arch_build::glm53_flash_dflash2_inputs(sel, gpu)?;
    let target = parallel.target;
    let exchange = match target.expert_exchange {
        ExpertExchange::MeasuredAllgather | ExpertExchange::FixedPattern => MoeExchange::GatherScatter,
        ExpertExchange::MegaMoe => MoeExchange::MegaMoe,
    };
    let deployment = glm53_flash_dp_ep::speculative::Dflash2Deployment {
        draft_tokens: parallel.draft_tokens,
        kda_verify: parallel.kda_spec_verify,
        kda_state_dtype: parallel.kda_state_dtype,
        kda_gate_up_merged: target.kda_gate_b_merged,
        dsa_front: parallel.dsa_front,
        moe: MoeKernelPath {
            router_gate_once: target.router_gate_once,
            input_copy: target.moe_input_copy,
            rank_token_budget: target.rank_token_budget,
            exchange,
            // MegaMoe outputs routed + shared already summed, so there is no add to merge.
            sum_in_next_post: target.moe_combine_add_in_mhc_post && exchange == MoeExchange::GatherScatter,
            ..MoeKernelPath::default()
        },
        fixed_expert_exchange: target.expert_exchange == ExpertExchange::FixedPattern,
        kda_group_size: target.kda_tp_gpus.into(),
        context_parallel: match (target.layer_context_parallel, target.dsa_context_parallel) {
            (true, true) => Some(DsaCpScope::Layer),
            (true, false) => bail!("layer_context_parallel needs dsa_context_parallel"),
            (false, true) => Some(DsaCpScope::Dsa),
            (false, false) => None,
        },
        draft_chain: parallel.draft_chain,
        kernels: parallel.kernels,
    };
    // Every other choice is in deployment; parallel only gives shapes.
    let shape = Glm53FlashDpAttnEpParallel::new(target.dp_size, target.max_model_len, target.gpu_name, target.cudagraph_capture_sizes, target.kernel_path);
    let mut built = glm53_flash_dp_ep::speculative::build(name, &model, &shape, &deployment, &demand, &constants(sel)?, FOLDING, bridge).context(BUILD_CONTEXT)?;
    built.weight_layout = weights;
    Ok(built)
}

fn not_built(sel: &IterArchSel, kind: &str) -> String {
    format!("this arch has no {kind}: {sel:?}")
}
