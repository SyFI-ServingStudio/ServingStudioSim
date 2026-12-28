//! Builds a selector's model, either implementation (`ModelSpec::unison`), and what a run records about it: cost trees, KV
//! cache and weight layouts.

use crate::arch_selector::config::{AttnArchSel, FfnArchSel, IterArchSel};
use crate::contract::{
    AttnLayerwiseModel, FfnLayerwiseModel, IterwiseUnifiedModel, SpeculativeUnifiedModel,
};
use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::arch::build::{
    deepseek_v41_vllm, deepseek_v41_vllm_dp_attn_ep_moe, deepseek_v41_vllm_dp_attn_ep_moe_dspark,
    deepseek_v41_vllm_dspark, deepseek_v41_vllm_pp, deepseek_v4_vllm, dense, dense_tp,
    dp_attn_tp_ffn, ergo_vllm_mxfp4_pp, ergo_vllm_mxfp4_tp_attn_ep_moe,
    ergo_vllm_mxfp4_tp_attn_ep_moe_dspark, glm52_sglang_nvfp4_tp_dsa_moe, glm52_vllm_dsa_moe,
    glm52_vllm_nvfp4_dp_attn_dsa_moe, glm52_vllm_nvfp4_dsa_moe,
    glm52_vllm_nvfp4_dsa_moe_speculative, glm52_vllm_nvfp4_pp_dsa_moe, glm53_flash_nvfp4_dflash2,
    glm53_flash_vllm_fp8_dp_attn_ep_moe, glm53_flash_vllm_fp8_kda_dsa_moe,
    glm53_flash_vllm_fp8_pp_kda_dsa_moe, glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2,
    glm53_vllm_nvfp4_dsa_moe_dflash2, inkling_vllm_nvfp4_rel_attn_moe,
    kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark, mimo_v2_vllm_fp8_swa_moe, minimax_m4_ep_moe_dspark,
    minimax_m4_official, minimax_m4_pp, minimax_m4_target, qwen35_vllm_nvfp4_gdn_dense,
    qwen36_local, qwen3_attn, qwen3_ffn_moe, qwen3_fp8_ffn_moe, qwen3_moe, qwen3_moe_fp8,
    qwen3_vllm_moe, qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative,
};
use crate::contract::kv_layout::KvCacheLayout;
use crate::contract::weight_layout::WeightLayout;
use crate::timing::PerfApiBridge;
use crate::unison::deployment as unison;

/// Build ONE iter-wise arch model from its selector, boxed as `dyn`. The
/// model-only seam the offline `timing-predict` (iter arch) path uses (it evaluates
/// [`IterwiseUnifiedModel`] directly, no worker/flow). The deployments do NOT box
/// — they call the concrete `arch::build` builders to keep their worker
/// factories monomorphized (L4 §4.1). This single match is the only place
/// the selector tag picks a builder.
pub fn build_iter_model(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Box<dyn IterwiseUnifiedModel>> {
    if sel.model().unison {
        return Ok(Box::new(unison::iterwise(sel, None, gpu, name, bridge)?));
    }
    Ok(match sel {
        IterArchSel::Qwen36Local { .. } => Box::new(qwen36_local(sel, gpu, name, bridge)?),
        IterArchSel::Llama3Dense { .. } => Box::new(dense(sel, gpu, name, bridge)?),
        IterArchSel::Llama3DenseTp { .. } => Box::new(dense_tp(sel, gpu, name, bridge)?),
        IterArchSel::Llama3DpAttnTpFfn { .. } => Box::new(dp_attn_tp_ffn(sel, gpu, name, bridge)?),
        IterArchSel::Qwen3MoeDpAttnEpFfn { .. } => Box::new(qwen3_moe(sel, gpu, name, bridge)?),
        IterArchSel::Qwen3MoeFp8DpAttnEpFfn { .. } => {
            Box::new(qwen3_moe_fp8(sel, gpu, name, bridge)?)
        }
        IterArchSel::Qwen3VllmMoeDpAttnEpFfn { .. } => {
            Box::new(qwen3_vllm_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::DeepseekV4Vllm { .. } | IterArchSel::DeepseekV4VllmSerialStreams { .. } => {
            Box::new(deepseek_v4_vllm(sel, None, gpu, name, bridge)?)
        }
        IterArchSel::DeepseekV41Vllm { .. } | IterArchSel::DeepseekV41VllmSerialStreams { .. } => {
            Box::new(deepseek_v41_vllm(sel, gpu, name, bridge)?)
        }
        IterArchSel::DeepseekV41VllmPp { .. } => {
            Box::new(deepseek_v41_vllm_pp(sel, gpu, name, bridge)?)
        }
        IterArchSel::DeepseekV41VllmDpAttnEpMoe { .. } => {
            Box::new(deepseek_v41_vllm_dp_attn_ep_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::Glm52VllmDsaMoe { .. } => {
            Box::new(glm52_vllm_dsa_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::Glm52VllmNvfp4DsaMoe { .. } => {
            Box::new(glm52_vllm_nvfp4_dsa_moe(sel, gpu, name, bridge)?)
        }
        sel @ IterArchSel::Glm52VllmNvfp4DpAttnDsaMoe { .. } => {
            Box::new(glm52_vllm_nvfp4_dp_attn_dsa_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::Glm52VllmNvfp4PpDsaMoe { .. } => {
            Box::new(glm52_vllm_nvfp4_pp_dsa_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::Glm52SglangNvfp4TpDsaMoe { .. } => {
            Box::new(glm52_sglang_nvfp4_tp_dsa_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::Glm53FlashVllmFp8KdaDsaMoe { .. }
        | IterArchSel::Glm53FlashVllmNvfp4KdaDsaMoe { .. } => {
            Box::new(glm53_flash_vllm_fp8_kda_dsa_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::InklingVllmNvfp4RelAttnMoe { .. } => {
            Box::new(inkling_vllm_nvfp4_rel_attn_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::MimoV2VllmFp8SwaMoe { .. } => {
            Box::new(mimo_v2_vllm_fp8_swa_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::Qwen35VllmNvfp4GdnDense { .. } => {
            Box::new(qwen35_vllm_nvfp4_gdn_dense(sel, gpu, name, bridge)?)
        }
        IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe { .. }
        | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe { .. } => {
            Box::new(glm53_flash_vllm_fp8_pp_kda_dsa_moe(sel, gpu, name, bridge)?)
        }
        IterArchSel::Glm53FlashVllmFp8DpAttnEpMoe { .. }
        | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoe { .. } => {
            Box::new(glm53_flash_vllm_fp8_dp_attn_ep_moe(sel, gpu, name, bridge)?)
        }
        sel @ IterArchSel::ErgoVllmMxfp4Pp { .. } => {
            Box::new(ergo_vllm_mxfp4_pp(sel, gpu, name, bridge)?)
        }
        sel @ IterArchSel::ErgoVllmMxfp4TpAttnEpMoe { .. } => {
            Box::new(ergo_vllm_mxfp4_tp_attn_ep_moe(sel, gpu, name, bridge)?)
        }
        sel @ IterArchSel::MinimaxM4Pp { .. } => {
            Box::new(minimax_m4_pp(sel, gpu, name, bridge)?.whole)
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
            Box::new(minimax_m4_target(sel, gpu, name, bridge)?)
        }
        IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative { .. }
        | IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 { .. }
        | IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 { .. }
        | IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { .. }
        | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { .. }
        | IterArchSel::DeepseekV41VllmDspark { .. }
        | IterArchSel::DeepseekV41VllmDpAttnEpMoeDspark { .. }
        | IterArchSel::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative { .. }
        | IterArchSel::KimiK31VllmNvfp4TpAttnEpMoeDspark { .. }
        | IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark { .. }
        | IterArchSel::MinimaxM4OfficialDcp8 { .. }
        | IterArchSel::MinimaxM4OfficialTp7Batch { .. }
        | IterArchSel::MinimaxM4TpAttnEpMoeDspark { .. }
        | IterArchSel::MinimaxM4DpAttnEpMoeDspark { .. }
        | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark { .. } => {
            bail!("timing-predict: use arch.speculative_iter for a speculative model")
        }
    })
}

/// Build the speculative query contract without an L5 worker.
pub fn build_speculative_iter_model(
    selector: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<(Box<dyn SpeculativeUnifiedModel>, u32)> {
    if selector.model().unison {
        let draft_tokens = selector
            .draft_tokens()
            .context("timing-predict speculative_iter requires a speculative architecture")?;
        let model = unison::speculative(selector, gpu, name, bridge)?;
        return Ok((Box::new(model), draft_tokens));
    }
    match selector {
        IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative { draft_tokens, .. } => Ok((
            Box::new(glm52_vllm_nvfp4_dsa_moe_speculative(
                selector, gpu, name, bridge,
            )?),
            *draft_tokens,
        )),
        IterArchSel::Glm53VllmNvfp4DsaMoeDflash2 { draft_tokens, .. } => Ok((
            Box::new(glm53_vllm_nvfp4_dsa_moe_dflash2(
                selector, gpu, name, bridge,
            )?),
            *draft_tokens,
        )),
        IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. } => Ok((
            Box::new(glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2(
                selector, gpu, name, bridge,
            )?),
            *draft_tokens,
        )),
        IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 { draft_tokens, .. }
        | IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { draft_tokens, .. } => Ok((
            Box::new(glm53_flash_nvfp4_dflash2(selector, gpu, name, bridge)?),
            *draft_tokens,
        )),
        IterArchSel::DeepseekV41VllmDspark { draft_tokens, .. } => Ok((
            Box::new(deepseek_v41_vllm_dspark(selector, gpu, name, bridge)?),
            *draft_tokens,
        )),
        IterArchSel::DeepseekV41VllmDpAttnEpMoeDspark { draft_tokens, .. } => Ok((
            Box::new(deepseek_v41_vllm_dp_attn_ep_moe_dspark(
                selector, gpu, name, bridge,
            )?),
            *draft_tokens,
        )),
        IterArchSel::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative { draft_tokens, .. } => Ok((
            Box::new(qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative(
                selector, gpu, name, bridge,
            )?),
            *draft_tokens,
        )),
        IterArchSel::KimiK31VllmNvfp4TpAttnEpMoeDspark { draft_tokens, .. } => Ok((
            Box::new(kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark(
                selector, gpu, name, bridge,
            )?),
            *draft_tokens,
        )),
        IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark { draft_tokens, .. } => Ok((
            Box::new(ergo_vllm_mxfp4_tp_attn_ep_moe_dspark(
                selector, gpu, name, bridge,
            )?),
            *draft_tokens,
        )),
        IterArchSel::MinimaxM4TpAttnEpMoeDspark { draft_tokens, .. }
        | IterArchSel::MinimaxM4DpAttnEpMoeDspark { draft_tokens, .. }
        | IterArchSel::MinimaxM4OwnerAttnEpMoeDspark { draft_tokens, .. }
            if *draft_tokens > 0 =>
        {
            Ok((
                Box::new(minimax_m4_ep_moe_dspark(selector, gpu, name, bridge)?),
                *draft_tokens,
            ))
        }
        IterArchSel::MinimaxM4OfficialDcp8 { draft_tokens, .. }
        | IterArchSel::MinimaxM4OfficialTp7Batch { draft_tokens, .. } => Ok((
            Box::new(minimax_m4_official(selector, gpu, name, bridge)?),
            *draft_tokens,
        )),
        _ => bail!("timing-predict speculative_iter requires a speculative architecture"),
    }
}

/// Build ONE AFD attn-side model from its selector, boxed as `dyn` — the
/// [`build_iter_model`] counterpart for the attn arch. The model-only seam the
/// offline `timing-predict` (attn arch) path uses: it drives [`AttnLayerwiseModel`]
/// directly, no worker/flow. The `afd` deployment does NOT box — it calls the
/// concrete [`qwen3_attn`] builder to keep its worker factory monomorphized.
/// Returning `Box<dyn>` (not `impl`) lets another implemented attention arch be
/// added without a signature break.
pub fn build_attn_model(
    sel: &AttnArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Box<dyn AttnLayerwiseModel>> {
    if sel.model().unison {
        return Ok(Box::new(unison::attention_side(sel, gpu, name, bridge)?));
    }
    Ok(match sel {
        AttnArchSel::Qwen3AttnTp { .. } => Box::new(qwen3_attn(sel, gpu, name, bridge)?),
    })
}

/// Build ONE AFD ffn-side model from its selector, boxed as `dyn` — the ffn
/// counterpart to [`build_attn_model`].
pub fn build_ffn_model(
    sel: &FfnArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Box<dyn FfnLayerwiseModel>> {
    if sel.model().unison {
        return Ok(Box::new(unison::ffn_side(sel, gpu, name, bridge)?));
    }
    Ok(match sel {
        FfnArchSel::Qwen3FfnMoe { .. } => Box::new(qwen3_ffn_moe(sel, gpu, name, bridge)?),
        FfnArchSel::Qwen3Fp8FfnMoe { .. } => Box::new(qwen3_fp8_ffn_moe(sel, gpu, name, bridge)?),
    })
}

/// One arch block on one GPU, built structure-only.
#[derive(Debug, serde::Serialize)]
pub struct ArchBuild {
    /// The arch contract, as `list-params` groups providers: `iter_wise`,
    /// `layer_wise_attn` or `layer_wise_ffn`.
    pub contract: &'static str,
    pub arch: String,
    /// The group's `gpu`, the profile.db key.
    pub gpu: String,
    /// The block's arch params, without `type`. Params the block leaves out
    /// took their schema defaults.
    pub params: serde_json::Map<String, serde_json::Value>,
    pub gpus_per_replica: Option<u16>,
    /// What a `timing-predict` case for this build looks like; `None` on error.
    pub predict: Option<PredictShape>,
    /// The cost tree, in the `cost_manifest/*.json` form; `None` on error.
    pub cost_manifest: Option<crate::timing::CostManifestDoc>,
    /// What the arch alone fixes about its KV cache; `None` for an FFN side,
    /// which holds none, and on error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache: Option<ArchKvCache>,
    /// The kernel configs the build asks profile.db for, as
    /// [`config_records_document`](crate::timing::bridge::config_records_document)
    /// builds; only when asked for, and `None` on error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel_configs: Option<serde_json::Value>,
    /// Per `cost_manifest` section, per slot: the index in `kernel_configs`'
    /// `configs` of the config the slot's kernel reads, matched by kind, GPU
    /// and [`KernelConfig::identity`](crate::timing::KernelConfig::identity);
    /// null when none matches. Only with `kernel_configs`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slot_configs: Option<Vec<Vec<Option<usize>>>>,
    pub error: Option<String>,
}

/// The `timing-predict` case shape of a built arch: the arch selector the
/// predict config names it under, and what each case must hold.
#[derive(Debug, serde::Serialize)]
pub struct PredictShape {
    /// `iter`, `speculative_iter`, `attn` or `ffn`.
    pub selector: &'static str,
    /// The groups each case lists (`groups`, or an ffn case's
    /// `tokens_per_group`): the model's attention DP shards.
    pub groups: u16,
    /// A speculative arch's verify width, `draft_tokens + 1`: every decode
    /// request's query length.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query_width: Option<u32>,
    /// The arch's longest request ([`IterArchSel::max_model_len`]), which no
    /// case's request may exceed; an FFN side, which holds no context, has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<u32>,
}

impl PredictShape {
    fn new(selector: &'static str, groups: u16) -> Self {
        Self {
            selector,
            groups,
            query_width: None,
            max_model_len: None,
        }
    }
}

/// Whether `selector` builds a [`SpeculativeUnifiedModel`] (the target's
/// verify pass plus its draft passes) rather than an iter-wise model.
pub fn builds_speculative_model(selector: &IterArchSel) -> bool {
    selector.draft_tokens().is_some()
}

/// The weights an iter-wise arch selector keeps on one replica, built
/// structure only (a [`PerfApiBridge::structure_only`] bridge), with its
/// placement checked. `None`: the arch does not declare its weights yet.
pub fn iter_weight_layout(
    selector: &IterArchSel,
    gpu: &str,
    bridge: &PerfApiBridge,
) -> Result<Option<WeightLayout>> {
    let layout = if builds_speculative_model(selector) {
        build_speculative_iter_model(selector, gpu, UNIFIED_MODEL_NAME, bridge)?
            .0
            .weight_layout()
    } else {
        build_iter_model(selector, gpu, UNIFIED_MODEL_NAME, bridge)?.weight_layout()
    };
    if let Some(layout) = &layout {
        layout.check_placement()?;
    }
    Ok(layout)
}

/// The arch's half of a KV report: its declared layout and how many GPUs one
/// partition spans. Budget, `kv_overhead`, prefix caching and tokens in flight
/// come from the worker, so the concurrency is in a run's `raw/kv_cache.json`
/// (or `launcher <preset> --kv-report`), not here.
#[derive(Debug, serde::Serialize)]
pub struct ArchKvCache {
    /// GPUs one KV partition spans; the layout's bytes are over all of them,
    /// so divide by this for one GPU. Partitions per replica are the
    /// prediction shape's `groups`.
    pub attention_shards: u16,
    pub layout: KvCacheLayout,
}

impl ArchKvCache {
    /// The arch's report half, rejecting a layout whose parts do not sit on
    /// the partition's `attention_shards` ranks.
    fn new(attention_shards: u16, layout: KvCacheLayout) -> Result<Self> {
        layout.check_placement(attention_shards)?;
        Ok(Self {
            attention_shards,
            layout,
        })
    }
}

/// What a structure-only build returns: the replica width, its prediction case
/// shape, its cost tree and its KV cache.
pub(crate) type Built = (
    u16,
    PredictShape,
    crate::timing::CostManifestDoc,
    Option<ArchKvCache>,
);

/// The dotted-leaf prefix a deployment gives its model, which starts every leaf
/// name and kernel-config role. Arch builds use the deployment's own, as
/// `timing-predict` does, so their leaves are named as a real run's are.
pub(crate) const UNIFIED_MODEL_NAME: &str = "unified";

pub(crate) const AFD_MODEL_NAME: &str = "afd";

/// One arch block on one GPU, as a run's pool group gives it.
/// `cost-trees FILE` reads a list of them.
#[derive(Debug, Deserialize)]
pub struct ArchBlock {
    pub gpu: String,
    /// `type` and the arch's params, file paths as this process opens them.
    pub arch: serde_json::Map<String, serde_json::Value>,
}

/// Build each block on its GPU structure only ([`PerfApiBridge::structure_only`]:
/// no Python, `profile.db` or GPU): a param the block leaves out takes its
/// schema default. Each result's `params` is its block without `type`. A block
/// whose tag no contract provides, or that fails to parse or build (including
/// a panicking shape assertion), is returned with its error, not raised.
pub fn build_arch_blocks(blocks: &[ArchBlock], kernel_configs: bool) -> Vec<ArchBuild> {
    let schema = crate::schema::list_params();
    blocks
        .iter()
        .map(|block| {
            let tag = block
                .arch
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let mut params = block.arch.clone();
            params.remove("type");
            let contract = ["iter_wise", "layer_wise_attn", "layer_wise_ffn"]
                .into_iter()
                .find(|c| schema["providers"]["arch"][*c].get(tag).is_some());
            match contract {
                Some(contract) => build_arch(
                    &schema,
                    contract,
                    tag,
                    block.gpu.clone(),
                    params,
                    block.arch.clone(),
                    kernel_configs,
                ),
                None => ArchBuild {
                    contract: "",
                    arch: tag.to_string(),
                    gpu: block.gpu.clone(),
                    params,
                    gpus_per_replica: None,
                    predict: None,
                    cost_manifest: None,
                    kv_cache: None,
                    kernel_configs: None,
                    slot_configs: None,
                    error: Some(format!("no arch contract provides {tag:?}")),
                },
            }
        })
        .collect()
}

/// Build one arch block of `contract` on `gpu`, every param the block leaves
/// out at its schema default. `params` is what the result reports.
pub(crate) fn build_arch(
    schema: &serde_json::Value,
    contract: &'static str,
    tag: &str,
    gpu: String,
    params: serde_json::Map<String, serde_json::Value>,
    block: serde_json::Map<String, serde_json::Value>,
    kernel_configs: bool,
) -> ArchBuild {
    let mut arch = serde_json::Map::new();
    let common = schema["arch_common"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let own = schema["providers"]["arch"][contract][tag]["params"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for param in common.iter().chain(&own) {
        if let Some(default) = param.get("default") {
            arch.insert(
                param["name"].as_str().unwrap_or_default().into(),
                default.clone(),
            );
        }
    }
    arch.extend(block);
    let built = match contract {
        "iter_wise" => build_selector(
            arch,
            &gpu,
            kernel_configs,
            |selector: &IterArchSel, gpu, bridge| {
                // A speculative arch builds a different model type, with its
                // own tree: the verify pass plus its draft passes.
                let (gpus, shape, manifest, kv_cache) = match selector {
                    selector if builds_speculative_model(selector) => {
                        let (model, draft_tokens) = build_speculative_iter_model(
                            selector,
                            gpu,
                            UNIFIED_MODEL_NAME,
                            bridge,
                        )?;
                        let shape = PredictShape {
                            query_width: Some(draft_tokens + 1),
                            max_model_len: Some(selector.max_model_len()?),
                            ..PredictShape::new("speculative_iter", model.num_attn_dp_groups())
                        };
                        let kv_cache =
                            ArchKvCache::new(model.num_attn_shards(), model.kv_cache_layout())?;
                        (
                            model.gpus_per_replica(),
                            shape,
                            model.cost_log_manifest(),
                            kv_cache,
                        )
                    }
                    _ => {
                        let model = build_iter_model(selector, gpu, UNIFIED_MODEL_NAME, bridge)?;
                        let shape = PredictShape {
                            max_model_len: Some(selector.max_model_len()?),
                            ..PredictShape::new("iter", model.num_attn_dp_groups())
                        };
                        let kv_cache =
                            ArchKvCache::new(model.num_attn_shards(), model.kv_cache_layout())?;
                        (
                            model.gpus_per_replica(),
                            shape,
                            model.cost_log_manifest(),
                            kv_cache,
                        )
                    }
                };
                Ok((
                    gpus,
                    shape,
                    crate::timing::CostManifestDoc::single("iter", manifest),
                    Some(kv_cache),
                ))
            },
        ),
        "layer_wise_attn" => build_selector(
            arch,
            &gpu,
            kernel_configs,
            |selector: &AttnArchSel, gpu, bridge| {
                let model = build_attn_model(selector, gpu, AFD_MODEL_NAME, bridge)?;
                let shape = PredictShape {
                    max_model_len: Some(selector.max_model_len()?),
                    ..PredictShape::new("attn", model.num_attn_dp_groups())
                };
                let kv_cache = ArchKvCache::new(model.num_attn_shards(), model.kv_cache_layout())?;
                Ok((
                    model.gpus_per_replica(),
                    shape,
                    model.cost_log_manifest(),
                    Some(kv_cache),
                ))
            },
        ),
        _ => build_selector(
            arch,
            &gpu,
            kernel_configs,
            |selector: &FfnArchSel, gpu, bridge| {
                let model = build_ffn_model(selector, gpu, AFD_MODEL_NAME, bridge)?;
                let shape = PredictShape::new("ffn", model.num_dp_groups());
                Ok((
                    model.gpus_per_replica(),
                    shape,
                    model.cost_log_manifest(),
                    None,
                ))
            },
        ),
    };
    let mut out = ArchBuild {
        contract,
        arch: tag.to_string(),
        gpu,
        params,
        gpus_per_replica: None,
        predict: None,
        cost_manifest: None,
        kv_cache: None,
        kernel_configs: None,
        slot_configs: None,
        error: None,
    };
    match built {
        Ok(((gpus_per_replica, shape, manifest, kv_cache), configs)) => {
            out.gpus_per_replica = Some(gpus_per_replica);
            out.predict = Some(shape);
            out.kv_cache = kv_cache;
            if let Some((document, slots)) = configs {
                out.kernel_configs = Some(document);
                out.slot_configs = Some(slots);
            }
            out.cost_manifest = Some(manifest);
        }
        Err(error) => out.error = Some(error),
    }
    out
}

/// The kernel-config records document and, per manifest section and slot, the
/// record its kernel reads ([`ArchBuild::slot_configs`]).
pub(crate) type Configs = (serde_json::Value, Vec<Vec<Option<usize>>>);

/// Parse `arch` as selector `S` and `build` it on `gpu` with a structure-only
/// bridge: the replica width, the prediction case shape, the cost tree and,
/// when asked, the kernel-config records with each slot's. A parse error, build error or panic is the error text.
pub(crate) fn build_selector<S: serde::de::DeserializeOwned>(
    arch: serde_json::Map<String, serde_json::Value>,
    gpu: &str,
    kernel_configs: bool,
    build: impl Fn(&S, &str, &PerfApiBridge) -> Result<Built>,
) -> std::result::Result<(Built, Option<Configs>), String> {
    let selector: S = serde_json::from_value(serde_json::Value::Object(arch))
        .map_err(|e| format!("config: {e}"))?;
    let bridge = PerfApiBridge::structure_only();
    if kernel_configs {
        bridge.enable_config_records();
    }
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        build(&selector, gpu, &bridge)
    }));
    match built {
        Ok(Ok(built)) => {
            let configs = if kernel_configs {
                let records = bridge.take_config_records();
                let slots = slot_configs(&built.2, &records).map_err(|e| format!("{e:#}"))?;
                Some((
                    crate::timing::bridge::config_records_document(&records),
                    slots,
                ))
            } else {
                None
            };
            Ok((built, configs))
        }
        Ok(Err(e)) => Err(format!("{e:#}")),
        Err(panic) => Err(panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
            .map_or_else(
                || "build panicked".into(),
                |message| format!("build panicked: {message}"),
            )),
    }
}

/// Per section and slot of `manifest`, the index in `records` of the config
/// the slot's kernel reads: the record with its kind, GPU and identity.
pub(crate) fn slot_configs(
    manifest: &crate::timing::CostManifestDoc,
    records: &[crate::timing::bridge::KernelConfigRecord],
) -> Result<Vec<Vec<Option<usize>>>> {
    let key = |kind: &str, gpu: &str, identity: &serde_json::Value| {
        serde_json::to_string(&(kind, gpu, identity)).expect("an identity serializes")
    };
    let index: std::collections::HashMap<String, usize> = records
        .iter()
        .enumerate()
        .map(|(i, r)| (key(r.kind, &r.gpu_name, &r.identity), i))
        .collect();
    manifest
        .sections
        .iter()
        .map(|section| {
            section
                .manifest
                .slots
                .iter()
                .map(|slot| {
                    let gpu = slot.kernel_config["gpu_name"].as_str().unwrap_or_default();
                    let identity = crate::timing::kernels::engine::config_identity(
                        &slot.kind,
                        slot.kernel_config.clone(),
                    )
                    .with_context(|| format!("slot {}", slot.name))?;
                    Ok(index.get(&key(&slot.kind, gpu, &identity)).copied())
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch_selector::config::{ModelSpec, RoutingKind};
    use crate::unison::model::glm52::config::Glm52MtpMode;
    use std::path::Path;

    fn glm52_model_spec() -> ModelSpec {
        ModelSpec {
            model_config: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("model/config/glm52.json")
                .to_string_lossy()
                .into_owned(),
            num_layers: None,
            sim_num_layers: None,
            fp8: false,
            unison: true,
        }
    }

    #[test]
    fn speculative_glm52_builds_through_its_typed_predict_dispatch() {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let selector = IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative {
            model: glm52_model_spec(),
            ep_size: 4,
            nvl_num_gpu: 4,
            max_model_len: 8192,
            routing: RoutingKind::Uniform,
            routing_seed: None,
            mtp_mode: Glm52MtpMode::IndexShare,
            draft_tokens: 5,
            expert_popularity_file: None,
            token_corpus_file: None,
        };
        let (built, drafts) =
            build_speculative_iter_model(&selector, "NVIDIA B200", "test", &bridge)
                .expect("build the speculative NVFP4 GLM");
        assert_eq!(drafts, 5);
        assert!(build_iter_model(&selector, "NVIDIA B200", "test", &bridge).is_err());

        assert_eq!(built.gpus_per_replica(), 4);
        assert_eq!(built.max_model_len(), 8_192);
        // A speculative iteration bills the target's slots plus five draft
        // passes, so its cost log is a different shape and no consumer can
        // read one as the other.
        let target = IterArchSel::Glm52VllmNvfp4DsaMoe {
            model: glm52_model_spec(),
            ep_size: 4,
            nvl_num_gpu: 4,
            max_model_len: 8192,
            routing: RoutingKind::Uniform,
            routing_seed: None,
            mtp_mode: Glm52MtpMode::Off,
            expert_popularity_file: None,
            token_corpus_file: None,
        };
        let target = build_iter_model(&target, "NVIDIA B200", "test", &bridge).unwrap();
        assert!(built.cost_log_manifest().slots.len() > target.cost_log_manifest().slots.len());
        assert_eq!(built.num_attn_shards(), 4);
    }

    /// A DSL arch block on `gpu` with `params`, its model config a `model/config/`
    /// file named by stem.
    fn arch_block(gpu: &str, tag: &str, model: &str, params: serde_json::Value) -> ArchBlock {
        let mut arch = params.as_object().cloned().unwrap_or_default();
        arch.insert("type".into(), tag.into());
        arch.insert("unison".into(), true.into());
        arch.insert(
            "model_config".into(),
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("model/config/{model}.json"))
                .to_string_lossy()
                .into_owned()
                .into(),
        );
        ArchBlock {
            gpu: gpu.into(),
            arch,
        }
    }

    /// An iter-wise block (GLM-5.2 NVFP4 at EP4) and an AFD attention block
    /// (Qwen3-235B attention at TP4).
    fn sample_blocks() -> Vec<ArchBlock> {
        vec![
            arch_block(
                "NVIDIA B200",
                "glm52_vllm_nvfp4_dsa_moe",
                "glm52_nvfp4",
                serde_json::json!({"ep_size": 4, "nvl_num_gpu": 4}),
            ),
            arch_block(
                "NVIDIA H200",
                "qwen3_attn_tp",
                "qwen3_235b",
                serde_json::json!({"attn_tp_size": 4}),
            ),
        ]
    }

    /// Each block builds a non-empty cost tree under its contract, its leaves
    /// named as a run of its deployment names them, so its kernel-config roles
    /// match a run's.
    #[test]
    fn arch_blocks_build_their_cost_trees_named_like_a_run() {
        let built = build_arch_blocks(&sample_blocks(), false);
        for (b, (contract, prefix)) in built
            .iter()
            .zip([("iter_wise", "unified."), ("layer_wise_attn", "afd.")])
        {
            assert_eq!(b.error, None, "{}", b.arch);
            assert_eq!(b.contract, contract);
            let doc = b.cost_manifest.as_ref().unwrap();
            assert!(
                !doc.sections.is_empty()
                    && doc.sections.iter().all(|s| !s.manifest.slots.is_empty()),
                "{}: empty cost tree",
                b.arch
            );
            for section in &doc.sections {
                for slot in &section.manifest.slots {
                    assert!(slot.name.starts_with(prefix), "{}: {}", b.arch, slot.name);
                }
            }
        }
    }

    /// Asked for, each build carries the kernel configs it builds; otherwise
    /// none.
    #[test]
    fn arch_blocks_carry_their_kernel_configs_when_asked() {
        for b in build_arch_blocks(&sample_blocks(), true) {
            let doc = b.kernel_configs.as_ref().expect("kernel_configs");
            assert_eq!(
                doc["schema_version"],
                crate::timing::bridge::CONFIG_RECORDS_SCHEMA_VERSION
            );
            let configs = doc["configs"].as_array().unwrap();
            assert!(!configs.is_empty(), "{} {:?}: no configs", b.arch, b.params);
            assert!(configs.iter().all(|c| c["gpu_name"] == b.gpu.as_str()));
            // Every slot names the record of the config its kernel reads.
            let manifest = b.cost_manifest.as_ref().unwrap();
            let slots = b.slot_configs.as_ref().expect("slot_configs");
            assert_eq!(slots.len(), manifest.sections.len());
            for (section, indices) in manifest.sections.iter().zip(slots) {
                assert_eq!(indices.len(), section.manifest.slots.len());
                for (slot, index) in section.manifest.slots.iter().zip(indices) {
                    let record = &configs[index.expect("a slot with no record")];
                    assert_eq!(record["kind"], slot.kind.as_str(), "{}", slot.name);
                }
            }
        }
        assert!(build_arch_blocks(&sample_blocks(), false)
            .iter()
            .all(|b| b.kernel_configs.is_none() && b.slot_configs.is_none()));
    }

    /// Each build names the `timing-predict` selector its cases go under and
    /// how many groups a case lists: one per attention DP shard, the context
    /// limit, and a speculative arch's verify width besides.
    #[test]
    fn arch_blocks_give_their_prediction_case_shape() {
        let mut blocks = sample_blocks();
        blocks.push(arch_block(
            "NVIDIA H200",
            "qwen3_moe_fp8_dp_attn_ep_ffn",
            "qwen3_235b_fp8",
            serde_json::json!({"ep_size": 8, "attn_tp_size": 2, "nvl_num_gpu": 8, "routing": "uniform", "fp8": true}),
        ));
        blocks.push(arch_block(
            "NVIDIA B200",
            "glm52_vllm_nvfp4_dsa_moe_speculative",
            "glm52_nvfp4",
            serde_json::json!({"ep_size": 4, "nvl_num_gpu": 4, "draft_tokens": 5, "max_model_len": 8192}),
        ));
        let shapes: Vec<_> = build_arch_blocks(&blocks, false)
            .into_iter()
            .map(|b| {
                let shape = b
                    .predict
                    .unwrap_or_else(|| panic!("{}: {:?}", b.arch, b.error));
                (
                    shape.selector,
                    shape.groups,
                    shape.query_width,
                    shape.max_model_len,
                )
            })
            .collect();
        assert_eq!(
            shapes,
            [
                // GLM-5.2 NVFP4's own max_model_len default; the others have
                // none, so their checkpoint's max_position_embeddings.
                ("iter", 1, None, Some(1_048_576)),
                ("attn", 1, None, Some(40_960)),
                ("iter", 4, None, Some(40_960)),
                ("speculative_iter", 1, Some(6), Some(8192)),
            ]
        );
    }

    /// An attention-holding build carries the arch's KV layout and how many
    /// GPUs one partition spans (bytes over all of them); an FFN side, none.
    #[test]
    fn arch_blocks_carry_their_kv_cache_layout() {
        let mut blocks = sample_blocks();
        blocks.push(arch_block(
            "NVIDIA H200",
            "qwen3_ffn_moe",
            "qwen3_235b",
            serde_json::json!({"ep_size": 4, "routing": "uniform"}),
        ));
        let built = build_arch_blocks(&blocks, false);
        let kv: Vec<_> = built
            .iter()
            .map(|b| {
                assert_eq!(b.error, None, "{}", b.arch);
                b.kv_cache.as_ref().map(|kv| {
                    let parts: Vec<_> = kv
                        .layout
                        .parts
                        .iter()
                        .map(|part| {
                            let per_gpu = part.bytes_per_entry / u64::from(kv.attention_shards);
                            (part.name, per_gpu)
                        })
                        .collect();
                    (kv.attention_shards, parts)
                })
            })
            .collect();
        assert_eq!(
            kv,
            [
                // GLM-5.2's MLA latent and indexer keys are held on each rank.
                Some((4, vec![("mla", 44_928), ("indexer", 2_772)])),
                // Qwen3-235B's 4 KV heads over attention TP4: one bf16 K and
                // V head of 128 per GPU on 94 layers.
                Some((4, vec![("gqa", 94 * 2 * 128 * 2)])),
                None,
            ]
        );
    }

    /// A param a block sets changes the tree its defaults build, and a tag no
    /// contract provides is an error, not a panic.
    #[test]
    fn a_block_param_changes_the_tree_and_an_unknown_tag_is_an_error() {
        let [base, _] = <[ArchBlock; 2]>::try_from(sample_blocks()).unwrap();
        let mut short = base.arch.clone();
        short.insert("max_model_len".into(), 8192.into());
        let blocks = [
            ArchBlock {
                gpu: base.gpu.clone(),
                arch: short,
            },
            ArchBlock {
                gpu: base.gpu.clone(),
                arch: [("type".to_string(), "no_such_arch".into())]
                    .into_iter()
                    .collect(),
            },
            base,
        ];
        let built = build_arch_blocks(&blocks, false);
        let json = |b: &ArchBuild| serde_json::to_value(b.cost_manifest.as_ref()).unwrap();
        assert_eq!(built[0].error, None);
        assert_eq!(built[0].params["max_model_len"], 8192);
        assert_ne!(json(&built[0]), json(&built[2]));
        assert!(built[1].error.as_deref().unwrap().contains("no_such_arch"));
    }
}
