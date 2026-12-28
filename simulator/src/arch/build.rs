//! Build an iter-wise arch model from its [`IterArchSel`] selector — the single
//! home for the per-arch `build_configs → resolve_configs → build` chain, the
//! `ModelSpec`→cfg layer-count override, and MoE routing resolution.
//!
//! Every caller that needs a built model goes through here: the `unified` and
//! `pd` deployments call the per-arch [`dense`] / [`dense_tp`] / … builders and
//! keep the *concrete* type for their dyn-free worker factories (the cost hot
//! path stays monomorphized, L4 §4.1); the offline `timing-predict` path
//! calls [`build_iter_model`], which boxes one as `dyn` (off the hot path). The
//! caller supplies `name` — the model's dotted-leaf prefix (`"unified"` / `"pd"`)
//! — so each deployment's cost manifests read naturally.

use std::path::Path;

use crate::arch::deepseek_v41_engram_fetch::EngramFetch;
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use crate::arch::config::{
    AttnArchSel, DsaGluePricing, FfnArchSel, IterArchSel, ModelSpec, RoutingKind,
};
use crate::arch::contract::SpeculativeUnifiedModel;
use crate::arch::glm53_flash_vllm_nvfp4_dflash2::{
    self, Glm53FlashDflash2Kernels, Glm53FlashDflash2Model,
};
use crate::arch::glm53_flash_weights::Glm53FlashWeightPlacement;
use crate::arch::glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2;
use crate::arch::glm53_vllm_nvfp4_dsa_moe_dflash2::Dflash2DraftChain;
use crate::arch::hisparse::HisparseConfig;
use crate::arch::kv_layout::KvCacheLayout;
use crate::arch::model_cfg::{DenseWeightPlacement, ModelCfg};
use crate::arch::moe_model_cfg::MoeModelCfg;
use crate::arch::weight_layout::WeightLayout;
use crate::arch::{
    deepseek_v41_vllm, deepseek_v41_vllm_dp_attn_ep_moe, deepseek_v41_vllm_dp_attn_ep_moe_dspark,
    deepseek_v41_vllm_dspark, deepseek_v41_vllm_pp, deepseek_v4_vllm,
    glm52_sglang_nvfp4_tp_dsa_moe, glm52_vllm_dsa_moe, glm52_vllm_nvfp4_dp_attn_dsa_moe,
    glm52_vllm_nvfp4_dsa_moe, glm52_vllm_nvfp4_pp_dsa_moe, glm53_flash_vllm_fp8_dp_attn_ep_moe,
    glm53_flash_vllm_fp8_kda_dsa_moe, glm53_flash_vllm_fp8_pp_kda_dsa_moe,
    glm53_vllm_nvfp4_dsa_moe_dflash2, inkling_vllm_nvfp4_rel_attn_moe, llama3_dense,
    llama3_dense_tp, llama3_dp_attn_tp_ffn, mimo_v2_vllm_fp8_swa_moe, qwen35_vllm_nvfp4_gdn_dense,
    qwen36_local, qwen3_attn_layerwise, qwen3_ffn_moe_layerwise, qwen3_fp8_ffn_moe_layerwise,
    qwen3_moe_dp_attn_ep_ffn, qwen3_moe_fp8_dp_attn_ep_ffn, qwen3_vllm_moe_dp_attn_ep_ffn,
    qwen4_exp_vllm_nvfp4_gdn_qsa_moe, AttnLayerwiseModel, DeepseekV41ModelCfg,
    DeepseekV41VllmDpDsparkModel, DeepseekV41VllmDsparkModel, DeepseekV41VllmModel,
    DeepseekV41VllmParallel, DeepseekV4ModelCfg, DeepseekV4VllmModel, DeepseekV4VllmParallel,
    DenseParallel, DenseTpParallel, Dflash2DraftResolved, DpAttnTpFfnParallel, DsparkCfg,
    FfnLayerwiseModel, Glm52ModelCfg, Glm52MtpMode, Glm52SglangNvfp4TpDsaMoeModel,
    Glm52SglangNvfp4TpDsaMoeParallel, Glm52VllmDsaMoeModel, Glm52VllmDsaMoeParallel,
    Glm52VllmNvfp4DpAttnDsaMoeModel, Glm52VllmNvfp4DpAttnParallel, Glm52VllmNvfp4DsaMoeModel,
    Glm52VllmNvfp4DsaMoeParallel, Glm52VllmNvfp4DsaMoeSpeculativeModel,
    Glm52VllmNvfp4PpDsaMoeModel, Glm52VllmNvfp4PpParallel, Glm53FlashKernelPath,
    Glm53FlashModelCfg, Glm53FlashQuant, Glm53FlashVllmFp8PpModel, Glm53FlashVllmFp8PpParallel,
    Glm53FlashVllmModel, Glm53FlashVllmParallel, Glm53VllmNvfp4DsaMoeDflash2Model,
    InklingExpertDemand, InklingExpertPrecision, InklingModelCfg, InklingVllmModel,
    InklingVllmParallel, IterwiseUnifiedModel, Llama3DenseModel, Llama3DenseTpModel,
    Llama3DpAttnTpFfnModel, MimoV2ModelCfg, MimoV2VllmModel, MimoV2VllmParallel, Qwen35ModelCfg,
    Qwen35VllmModel, Qwen35VllmParallel, Qwen36LocalModel, Qwen36LocalParallel, Qwen36ModelCfg,
    Qwen3AttnLayerwiseModel, Qwen3AttnParallel, Qwen3FfnMoeLayerwiseModel, Qwen3FfnMoeParallel,
    Qwen3Fp8FfnMoeLayerwiseModel, Qwen3Fp8FfnMoeParallel, Qwen3MoeDpAttnEpFfnModel,
    Qwen3MoeFp8DpAttnEpFfnModel, Qwen3MoeFp8Parallel, Qwen3MoeParallel,
    Qwen3VllmMoeDpAttnEpFfnModel, Qwen3VllmMoeParallel, Qwen4ExpModelCfg, Qwen4ExpVllmParallel,
    Qwen4ExpVllmSpeculativeModel,
};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::AllReduceKernelConfig;
use crate::timing::routing::RoutingDistribution;
use crate::timing::ExpertDemand;
use crate::timing::{Dim, PerfApiBridge};
use crate::unison::deployment as unison;
use crate::worklet::dflash2_checkpoint::{Dflash2Checkpoint, GLM53_DFLASH2, GLM53_FLASH_DFLASH2};
use crate::worklet::{
    Dflash2ContextKvLocalWorklet, Dflash2ContextKvLocalWorkletConfig, Dflash2DraftAttnLocalWorklet,
    Dflash2DraftFfnLocalWorklet, Dflash2DraftLayerLocalWorkletConfig, Dflash2SelectorLocalWorklet,
    Dflash2SelectorLocalWorkletConfig, Glm53DsaFront, KdaSpecVerify,
};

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

/// Resolve the synthetic MoE routing distribution the L2 MoE op samples against from the
/// selector's [`RoutingKind`]: `uniform` spreads load evenly over `num_experts`;
/// `random` draws a `seed`-seeded deterministic skew (0 when unset). Profile-backed
/// Qwen builds use [`resolve_routing_source`] below.
pub fn resolve_routing(
    kind: RoutingKind,
    seed: Option<u64>,
    num_experts: u32,
) -> Result<RoutingDistribution> {
    Ok(match kind {
        RoutingKind::Uniform => RoutingDistribution::uniform(num_experts),
        RoutingKind::Random => RoutingDistribution::random(num_experts, seed.unwrap_or(0)),
        RoutingKind::Popularity => anyhow::bail!(
            "routing=popularity requires expert_popularity_file on an arch that supports it"
        ),
        RoutingKind::Corpus => {
            anyhow::bail!("routing=corpus requires token_corpus_file on an arch that supports it")
        }
    })
}

/// Legacy schema-v1 subset. Keep this permissive reader only so existing
/// alignment artifacts remain usable; every newly generated profile is v2.
#[derive(Debug, Deserialize)]
struct ExpertPopularityProfileV1 {
    #[serde(rename = "schema_version")]
    _schema_version: u32,
    num_logical_experts: u32,
    #[serde(default)]
    counts_by_layer: Vec<Vec<u64>>,
    #[serde(default)]
    probabilities_all_layers: Vec<f64>,
    #[serde(default)]
    counts_all_layers: Vec<u64>,
}

/// Schemas v2 and v3 share the measured tensors but have distinct closed
/// aggregation metadata. Cross-field dimensions are validated after serde
/// because JSON Schema cannot express them all.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpertPopularityProfile {
    schema_version: u32,
    model: String,
    #[serde(default)]
    model_role: Option<String>,
    num_moe_layers: u32,
    num_logical_experts: u32,
    /// The EP the capture ran at, kept as provenance. The counts are of logical
    /// experts, so a run at any EP partitions them by its own `ep_size`.
    expert_parallel_size: u16,
    experts_per_rank: u32,
    experts_per_token: u32,
    count_semantics: String,
    aggregation: ExpertPopularityAggregation,
    expert_partitioning: ExpertPopularityPartitioning,
    counts_by_layer: Vec<Vec<u64>>,
    probabilities_by_layer: Vec<Vec<f64>>,
    counts_all_layers: Vec<u64>,
    probabilities_all_layers: Vec<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpertPopularityAggregationV2 {
    scope: String,
    observed_eplb_step_min: u64,
    observed_eplb_step_max: u64,
    record_count: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpertPopularityAggregationV3 {
    scope: String,
    observed_eplb_step_min: u64,
    observed_eplb_step_max: u64,
    /// Optional provenance added by newer recorders. It does not change the
    /// routed counts; older v3 artifacts remain valid without it.
    #[serde(default, rename = "observed_forward_pass_count")]
    _observed_forward_pass_count: Option<u64>,
    record_count: u64,
    raw_record_count: u64,
    discarded_oversized_record_count: u64,
    discarded_oversized_eplb_steps: Vec<u64>,
    max_tokens_per_step: u64,
    /// Number of leading dense layers removed by a recorder that reports every
    /// model layer. Optional because older v3 artifacts already stored only MoE
    /// layers and therefore had nothing to declare.
    #[serde(default, rename = "dense_prefix_layers")]
    _dense_prefix_layers: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ExpertPopularityAggregation {
    V2(ExpertPopularityAggregationV2),
    V3(ExpertPopularityAggregationV3),
    V4(ExpertPopularityAggregationV4),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpertPopularityAggregationV4 {
    scope: String,
    observed_eplb_step_min: u64,
    observed_eplb_step_max: u64,
    record_count: u64,
    raw_record_count: u64,
    discarded_oversized_record_count: u64,
    discarded_oversized_eplb_steps: Vec<u64>,
    discarded_outside_replay_window_record_count: u64,
    max_tokens_per_step: u64,
    max_forwards_per_step: u64,
    replay_start_monotonic_ns: u64,
    replay_end_monotonic_ns: u64,
    observed_monotonic_ns_min: u64,
    observed_monotonic_ns_max: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpertPopularityPartitioning {
    kind: String,
    layout: String,
}

#[derive(Debug, Deserialize)]
struct ExpertPopularityVersion {
    schema_version: u32,
}

/// Canonicalize each layer's EP load while retaining the layer boundary.
///
/// Expert ids and EP rank ids are irrelevant to local expert-compute cost. For
/// every layer, sort experts within each physical rank by descending load, then
/// sort ranks by descending total load. A later routing sampler can then realize
/// every layer independently before folding equal canonical slots. Ties use the
/// sorted expert vector, keeping the transformation deterministic without
/// restoring physical ids.
fn canonicalize_layerwise_expert_counts(
    counts_by_layer: &[Vec<u64>],
    expected_num_experts: u32,
    ep_size: u16,
    path: &str,
) -> Result<Vec<Vec<f32>>> {
    anyhow::ensure!(ep_size > 0, "ep_size must be non-zero");
    anyhow::ensure!(
        expected_num_experts % u32::from(ep_size) == 0,
        "expert popularity profile {} cannot partition {} experts across ep_size {}",
        path,
        expected_num_experts,
        ep_size
    );
    let experts_per_rank = expected_num_experts as usize / usize::from(ep_size);
    let mut canonical_layers = Vec::with_capacity(counts_by_layer.len());

    for (layer_index, layer_counts) in counts_by_layer.iter().enumerate() {
        anyhow::ensure!(
            layer_counts.len() == expected_num_experts as usize,
            "expert popularity profile {} layer {} has {} experts, expected {}",
            path,
            layer_index,
            layer_counts.len(),
            expected_num_experts
        );
        let mut rank_counts = layer_counts
            .chunks_exact(experts_per_rank)
            .map(|physical_rank_counts| {
                let mut sorted_expert_counts = physical_rank_counts.to_vec();
                sorted_expert_counts.sort_unstable_by(|left, right| right.cmp(left));
                let rank_total = sorted_expert_counts.iter().try_fold(0u64, |total, count| {
                    total.checked_add(*count).ok_or_else(|| {
                        anyhow::anyhow!(
                            "expert popularity profile {} layer {} rank count overflow",
                            path,
                            layer_index
                        )
                    })
                })?;
                Ok((rank_total, sorted_expert_counts))
            })
            .collect::<Result<Vec<_>>>()?;
        rank_counts.sort_unstable_by(|left, right| {
            right.0.cmp(&left.0).then_with(|| right.1.cmp(&left.1))
        });

        let mut canonical_counts = vec![0u64; expected_num_experts as usize];
        for (canonical_rank, (_, sorted_expert_counts)) in rank_counts.iter().enumerate() {
            let canonical_start = canonical_rank * experts_per_rank;
            for (expert_slot, count) in sorted_expert_counts.iter().enumerate() {
                let canonical_slot = canonical_start + expert_slot;
                canonical_counts[canonical_slot] = *count;
            }
        }
        canonical_layers.push(
            canonical_counts
                .into_iter()
                .map(|count| count as f32)
                .collect(),
        );
    }
    Ok(canonical_layers)
}

fn load_expert_popularity(
    path: &str,
    expected_num_experts: u32,
    ep_size: u16,
    expected_num_moe_layers: u32,
    expected_experts_per_token: u32,
) -> Result<RoutingDistribution> {
    // Read whole, then parse the bytes: `serde_json::from_reader` on an
    // unbuffered `File` issues one read syscall per byte. The version and the
    // profile are each parsed from the bytes rather than through a `Value`
    // tree, which would be cloned for the version alone.
    let profile_bytes =
        std::fs::read(path).with_context(|| format!("reading expert popularity profile {path}"))?;
    let version: ExpertPopularityVersion = serde_json::from_slice(&profile_bytes)
        .with_context(|| format!("parsing expert popularity schema_version from {path}"))?;
    let (num_logical_experts, counts_by_layer, legacy_ratios) = match version.schema_version {
        1 => {
            let profile: ExpertPopularityProfileV1 = serde_json::from_slice(&profile_bytes)
                .with_context(|| format!("parsing legacy expert popularity v1 profile {path}"))?;
            let ratios = if profile.counts_by_layer.is_empty()
                && profile.probabilities_all_layers.len() == expected_num_experts as usize
            {
                Some(
                    profile
                        .probabilities_all_layers
                        .into_iter()
                        .map(|ratio| {
                            anyhow::ensure!(
                                ratio.is_finite() && ratio >= 0.0,
                                "expert popularity profile {} contains invalid probability {}",
                                path,
                                ratio
                            );
                            Ok(ratio as f32)
                        })
                        .collect::<Result<Vec<_>>>()?,
                )
            } else if profile.counts_by_layer.is_empty()
                && profile.counts_all_layers.len() == expected_num_experts as usize
            {
                Some(
                    profile
                        .counts_all_layers
                        .into_iter()
                        .map(|count| count as f32)
                        .collect(),
                )
            } else {
                None
            };
            (profile.num_logical_experts, profile.counts_by_layer, ratios)
        }
        2 | 3 | 4 => {
            let profile: ExpertPopularityProfile = serde_json::from_slice(&profile_bytes)
                .with_context(|| {
                    format!(
                        "parsing strict expert popularity v{} profile {path}",
                        version.schema_version
                    )
                })?;
            validate_expert_popularity(
                &profile,
                expected_num_experts,
                expected_num_moe_layers,
                expected_experts_per_token,
                path,
            )?;
            (profile.num_logical_experts, profile.counts_by_layer, None)
        }
        other => bail!(
            "unsupported expert popularity schema_version {} in {} (supported: 1 legacy, 2, 3, 4)",
            other,
            path
        ),
    };
    anyhow::ensure!(
        num_logical_experts == expected_num_experts,
        "expert popularity profile {} has {} experts, model requires {}",
        path,
        num_logical_experts,
        expected_num_experts
    );

    let routing = if !counts_by_layer.is_empty() {
        let layers = canonicalize_layerwise_expert_counts(
            &counts_by_layer,
            expected_num_experts,
            ep_size,
            path,
        )?;
        anyhow::ensure!(
            layers.iter().flatten().any(|ratio| *ratio > 0.0),
            "expert popularity profile {} has zero total routing mass",
            path
        );
        RoutingDistribution::from_layer_profiles(&layers)
    } else if let Some(ratios) = legacy_ratios {
        anyhow::ensure!(
            ratios.iter().any(|ratio| *ratio > 0.0),
            "expert popularity profile {} has zero total routing mass",
            path
        );
        RoutingDistribution::from_profile(&ratios)
    } else {
        bail!(
            "legacy expert popularity profile {} must contain counts_by_layer or {} probabilities_all_layers/counts_all_layers entries",
            path,
            expected_num_experts
        );
    };
    Ok(routing)
}

fn validate_expert_popularity(
    profile: &ExpertPopularityProfile,
    expected_num_experts: u32,
    expected_num_moe_layers: u32,
    expected_experts_per_token: u32,
    path: &str,
) -> Result<()> {
    anyhow::ensure!(
        matches!(profile.schema_version, 2 | 3 | 4),
        "internal expert popularity version mismatch"
    );
    anyhow::ensure!(
        if profile.schema_version == 4 {
            matches!(profile.model_role.as_deref(), Some("target" | "draft"))
        } else {
            profile.model_role.is_none()
        },
        "expert popularity profile {path} has invalid model_role for its schema"
    );
    anyhow::ensure!(
        !profile.model.is_empty(),
        "expert popularity profile {path} has empty model"
    );
    anyhow::ensure!(
        profile.num_logical_experts == expected_num_experts,
        "expert popularity profile {path} has {} experts, model requires {expected_num_experts}",
        profile.num_logical_experts
    );
    anyhow::ensure!(
        profile.num_moe_layers == expected_num_moe_layers,
        "expert popularity profile {path} has {} MoE layers, model requires {expected_num_moe_layers}",
        profile.num_moe_layers
    );
    anyhow::ensure!(
        profile.experts_per_rank * u32::from(profile.expert_parallel_size)
            == profile.num_logical_experts,
        "expert popularity profile {path} has inconsistent experts_per_rank"
    );
    anyhow::ensure!(
        profile.experts_per_token == expected_experts_per_token,
        "expert popularity profile {path} has top_k {}, model requires {expected_experts_per_token}",
        profile.experts_per_token
    );
    anyhow::ensure!(
        profile.count_semantics == "logical_routed_token_assignments",
        "expert popularity profile {path} has unsupported count_semantics {:?}",
        profile.count_semantics
    );
    match (&profile.aggregation, profile.schema_version) {
        (ExpertPopularityAggregation::V2(aggregation), 2) => anyhow::ensure!(
            aggregation.scope == "all_captured_eplb_steps"
                && aggregation.record_count > 0
                && aggregation.observed_eplb_step_min <= aggregation.observed_eplb_step_max,
            "expert popularity profile {path} has invalid v2 aggregation metadata"
        ),
        (ExpertPopularityAggregation::V3(aggregation), 3) => anyhow::ensure!(
            aggregation.scope == "captured_eplb_steps_within_token_ceiling"
                && aggregation.record_count > 0
                && aggregation.observed_eplb_step_min <= aggregation.observed_eplb_step_max
                && aggregation.max_tokens_per_step > 0
                && aggregation.raw_record_count
                    == aggregation.record_count + aggregation.discarded_oversized_record_count
                && aggregation.discarded_oversized_record_count
                    == aggregation.discarded_oversized_eplb_steps.len() as u64,
            "expert popularity profile {path} has invalid v3 aggregation metadata"
        ),
        (ExpertPopularityAggregation::V4(aggregation), 4) => anyhow::ensure!(
            aggregation.scope == "replay_window_within_role_specific_token_ceiling"
                && aggregation.record_count > 0
                && aggregation.observed_eplb_step_min <= aggregation.observed_eplb_step_max
                && aggregation.max_tokens_per_step > 0
                && aggregation.max_forwards_per_step > 0
                && (profile.model_role.as_deref() != Some("target")
                    || aggregation.max_forwards_per_step == 1)
                && aggregation.replay_start_monotonic_ns > 0
                && aggregation.replay_start_monotonic_ns <= aggregation.observed_monotonic_ns_min
                && aggregation.observed_monotonic_ns_min <= aggregation.observed_monotonic_ns_max
                && aggregation.observed_monotonic_ns_max <= aggregation.replay_end_monotonic_ns
                && u128::from(aggregation.raw_record_count)
                    == u128::from(aggregation.record_count)
                        + u128::from(aggregation.discarded_oversized_record_count)
                        + u128::from(aggregation.discarded_outside_replay_window_record_count)
                && aggregation.discarded_oversized_record_count
                    == aggregation.discarded_oversized_eplb_steps.len() as u64,
            "expert popularity profile {path} has invalid v4 aggregation metadata"
        ),
        _ => bail!(
            "expert popularity profile {path} schema_version does not match its aggregation shape"
        ),
    }
    anyhow::ensure!(
        profile.expert_partitioning.kind == "contiguous_logical_expert_ids"
            && profile.expert_partitioning.layout == "rank_major",
        "expert popularity profile {path} has unsupported expert_partitioning"
    );
    anyhow::ensure!(
        profile.counts_by_layer.len() == expected_num_moe_layers as usize,
        "expert popularity profile {path} counts_by_layer has {} layers, expected {expected_num_moe_layers}",
        profile.counts_by_layer.len()
    );
    anyhow::ensure!(
        profile.probabilities_by_layer.len() == profile.counts_by_layer.len(),
        "expert popularity profile {path} probabilities_by_layer layer count mismatch"
    );
    anyhow::ensure!(
        profile.counts_all_layers.len() == expected_num_experts as usize
            && profile.probabilities_all_layers.len() == expected_num_experts as usize,
        "expert popularity profile {path} all-layer vector width mismatch"
    );
    let mut derived_all_layer_counts = vec![0u64; expected_num_experts as usize];
    for (layer_index, (counts, probabilities)) in profile
        .counts_by_layer
        .iter()
        .zip(&profile.probabilities_by_layer)
        .enumerate()
    {
        anyhow::ensure!(
            counts.len() == expected_num_experts as usize
                && probabilities.len() == expected_num_experts as usize,
            "expert popularity profile {path} layer {layer_index} width mismatch"
        );
        anyhow::ensure!(
            probabilities
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0),
            "expert popularity profile {path} layer {layer_index} has invalid probability"
        );
        ensure_normalized_probabilities(
            counts,
            probabilities,
            path,
            &format!("layer {layer_index}"),
        )?;
        let layer_total = counts.iter().try_fold(0u64, |sum, count| {
            sum.checked_add(*count).ok_or_else(|| {
                anyhow::anyhow!(
                    "expert popularity profile {path} layer {layer_index} count overflow"
                )
            })
        })?;
        anyhow::ensure!(
            expected_experts_per_token > 0
                && layer_total % u64::from(expected_experts_per_token) == 0,
            "expert popularity profile {path} layer {layer_index} assignment count is not divisible by top_k"
        );
        anyhow::ensure!(
            counts.iter().all(|count| {
                u128::from(*count) * u128::from(expected_experts_per_token)
                    <= u128::from(layer_total)
            }),
            "expert popularity profile {path} layer {layer_index} has infeasible distinct top-k marginals"
        );
        for (expert_index, count) in counts.iter().enumerate() {
            derived_all_layer_counts[expert_index] = derived_all_layer_counts[expert_index]
                .checked_add(*count)
                .with_context(|| {
                    format!(
                        "expert popularity profile {path} all-layer count overflow at expert {expert_index}"
                    )
                })?;
        }
    }
    anyhow::ensure!(
        profile.counts_all_layers == derived_all_layer_counts,
        "expert popularity profile {path} counts_all_layers is not the sum of counts_by_layer"
    );
    ensure_normalized_probabilities(
        &profile.counts_all_layers,
        &profile.probabilities_all_layers,
        path,
        "all layers",
    )?;
    Ok(())
}

fn ensure_normalized_probabilities(
    counts: &[u64],
    probabilities: &[f64],
    path: &str,
    scope: &str,
) -> Result<()> {
    let total = counts.iter().try_fold(0u64, |sum, count| {
        sum.checked_add(*count).ok_or_else(|| {
            anyhow::anyhow!("expert popularity profile {path} {scope} count overflow")
        })
    })?;
    for (expert_index, (count, probability)) in counts.iter().zip(probabilities).enumerate() {
        let expected = if total == 0 {
            0.0
        } else {
            *count as f64 / total as f64
        };
        anyhow::ensure!(
            probability.is_finite() && (*probability - expected).abs() <= 1e-9,
            "expert popularity profile {path} {scope} probability {expert_index} is {probability}, expected {expected}"
        );
    }
    Ok(())
}

/// One selector's answer to "where does this model's routed demand come from",
/// resolved per MoE callable.
///
/// The callables differ by which layers they cover and how wide a verify block
/// their batch carries. A token corpus answers both from one artifact — the
/// layers are a slice and the width is a sampling parameter. A marginal has
/// already summed the layer axis away, so every callable of a model folds the
/// same one; the MTP layer's own routing is measured through a corpus.
struct ExpertDemandSource<'a> {
    kind: RoutingKind,
    seed: Option<u64>,
    num_experts: u32,
    experts_per_token: u32,
    ep_size: u16,
    expert_popularity_file: Option<&'a str>,
    token_corpus_file: Option<&'a str>,
    /// The body's routed layers — the axis an expert-popularity profile is
    /// validated against, and the boundary past which one has no evidence.
    num_routed_layers: u32,
}

impl ExpertDemandSource<'_> {
    /// `layers` is the callable's slice of the model's routed layer axis and
    /// `group_size` the verify width its batch presents.
    fn demand(&self, layers: std::ops::Range<usize>, group_size: u32) -> Result<ExpertDemand> {
        if self.kind == RoutingKind::Corpus {
            // A preset migrated from `popularity` keeps costing the same
            // whichever field it left behind, so a leftover is rejected rather
            // than ignored. The mirror case is checked below.
            anyhow::ensure!(
                self.expert_popularity_file.is_none(),
                "expert_popularity_file cannot be combined with routing=corpus; \
                 omit the profile or use routing=popularity"
            );
            let path = self
                .token_corpus_file
                .context("routing=corpus requires token_corpus_file on an arch that supports it")?;
            let demand = ExpertDemand::corpus(path, group_size, layers)?;
            let ExpertDemand::Corpus(config) = &demand else {
                unreachable!("ExpertDemand::corpus returns the corpus arm")
            };
            anyhow::ensure!(
                config.num_experts == self.num_experts as usize
                    && config.top_k == self.experts_per_token as usize,
                "token corpus {path} records top-{} of {} experts; this model routes top-{} of {}",
                config.top_k,
                config.num_experts,
                self.experts_per_token,
                self.num_experts
            );
            // Checking the layer axis is what makes the other dimensions
            // trustworthy: the payload length constrains only their product, so
            // a manifest that trades tokens for layers keeps its bytes and its
            // checksum while sampling every other token. The axis is the body,
            // plus one slot when the capture ran a drafter -- whether this build
            // prices that slot is its own business, so a speculative capture
            // still serves a counterfactual run without drafting.
            let body = self.num_routed_layers as usize;
            anyhow::ensure!(
                config.num_layers == body || config.num_layers == body + 1,
                "token corpus {path} records {} layers; this model has {body} routed \
                 body layers, and a capture records those plus at most one MTP layer",
                config.num_layers,
            );
            return Ok(demand);
        }
        anyhow::ensure!(
            self.token_corpus_file.is_none(),
            "token_corpus_file cannot be combined with routing={:?}; omit it or use routing=corpus",
            self.kind
        );
        let routing = resolve_routing_source(
            self.kind,
            self.seed,
            self.num_experts,
            self.ep_size,
            self.num_routed_layers,
            self.experts_per_token,
            self.expert_popularity_file,
        )?;
        Ok(if layers.end <= self.num_routed_layers as usize {
            ExpertDemand::popularity(&routing, layers.len() as u32)
        } else {
            ExpertDemand::popularity_summed(&routing)
        })
    }
}

/// Resolve measured routing from a required profile, or synthetic uniform/random
/// routing without a profile. Invalid combinations fail rather than falling back.
#[allow(clippy::too_many_arguments)]
pub fn resolve_routing_source(
    kind: RoutingKind,
    seed: Option<u64>,
    num_experts: u32,
    ep_size: u16,
    num_moe_layers: u32,
    experts_per_token: u32,
    expert_popularity_file: Option<&str>,
) -> Result<RoutingDistribution> {
    if let Some(path) = expert_popularity_file {
        anyhow::ensure!(
            kind == RoutingKind::Popularity,
            "expert_popularity_file cannot be combined with routing={:?}; omit the profile or use routing=popularity",
            kind
        );
        return load_expert_popularity(
            path,
            num_experts,
            ep_size,
            num_moe_layers,
            experts_per_token,
        );
    }
    resolve_routing(kind, seed, num_experts)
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
        tp_size: deepseek_v41_vllm::TP_SIZE,
        ep_size: deepseek_v41_vllm::EP_SIZE,
        gpu_name: gpu.to_string(),
        serialize_streams: matches!(sel, IterArchSel::DeepseekV41VllmSerialStreams { .. }),
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_model_len: deepseek_v41_vllm::resolve_max_model_len(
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
        tp_size: deepseek_v41_vllm::TP_SIZE,
        ep_size: deepseek_v41_vllm::EP_SIZE,
        gpu_name: gpu.to_string(),
        serialize_streams: false,
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_model_len: deepseek_v41_vllm::resolve_max_model_len(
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

/// Routed demand resolves as for [`deepseek_v41_inputs`]: one binding over all
/// 40 routed layers, verify width 1.
pub(crate) fn deepseek_v41_dp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        DeepseekV41ModelCfg,
        (
            deepseek_v41_vllm_dp_attn_ep_moe::DeepseekV41VllmDpParallel,
            EngramFetch,
        ),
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
    let parallel = deepseek_v41_vllm_dp_attn_ep_moe::DeepseekV41VllmDpParallel {
        gpu_name: gpu.to_string(),
        max_model_len: deepseek_v41_vllm::resolve_max_model_len(
            *max_model_len,
            model.max_position_embeddings,
        )?,
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_num_batched_tokens: *max_num_batched_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        deepinfer: super::config::deepseek_v41_dp_engine(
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

/// Drop the Engram work `fetch` leaves out of a DP graph.
fn apply_engram_fetch(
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

/// Routed demand is one binding over all 40 routed layers at EP1, verify
/// width 1.
pub(crate) fn deepseek_v41_pp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        DeepseekV41ModelCfg,
        (deepseek_v41_vllm_pp::DeepseekV41VllmPpParallel, EngramFetch),
        ExpertDemand,
    >,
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
    let parallel = deepseek_v41_vllm_pp::DeepseekV41VllmPpParallel {
        pp_size: *pp_size,
        layer_partition: layer_partition.clone(),
        gpu_name: gpu.to_string(),
        max_model_len: deepseek_v41_vllm::resolve_max_model_len(
            *max_model_len,
            model.max_position_embeddings,
        )?,
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_num_batched_tokens: *max_num_batched_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        stage_layers: deepseek_v41_vllm_pp::parse_stage_layers(stage_layers)?,
        cut_handoff: *cut_handoff,
        deepinfer: super::config::deepseek_v41_dp_engine(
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

/// How a `deepseek_v41_vllm_dp_attn_ep_moe_dspark` deployment runs.
pub(crate) struct DeepseekV41DpDsparkParallel {
    pub target: deepseek_v41_vllm_dp_attn_ep_moe::DeepseekV41VllmDpParallel,
    pub engram_fetch: EngramFetch,
    /// The proposer's DeepInfer options; None under vLLM.
    pub dflash: Option<deepseek_v41_vllm_dp_attn_ep_moe_dspark::DflashDeepInfer>,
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
    let (deepinfer, dflash) = super::config::deepseek_v41_dp_dspark_engine(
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
    )?
    .unzip();
    let target = deepseek_v41_vllm_dp_attn_ep_moe::DeepseekV41VllmDpParallel {
        gpu_name: gpu.to_string(),
        max_model_len: deepseek_v41_vllm::resolve_max_model_len(
            *max_model_len,
            model.max_position_embeddings,
        )?,
        decoder_swa_bounded_replay: *decoder_swa_bounded_replay,
        max_num_batched_tokens: *max_num_batched_tokens,
        cudagraph_capture_sizes: cudagraph_capture_sizes.clone(),
        deepinfer,
        dp_size: deepseek_v41_vllm_dp_attn_ep_moe::DP_SIZE,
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

/// The checkpoint's layer schedule is exact, so layer-count overrides are
/// rejected. Routing is resolved over the body's routed layers; a corpus
/// captured with MTP on records the MTP layer as one more.
pub(crate) fn qwen4_exp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        Qwen4ExpModelCfg,
        Qwen4ExpVllmParallel,
        qwen4_exp_vllm_nvfp4_gdn_qsa_moe::Qwen4ExpDemand,
    >,
> {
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
    let demand = qwen4_exp_vllm_nvfp4_gdn_qsa_moe::Qwen4ExpDemand {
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
    for (stage, (start, end)) in
        glm53_flash_vllm_fp8_pp_kda_dsa_moe::stage_ranges(model.num_layers, &parallel)?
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

pub(crate) fn glm53_flash_dp_ep_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        Glm53FlashModelCfg,
        glm53_flash_vllm_fp8_dp_attn_ep_moe::Glm53FlashDpAttnEpParallel,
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
    let parallel = glm53_flash_vllm_fp8_dp_attn_ep_moe::Glm53FlashDpAttnEpParallel::new(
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

/// How a GLM-5.3-Flash NVFP4 + DFlash2 deployment runs: the target's layout
/// and what its verify, its DSA chain and its draft run on.
pub(crate) struct Glm53FlashDflash2Parallel {
    pub target: glm53_flash_vllm_fp8_dp_attn_ep_moe::Glm53FlashDpAttnEpParallel,
    pub draft_tokens: u32,
    pub kda_state_dtype: DType,
    pub kda_spec_verify: KdaSpecVerify,
    pub dsa_glue: DsaGluePricing,
    pub dsa_front: Glm53DsaFront,
    pub draft_chain: Dflash2DraftChain,
    pub kernels: Glm53FlashDflash2Kernels,
}

type Glm53FlashDflash2Inputs =
    ArchInputs<Glm53FlashModelCfg, Glm53FlashDflash2Parallel, ExpertDemand>;

/// Of either GLM-5.3-Flash DFlash2 tag.
pub(crate) fn glm53_flash_dflash2_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<Glm53FlashDflash2Inputs> {
    use crate::arch::glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2::{
        design_kernels, target_selector,
    };
    let IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 { draft_tokens, .. } = sel else {
        let kernels = glm53_flash_vllm_nvfp4_dflash2::VLLM_FORK_KERNELS;
        return glm53_flash_dflash2_knobs(sel, kernels, gpu);
    };
    glm53_flash_dflash2_knobs(&target_selector(sel)?, design_kernels(*draft_tokens), gpu)
}

/// [`IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2`]'s knobs on `kernels`.
fn glm53_flash_dflash2_knobs(
    sel: &IterArchSel,
    kernels: Glm53FlashDflash2Kernels,
    gpu: &str,
) -> Result<Glm53FlashDflash2Inputs> {
    use crate::arch::config::{DsaHiddenGemmMode, DsaQLoraGemmMode};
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
    let mut parallel = glm53_flash_vllm_fp8_dp_attn_ep_moe::Glm53FlashDpAttnEpParallel::new(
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
    let draft_weights = crate::arch::glm53_flash_weights::dflash2_draft_weights(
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

fn glm53_flash_dflash2_from(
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
    parallel.kernels.apply(&mut configs);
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

/// Build ONE iter-wise arch model from its selector, boxed as `dyn`. The
/// model-only seam the offline `timing-predict` (iter arch) path uses (it evaluates
/// [`IterwiseUnifiedModel`] directly, no worker/flow). The deployments do NOT box
/// — they call the concrete `dense` / `dense_tp` / … builders above to keep their
/// worker factories monomorphized (L4 §4.1). This single match is the only place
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

/// What an official decode selector expands to (cf. [`ArchInputs`]).
pub(crate) struct MinimaxM4OfficialInputs {
    pub target_config: String,
    pub draft_config: String,
    pub plan: crate::arch::minimax_m4_official::Plan,
    pub draft_tokens: u32,
}

pub(crate) fn minimax_m4_official_inputs(sel: &IterArchSel) -> Result<MinimaxM4OfficialInputs> {
    use crate::arch::minimax_m4_official::{OfficialStack, Plan};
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
type Built = (
    u16,
    PredictShape,
    crate::timing::CostManifestDoc,
    Option<ArchKvCache>,
);

/// The dotted-leaf prefix a deployment gives its model, which starts every leaf
/// name and kernel-config role. Arch builds use the deployment's own, as
/// `timing-predict` does, so their leaves are named as a real run's are.
const UNIFIED_MODEL_NAME: &str = "unified";
const AFD_MODEL_NAME: &str = "afd";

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
fn build_arch(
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
type Configs = (serde_json::Value, Vec<Vec<Option<usize>>>);

/// Parse `arch` as selector `S` and `build` it on `gpu` with a structure-only
/// bridge: the replica width, the prediction case shape, the cost tree and,
/// when asked, the kernel-config records with each slot's. A parse error, build error or panic is the error text.
fn build_selector<S: serde::de::DeserializeOwned>(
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
fn slot_configs(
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
    use std::io::Write;

    use super::*;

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

    /// A GLM-5.3-Flash arch builds only the checkpoint whose precision its tag
    /// names: the FP8 and NVFP4 tags share one graph, so a mismatch would
    /// otherwise build silently at the wrong precision.
    #[test]
    fn glm53_flash_tags_reject_the_other_checkpoint() {
        let build = |arch: &str, config: &str, fp8: bool| {
            let raw = format!(
                r#"{{"type":"{arch}","model_config":"{}","fp8":{fp8}}}"#,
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

    /// Two callables, one artifact. This is the whole reason the corpus is
    /// layer-indexed: a marginal has to be handed a second file to say that the
    /// MTP layer routes differently, and here it is a slice of the same bytes.
    #[test]
    fn a_corpus_serves_the_body_and_the_mtp_layer_from_one_artifact() {
        let dir = crate::timing::token_corpus::tests::temp_dir("arch-corpus");
        let corpus = crate::timing::token_corpus::tests::synthetic(&dir, 64, 4, 8, 512);
        let source = ExpertDemandSource {
            kind: RoutingKind::Corpus,
            seed: None,
            num_experts: 64,
            experts_per_token: 4,
            ep_size: 2,
            expert_popularity_file: None,
            token_corpus_file: Some(&corpus.data_file.replace("routes.u16", "manifest.json")),
            num_routed_layers: 7,
        };
        let body = source.demand(0..7, 6).unwrap();
        let mtp = source.demand(7..8, 1).unwrap();

        assert_eq!((body.num_experts(), mtp.num_experts()), (64, 64));
        assert_ne!(
            body.prepare().unwrap().sample_and_fold(4, 24, 32),
            mtp.prepare().unwrap().sample_and_fold(4, 24, 32),
            "the MTP slice must not be the body's fold"
        );
        // The verify width reaches the sampler: only the body's batch is
        // block-structured, so only its axis gains the block multiples.
        assert!(
            body.token_axis(vec![1.0]).contains(&48.0),
            "eight width-6 verify blocks must be a profiled shape"
        );
        assert!(
            !mtp.token_axis(vec![1.0]).contains(&48.0),
            "a width-1 draft pass has no block structure to widen the axis for"
        );
    }

    #[test]
    fn a_demand_source_refuses_the_artifact_its_routing_kind_did_not_name() {
        let dir = crate::timing::token_corpus::tests::temp_dir("arch-corpus-mismatch");
        let corpus = crate::timing::token_corpus::tests::synthetic(&dir, 64, 4, 8, 512);
        let manifest = corpus.data_file.replace("routes.u16", "manifest.json");
        let source = |kind, popularity, token_corpus| ExpertDemandSource {
            kind,
            seed: None,
            num_experts: 64,
            experts_per_token: 4,
            ep_size: 2,
            expert_popularity_file: popularity,
            token_corpus_file: token_corpus,
            num_routed_layers: 7,
        };
        let demand = |s: ExpertDemandSource<'_>| s.demand(0..7, 6);

        let missing = demand(source(RoutingKind::Corpus, None, None)).unwrap_err();
        assert!(missing.to_string().contains("requires token_corpus_file"));

        let unused = demand(source(RoutingKind::Uniform, None, Some(&manifest))).unwrap_err();
        assert!(unused.to_string().contains("use routing=corpus"));

        // A corpus recorded for a different router is a silent mis-pricing, so
        // it is rejected on dimensions rather than on the file name.
        let wrong = ExpertDemandSource {
            experts_per_token: 8,
            ..source(RoutingKind::Corpus, None, Some(&manifest))
        };
        let error = demand(wrong).unwrap_err();
        assert!(format!("{error:#}").contains("records top-4 of 64 experts"));

        // The payload length pins only the product of the dimensions, so a
        // manifest that trades tokens for layers keeps its byte count and its
        // checksum while sampling every other token.
        let restated = ExpertDemandSource {
            num_routed_layers: 3,
            ..source(RoutingKind::Corpus, None, Some(&manifest))
        };
        let error = ExpertDemandSource::demand(&restated, 0..3, 6).unwrap_err();
        assert!(format!("{error:#}").contains("records 8 layers; this model has 3"));

        // Both legitimate axes load: a capture without a drafter records the
        // body alone, and `restated` above failed only for being neither.
        // (A drafted capture pricing an undrafted build is the 0..7 call in
        // `a_corpus_serves_the_body_and_the_mtp_layer_from_one_artifact`.)
        let undrafted = ExpertDemandSource {
            num_routed_layers: 8,
            ..source(RoutingKind::Corpus, None, Some(&manifest))
        };
        ExpertDemandSource::demand(&undrafted, 0..8, 1).expect("the body of an 8-layer corpus");

        // Leaving the other kind's file behind is rejected in both directions:
        // the cost would not change, so nothing would show which source was read.
        let both = demand(source(
            RoutingKind::Corpus,
            Some("presets/alignment/x/expert_popularity.json"),
            Some(&manifest),
        ))
        .unwrap_err();
        assert!(format!("{both:#}").contains("use routing=popularity"));
    }

    /// The other half of the same point: a marginal was captured over the body's
    /// layers and stops there, so the MTP layer folds the layer-summed
    /// distribution rather than a layer of its own.
    #[test]
    fn a_marginal_gives_the_mtp_layer_the_only_resolution_it_has() {
        let mut profile = tempfile::NamedTempFile::new().unwrap();
        // Two layers that disagree completely, so a sum is distinguishable from
        // either of them.
        write!(
            profile,
            r#"{{"schema_version": 1, "num_logical_experts": 4,
                 "counts_by_layer": [[100, 0, 0, 0], [25, 25, 25, 25]]}}"#
        )
        .unwrap();
        let source = ExpertDemandSource {
            kind: RoutingKind::Popularity,
            seed: None,
            num_experts: 4,
            experts_per_token: 2,
            ep_size: 2,
            expert_popularity_file: profile.path().to_str(),
            token_corpus_file: None,
            num_routed_layers: 2,
        };
        let ppm = |demand| match demand {
            ExpertDemand::Popularity {
                layerwise_global_ppm,
            } => layerwise_global_ppm,
            _ => unreachable!("popularity routing resolves to the popularity arm"),
        };

        assert_eq!(
            ppm(source.demand(0..2, 1).unwrap()),
            vec![
                vec![1_000_000, 0, 0, 0],
                vec![250_000, 250_000, 250_000, 250_000]
            ],
            "the body reads the profile's own layers"
        );
        // One layer, and not either of the body's: the profile has no row for
        // the MTP layer, so the only honest answer is the mean of the rows it
        // does have.
        assert_eq!(
            ppm(source.demand(2..3, 1).unwrap()),
            vec![vec![625_000, 125_000, 125_000, 125_000]]
        );
    }

    #[test]
    fn routing_source_requires_explicit_custom_and_never_falls_back() {
        for kind in [RoutingKind::Uniform, RoutingKind::Random] {
            assert!(resolve_routing_source(kind, None, 4, 2, 2, 2, None).is_ok());
            let error =
                resolve_routing_source(kind, None, 4, 2, 2, 2, Some("unused.json")).unwrap_err();
            assert!(error.to_string().contains("use routing=popularity"));
        }
        let error =
            resolve_routing_source(RoutingKind::Popularity, None, 4, 2, 2, 2, None).unwrap_err();
        assert!(error
            .to_string()
            .contains("requires expert_popularity_file"));
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.json");
        assert!(resolve_routing_source(
            RoutingKind::Popularity,
            None,
            4,
            2,
            2,
            2,
            missing.to_str(),
        )
        .is_err());
    }

    #[test]
    fn custom_expert_popularity_profile_loads_and_preserves_ppm_sum() {
        let mut profile_file = tempfile::NamedTempFile::new().unwrap();
        write!(
            profile_file,
            r#"{{
                "schema_version": 1,
                "num_logical_experts": 4,
                "probabilities_all_layers": [0.7, 0.2, 0.09, 0.01],
                "counts_all_layers": [70, 20, 9, 1]
            }}"#
        )
        .unwrap();
        let profile_path = profile_file.path().to_str().unwrap();
        let routing = resolve_routing_source(
            RoutingKind::Popularity,
            None,
            4,
            2,
            2,
            2,
            Some(profile_path),
        )
        .unwrap();
        assert_eq!(routing.num_experts(), 4);
        assert_eq!(
            routing.ppm().iter().sum::<u32>(),
            RoutingDistribution::TOTAL_PPM
        );
        assert!(routing.ppm()[0] > routing.ppm()[1]);
        assert!(resolve_routing_source(
            RoutingKind::Random,
            Some(7),
            4,
            2,
            2,
            2,
            Some(profile_path),
        )
        .is_err());
    }

    #[test]
    fn layerwise_expert_popularity_sorts_ep_ranks_and_experts_before_adding() {
        let mut profile_file = tempfile::NamedTempFile::new().unwrap();
        write!(
            profile_file,
            r#"{{
                "schema_version": 1,
                "num_logical_experts": 4,
                "counts_by_layer": [
                    [9, 2, 5, 5],
                    [2, 2, 0, 8]
                ],
                "counts_all_layers": [11, 4, 5, 13]
            }}"#
        )
        .unwrap();

        let routing = resolve_routing_source(
            RoutingKind::Popularity,
            None,
            4,
            2,
            2,
            2,
            profile_file.path().to_str(),
        )
        .unwrap();

        // Layer 0 canonicalizes to [[9, 2], [5, 5]], layer 1 to
        // [[8, 0], [2, 2]], and equal slots add to [17, 2, 7, 7]. The first
        // canonical rank therefore carries sum(layer-wise max rank) = 19.
        assert_eq!(routing.ppm(), &[515_152, 60_606, 212_121, 212_121]);
        assert_eq!(routing.ppm()[..2].iter().sum::<u32>(), 575_758);
        assert_eq!(routing.layer_ppm().len(), 2);
        assert_eq!(routing.layer_ppm()[0], [428_572, 95_238, 238_095, 238_095]);
        assert_eq!(routing.layer_ppm()[1], [666_666, 0, 166_667, 166_667]);
    }

    #[test]
    fn expert_popularity_v2_and_v3_validate_full_model_and_partition_contract() {
        let profile = serde_json::json!({
            "schema_version": 2,
            "model": "Qwen/test",
            "num_moe_layers": 2,
            "num_logical_experts": 4,
            "expert_parallel_size": 2,
            "experts_per_rank": 2,
            "experts_per_token": 2,
            "count_semantics": "logical_routed_token_assignments",
            "aggregation": {
                "scope": "all_captured_eplb_steps",
                "observed_eplb_step_min": 10,
                "observed_eplb_step_max": 11,
                "record_count": 2
            },
            "expert_partitioning": {
                "kind": "contiguous_logical_expert_ids",
                "layout": "rank_major"
            },
            "counts_by_layer": [[6, 2, 5, 3], [2, 2, 6, 6]],
            "probabilities_by_layer": [
                [6.0 / 16.0, 2.0 / 16.0, 5.0 / 16.0, 3.0 / 16.0],
                [2.0 / 16.0, 2.0 / 16.0, 6.0 / 16.0, 6.0 / 16.0]
            ],
            "counts_all_layers": [8, 4, 11, 9],
            "probabilities_all_layers": [8.0 / 32.0, 4.0 / 32.0, 11.0 / 32.0, 9.0 / 32.0]
        });
        let mut profile_file = tempfile::NamedTempFile::new().unwrap();
        write!(profile_file, "{profile}").unwrap();
        let profile_path = profile_file.path().to_str().unwrap();

        let routing = resolve_routing_source(
            RoutingKind::Popularity,
            None,
            4,
            2,
            2,
            2,
            Some(profile_path),
        )
        .unwrap();
        assert_eq!(routing.ppm(), &[375_000, 250_000, 218_750, 156_250]);
        assert_eq!(routing.layer_ppm().len(), 2);

        // Captured at EP2, the counts are of logical experts, so a run at any EP
        // partitions them: at EP1 and EP4 each layer sorts all four experts.
        for ep_size in [1, 4] {
            let other_ep = resolve_routing_source(
                RoutingKind::Popularity,
                None,
                4,
                ep_size,
                2,
                2,
                Some(profile_path),
            )
            .unwrap();
            assert_eq!(other_ep.ppm(), &[375_000, 343_750, 156_250, 125_000]);
        }

        let mut infeasible_profile = profile.clone();
        infeasible_profile["counts_by_layer"][0] = serde_json::json!([9, 2, 3, 2]);
        infeasible_profile["probabilities_by_layer"][0] =
            serde_json::json!([9.0 / 16.0, 2.0 / 16.0, 3.0 / 16.0, 2.0 / 16.0]);
        infeasible_profile["counts_all_layers"] = serde_json::json!([11, 4, 9, 8]);
        infeasible_profile["probabilities_all_layers"] =
            serde_json::json!([11.0 / 32.0, 4.0 / 32.0, 9.0 / 32.0, 8.0 / 32.0]);
        let mut infeasible_file = tempfile::NamedTempFile::new().unwrap();
        write!(infeasible_file, "{infeasible_profile}").unwrap();
        let error = resolve_routing_source(
            RoutingKind::Popularity,
            None,
            4,
            2,
            2,
            2,
            infeasible_file.path().to_str(),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("infeasible distinct top-k marginals"));

        let mut v3_profile = profile.clone();
        v3_profile["schema_version"] = serde_json::json!(3);
        v3_profile["aggregation"] = serde_json::json!({
            "scope": "captured_eplb_steps_within_token_ceiling",
            "observed_eplb_step_min": 10,
            "observed_eplb_step_max": 11,
            "record_count": 2,
            "raw_record_count": 3,
            "discarded_oversized_record_count": 1,
            "discarded_oversized_eplb_steps": [9],
            "max_tokens_per_step": 32
        });
        let mut v3_file = tempfile::NamedTempFile::new().unwrap();
        write!(v3_file, "{v3_profile}").unwrap();
        assert!(resolve_routing_source(
            RoutingKind::Popularity,
            None,
            4,
            2,
            2,
            2,
            v3_file.path().to_str(),
        )
        .is_ok());

        v3_profile["aggregation"]["raw_record_count"] = serde_json::json!(4);
        let mut invalid_v3_file = tempfile::NamedTempFile::new().unwrap();
        write!(invalid_v3_file, "{v3_profile}").unwrap();
        let error = resolve_routing_source(
            RoutingKind::Popularity,
            None,
            4,
            2,
            2,
            2,
            invalid_v3_file.path().to_str(),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("invalid v3 aggregation metadata"));

        let mut v4_profile = profile.clone();
        v4_profile["schema_version"] = serde_json::json!(4);
        v4_profile["model_role"] = serde_json::json!("target");
        v4_profile["aggregation"] = serde_json::json!({
            "scope": "replay_window_within_role_specific_token_ceiling",
            "observed_eplb_step_min": 10,
            "observed_eplb_step_max": 11,
            "record_count": 2,
            "raw_record_count": 4,
            "discarded_oversized_record_count": 1,
            "discarded_oversized_eplb_steps": [9],
            "discarded_outside_replay_window_record_count": 1,
            "max_tokens_per_step": 32,
            "max_forwards_per_step": 1,
            "replay_start_monotonic_ns": 100,
            "replay_end_monotonic_ns": 200,
            "observed_monotonic_ns_min": 110,
            "observed_monotonic_ns_max": 190
        });
        let mut v4_file = tempfile::NamedTempFile::new().unwrap();
        write!(v4_file, "{v4_profile}").unwrap();
        let v4_path = v4_file.path().to_str().unwrap();
        let v4 = load_expert_popularity(v4_path, 4, 2, 2, 2).unwrap();
        assert_eq!(v4.ppm(), routing.ppm());
        v4_profile["aggregation"]["observed_monotonic_ns_max"] = serde_json::json!(201);
        let mut outside_file = tempfile::NamedTempFile::new().unwrap();
        write!(outside_file, "{v4_profile}").unwrap();
        assert!(load_expert_popularity(outside_file.path().to_str().unwrap(), 4, 2, 2, 2).is_err());

        let mut unknown_field_profile = profile;
        unknown_field_profile["unregulated"] = serde_json::json!(true);
        let mut invalid_file = tempfile::NamedTempFile::new().unwrap();
        write!(invalid_file, "{unknown_field_profile}").unwrap();
        let error = resolve_routing_source(
            RoutingKind::Popularity,
            None,
            4,
            2,
            2,
            2,
            invalid_file.path().to_str(),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("unknown field"));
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
        // The target alone is 474 slots. A speculative iteration bills those
        // plus five draft passes, so its cost log is a different shape and no
        // consumer can read one as the other.
        assert!(built.cost_log_manifest().slots.len() > 474);
        assert_eq!(built.num_attn_shards(), 4);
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
        use crate::arch::contract::{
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
            crate::arch::kv_layout::KvGrowth::PerToken { .. }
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
        use crate::arch::contract::SpeculativeUnifiedModel;
        use crate::arch::kv_layout::KvGrowth;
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
        let part = |layout: &crate::arch::kv_layout::KvCacheLayout, name: &str| {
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
            &crate::arch::qwen3_fp8_ffn_moe_layerwise::Qwen3Fp8FfnMoeParallel {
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
        use crate::arch::glm52_model_cfg::Glm52MtpMode;
        use crate::arch::kv_layout::KvCachePart;
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let layout = crate::arch::glm52_vllm_nvfp4_dsa_moe::kv_cache_layout(4, Glm52MtpMode::Off)
            .with_part(KvCachePart::per_token(
                "dflash2_draft",
                narrow_bytes,
                crate::arch::kv_layout::KvPrecision::FP8_E4M3,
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

    /// An arch block on `gpu` with `params`, its model config a `model/config/`
    /// file named by stem.
    fn arch_block(gpu: &str, tag: &str, model: &str, params: serde_json::Value) -> ArchBlock {
        let mut arch = params.as_object().cloned().unwrap_or_default();
        arch.insert("type".into(), tag.into());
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

pub(crate) fn kimi_k31_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        (
            crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::KimiK31ModelCfg,
            crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::KimiDsparkCfg,
        ),
        crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::KimiK31Parallel,
        ExpertDemand,
    >,
> {
    use crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark as kimi;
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

pub(crate) fn ergo_dspark_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        (
            crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoModelCfg,
            crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoDsparkCfg,
        ),
        crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoParallel,
        ExpertDemand,
    >,
> {
    use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark as ergo;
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
    let draft = ergo::ErgoDsparkCfg::from_json(Path::new(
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

pub(crate) fn ergo_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoModelCfg,
        crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoParallel,
        ExpertDemand,
    >,
> {
    use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark as ergo;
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

pub(crate) fn ergo_pp_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoModelCfg,
        crate::arch::ergo_vllm_mxfp4_pp::ErgoPpParallel,
        ExpertDemand,
    >,
> {
    use crate::arch::ergo_vllm_mxfp4_pp as ergo_pp;
    use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoModelCfg;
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

pub(crate) fn minimax_m4_inputs(
    sel: &IterArchSel,
    gpu: &str,
) -> Result<
    ArchInputs<
        (
            crate::arch::minimax_m4_ep_moe_dspark::MinimaxM4ModelCfg,
            crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoDsparkCfg,
        ),
        crate::arch::minimax_m4_ep_moe_dspark::MinimaxM4Parallel,
        ExpertDemand,
    >,
> {
    use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoDsparkCfg;
    use crate::arch::minimax_m4_ep_moe_dspark as m4;
    use crate::worklet::minimax_m4_attn_tp::IndexerSplit;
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
    let draft = ErgoDsparkCfg::from_json(Path::new(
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

/// `minimax_m4_pp`: `pp_size` stages of the DP-attention target graph.
pub fn minimax_m4_pp(
    sel: &IterArchSel,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<crate::arch::minimax_m4_ep_moe_dspark::pp::Pipeline> {
    use crate::arch::minimax_m4_ep_moe_dspark::{pp::Pipeline, MinimaxM4ModelCfg};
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
