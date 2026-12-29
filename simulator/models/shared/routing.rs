//! Expert demand from a selector's routing parameters: a synthetic distribution, a popularity profile or a token corpus.

use crate::spec::RoutingKind;
use kernel::routing::RoutingDistribution;
use kernel::ExpertDemand;
use anyhow::{bail, Context, Result};
use serde::Deserialize;

/// Resolve the synthetic MoE routing distribution the L2 MoE op samples against from the
/// selector's [`RoutingKind`]: `uniform` spreads load evenly over `num_experts`;
/// `random` draws a deterministic skew from `seed`. Profile-backed
/// Qwen builds use [`resolve_routing_source`] below.
pub fn resolve_routing(
    kind: RoutingKind,
    seed: Option<u64>,
    num_experts: u32,
) -> Result<RoutingDistribution> {
    check_seed(kind, seed)?;
    Ok(match kind {
        RoutingKind::Uniform => RoutingDistribution::uniform(num_experts),
        RoutingKind::Random => RoutingDistribution::random(num_experts, seed.context("routing=random requires routing_seed")?),
        RoutingKind::Popularity => anyhow::bail!(
            "routing=popularity requires expert_popularity_file on an arch that supports it"
        ),
        RoutingKind::Corpus => {
            anyhow::bail!("routing=corpus requires token_corpus_file on an arch that supports it")
        }
    })
}

/// Only `routing=random` draws from a seed.
fn check_seed(kind: RoutingKind, seed: Option<u64>) -> Result<()> {
    anyhow::ensure!(kind == RoutingKind::Random || seed.is_none(), "routing_seed cannot be combined with routing={kind:?}; omit it or use routing=random");
    Ok(())
}

/// Legacy schema-v1 subset. Keep this permissive reader only so existing
/// alignment artifacts remain usable; every newly generated profile is v2.
#[derive(Debug, Deserialize)]
pub struct ExpertPopularityProfileV1 {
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
pub struct ExpertPopularityProfile {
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
pub struct ExpertPopularityAggregationV2 {
    scope: String,
    observed_eplb_step_min: u64,
    observed_eplb_step_max: u64,
    record_count: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpertPopularityAggregationV3 {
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
pub enum ExpertPopularityAggregation {
    V2(ExpertPopularityAggregationV2),
    V3(ExpertPopularityAggregationV3),
    V4(ExpertPopularityAggregationV4),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpertPopularityAggregationV4 {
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
pub struct ExpertPopularityPartitioning {
    kind: String,
    layout: String,
}

#[derive(Debug, Deserialize)]
pub struct ExpertPopularityVersion {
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
pub fn canonicalize_layerwise_expert_counts(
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

pub fn load_expert_popularity(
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

pub fn validate_expert_popularity(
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

pub fn ensure_normalized_probabilities(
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
pub struct ExpertDemandSource<'a> {
    pub kind: RoutingKind,
    pub seed: Option<u64>,
    pub num_experts: u32,
    pub experts_per_token: u32,
    pub ep_size: u16,
    pub expert_popularity_file: Option<&'a str>,
    pub token_corpus_file: Option<&'a str>,
    /// The body's routed layers — the axis an expert-popularity profile is
    /// validated against, and the boundary past which one has no evidence.
    pub num_routed_layers: u32,
}

impl ExpertDemandSource<'_> {
    /// `layers` is the callable's slice of the model's routed layer axis and
    /// `group_size` the verify width its batch presents.
    pub fn demand(
        &self,
        layers: std::ops::Range<usize>,
        group_size: u32,
    ) -> Result<ExpertDemand> {
        check_seed(self.kind, self.seed)?;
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
    check_seed(kind, seed)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use kernel::token_corpus::{checksum, TokenCorpusConfig};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "token-corpus-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// A corpus whose token `t` selects experts `t, t+1, ... t+top_k-1` mod
    /// `num_experts`, offset per layer. Consecutive tokens therefore overlap
    /// heavily and distant ones do not, which is the property a contiguous-group
    /// sampler exists to exploit.
    fn synthetic(
        dir: &std::path::Path,
        num_experts: usize,
        top_k: usize,
        num_layers: usize,
        num_tokens: usize,
    ) -> TokenCorpusConfig {
        let mut ids: Vec<u16> = Vec::with_capacity(num_tokens * num_layers * top_k);
        for token in 0..num_tokens {
            for layer in 0..num_layers {
                for slot in 0..top_k {
                    ids.push(((token + layer * 17 + slot) % num_experts) as u16);
                }
            }
        }
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        std::fs::write(dir.join("routes.u16"), &bytes).expect("corpus payload");
        let manifest = serde_json::json!({
            "schema_version": 1,
            "data_file": "routes.u16",
            "num_tokens": num_tokens,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "top_k": top_k,
            "checksum_fnv1a64": checksum(&bytes),
        });
        let path = dir.join("manifest.json");
        std::fs::write(&path, manifest.to_string()).expect("corpus manifest");
        TokenCorpusConfig::from_manifest(path.to_str().unwrap(), 8, 0, 0..num_layers)
            .expect("manifest loads")
    }

    /// Two callables, one artifact. This is the whole reason the corpus is
    /// layer-indexed: a marginal has to be handed a second file to say that the
    /// MTP layer routes differently, and here it is a slice of the same bytes.
    #[test]
    fn a_corpus_serves_the_body_and_the_mtp_layer_from_one_artifact() {
        let dir = temp_dir("arch-corpus");
        let corpus = synthetic(&dir, 64, 4, 8, 512);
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
        let dir = temp_dir("arch-corpus-mismatch");
        let corpus = synthetic(&dir, 64, 4, 8, 512);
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
        for (kind, seed) in [(RoutingKind::Uniform, None), (RoutingKind::Random, Some(1))] {
            assert!(resolve_routing_source(kind, seed, 4, 2, 2, 2, None).is_ok());
            // The seed is required exactly where it is read.
            let error = resolve_routing_source(kind, seed.xor(Some(1)), 4, 2, 2, 2, None).unwrap_err();
            assert!(error.to_string().contains("routing_seed"), "{error}");
            let error =
                resolve_routing_source(kind, seed, 4, 2, 2, 2, Some("unused.json")).unwrap_err();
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
}
