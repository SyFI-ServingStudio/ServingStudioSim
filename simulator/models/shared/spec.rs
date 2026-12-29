//! What an arch selector says about the model itself: the checkpoint and its layers, and where its expert demand comes from.

use std::path::Path;

use anyhow::{Context, Result};
use schema_derive::ParamStruct;
use serde::Deserialize;

/// Model identity + layer controls. Flattened into every arch tag (§4), so it
/// carries no `deny_unknown_fields` (the flattened struct must let the arch's
/// own sharding fields through). `model_config` / `fp8` are cache-key (model
/// identity / dtype change which kernels are needed); `num_layers` /
/// `sim_num_layers` change layer COUNT, not per-layer shape, so they are not.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct ModelSpec {
    /// Path to the model config JSON (or a known model name).
    #[param(cache_key)]
    pub model_config: String,
    /// Number of transformer layers (omit to use the model config's value).
    #[serde(default)]
    pub num_layers: Option<u32>,
    /// Simulate only this many layers with scaled timing (omit = all layers).
    #[serde(default)]
    pub sim_num_layers: Option<u32>,
    /// Use FP8 precision (DeepGEMM / fp8 prefill, halved transfers).
    #[param(cache_key)]
    pub fp8: bool,
}

impl ModelSpec {
    /// The checkpoint's `max_position_embeddings`, the longest request an arch
    /// without its own `max_model_len` serves (see
    /// [`max_position_embeddings`]).
    pub fn max_position_embeddings(&self) -> anyhow::Result<u32> {
        max_position_embeddings(Path::new(&self.model_config))
    }
}

/// A checkpoint's `max_position_embeddings`: the longest request vLLM serves
/// when no `--max-model-len` is given. A multimodal checkpoint (Qwen3.6) keeps
/// it under `text_config`, which is the config vLLM reads it from.
///
/// vLLM also rescales the value for some RoPE scalings; for every checked-in
/// config the result is this field (Llama 3's `llama3` scaling is exempt, and
/// DeepSeek V4's YaRN `original_max_position_embeddings × factor` equals it).
pub fn max_position_embeddings(path: &Path) -> Result<u32> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading model config {}", path.display()))?;
    let raw: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing model config {}", path.display()))?;
    let config = raw.get("text_config").unwrap_or(&raw);
    let value = config.get("max_position_embeddings").with_context(|| {
        format!(
            "model config {} has no max_position_embeddings, which this arch takes as its \
             longest request; add the checkpoint's value to the config",
            path.display()
        )
    })?;
    value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .with_context(|| {
            format!(
                "model config {}: max_position_embeddings {value} is not a token count",
                path.display()
            )
        })
}

/// What every `arch` type tells the deployment about itself, whatever model it is.
pub trait ArchParams {
    fn model(&self) -> &ModelSpec;

    /// The longest request it serves, in tokens (prompt, output and any tokens a verify reads ahead).
    fn max_model_len(&self) -> Result<u32>;

    /// The most tokens of a step the arch's buffers and kernels are sized for, when it is one of its parameters; the worker's budget
    /// must be the same.
    fn max_batch_tokens(&self) -> Option<u32> {
        None
    }

    /// The verify width less one, for an arch that drafts; it runs on the `speculative` worker.
    fn draft_tokens(&self) -> Option<u32> {
        None
    }
}

/// The error context of building an arch's model.
pub const BUILD_CONTEXT: &str = "building the Unison model (often a missing profile.db row)";

/// The `routing` choices of an arch (mirror of [`RoutingKind`]).
pub const ROUTING_KINDS: [&str; 4] = ["uniform", "random", "popularity", "corpus"];

/// The kinds of an arch that cannot read a token corpus.
pub const MARGINAL_ROUTING_KINDS: [&str; 3] = ["uniform", "random", "popularity"];

/// Where a MoE arch's expert demand comes from: synthetic uniform/random
/// demand, or a measured one. It moves the price, so every MoE arch asks for
/// it and none has a default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingKind {
    /// Even load across all experts.
    Uniform,
    /// Deterministic pseudo-random skew seeded by `routing_seed`.
    Random,
    /// Measured per-expert marginal; requires `expert_popularity_file`.
    Popularity,
    /// Recorded per-token expert routes; requires `token_corpus_file`. Unlike a
    /// marginal it keeps whole tokens, so a batch's verify blocks can be
    /// sampled as the contiguous runs they are.
    Corpus,
}
