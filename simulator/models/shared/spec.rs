//! What an arch selector says about the model itself: the checkpoint and its layers, and where its expert demand comes from.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use schema_derive::ParamStruct;
use serde::Deserialize;

/// Model identity + layer controls. Flattened into every arch tag (§4), so it
/// carries no `deny_unknown_fields` (the flattened struct must let the arch's
/// own sharding fields through). All are cache-key: model identity and dtype
/// change which kernels are needed, and a kernel over several layers (a compiled
/// graph, a recurrent-state copy) has their number in its row.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct ModelSpec {
    /// Path to the model config JSON (or a known model name).
    #[param(cache_key)]
    pub model_config: String,
    /// Build only the first `num_layers` layers; nothing scales the times back up. Omit for the
    /// whole checkpoint. An arch whose layers differ refuses it.
    #[serde(default)]
    #[param(cache_key)]
    pub num_layers: Option<u32>,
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

    /// For an arch whose layers differ by position, so none can be cut.
    pub fn require_full_depth(&self) -> Result<()> {
        ensure!(self.num_layers.is_none(), "this arch rejects num_layers: its layer schedule is the checkpoint's");
        Ok(())
    }

    /// Refuse a checkpoint whose weights are not in the format this arch's kernels read, and an `fp8` flag that says otherwise.
    pub fn require_weights(&self, format: CheckpointFormat) -> Result<()> {
        let declared = CheckpointFormat::of_checkpoint(Path::new(&self.model_config))?;
        ensure!(
            declared == format,
            "{} declares {declared:?} weights, but this arch prices {format:?} weights",
            self.model_config
        );
        self.require_fp8_flag(format == CheckpointFormat::Fp8)
    }

    pub fn require_fp8_flag(&self, fp8: bool) -> Result<()> {
        ensure!(self.fp8 == fp8, "this arch needs fp8: {fp8}");
        Ok(())
    }
}

/// Refuse the options that `set` marks as given but that nothing reads in this combination; `why` says what they need.
pub fn refuse_unread(why: &str, set: &[(&str, bool)]) -> Result<()> {
    let given: Vec<&str> = set.iter().filter(|(_, given)| *given).map(|(name, _)| *name).collect();
    ensure!(given.is_empty(), "{} would do nothing: {why}", given.join(", "));
    Ok(())
}

/// A checkpoint's weight quantization, as its `quantization_config` declares it. Which modules it covers and its block sizes are the
/// model config's to check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointFormat {
    /// No `quantization_config`.
    Unquantized,
    /// `quant_method: fp8`.
    Fp8,
    /// `quant_method: mxfp4`.
    Mxfp4,
    /// `quant_method: mxfp8`, with the routed experts in `moe_quant_algo: NVFP4`.
    Mxfp8Nvfp4Experts,
    /// ModelOpt with one format for every quantized module, `quant_algo: NVFP4`.
    Nvfp4,
    /// ModelOpt with a format per module, `quant_algo: MIXED_PRECISION`.
    ModelOptMixed,
}

impl CheckpointFormat {
    pub fn of_checkpoint(path: &Path) -> Result<Self> {
        let config = read_config(path)?;
        let Some(quantization) = config.get("quantization_config") else {
            return Ok(Self::Unquantized);
        };
        let field = |name: &str| quantization.get(name).and_then(serde_json::Value::as_str);
        Ok(match (field("quant_method"), field("quant_algo")) {
            (Some("fp8"), _) => Self::Fp8,
            (Some("mxfp4"), _) => Self::Mxfp4,
            (Some("mxfp8"), _) if field("moe_quant_algo") == Some("NVFP4") => Self::Mxfp8Nvfp4Experts,
            (Some("modelopt"), Some("NVFP4")) => Self::Nvfp4,
            (Some("modelopt" | "modelopt_mixed"), Some("MIXED_PRECISION")) => Self::ModelOptMixed,
            (method, algo) => bail!("{}: no arch prices quant_method {method:?} with quant_algo {algo:?}", path.display()),
        })
    }
}

fn read_config(path: &Path) -> Result<serde_json::Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading model config {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing model config {}", path.display()))
}

/// A checkpoint's `max_position_embeddings`: the longest request vLLM serves
/// when no `--max-model-len` is given. A multimodal checkpoint (Qwen3.6) keeps
/// it under `text_config`, which is the config vLLM reads it from.
///
/// vLLM also rescales the value for some RoPE scalings; for every checked-in
/// config the result is this field (Llama 3's `llama3` scaling is exempt, and
/// DeepSeek V4's YaRN `original_max_position_embeddings × factor` equals it).
pub fn max_position_embeddings(path: &Path) -> Result<u32> {
    let raw = read_config(path)?;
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

    /// The verify width less one, for an arch that drafts; it runs on the `speculative` worker.
    fn draft_tokens(&self) -> Option<u32> {
        None
    }

    /// Whether its engine runs a step with only prefills or only decodes, so the worker must not mix them.
    fn separates_prefill_and_decode(&self) -> bool {
        false
    }

    /// Whether it is split into pipeline stages, each with a worker of its own.
    fn is_pipeline(&self) -> bool {
        false
    }

    /// Whether its engine runs one whole prompt per iteration, and never together with decodes.
    fn runs_prompts_alone(&self) -> bool {
        false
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

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(config: &str, fp8: bool) -> ModelSpec {
        let model_config = format!("{}/../../../model/config/{config}.json", env!("CARGO_MANIFEST_DIR"));
        ModelSpec { model_config, num_layers: None, fp8 }
    }

    #[test]
    fn an_arch_takes_only_a_checkpoint_in_its_own_weight_format() {
        use CheckpointFormat::*;
        let formats = [
            ("llama3_8b", Unquantized),
            ("glm52_fp8", Fp8),
            ("ergo_mxfp4", Mxfp4),
            ("glm54_nvfp4", Mxfp8Nvfp4Experts),
            ("glm52_nvfp4", Nvfp4),
            ("kimi_k31_pro_nvfp4", ModelOptMixed),
        ];
        for (config, declared) in formats {
            for (_, format) in formats {
                let spec = spec(config, format == Fp8);
                assert_eq!(spec.require_weights(format).is_ok(), format == declared, "{config} as {format:?}");
            }
        }
        assert!(spec("glm52_fp8", false).require_weights(Fp8).unwrap_err().to_string().contains("needs fp8: true"));
        assert!(spec("glm52_nvfp4", true).require_weights(Nvfp4).unwrap_err().to_string().contains("needs fp8: false"));
    }
}
