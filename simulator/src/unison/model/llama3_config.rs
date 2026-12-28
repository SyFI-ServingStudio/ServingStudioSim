//! Numeric model dims (`ModelCfg`) consumed by model_arch `build_configs`
//! (L4 design.md §1.1). The parallel/sharding degrees are NOT here: each arch
//! owns its own numeric parallel struct (`DenseParallel`, `DenseTpParallel`, …)
//! co-located with the arch, per the L4 design (the retired shared
//! `ParallelCfg` union).
//!
//! These are the *resolved numeric* dims, distinct from the CLI parameter layer
//! (`schema::ModelCommon`, where `model_config` is a JSON path). `from_json` loads
//! a HuggingFace `config.json` and is the only runtime source of dims; the
//! `llama3_8b()` preset is a `#[cfg(test)]` fixture, not API.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::contract::weight_layout::{
    gqa_attention, AttentionDesc, LayerWeights, ModelWeights, WeightComponent, WeightFormat,
    WeightLayout, WeightPlacement, WeightRole, WeightTensor,
};
use crate::timing::bridge::DType;
use crate::timing::Dim;

/// Raw transformer dims (per-model identity, parallelism-agnostic). The shape
/// dims are [`Dim`]s carrying their HF-config provenance (`hidden` → the leaf
/// `Dim::param("hidden", …)`), so every per-op fixed dim derived from them
/// records the formula. `num_layers` is a fold count, not a shape, so it stays a
/// plain `u32`.
#[derive(Clone, Debug)]
pub struct ModelCfg {
    pub hidden: Dim,
    pub intermediate: Dim,
    pub num_qo_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    pub vocab: Dim,
    pub num_layers: u32,
    pub dtype: DType,
    pub kv_dtype: DType,
    /// Whether the LM head reuses the embedding table.
    pub tie_word_embeddings: bool,
}

impl ModelCfg {
    /// Load from a HuggingFace `config.json`. `head_dim` falls back to
    /// `hidden_size / num_attention_heads` when absent; `kv_dtype` mirrors
    /// `torch_dtype`.
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading model config {}", path.display()))?;
        let raw: JsonModelConfig = serde_json::from_str(&text)
            .with_context(|| format!("parsing model config {}", path.display()))?;
        let dtype = parse_dtype(&raw.torch_dtype)?;
        let head_dim = raw
            .head_dim
            .unwrap_or(raw.hidden_size / raw.num_attention_heads);
        Ok(Self {
            hidden: Dim::param("hidden", raw.hidden_size),
            intermediate: Dim::param("intermediate", raw.intermediate_size),
            num_qo_heads: Dim::param("num_qo_heads", raw.num_attention_heads),
            num_kv_heads: Dim::param("num_kv_heads", raw.num_key_value_heads),
            head_dim: Dim::param("head_dim", head_dim),
            vocab: Dim::param("vocab", raw.vocab_size),
            num_layers: raw.num_hidden_layers,
            dtype,
            kv_dtype: dtype,
            tie_word_embeddings: raw.tie_word_embeddings,
        })
    }
}

/// HuggingFace `config.json` shape (only the fields model_arch needs).
/// How a dense Llama-style arch places its weights on one replica: attention
/// cut over `attn_tp` ranks and kept by `attn_dp` DP groups, the MLP cut over
/// `attn_tp × attn_dp` ranks; norms, embedding and LM head kept whole on every
/// rank (the Llama arches price the full LM head on each rank).
#[derive(Clone, Copy, Debug)]
pub struct DenseWeightPlacement {
    pub attn_tp: u32,
    pub attn_dp: u32,
}

impl ModelCfg {
    /// The dense GQA decoder's weights in its master dtype.
    pub fn weight_layout(&self, placement: DenseWeightPlacement) -> WeightLayout {
        let f = WeightFormat::of_master(self.dtype);
        let h = u64::from(self.hidden.get());
        let (q, kv, d) = (
            u64::from(self.num_qo_heads.get()),
            u64::from(self.num_kv_heads.get()),
            u64::from(self.head_dim.get()),
        );
        let inter = u64::from(self.intermediate.get());
        let gpus = placement.attn_tp * placement.attn_dp;
        let everywhere = WeightPlacement::replicated(gpus);
        let attention = AttentionDesc {
            kind: "gqa",
            q_heads: q as u32,
            kv_heads: kv as u32,
            qk_head_dim: d as u32,
            v_head_dim: d as u32,
            kv_dtype: self.kv_dtype.as_str().to_string(),
            ..Default::default()
        };
        let layers = (0..self.num_layers)
            .map(|index| LayerWeights {
                index,
                kind: "gqa+dense_mlp".to_string(),
                attention: attention.clone(),
                components: [
                    gqa_attention(h, q, kv, d, f, placement.attn_tp, placement.attn_dp),
                    vec![
                        WeightComponent::new(
                            WeightRole::DenseMlp,
                            vec![
                                WeightTensor::matrix("gate_up_proj", 2 * inter, h, f),
                                WeightTensor::matrix("down_proj", h, inter, f),
                            ],
                        )
                        .placed(WeightPlacement::sharded(gpus)),
                        WeightComponent::new(
                            WeightRole::Norms,
                            vec![
                                WeightTensor::vector("input_layernorm", h, f),
                                WeightTensor::vector("post_attention_layernorm", h, f),
                            ],
                        )
                        .placed(everywhere),
                    ],
                ]
                .concat(),
            })
            .collect();
        let vocab = u64::from(self.vocab.get());
        let mut outside = vec![
            WeightComponent::new(
                WeightRole::Embedding,
                vec![WeightTensor::matrix("embed_tokens", vocab, h, f)],
            )
            .lookup()
            .placed(everywhere),
            WeightComponent::new(WeightRole::Norms, vec![WeightTensor::vector("norm", h, f)])
                .placed(everywhere),
        ];
        if !self.tie_word_embeddings {
            outside.push(
                WeightComponent::new(
                    WeightRole::LmHead,
                    vec![WeightTensor::matrix("lm_head", vocab, h, f)],
                )
                .placed(everywhere),
            );
        }
        WeightLayout::new(gpus, ModelWeights::target(layers, outside))
    }
}

#[derive(Deserialize)]
struct JsonModelConfig {
    hidden_size: u32,
    intermediate_size: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    #[serde(default)]
    head_dim: Option<u32>,
    vocab_size: u32,
    num_hidden_layers: u32,
    torch_dtype: String,
    #[serde(default)]
    tie_word_embeddings: bool,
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

fn parse_dtype(s: &str) -> Result<DType> {
    Ok(match s {
        "float16" | "fp16" => DType::Fp16,
        "bfloat16" | "bf16" => DType::Bf16,
        "float32" | "fp32" => DType::Fp32,
        "float8_e4m3fn" | "fp8_e4m3" => DType::Fp8E4m3,
        "float8_e5m2" | "fp8_e5m2" => DType::Fp8E5m2,
        "mxfp8_e4m3" => DType::Mxfp8E4m3,
        "int8" => DType::Int8,
        "int4" => DType::Int4,
        other => bail!("unsupported torch_dtype {other:?}"),
    })
}

/// Test-only fixtures, kept out of the production `impl` block. Runtime dims
/// always come from [`ModelCfg::from_json`].
#[cfg(test)]
impl ModelCfg {
    /// Llama3-8B dense preset (bf16).
    pub fn llama3_8b() -> Self {
        Self {
            hidden: Dim::param("hidden", 4096),
            intermediate: Dim::param("intermediate", 14336),
            num_qo_heads: Dim::param("num_qo_heads", 32),
            num_kv_heads: Dim::param("num_kv_heads", 8),
            head_dim: Dim::param("head_dim", 128),
            vocab: Dim::param("vocab", 128256),
            num_layers: 32,
            dtype: DType::Bf16,
            kv_dtype: DType::Bf16,
            tie_word_embeddings: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::unison::model::llama3_config::*;

    #[test]
    fn from_json_llama3_shape_with_head_dim_fallback() {
        // Llama3-8B config.json shape, no explicit head_dim.
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "num_hidden_layers": 32,
            "torch_dtype": "bfloat16"
        }"#;
        let dir = std::env::temp_dir();
        let path = dir.join(format!("vibesim_cfg_{}.json", std::process::id()));
        std::fs::write(&path, json).unwrap();
        let cfg = ModelCfg::from_json(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(cfg.hidden, 4096);
        assert_eq!(cfg.intermediate, 14336);
        assert_eq!(cfg.num_qo_heads, 32);
        assert_eq!(cfg.num_kv_heads, 8);
        assert_eq!(cfg.head_dim, 128); // 4096 / 32 fallback
        assert_eq!(cfg.vocab, 128256);
        assert_eq!(cfg.num_layers, 32);
        assert_eq!(cfg.dtype, DType::Bf16);
        assert_eq!(cfg.kv_dtype, DType::Bf16);
    }

    /// The payoff: a per-op fixed dim derived from `ModelCfg` carries its
    /// derivation formula, not just the folded value. The QKV-projection `n`
    /// (as computed in `pre_attn_local::resolve`) renders through `Dim`'s
    /// `Debug` — the same path `KernelConfig::describe_config` (`{:?}`) takes —
    /// as `formula=value` with the originating HF-config param names. This is
    /// what surfaces in `cost_tree.describe()` / the `CostManifest` slot config.
    #[test]
    fn derived_dim_carries_model_config_provenance() {
        let m = ModelCfg::llama3_8b();
        // Fused QKV output width: (num_qo_heads + 2·num_kv_heads)·head_dim.
        let qkv_n = (m.num_qo_heads.clone() + 2 * m.num_kv_heads.clone()) * m.head_dim.clone();

        assert_eq!(qkv_n, 6144); // folds to the same value (cache key unchanged)
        assert_eq!(
            format!("{qkv_n:?}"),
            "(num_qo_heads+2*num_kv_heads)*head_dim=6144"
        );
        // Provenance = exactly the model dims that feed this op.
        let params: Vec<&str> = qkv_n.params().into_iter().collect();
        assert_eq!(params, ["head_dim", "num_kv_heads", "num_qo_heads"]);
    }

    #[test]
    fn parse_dtype_maps_hf_names() {
        assert_eq!(parse_dtype("bfloat16").unwrap(), DType::Bf16);
        assert_eq!(parse_dtype("float16").unwrap(), DType::Fp16);
        assert_eq!(parse_dtype("float8_e4m3fn").unwrap(), DType::Fp8E4m3);
        assert!(parse_dtype("nonsense").is_err());
    }
}

/// This arch's numeric parallel input: dense local has no sharding, so the only
/// dim it forwards is the `gpu_name` every kernel lookup keys on (L4 §3.8). Each
/// arch owns the numeric parallel struct it needs,
/// replacing the retired shared `ParallelCfg` union.
#[derive(Clone, Debug)]
pub struct DenseParallel {
    pub gpu_name: String,
}

/// This arch's numeric parallel input: the Megatron `tp_size` it shards on plus
/// the `gpu_name` every kernel lookup keys on (L4 §3.8). Each arch owns the
/// numeric parallel struct it needs, replacing the retired
/// shared `ParallelCfg` union.
#[derive(Clone, Debug)]
pub struct DenseTpParallel {
    pub tp_size: u16,
    pub gpu_name: String,
}

/// This arch's numeric parallel input: the attention TP degree (`attn_tp_size`,
/// heads sharded) and the FFN TP degree (`ffn_tp_size`, hidden/intermediate
/// sharded), plus the `gpu_name` every kernel lookup keys on (L4 §3.8). The DP
/// degree is derived (`ffn_tp_size / attn_tp_size`). Each arch owns the numeric
/// parallel struct it needs.
#[derive(Clone, Debug)]
pub struct DpAttnTpFfnParallel {
    pub attn_tp_size: u16,
    pub ffn_tp_size: u16,
    pub gpu_name: String,
}
