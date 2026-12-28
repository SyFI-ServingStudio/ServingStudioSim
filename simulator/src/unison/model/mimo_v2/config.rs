//! The MiMo-V2 text model (`MiMoV2ForCausalLM`, model_type `mimo_v2`) as its
//! checkpoint describes it (`XiaomiMiMo/MiMo-V2.6-Flash-RL`, config.json kept
//! verbatim as `model/config/mimo_v2_6_flash_rl.json`).
//!
//! Read the way vLLM's `vllm/model_executor/models/mimo_v2.py` reads it:
//!
//! - `hybrid_layer_pattern[layer] == 1` is a sliding-window layer (`swa_*`
//!   heads and dims, `sliding_window_size`, sink logits when
//!   `add_swa_attention_sink_bias`); 0 is a global layer (`num_attention_heads`
//!   etc., sinks when `add_full_attention_sink_bias`).
//! - `moe_layer_freq[layer]` truthy is a routed-MoE layer
//!   (`moe_intermediate_size`), else a dense SwiGLU MLP (`intermediate_size`).
//! - RoPE rotates the first `int(head_dim * partial_rotary_factor)` channels
//!   (`get_rope`), and V is scaled by `attention_value_scale`.
//! - `quantization_config` (`quant_method: fp8`): 128x128 block FP8 linears,
//!   routed experts stored MXFP4 (`store_dtype`, `mxfp4_block_size`), and the
//!   `ignored_layers` (every `o_proj`) left BF16. The router (`GateLinear`)
//!   holds `moe_router_dtype` weights and writes FP32 logits.
//!
//! The vision tower, the audio stack and the MTP layers are not modeled.

use std::path::Path;

use crate::contract::kv_layout::{
    gqa_kv_bytes_per_token, gqa_placement, KvCacheLayout, KvCachePart, KvPrecision,
};
use crate::timing::bridge::DType;
use crate::timing::BuildError;
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

/// One attention layer type's shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MimoV2AttnShape {
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub v_head_dim: u32,
    /// Learnable per-head sink logits in the softmax denominator.
    pub sinks: bool,
}

/// The checkpoint's text-model dimensions, read strictly from its config.
#[derive(Clone, Debug, PartialEq)]
pub struct MimoV2ModelCfg {
    pub hidden: u32,
    pub num_layers: u32,
    pub vocab_size: u32,
    pub global_attn: MimoV2AttnShape,
    pub swa_attn: MimoV2AttnShape,
    pub sliding_window_size: u32,
    /// Sliding-window layers; the rest are global.
    pub swa_layer_ids: Vec<u32>,
    /// Channels RoPE rotates per head (the same on both layer types, whose
    /// head dims are equal in every released checkpoint).
    pub rotary_dim: u32,
    /// Whether `v * attention_value_scale` runs (fused with RoPE).
    pub scales_v: bool,
    /// Routed-MoE layers; the rest carry the dense MLP.
    pub moe_layer_ids: Vec<u32>,
    pub dense_intermediate_size: u32,
    pub moe_intermediate_size: u32,
    pub n_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub n_group: u32,
    pub topk_group: u32,
    /// `routed_scaling_factor` as an exact fraction (`null` = 1).
    pub routed_scaling: (u32, u32),
    /// The FP8 linears' block edge (`weight_block_size`), also the activation
    /// quant group.
    pub fp8_block_size: u32,
    /// Elements per MXFP4 expert-weight scale.
    pub mxfp4_block_size: u32,
}

impl MimoV2ModelCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading MiMo-V2 config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing MiMo-V2 config {}", path.display()))?;
        Self::from_value(&root)
    }

    pub fn from_value(cfg: &Value) -> Result<Self> {
        let u = |key: &str| -> Result<u32> {
            let value = cfg
                .get(key)
                .and_then(Value::as_u64)
                .with_context(|| format!("MiMo-V2 config.{key} must be an integer"))?;
            u32::try_from(value).with_context(|| format!("config.{key} exceeds u32"))
        };
        let flag = |key: &str| -> Result<bool> {
            cfg.get(key)
                .and_then(Value::as_bool)
                .with_context(|| format!("MiMo-V2 config.{key} must be a boolean"))
        };
        let text = |key: &str| cfg.get(key).and_then(Value::as_str).unwrap_or("");
        ensure!(
            text("model_type") == "mimo_v2",
            "MiMo-V2 arches require a mimo_v2 config, got model_type {:?}",
            text("model_type")
        );
        ensure!(
            text("scoring_func") == "sigmoid" && text("topk_method") == "noaux_tc",
            "MiMo-V2 arches model sigmoid scoring with noaux_tc (bias-corrected) top-k"
        );
        ensure!(
            !flag("attention_bias")?,
            "MiMo-V2 arches model bias-free QKV"
        );
        let num_layers = u("num_hidden_layers")?;
        let layer_flags = |key: &str| -> Result<Vec<u32>> {
            let entries = cfg
                .get(key)
                .and_then(Value::as_array)
                .with_context(|| format!("MiMo-V2 config.{key} must be an array"))?;
            ensure!(
                entries.len() == num_layers as usize,
                "config.{key} has {} entries for {num_layers} layers",
                entries.len()
            );
            entries
                .iter()
                .enumerate()
                .filter_map(|(layer, entry)| match entry.as_u64() {
                    Some(0) => None,
                    Some(1) => Some(Ok(layer as u32)),
                    _ => Some(Err(anyhow::anyhow!("config.{key} entries must be 0 or 1"))),
                })
                .collect()
        };
        let attn = |prefix: &str, v_key: &str, sink_key: &str| -> Result<MimoV2AttnShape> {
            Ok(MimoV2AttnShape {
                num_attention_heads: u(&format!("{prefix}num_attention_heads"))?,
                num_key_value_heads: u(&format!("{prefix}num_key_value_heads"))?,
                head_dim: u(&format!("{prefix}head_dim"))?,
                v_head_dim: u(v_key)?,
                sinks: flag(sink_key)?,
            })
        };
        let global_attn = attn("", "v_head_dim", "add_full_attention_sink_bias")?;
        let swa_attn = attn("swa_", "swa_v_head_dim", "add_swa_attention_sink_bias")?;
        ensure!(
            global_attn.head_dim == swa_attn.head_dim,
            "MiMo-V2 arches assume one QK head dim for both layer types (one RoPE width)"
        );
        let partial_rotary_factor = cfg
            .get("partial_rotary_factor")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        // vLLM `get_rope`: `int(head_size * partial_rotary_factor)`.
        let rotary_dim = (f64::from(global_attn.head_dim) * partial_rotary_factor) as u32;
        let routed_scaling = match cfg.get("routed_scaling_factor") {
            None | Some(Value::Null) => (1, 1),
            Some(value) => {
                let factor = value
                    .as_f64()
                    .context("routed_scaling_factor must be a number or null")?;
                ensure!(
                    factor > 0.0 && factor.fract() == 0.0,
                    "routed_scaling_factor {factor} must be a positive integer"
                );
                (factor as u32, 1)
            }
        };
        let quant = cfg
            .get("quantization_config")
            .context("MiMo-V2 arches model the FP8 checkpoint's quantization_config")?;
        ensure!(
            quant.get("quant_method").and_then(Value::as_str) == Some("fp8")
                && quant.get("store_dtype").and_then(Value::as_str) == Some("mxfp4"),
            "MiMo-V2 arches model block-FP8 linears with MXFP4-stored experts"
        );
        let block = quant
            .get("weight_block_size")
            .and_then(Value::as_array)
            .context("quantization_config.weight_block_size must be an array")?;
        let fp8_block_size = match block.as_slice() {
            [n, k] if n.as_u64() == k.as_u64() => n
                .as_u64()
                .and_then(|edge| u32::try_from(edge).ok())
                .context("weight_block_size entries must be u32")?,
            _ => bail!("weight_block_size must be a square [n, k] block"),
        };
        let mxfp4_block_size = quant
            .get("mxfp4_block_size")
            .and_then(Value::as_u64)
            .and_then(|size| u32::try_from(size).ok())
            .context("quantization_config.mxfp4_block_size must be an integer")?;
        let ignored: Vec<&str> = quant
            .get("ignored_layers")
            .and_then(Value::as_array)
            .map(|layers| layers.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        ensure!(
            (0..num_layers).all(|layer| ignored
                .contains(&format!("model.layers.{layer}.self_attn.o_proj").as_str())),
            "MiMo-V2 arches model a BF16 o_proj on every layer (quantization_config.ignored_layers)"
        );
        ensure!(
            text("moe_router_dtype") == "bfloat16",
            "MiMo-V2 arches model the BF16 router (moe_router_dtype)"
        );
        Ok(Self {
            hidden: u("hidden_size")?,
            num_layers,
            vocab_size: u("vocab_size")?,
            global_attn,
            swa_attn,
            sliding_window_size: u("sliding_window_size")?,
            swa_layer_ids: layer_flags("hybrid_layer_pattern")?,
            rotary_dim,
            scales_v: cfg
                .get("attention_value_scale")
                .is_some_and(|scale| !scale.is_null()),
            moe_layer_ids: layer_flags("moe_layer_freq")?,
            dense_intermediate_size: u("intermediate_size")?,
            moe_intermediate_size: u("moe_intermediate_size")?,
            n_routed_experts: u("n_routed_experts")?,
            num_experts_per_tok: u("num_experts_per_tok")?,
            n_group: u("n_group")?,
            topk_group: u("topk_group")?,
            routed_scaling,
            fp8_block_size,
            mxfp4_block_size,
        })
    }

    pub fn is_swa(&self, layer: u32) -> bool {
        self.swa_layer_ids.contains(&layer)
    }

    pub fn is_moe(&self, layer: u32) -> bool {
        self.moe_layer_ids.contains(&layer)
    }

    pub fn attn(&self, layer: u32) -> &MimoV2AttnShape {
        if self.is_swa(layer) {
            &self.swa_attn
        } else {
            &self.global_attn
        }
    }

    pub fn num_moe_layers(&self) -> u32 {
        self.moe_layer_ids.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use crate::unison::model::mimo_v2::config::*;

    fn cfg() -> MimoV2ModelCfg {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/mimo_v2_6_flash_rl.json");
        MimoV2ModelCfg::from_json(&path).unwrap()
    }

    #[test]
    fn reads_the_released_checkpoint() {
        let cfg = cfg();
        assert_eq!(
            (cfg.hidden, cfg.num_layers, cfg.vocab_size),
            (4096, 48, 152576)
        );
        let global: Vec<u32> = (0..48).filter(|&layer| !cfg.is_swa(layer)).collect();
        assert_eq!(global, [0, 5, 11, 17, 23, 29, 35, 41, 47]);
        assert_eq!(
            cfg.global_attn,
            MimoV2AttnShape {
                num_attention_heads: 64,
                num_key_value_heads: 4,
                head_dim: 192,
                v_head_dim: 128,
                sinks: false,
            }
        );
        assert_eq!(
            (cfg.swa_attn.num_key_value_heads, cfg.swa_attn.sinks),
            (8, true)
        );
        assert_eq!((cfg.sliding_window_size, cfg.rotary_dim), (128, 64));
        assert!(cfg.scales_v);
        assert_eq!(cfg.num_moe_layers(), 47);
        assert!(!cfg.is_moe(0) && cfg.is_moe(1) && cfg.is_moe(47));
        assert_eq!(
            (
                cfg.n_routed_experts,
                cfg.num_experts_per_tok,
                cfg.moe_intermediate_size
            ),
            (256, 8, 2048)
        );
        assert_eq!(cfg.dense_intermediate_size, 16384);
        assert_eq!(
            (cfg.n_group, cfg.topk_group, cfg.routed_scaling),
            (1, 1, (1, 1))
        );
        assert_eq!((cfg.fp8_block_size, cfg.mxfp4_block_size), (128, 32));
    }

    #[test]
    fn a_quantized_o_proj_is_refused() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/mimo_v2_6_flash_rl.json");
        let mut root: Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        root["quantization_config"]["ignored_layers"] = Value::Array(Vec::new());
        let error = MimoV2ModelCfg::from_value(&root).unwrap_err();
        assert!(error.to_string().contains("o_proj"), "{error}");
    }

    #[test]
    fn kv_cache_layout_reproduces_vllms_logged_concurrency() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        // "Maximum concurrency for 131,072 tokens per request" at TP4 with two
        // async batches of 2048 tokens in flight: the draft capture (110.52
        // GiB per rank) and the fused-all-reduce capture 6264 (110.07 GiB).
        let layout = kv_cache_layout(&cfg(), 4).unwrap();
        for (gib_per_rank, logged) in [(110.52, 118.76), (110.07, 118.28)] {
            let budget = (gib_per_rank * f64::from(1u32 << 30)) as u64 * 4;
            let options = KvAccountingOptions {
                max_in_flight_tokens: Some(2 * 2048),
                ..Default::default()
            };
            let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
            let concurrency = accounting.concurrency_at(131072);
            assert!(
                (concurrency / logged - 1.0).abs() < 0.005,
                "{gib_per_rank} GiB: {concurrency} vs {logged}"
            );
        }
    }

    #[test]
    fn kv_layout_pads_the_window_layers_to_whole_groups() {
        // 9 global layers x 4 KV heads and 39 window layers x 8 KV heads, each
        // head 192 + 128 bf16 channels; the window layers fill five groups of
        // nine.
        let layout = kv_cache_layout(&cfg(), 4).unwrap();
        let [global, swa] = layout.parts.as_slice() else {
            panic!("two parts expected");
        };
        assert_eq!(global.bytes_per_entry, 9 * 4 * 320 * 2);
        assert_eq!(global.overhead.padded_bytes_per_entry, None);
        assert_eq!(swa.bytes_per_entry, 39 * 8 * 320 * 2);
        assert_eq!(swa.overhead.padded_bytes_per_entry, Some(45 * 8 * 320 * 2));
        assert_eq!(kv_page_sizes(&cfg(), 4).unwrap(), (32, 16));
        assert_eq!(kv_group_size(&[12, 13]), 13);
    }
}

pub(crate) const ARCH_KIND: &str = "mimo_v2_vllm_fp8_swa_moe";

pub(crate) const ACTIVATION_DTYPE: DType = DType::Bf16;

/// vLLM `--block-size` (the capture's, and vLLM's default). The layer type
/// with the smaller page scales its block up to the largest page
/// (`unify_kv_cache_spec_page_size`), see [`kv_page_sizes`].
pub(crate) const KV_BLOCK_SIZE: u32 = 16;

/// Deployment layout: one tensor-parallel rank group, experts EP over it.
#[derive(Clone, Debug)]
pub struct MimoV2VllmParallel {
    pub tp_size: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM `--cudagraph-capture-sizes`; empty runs eager (no padding).
    pub cudagraph_capture_sizes: Vec<u32>,
}

/// KV heads one rank stores: its share, or one whole head when TP exceeds
/// the head count (`max(1, num_kv_heads // tp)` in `MiMoV2Attention`).
pub(crate) fn kv_heads_per_rank(
    shape: &MimoV2AttnShape,
    tp: u32,
) -> std::result::Result<u32, BuildError> {
    let heads = shape.num_key_value_heads;
    if heads.is_multiple_of(tp) || tp.is_multiple_of(heads) {
        Ok((heads / tp).max(1))
    } else {
        Err(fit_failed(format!(
            "{heads} KV heads neither divide by nor divide TP {tp}"
        )))
    }
}

/// One rank's KV page bytes of one layer at `block` tokens.
pub(crate) fn page_bytes(shape: &MimoV2AttnShape, kv_heads: u32, block: u32) -> u32 {
    block * kv_heads * (shape.head_dim + shape.v_head_dim) * ACTIVATION_DTYPE.size_bytes()
}

/// Tokens per KV page of the global and sliding-window layers. vLLM gives
/// every layer `KV_BLOCK_SIZE` tokens, then scales the block of the type with
/// the smaller page until both pages are the same size
/// (`unify_kv_cache_spec_page_size`): at TP4 a global layer's one KV head
/// takes 32-token pages to match a window layer's two heads at 16.
pub(crate) fn kv_page_sizes(
    model: &MimoV2ModelCfg,
    tp: u32,
) -> std::result::Result<(u32, u32), BuildError> {
    let global = page_bytes(
        &model.global_attn,
        kv_heads_per_rank(&model.global_attn, tp)?,
        KV_BLOCK_SIZE,
    );
    let swa = page_bytes(
        &model.swa_attn,
        kv_heads_per_rank(&model.swa_attn, tp)?,
        KV_BLOCK_SIZE,
    );
    let largest = global.max(swa);
    let scaled = |page: u32| {
        if largest.is_multiple_of(page) {
            Ok(KV_BLOCK_SIZE * (largest / page))
        } else {
            Err(fit_failed(format!(
                "a {page}-byte KV page does not divide the {largest}-byte one (vLLM then pads \
                 the page, which is not modeled)"
            )))
        }
    };
    Ok((scaled(global)?, scaled(swa)?))
}

/// vLLM's KV cache group size for layer types of these layer counts
/// (`_get_kv_cache_groups_uniform_page_size`): the smallest count, or the
/// largest when it is under 1.5x the smallest. Each type then fills
/// `ceil(layers / group_size)` groups, its last one padded with empty layers
/// that still take pages.
pub(crate) fn kv_group_size(layer_counts: &[u64]) -> u64 {
    let smallest = layer_counts.iter().copied().min().unwrap_or(1).max(1);
    let largest = layer_counts.iter().copied().max().unwrap_or(1);
    if (largest as f64) < smallest as f64 * 1.5 {
        largest
    } else {
        smallest
    }
}

/// One request's cache over the TP group: K and V of the global layers for
/// every token, and K and V of the sliding-window layers for the last
/// `sliding_window_size` tokens.
///
/// vLLM's hybrid allocator groups the layers of each type into equal-size KV
/// cache groups that share one block pool ([`kv_group_size`]); the padding
/// layers of a type's last group are allocated like real ones, so they are the
/// part's padded bytes. At TP4 the 9 global layers form one group and the 39
/// window layers five (45 layer slots).
pub(crate) fn kv_cache_layout(
    model: &MimoV2ModelCfg,
    tp_size: u16,
) -> std::result::Result<KvCacheLayout, BuildError> {
    let tp = u64::from(tp_size);
    let elem = u64::from(ACTIVATION_DTYPE.size_bytes());
    let layer_bytes = |shape: &MimoV2AttnShape| {
        gqa_kv_bytes_per_token(
            1,
            u64::from(shape.num_key_value_heads),
            u64::from(shape.head_dim),
            u64::from(shape.v_head_dim),
            elem,
        )
    };
    let placement =
        |shape: &MimoV2AttnShape| gqa_placement(u64::from(shape.num_key_value_heads), tp);
    let swa_layers = u64::from(model.swa_layer_ids.len() as u32);
    let global_layers = u64::from(model.num_layers) - swa_layers;
    let counts: Vec<u64> = [global_layers, swa_layers]
        .into_iter()
        .filter(|&count| count > 0)
        .collect();
    let group = kv_group_size(&counts);
    let padded = |layers: u64| layers.div_ceil(group) * group;
    let mut layout = KvCacheLayout::new();
    if global_layers > 0 {
        let bytes = layer_bytes(&model.global_attn);
        let mut part = KvCachePart::per_token(
            "global_attn",
            global_layers * bytes,
            KvPrecision::of(ACTIVATION_DTYPE),
        );
        if padded(global_layers) > global_layers {
            part = part.padded_to(padded(global_layers) * bytes);
        }
        layout = layout.with_part(part.placed(placement(&model.global_attn)));
    }
    if swa_layers > 0 {
        let bytes = layer_bytes(&model.swa_attn);
        let mut part = KvCachePart::sliding_window(
            "swa_attn",
            model.sliding_window_size,
            swa_layers * bytes,
            KvPrecision::of(ACTIVATION_DTYPE),
        );
        if padded(swa_layers) > swa_layers {
            part = part.padded_to(padded(swa_layers) * bytes);
        }
        layout = layout.with_part(part.placed(placement(&model.swa_attn)));
    }
    if layout.parts.is_empty() {
        return Err(fit_failed("the model has no attention layers"));
    }
    Ok(layout)
}

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}
