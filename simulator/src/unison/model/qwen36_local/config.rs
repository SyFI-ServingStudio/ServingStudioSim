//! The Qwen3.6 checkpoint config, the deployment parameters and the KV cache layout.

use crate::arch_selector::config::ModelSpec;
use crate::contract::kv_layout::{
    hybrid_attention_state_layout, KvCacheLayout, KvElements, KvPrecision,
};
use crate::timing::{DType, Dim};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::Path;

pub(crate) const CHECKPOINT_LAYERS: u32 = 40;

pub(crate) const HIDDEN: u32 = 2_048;

pub(crate) const VOCAB: u32 = 248_320;

pub(crate) const GQA_HEADS: u32 = 16;

pub(crate) const GQA_KV_HEADS: u32 = 2;

pub(crate) const GQA_HEAD_DIM: u32 = 256;

pub(crate) const ROPE_DIM: u32 = 64;

pub(crate) const GDN_KEY_HEADS: u32 = 16;

pub(crate) const GDN_VALUE_HEADS: u32 = 32;

pub(crate) const GDN_KEY_DIM: u32 = 128;

pub(crate) const GDN_VALUE_DIM: u32 = 128;

pub(crate) const GDN_CONV_KERNEL: u32 = 4;

pub(crate) const NUM_EXPERTS: u32 = 256;

pub(crate) const TOP_K: u32 = 8;

pub(crate) const ALIGN_BLOCK: u32 = 16;

pub(crate) const EXPERT_WIDTH: u32 = 512;

pub(crate) const NUM_SHARED_EXPERTS: u32 = 1;

pub(crate) const FP8_GROUP: u32 = 128;

/// vLLM's attention KV block, in tokens.
pub(crate) const KV_CACHE_BLOCK_SIZE: u32 = 16;

/// Parsed and pinned text-only identity. `logical_num_layers` is the requested
/// checkpoint prefix; `num_layers` is the effective simulated prefix after the
/// standard `sim_num_layers` override.
#[derive(Clone, Debug)]
pub struct Qwen36ModelCfg {
    pub hidden: Dim,
    pub vocab_size: Dim,
    pub num_qo_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    pub rope_dim: Dim,
    pub linear_num_key_heads: Dim,
    pub linear_num_value_heads: Dim,
    pub linear_key_head_dim: Dim,
    pub linear_value_head_dim: Dim,
    pub linear_conv_kernel_dim: Dim,
    pub num_experts: Dim,
    pub top_k: u32,
    pub alignment_block_size: u32,
    pub moe_intermediate: Dim,
    pub shared_intermediate: Dim,
    pub num_shared_experts: u32,
    pub activation_dtype: DType,
    pub conv_state_dtype: DType,
    pub ssm_state_dtype: DType,
    pub logical_num_layers: u32,
    pub num_layers: u32,
    pub num_gdn_layers: u32,
    pub num_gqa_layers: u32,
}

impl Qwen36ModelCfg {
    pub fn from_json(path: &Path, spec: &ModelSpec) -> Result<Self> {
        ensure!(spec.fp8, "qwen36_local requires fp8=true");
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading Qwen3.6 config {}", path.display()))?;
        parse_model_json(&text, spec.num_layers, spec.sim_num_layers)
            .with_context(|| format!("validating Qwen3.6 config {}", path.display()))
    }
}

#[derive(Deserialize)]
pub(crate) struct JsonQwen36Config {
    architectures: Vec<String>,
    model_type: String,
    tie_word_embeddings: bool,
    text_config: JsonQwen36TextConfig,
    quantization_config: JsonQwen36QuantConfig,
    // Presence is deliberate: this checkpoint is multimodal, while this arch
    // selects only `text_config` and never constructs the vision branch.
    vision_config: serde_json::Value,
}

#[derive(Deserialize)]
pub(crate) struct JsonQwen36TextConfig {
    model_type: String,
    dtype: String,
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    partial_rotary_factor: f64,
    attn_output_gate: bool,
    full_attention_interval: u32,
    layer_types: Vec<String>,
    linear_conv_kernel_dim: u32,
    linear_key_head_dim: u32,
    linear_value_head_dim: u32,
    linear_num_key_heads: u32,
    linear_num_value_heads: u32,
    mamba_ssm_dtype: String,
    moe_intermediate_size: u32,
    shared_expert_intermediate_size: u32,
    num_experts_per_tok: u32,
    num_experts: u32,
    tie_word_embeddings: bool,
    mtp_num_hidden_layers: u32,
}

#[derive(Deserialize)]
pub(crate) struct JsonQwen36QuantConfig {
    activation_scheme: String,
    fmt: String,
    quant_method: String,
    modules_to_not_convert: Vec<String>,
    weight_block_size: Vec<u32>,
}

pub(crate) fn parse_model_json(
    text: &str,
    requested_layers: Option<u32>,
    simulated_layers: Option<u32>,
) -> Result<Qwen36ModelCfg> {
    let raw: JsonQwen36Config = serde_json::from_str(text).context("parsing JSON")?;
    ensure!(
        raw.architectures == ["Qwen3_5MoeForConditionalGeneration"],
        "architectures must identify Qwen3_5MoeForConditionalGeneration"
    );
    ensure!(
        raw.model_type == "qwen3_5_moe",
        "outer model_type must be qwen3_5_moe"
    );
    ensure!(!raw.tie_word_embeddings, "outer embeddings must be untied");
    ensure!(
        raw.vision_config.is_object(),
        "pinned checkpoint must contain vision_config"
    );

    let t = raw.text_config;
    ensure!(
        t.model_type == "qwen3_5_moe_text",
        "text model_type must be qwen3_5_moe_text"
    );
    ensure!(t.dtype == "bfloat16", "text dtype must be bfloat16");
    ensure!(!t.tie_word_embeddings, "text embeddings must be untied");
    for (name, actual, expected) in [
        ("hidden_size", t.hidden_size, HIDDEN),
        ("vocab_size", t.vocab_size, VOCAB),
        ("num_hidden_layers", t.num_hidden_layers, CHECKPOINT_LAYERS),
        ("num_attention_heads", t.num_attention_heads, GQA_HEADS),
        ("num_key_value_heads", t.num_key_value_heads, GQA_KV_HEADS),
        ("head_dim", t.head_dim, GQA_HEAD_DIM),
        ("full_attention_interval", t.full_attention_interval, 4),
        (
            "linear_num_key_heads",
            t.linear_num_key_heads,
            GDN_KEY_HEADS,
        ),
        (
            "linear_num_value_heads",
            t.linear_num_value_heads,
            GDN_VALUE_HEADS,
        ),
        ("linear_key_head_dim", t.linear_key_head_dim, GDN_KEY_DIM),
        (
            "linear_value_head_dim",
            t.linear_value_head_dim,
            GDN_VALUE_DIM,
        ),
        (
            "linear_conv_kernel_dim",
            t.linear_conv_kernel_dim,
            GDN_CONV_KERNEL,
        ),
        ("num_experts", t.num_experts, NUM_EXPERTS),
        ("num_experts_per_tok", t.num_experts_per_tok, TOP_K),
        (
            "moe_intermediate_size",
            t.moe_intermediate_size,
            EXPERT_WIDTH,
        ),
        (
            "shared_expert_intermediate_size",
            t.shared_expert_intermediate_size,
            EXPERT_WIDTH,
        ),
        ("mtp_num_hidden_layers", t.mtp_num_hidden_layers, 1),
    ] {
        ensure!(
            actual == expected,
            "{name} must be {expected}, got {actual}"
        );
    }
    ensure!(
        t.partial_rotary_factor == 0.25,
        "partial_rotary_factor must be 0.25"
    );
    ensure!(t.attn_output_gate, "attention output gate must be enabled");
    ensure!(
        t.mamba_ssm_dtype == "float32",
        "GDN recurrent state must be float32"
    );
    let expected_layers: Vec<&str> = (0..CHECKPOINT_LAYERS)
        .map(|i| {
            if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    ensure!(
        t.layer_types.iter().map(String::as_str).eq(expected_layers),
        "layer_types must match the exact repeating 3 GDN / 1 gated-GQA schedule"
    );

    let q = raw.quantization_config;
    ensure!(
        q.activation_scheme == "dynamic",
        "FP8 activation scheme must be dynamic"
    );
    ensure!(q.fmt == "e4m3", "FP8 format must be e4m3");
    ensure!(q.quant_method == "fp8", "quant_method must be fp8");
    ensure!(
        q.weight_block_size == [FP8_GROUP, FP8_GROUP],
        "weight block must be 128x128"
    );
    for required in ["lm_head", "model.embed_tokens"] {
        ensure!(
            q.modules_to_not_convert
                .iter()
                .any(|entry| entry == required),
            "missing FP8 exclusion {required}"
        );
    }
    for layer in 0..CHECKPOINT_LAYERS {
        let shared_gate = format!("model.language_model.layers.{layer}.mlp.shared_expert_gate");
        ensure!(
            q.modules_to_not_convert
                .iter()
                .any(|entry| entry == &shared_gate),
            "missing shared gate FP8 exclusion for layer {layer}"
        );
        if layer % 4 != 3 {
            let ba = format!("model.language_model.layers.{layer}.linear_attn.in_proj_ba");
            ensure!(
                q.modules_to_not_convert.iter().any(|entry| entry == &ba),
                "missing BA FP8 exclusion for layer {layer}"
            );
        }
    }

    let logical_num_layers = requested_layers.unwrap_or(CHECKPOINT_LAYERS);
    let num_layers = simulated_layers.unwrap_or(logical_num_layers);
    ensure!(
        (1..=CHECKPOINT_LAYERS).contains(&logical_num_layers),
        "num_layers must be in 1..=40"
    );
    ensure!(
        (1..=logical_num_layers).contains(&num_layers),
        "sim_num_layers must be in 1..=num_layers"
    );
    let num_gqa_layers = num_layers / 4;
    let num_gdn_layers = num_layers - num_gqa_layers;

    Ok(Qwen36ModelCfg {
        hidden: HIDDEN.into(),
        vocab_size: VOCAB.into(),
        num_qo_heads: GQA_HEADS.into(),
        num_kv_heads: GQA_KV_HEADS.into(),
        head_dim: GQA_HEAD_DIM.into(),
        rope_dim: ROPE_DIM.into(),
        linear_num_key_heads: GDN_KEY_HEADS.into(),
        linear_num_value_heads: GDN_VALUE_HEADS.into(),
        linear_key_head_dim: GDN_KEY_DIM.into(),
        linear_value_head_dim: GDN_VALUE_DIM.into(),
        linear_conv_kernel_dim: GDN_CONV_KERNEL.into(),
        num_experts: NUM_EXPERTS.into(),
        top_k: TOP_K,
        alignment_block_size: ALIGN_BLOCK,
        moe_intermediate: EXPERT_WIDTH.into(),
        shared_intermediate: EXPERT_WIDTH.into(),
        num_shared_experts: NUM_SHARED_EXPERTS,
        activation_dtype: DType::Bf16,
        conv_state_dtype: DType::Bf16,
        ssm_state_dtype: DType::Fp32,
        logical_num_layers,
        num_layers,
        num_gdn_layers,
        num_gqa_layers,
    })
}

#[derive(Clone, Debug)]
pub struct Qwen36LocalParallel {
    pub gpu_name: String,
}

/// One full-attention layer's KV bytes for one token — K and V together. This is
/// the unit vLLM's hybrid page alignment measures the SSM page against.
pub(crate) fn attention_page_bytes_per_token_per_layer(model: &Qwen36ModelCfg) -> Dim {
    2 * model.num_kv_heads.clone()
        * model.head_dim.clone()
        * Dim::param("kv_bytes", model.activation_dtype.size_bytes())
}

/// One GDN layer's SSM state: the `(num_value_heads, key_head_dim,
/// value_head_dim)` recurrent tensor.
pub(crate) fn ssm_state_bytes_per_layer(model: &Qwen36ModelCfg) -> Dim {
    model.linear_num_value_heads.clone()
        * model.linear_key_head_dim.clone()
        * model.linear_value_head_dim.clone()
        * Dim::param("ssm_state_bytes", model.ssm_state_dtype.size_bytes())
}

/// One GDN layer's causal-conv window over the mixed q/k/v channel stack. vLLM
/// keeps `conv_kernel_size - 1` taps, because the current token supplies the
/// last one.
pub(crate) fn conv_state_bytes_per_layer(model: &Qwen36ModelCfg) -> Dim {
    let channels = 2 * model.linear_num_key_heads.clone() * model.linear_key_head_dim.clone()
        + model.linear_num_value_heads.clone() * model.linear_value_head_dim.clone();
    channels
        * (model.linear_conv_kernel_dim.clone() - 1)
        * Dim::param("conv_state_bytes", model.conv_state_dtype.size_bytes())
}

/// One GDN layer's mamba page: SSM state plus conv window. Both halves are
/// required to resume a sequence, so a checkpoint that stores one without the
/// other is unusable — they are always retained and charged together.
pub(crate) fn mamba_page_bytes_per_layer(model: &Qwen36ModelCfg) -> Dim {
    ssm_state_bytes_per_layer(model) + conv_state_bytes_per_layer(model)
}

/// One request's cache: K and V of every gated-GQA layer per token, and one
/// SSM + conv state per GDN layer, padded to vLLM's attention page
/// ([`hybrid_attention_state_layout`]).
pub(crate) fn kv_cache_layout(model: &Qwen36ModelCfg) -> KvCacheLayout {
    hybrid_attention_state_layout(
        u64::from(KV_CACHE_BLOCK_SIZE),
        u64::from(attention_page_bytes_per_token_per_layer(model).get()),
        u64::from(model.num_gqa_layers),
        KvPrecision::of(model.activation_dtype),
        u64::from(mamba_page_bytes_per_layer(model).get()),
        u64::from(model.num_gdn_layers),
        KvPrecision::mixed(&[
            ("ssm state", KvElements::of(model.ssm_state_dtype)),
            ("conv window", KvElements::of(model.conv_state_dtype)),
        ]),
    )
}
