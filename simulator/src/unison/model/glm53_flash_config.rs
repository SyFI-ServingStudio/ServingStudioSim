//! GLM-5.3-Flash: the checkpoint config, the TP deployment parameters, the KV cache layout and how an iteration is read.
//! Shared by its deployments.

use crate::common::gpu::compute_capability;
use crate::contract::kv_layout::{
    ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision,
};
use crate::contract::weight_layout::{
    AttentionDesc, LayerWeights, ModelWeights, WeightComponent, WeightFormat, WeightPlacement,
    WeightRole, WeightTensor,
};
use crate::contract::{split_short_appends, UnifiedArchInput};
use crate::timing::bridge::DType;
use crate::timing::BuildError;
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

pub(crate) const ARCH_KIND: &str = "glm53_flash_vllm_fp8_kda_dsa_moe";

/// Sparse page-table width: `round_up(index_topk + index_kpool - 1, 128)`.
pub(crate) const SELECTED_K: u32 = 2176;

pub(crate) const CACHE_BLOCK_SIZE: u32 = 64;

/// `Parallel{overlap}` of the aux-stream shared expert against its routed slice.
/// The two streams contend for SMs and HBM: decode's routed and shared kernels
/// each run 15-75% above their isolated profile.db rows, while the serial
/// (T > 256) copies match within 2%. Measured union / isolated max over
/// decode: 1.091 (20260924_0, bs 32) and 1.129 (20260925_0 diverse_100,
/// bs 1-24, graph-padded) -> 1/0.9.
pub(crate) const SHARED_EXPERTS_STREAM_OVERLAP: f32 = 0.9;

/// The fork runs the DSA index plumbing as eager torch ops.
pub const EAGER_TORCH_BACKENDS: &[&str] = &["torch_vllm"];

/// The checkpoint's dimensions, read strictly from its `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Glm53FlashModelCfg {
    pub hidden: u32,
    pub num_layers: u32,
    pub kda_layers: Vec<u32>,
    pub first_k_dense_replace: u32,
    pub kda_num_heads: u32,
    pub kda_head_dim: u32,
    pub short_conv_kernel_size: u32,
    pub num_attention_heads: u32,
    pub q_lora_rank: u32,
    pub kv_lora_rank: u32,
    pub qk_nope_head_dim: u32,
    pub v_head_dim: u32,
    pub index_n_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub index_kpool: u32,
    pub intermediate_size: u32,
    pub moe_intermediate_size: u32,
    pub n_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub n_shared_experts: u32,
    pub n_group: u32,
    pub topk_group: u32,
    /// `routed_scaling_factor` as an exact fraction.
    pub routed_scaling: (u32, u32),
    pub hc_mult: u32,
    pub rms_norm_eps: f64,
    pub vocab_size: u32,
    pub quant: Glm53FlashQuant,
}

/// The checkpoint's weight quantization, from its `quantization_config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53FlashQuant {
    /// `quant_method: fp8`, 128x128 blocks: dense FFN, shared and routed
    /// experts FP8 (`zai-org/GLM-5.3-Flash-FP8`).
    Fp8Block,
    /// ModelOpt NVFP4 W4A4, 16-element groups: dense FFN and routed experts
    /// NVFP4, shared expert BF16 (`nvidia/GLM-5.3-Flash-NVFP4`).
    Nvfp4,
}

impl Glm53FlashQuant {
    /// The modeled schemes only. A config that converts a different module set
    /// (attention, routers or the shared expert) is refused, not approximated.
    fn from_config(cfg: &Value, num_layers: u32, first_k_dense_replace: u32) -> Result<Self> {
        let quant = cfg
            .get("quantization_config")
            .context("GLM-5.3-Flash is modeled for a quantized checkpoint; config has no quantization_config")?;
        match quant.get("quant_method").and_then(Value::as_str) {
            Some("fp8") => {
                let block = quant.get("weight_block_size");
                ensure!(
                    block == Some(&serde_json::json!([128, 128])),
                    "GLM-5.3-Flash FP8 is modeled with 128x128 weight blocks, got {block:?}"
                );
                Ok(Self::Fp8Block)
            }
            Some("modelopt") => {
                Self::check_nvfp4(quant, num_layers, first_k_dense_replace)?;
                Ok(Self::Nvfp4)
            }
            other => anyhow::bail!("GLM-5.3-Flash quant_method {other:?} is not modeled"),
        }
    }

    /// ModelOpt NVFP4 as `nvidia/GLM-5.3-Flash-NVFP4` ships it: 16-element
    /// FP4 groups for weights and activations, FP8 KV, and an `ignore` list
    /// that leaves exactly every layer's attention and every MoE layer's
    /// router and shared expert BF16. Every other entry must name a module
    /// outside the decoder body (`lm_head`, embeddings, vision tower, layers at
    /// or past `num_hidden_layers`, i.e. MTP).
    fn check_nvfp4(quant: &Value, num_layers: u32, first_k_dense_replace: u32) -> Result<()> {
        ensure!(
            quant.get("quant_algo").and_then(Value::as_str) == Some("NVFP4"),
            "GLM-5.3-Flash ModelOpt is modeled for quant_algo NVFP4"
        );
        if let Some(groups) = quant.get("config_groups").and_then(Value::as_object) {
            for (name, group) in groups {
                for side in ["weights", "input_activations"] {
                    let size = group.pointer(&format!("/{side}/group_size"));
                    ensure!(
                        size == Some(&serde_json::json!(16)),
                        "GLM-5.3-Flash NVFP4 is modeled with 16-element groups; \
                         config_groups.{name}.{side}.group_size is {size:?}"
                    );
                }
            }
        }
        if let Some(kv) = quant.get("kv_cache_scheme").filter(|kv| !kv.is_null()) {
            ensure!(
                kv.get("num_bits") == Some(&serde_json::json!(8)),
                "GLM-5.3-Flash NVFP4 is modeled with an 8-bit KV cache, got {kv}"
            );
        }
        let entries = quant
            .get("ignore")
            .and_then(Value::as_array)
            .context("ModelOpt NVFP4 config needs an `ignore` list")?;
        // Per body layer: [self_attn*, mlp.gate, mlp.shared_experts*] seen.
        let mut seen = vec![[false; 3]; num_layers as usize];
        for entry in entries {
            let entry = entry
                .as_str()
                .context("ModelOpt `ignore` entries must be strings")?;
            let body = entry.split_once("layers.").and_then(|(prefix, rest)| {
                let digits = rest
                    .find(|c: char| !c.is_ascii_digit())
                    .unwrap_or(rest.len());
                let layer: u32 = rest[..digits].parse().ok()?;
                Some((prefix, layer, &rest[digits..]))
            });
            match body {
                Some((prefix, layer, "*"))
                    if layer >= num_layers && (prefix.is_empty() || prefix.ends_with('.')) => {}
                Some((_, layer, suffix)) if layer < num_layers => {
                    let module = match suffix {
                        ".self_attn*" => 0,
                        ".mlp.gate" | ".mlp.shared_experts*" if layer >= first_k_dense_replace => {
                            if suffix == ".mlp.gate" {
                                1
                            } else {
                                2
                            }
                        }
                        _ => anyhow::bail!(
                            "GLM-5.3-Flash NVFP4 does not model `ignore` entry {entry:?}: \
                             only attention, MoE routers and shared experts stay BF16"
                        ),
                    };
                    seen[layer as usize][module] = true;
                }
                Some(_) => {
                    anyhow::bail!("GLM-5.3-Flash NVFP4 does not model `ignore` entry {entry:?}")
                }
                None => ensure!(
                    entry == "lm_head"
                        || entry.ends_with("embed_tokens")
                        || entry.ends_with("visual*"),
                    "GLM-5.3-Flash NVFP4 does not model `ignore` entry {entry:?}"
                ),
            }
        }
        for (layer, [attn, gate, shared]) in seen.into_iter().enumerate() {
            let moe = layer as u32 >= first_k_dense_replace;
            ensure!(
                attn,
                "GLM-5.3-Flash NVFP4 is modeled with layer {layer} self_attn* left BF16"
            );
            ensure!(
                !moe || (gate && shared),
                "GLM-5.3-Flash NVFP4 is modeled with layer {layer} mlp.gate and \
                 mlp.shared_experts* left BF16"
            );
        }
        Ok(())
    }

    /// The arch-tag word for this scheme.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Fp8Block => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

impl Glm53FlashModelCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading GLM-5.3-Flash config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing GLM-5.3-Flash config {}", path.display()))?;
        Self::from_value(&root)
    }

    pub fn from_value(root: &Value) -> Result<Self> {
        let cfg = root.get("text_config").unwrap_or(root);
        let u = |key: &str| -> Result<u32> {
            let value = cfg.get(key).and_then(Value::as_u64).with_context(|| {
                format!("GLM-5.3-Flash config field `{key}` must be an integer")
            })?;
            u32::try_from(value).with_context(|| format!("`{key}` exceeds u32"))
        };
        let f = |key: &str| -> Result<f64> {
            cfg.get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("GLM-5.3-Flash config field `{key}` must be a number"))
        };
        let model_type = cfg.get("model_type").and_then(Value::as_str).unwrap_or("");
        ensure!(
            model_type == "glm5_next_text" || model_type == "glm5_next",
            "GLM-5.3-Flash arches require a glm5_next config, got model_type {model_type:?}"
        );
        let linear = cfg
            .get("linear_attn_config")
            .context("GLM-5.3-Flash config needs linear_attn_config")?;
        let lu = |key: &str| -> Result<u32> {
            let value = linear
                .get(key)
                .and_then(Value::as_u64)
                .with_context(|| format!("linear_attn_config.{key} must be an integer"))?;
            u32::try_from(value).with_context(|| format!("linear_attn_config.{key} exceeds u32"))
        };
        let kda_layers: Vec<u32> = linear
            .get("kda_layers")
            .and_then(Value::as_array)
            .context("linear_attn_config.kda_layers must be an array")?
            .iter()
            .map(|layer| {
                layer
                    .as_u64()
                    .and_then(|layer| u32::try_from(layer).ok())
                    .context("kda_layers entries must be u32")
            })
            .collect::<Result<_>>()?;
        let routed_scaling_factor = f("routed_scaling_factor")?;
        let doubled = routed_scaling_factor * 2.0;
        ensure!(
            doubled.fract() == 0.0 && doubled > 0.0,
            "routed_scaling_factor {routed_scaling_factor} must be a positive multiple of 1/2"
        );
        let model = Self {
            hidden: u("hidden_size")?,
            num_layers: u("num_hidden_layers")?,
            kda_layers,
            first_k_dense_replace: u("first_k_dense_replace")?,
            kda_num_heads: lu("num_heads")?,
            kda_head_dim: lu("head_dim")?,
            short_conv_kernel_size: lu("short_conv_kernel_size")?,
            num_attention_heads: u("num_attention_heads")?,
            q_lora_rank: u("q_lora_rank")?,
            kv_lora_rank: u("kv_lora_rank")?,
            qk_nope_head_dim: u("qk_nope_head_dim")?,
            v_head_dim: u("v_head_dim")?,
            index_n_heads: u("index_n_heads")?,
            index_head_dim: u("index_head_dim")?,
            index_topk: u("index_topk")?,
            index_kpool: u("index_kpool")?,
            intermediate_size: u("intermediate_size")?,
            moe_intermediate_size: u("moe_intermediate_size")?,
            n_routed_experts: u("n_routed_experts")?,
            num_experts_per_tok: u("num_experts_per_tok")?,
            n_shared_experts: u("n_shared_experts")?,
            n_group: u("n_group")?,
            topk_group: u("topk_group")?,
            routed_scaling: (doubled as u32, 2),
            hc_mult: u("hc_mult")?,
            rms_norm_eps: f("rms_norm_eps")?,
            vocab_size: u("vocab_size")?,
            // HF nests the text model under `text_config` and keeps
            // `quantization_config` at the top level.
            quant: Glm53FlashQuant::from_config(
                if cfg.get("quantization_config").is_some() {
                    cfg
                } else {
                    root
                },
                u("num_hidden_layers")?,
                u("first_k_dense_replace")?,
            )?,
        };
        ensure!(
            u("qk_rope_head_dim")? == 0,
            "GLM-5.3-Flash arches model the no-rope MLA latent; qk_rope_head_dim must be 0"
        );
        ensure!(
            model.n_shared_experts == 1,
            "exactly one shared expert is modeled"
        );
        ensure!(
            model
                .kda_layers
                .iter()
                .all(|&layer| layer < model.num_layers),
            "kda_layers must index model layers"
        );
        ensure!(
            model.first_k_dense_replace <= model.num_layers,
            "first_k_dense_replace exceeds num_hidden_layers"
        );
        Ok(model)
    }

    pub(crate) fn is_kda(&self, layer: u32) -> bool {
        self.kda_layers.contains(&layer)
    }

    pub(crate) fn is_dense(&self, layer: u32) -> bool {
        layer < self.first_k_dense_replace
    }

    pub fn num_dsa_layers(&self) -> u32 {
        (0..self.num_layers).filter(|&l| !self.is_kda(l)).count() as u32
    }

    pub fn num_moe_layers(&self) -> u32 {
        self.num_layers - self.first_k_dense_replace
    }
}

/// Deployment layout: one tensor-parallel rank group.
#[derive(Clone, Debug)]
pub struct Glm53FlashVllmParallel {
    pub tp_size: u16,
    /// vLLM `--enable-expert-parallel`: routed experts EP = TP when on, sliced
    /// on the intermediate axis over the TP ranks when off.
    pub enable_expert_parallel: bool,
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM `--cudagraph-capture-sizes`; empty runs eager (no padding).
    pub cudagraph_capture_sizes: Vec<u32>,
    pub kernel_path: Glm53FlashKernelPath,
}

/// Which vLLM code path the layers follow where the fork this arch was
/// captured on (3f667d7) and current vLLM differ in more than a kernel's
/// backend. Backends are chosen per kernel through the run config's
/// `backends` override, like every other arch's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53FlashKernelPath {
    /// Whether the DSA layers pay the fork's `q_concat` and output
    /// `masked_fill_` copies.
    pub mla_layout_copies: bool,
    /// Whether a FlashKDA prefill pays the q/k/v `.contiguous()` copies.
    pub kda_qkv_copies: bool,
    /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`.
    pub indexer_max_logits_mb: u32,
}

impl Default for Glm53FlashKernelPath {
    /// The captured fork.
    fn default() -> Self {
        Self {
            mla_layout_copies: true,
            // The capture has no FlashKDA path to copy for; no copy is what
            // vLLM does since 602811546b.
            kda_qkv_copies: false,
            indexer_max_logits_mb: 512,
        }
    }
}

/// The prefill kernels an engine built on this graph runs where they differ
/// from the vLLM fork's (this file's `*_BACKENDS`). Each list prices at its
/// fastest measured row per shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Glm53FlashPrefillKernels {
    /// KDA chunked prefill (`kda.chunk_prefill`).
    pub kda_chunk_prefill: &'static [&'static str],
    /// KDA short causal conv over prefill tokens (`kda.short_conv_prefill`).
    pub kda_conv_prefill: &'static [&'static str],
    /// Every fused mHC post + pre boundary (`*_mhc_post_pre`); the first pre
    /// and the terminal post stay TileLang.
    pub mhc_post_pre: &'static [&'static str],
    /// The DSA indexer's prefill top-k (`dsa.indexer.topk_prefill`).
    pub dsa_topk_prefill: &'static [&'static str],
}

/// SSEngine's prefill (pp-impl, the engine `presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.yaml`
/// replicates): the roles its `backends_file` moves off vLLM's defaults. A
/// test checks this set against that file.
pub const SSENGINE_PREFILL_KERNELS: Glm53FlashPrefillKernels = Glm53FlashPrefillKernels {
    kda_chunk_prefill: &["flashinfer_cute_persistent"],
    kda_conv_prefill: &["dao_channellast"],
    mhc_post_pre: &["deepgemm_mega_nonshifted"],
    // The faster per launch; a launch packing several requests runs on vLLM
    // only, which takes row starts.
    dsa_topk_prefill: &["deep_select", "vllm_cuda"],
};

/// One request's cache over an attention TP group of `attn_tp` ranks for
/// `dsa_layers` DSA and `kda_layers` KDA layers, as vLLM's GLM-5.3 hybrid
/// manager allocates it (`kv_cache_utils.py` `_get_kv_cache_groups_glm5_next`).
/// `kda_state_bytes_per_layer` and the block are one rank's; the state is
/// stored at `kda_state_precision`.
///
/// The ranks hold the parts differently: the FP8 MLA latent, the kpool index
/// and its tail are replicated on every rank, while the KDA heads are split, so
/// the TP group keeps one copy of the KDA state (padding included).
///
/// One block id spans every DSA layer's MLA latent and kpool index pages for
/// `block_tokens` tokens, so its bytes are the DSA layers' alone. Each KDA layer
/// keeps its state in a slot of one of those blocks, padded to an MLA page, and
/// the KDA layers are dealt over `kda_groups` groups: a request holds one block
/// per group, `kda_groups` blocks however few KDA layers fill the last one, and
/// `kda_state_pages` such sets when each layer keeps that many state pages per
/// request (a per-position speculative verify keeps `1 + k`). The
/// kpool tail, the raw index keys of a pool still filling up, takes one more
/// block per request and is never reused by a prefix hit. vLLM reserves one null
/// block out of the pool.
pub(crate) fn hybrid_kv_cache_layout(
    model: &Glm53FlashModelCfg,
    kda_state_bytes_per_layer: u64,
    kda_state_precision: KvPrecision,
    dsa_layers: u32,
    kda_layers: u32,
    kda_groups: u32,
    kda_state_pages: u32,
    block_tokens: u32,
    attn_tp: u16,
) -> KvCacheLayout {
    let tp = u32::from(attn_tp);
    let dsa = u64::from(dsa_layers);
    let index_entry_bytes = u64::from(model.index_head_dim + DType::Fp32.size_bytes());
    let block_bytes = dsa
        * (u64::from(block_tokens) * u64::from(model.kv_lora_rank)
            + u64::from(block_tokens / model.index_kpool) * index_entry_bytes);
    // The tail ring holds [K, gate score] for `index_kpool` tokens in bf16.
    let tail_bytes = dsa
        * u64::from(model.index_kpool)
        * 2
        * u64::from(model.index_head_dim)
        * u64::from(DType::Bf16.size_bytes());
    let mut layout = KvCacheLayout::new()
        .with_part(
            KvCachePart::per_token(
                "mla",
                dsa * u64::from(model.kv_lora_rank),
                KvPrecision::FP8_E4M3,
            )
            .replicated(tp),
        )
        .with_part(
            KvCachePart::compressed(
                "indexer",
                model.index_kpool,
                dsa * index_entry_bytes,
                KvPrecision::block_scaled(
                    ElementType::Fp8E4m3,
                    ElementType::Fp32,
                    model.index_head_dim,
                ),
            )
            .replicated(tp),
        );
    if kda_layers > 0 {
        // One rank's slice of every KDA layer's state, times the ranks and
        // the state pages each request keeps per layer.
        let ranks = u64::from(tp);
        let pages = u64::from(kda_state_pages);
        layout = layout.with_part(
            KvCachePart::per_request(
                "kda",
                pages * ranks * u64::from(kda_layers) * kda_state_bytes_per_layer,
                kda_state_precision,
            )
            .padded_to(pages * ranks * u64::from(kda_groups) * block_bytes)
            .sharded(tp),
        );
    }
    layout
        .with_part(
            KvCachePart::per_request("kpool_tail", tail_bytes, KvPrecision::BF16)
                .padded_to(block_bytes)
                .not_prefix_reusable()
                .replicated(tp),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(block_tokens),
            fixed_device_bytes: u64::from(tp) * block_bytes,
        })
}

/// vLLM's split of the KDA layers into KV-cache groups (`kv_cache_utils.py`,
/// uniform page size): the group size is the smaller layer count of the two
/// cache types, or the larger when it is under 1.5x the smaller, and group `i`
/// takes every `num_groups`-th layer from `i`. A DFlash2 draft's window layers
/// are paged as their own group and take no part. 34 KDA beside 11 DSA layers
/// make groups of 9, 9, 8 and 8.
pub(crate) fn kda_cache_group_layers(kda_layers: u32, dsa_layers: u32) -> Vec<u32> {
    let (fewer, more) = (kda_layers.min(dsa_layers), kda_layers.max(dsa_layers));
    if fewer == 0 {
        return vec![kda_layers];
    }
    let size = if 2 * more < 3 * fewer { more } else { fewer };
    let groups = kda_layers.div_ceil(size);
    (0..groups)
        .map(|i| (kda_layers - i).div_ceil(groups))
        .collect()
}

/// vLLM's hybrid attention block size (`platforms/interface.py`
/// `_align_hybrid_block_size`, prefix caching on): the smallest multiple of the
/// 128-token kernel alignment whose MLA page (`mla_bytes_per_token` per token)
/// holds one KDA layer's state page. The KDA page is then padded to it. The
/// fp8 MLA latent is not split by TP while the KDA heads are, so the block is
/// 8576 at TP1, 2176 at TP4 (the capture's "Setting attention block size to
/// 2176 tokens") and 1152 at TP8.
pub(crate) fn hybrid_block_tokens(kda_state_page_bytes: u64, mla_bytes_per_token: u64) -> u32 {
    const KERNEL_ALIGNMENT_TOKENS: u64 = 128;
    crate::contract::kv_layout::hybrid_attention_block_tokens(
        KERNEL_ALIGNMENT_TOKENS,
        kda_state_page_bytes,
        mla_bytes_per_token,
    )
}

/// The row count vLLM runs a CUDA-graph replay on: the smallest captured size
/// that holds `tokens`, or `tokens` itself above the largest (eager).
pub(crate) fn graph_padded_tokens(sorted_sizes: &[u32], tokens: u32) -> u32 {
    match sorted_sizes.binary_search(&tokens) {
        Ok(_) => tokens,
        Err(index) => sorted_sizes.get(index).copied().unwrap_or(tokens),
    }
}

/// One iteration, as every layer sees it (one TP group, no attention DP).
pub(crate) struct NormalizedBatch {
    pub(crate) total_tokens: u32,
    pub(crate) request_count: u32,
    pub(crate) kda: Glm53KdaAttnLocalWorkletInput,
    pub(crate) dsa: Glm53DsaAttnLocalWorkletInput,
}

/// The KDA and DSA sublayer inputs for one attention group, with each request
/// classified the way vLLM's attention metadata does
/// ([`crate::contract::runs_as_decode`]).
///
/// A one-token append after a cached prefix runs the decode kernels: KDA's
/// recurrent step instead of `chunk_kda` (the GDN builder splits at a decode
/// threshold of 1, `v1/attention/backends/gdn_attn.py`), and the DSA decode
/// indexer and sparse MLA (the indexer and sparse-MLA builders keep
/// `treat_short_extends_as_decodes` on without prefill context parallelism).
///
/// Under a speculative verify (`verify_width` = `k + 1` > 1) such an append
/// joins the decodes too (the GLM-5.3 NVFP4 DFlash2 fork splits by query
/// length: every request with at most `1 + k` query rows is a decode). The
/// uniform decode launch bills it a whole `verify_width` row group, so its
/// context is billed at no less than `verify_width` keys, the least a verify
/// row group can attend: a prompt chunked down to `(2, 1)` by a spent token
/// budget would otherwise present 8 query rows over 3 keys.
pub(crate) fn attention_inputs(
    prefill_chunk_pairs: &[(u32, u32)],
    decode_kv_lens: &[u32],
    verify_width: u32,
) -> (Glm53KdaAttnLocalWorkletInput, Glm53DsaAttnLocalWorkletInput) {
    let (prefills, appended) = split_short_appends(prefill_chunk_pairs);
    let mut decodes = decode_kv_lens.to_vec();
    decodes.extend(
        appended
            .into_iter()
            .map(|context| context.max(verify_width)),
    );
    (
        Glm53KdaAttnLocalWorkletInput {
            prefill_sequence_lengths: prefills.iter().map(|&(_, append)| append).collect(),
            decode_batch_size: decodes.len() as u32,
        },
        Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: prefills,
            decode_kv_lens: decodes,
            decode_graph_replay: false,
        },
    )
}

/// Whether vLLM replays a batch of `rows` as one full CUDA graph: a uniform
/// decode batch (no prefill once short appends join the decodes, see
/// [`attention_inputs`]) within the largest captured size. vLLM's default
/// `FULL_AND_PIECEWISE` mode runs any other batch on the piecewise graphs,
/// attention eager. The DSA indexer's short-context skip is host-side, so it
/// happens only outside a full replay ([`Glm53DsaAttnLocalWorkletInput`]).
pub(crate) fn replays_full_graph(
    sorted_capture_sizes: &[u32],
    rows: u32,
    dsa: &Glm53DsaAttnLocalWorkletInput,
) -> bool {
    dsa.prefill_chunk_pairs.is_empty()
        && sorted_capture_sizes
            .last()
            .is_some_and(|&largest| rows <= largest)
}

pub(crate) fn normalize_input(
    input: &UnifiedArchInput,
    max_model_len: u32,
    sorted_capture_sizes: &[u32],
) -> std::result::Result<NormalizedBatch, String> {
    let [group] = input.groups.as_slice() else {
        return Err(format!(
            "expected exactly one tensor-parallel attention group, got {}",
            input.groups.len()
        ));
    };
    let mut prefill_tokens = 0_u32;
    for (request, &(prefix, append)) in group.prefill_chunk_pairs.iter().enumerate() {
        if append == 0 {
            return Err(format!("prefill request {request} append must be nonzero"));
        }
        let context = prefix
            .checked_add(append)
            .ok_or_else(|| format!("prefill request {request} context overflows u32"))?;
        if context > max_model_len {
            return Err(format!(
                "prefill request {request} context {context} exceeds max_model_len {max_model_len}"
            ));
        }
        prefill_tokens = prefill_tokens
            .checked_add(append)
            .ok_or("prefill token sum overflows u32")?;
    }
    if group.prefill_tokens != prefill_tokens {
        return Err(format!(
            "prefill_tokens {} must equal append sum {prefill_tokens}",
            group.prefill_tokens
        ));
    }
    for (request, &context) in group.decode_kv_lens.iter().enumerate() {
        if !(1..=max_model_len).contains(&context) {
            return Err(format!(
                "decode request {request} context {context} must be in 1..={max_model_len}"
            ));
        }
    }
    let decode_tokens = group.decode_kv_lens.len() as u32;
    if group.decode_tokens != decode_tokens {
        return Err(format!(
            "decode_tokens {} must equal decode_kv_lens length {decode_tokens}",
            group.decode_tokens
        ));
    }
    let total_tokens = prefill_tokens + decode_tokens;
    if group.batch_tokens != total_tokens {
        return Err(format!(
            "batch_tokens {} must equal prefill+decode {total_tokens}",
            group.batch_tokens
        ));
    }
    if total_tokens == 0 {
        return Err("an iteration must carry at least one token".into());
    }
    let (kda, mut dsa) = attention_inputs(&group.prefill_chunk_pairs, &group.decode_kv_lens, 1);
    dsa.decode_graph_replay = replays_full_graph(sorted_capture_sizes, total_tokens, &dsa);
    Ok(NormalizedBatch {
        total_tokens,
        request_count: group.request_count(),
        kda,
        dsa,
    })
}

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

/// Fused launches that replace groups of the fork's DSA launches, each priced
/// only by rows of the backend it names (a run-config override of its slot to
/// another backend fails the build). The default is the fork's launches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glm53DsaFront {
    /// The projections that read the hidden state (`fused_qkv_a`,
    /// `wk_weights`, `kpool_gate_score`, and the fp32 `head_weights` with its
    /// input cast) as one fp32-output GEMM over every column
    /// (`gemm_fp32_output` on `fp32_gemm_backends`, slot `hidden_gemm`). Its
    /// epilogue runs on this backend: decode rows take one state-update
    /// launch (`dsa_fp32_split_state_update`, slot `hidden_state_writer`)
    /// that rounds the bf16 column groups, LayerNorms the indexer k,
    /// RMS-norms q and kv, appends the kv rows to the FP8 MLA cache, casts the
    /// kpool positions and runs the kpool decode update
    /// ([`SPLIT_STATE_WRITER_ABSORBS`]); prefill rows take one row-split
    /// launch (`fp32_row_split_layer_norm`, slot `hidden_row_split`) and keep
    /// the fork's norm and cache append. Absorbs the separate projections,
    /// `indexer.k_norm` and the fork glue's hidden-state cast.
    pub hidden_split_state_writer: Option<&'static str>,
    /// `q_b` and the indexer's `wq_b`, which both read the normed q latent, as
    /// one bf16 GEMM over concatenated weights (their callable and backends at
    /// the summed width, slot `q_lora_gemm`), plus one epilogue launch on this
    /// backend that reads the indexer query heads in place from the
    /// concatenated output, Hadamard-rotates and FP8-quantizes them and
    /// scales the head weights (`hadamard_fp8_quant_weight_scale`, slot
    /// `q_lora_epilogue`). Absorbs `q_b_proj`, `indexer.wq_b`,
    /// `indexer.q_fwht_quant` and `indexer.weight_scale`; the q/kv RMS norm
    /// stays.
    pub q_lora_hadamard_epilogue: Option<&'static str>,
    /// `q_absorb`'s batched GEMM with the static FP8 quant of its output in
    /// the epilogue (`batched_gemm_static_fp8_quant`, slot `q_absorb_fp8`).
    /// Absorbs `q_absorb` and `q_fp8_quant`.
    pub q_absorb_fp8: Option<&'static str>,
    /// The decode rows' selected pools to the final physical page table and
    /// valid counts in one launch after the decode top-k
    /// (`dsa_pooled_topk_page_table`, slot `indexer.topk_page_table`), priced
    /// at the batch's longest context. Absorbs the decode rows' pool expand
    /// and index remap, and the fork glue's top-k buffer fill, pool-id cast,
    /// sequence-length `+ 1` and buffer copy ([`PAGE_TABLE_ABSORBS`]).
    /// Prefill rows keep the fork's expand and remap.
    pub topk_page_table: Option<&'static str>,
}

/// One iteration's DSA work on this rank.
#[derive(Clone, Debug, Default)]
pub struct Glm53DsaAttnLocalWorkletInput {
    /// `(prefix, append)` per prefill request.
    pub prefill_chunk_pairs: Vec<(u32, u32)>,
    /// KV length per decode request, including every query row it presents
    /// (`decode_next_n` of them, ending at this length).
    pub decode_kv_lens: Vec<u32>,
    /// The iteration replays a full CUDA graph (a uniform decode batch within
    /// the captured sizes). The graph was captured on the decode indexer's
    /// long path, so a replay runs its MQA logits and top-k at any context;
    /// an eager or piecewise iteration takes the indexer's host-side
    /// short-context branch ([`Glm53DsaAttnLocalWorklet::eval`]).
    pub decode_graph_replay: bool,
}

/// The fork's CuTe RecoverSSM kernels (`kda.py` `recoverssm_backend = "cute"`):
/// the conv and the verify in one launch on its `[state_len, dim]` conv pages,
/// and the commit fold. The default of `conv_verify_backends` and
/// `commit_backends`.
pub const RECOVERSSM_CUTE_BACKENDS: &[&str] = &["vllm_cute"];

/// `can_use_cute_recoverssm`: head dim 128, a width-4 conv and a 1..8-token
/// window (`recoverssm/kernels.py` `K`, `MAX_WINDOW`).
pub(crate) const CUTE_RECOVERSSM_HEAD_DIM: u32 = 128;

pub(crate) const CUTE_RECOVERSSM_CONV_WIDTH: u32 = 4;

pub(crate) const CUTE_RECOVERSSM_MAX_WINDOW: u32 = 8;

/// How a speculative verify advances the KDA state.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum KdaSpecVerify {
    /// RecoverSSM: a verify that reads each request's state once, and a
    /// commit that folds the accepted rows into it.
    #[default]
    Recoverssm,
    /// The vLLM fork's GLM path (`kda.py` spec branch): `fused_recurrent_kda`
    /// reads the last accepted state and stores the state after every
    /// position into that position's slot.
    RecurrentPerPosition,
}

/// One iteration's KDA work on this rank.
#[derive(Clone, Debug, Default)]
pub struct Glm53KdaAttnLocalWorkletInput {
    /// Appended tokens of each prefill request.
    pub prefill_sequence_lengths: Vec<u32>,
    pub decode_batch_size: u32,
}

/// [`cute_recoverssm`] at bf16 activations, for a caller without the worklet
/// config.
pub(crate) fn cute_recoverssm_serves(
    gpu_name: &str,
    head_dim: u32,
    conv_width: u32,
    window: u32,
    state_dtype: DType,
) -> bool {
    matches!(compute_capability(gpu_name), Some((10, _)))
        && head_dim == CUTE_RECOVERSSM_HEAD_DIM
        && conv_width == CUTE_RECOVERSSM_CONV_WIDTH
        && window <= CUTE_RECOVERSSM_MAX_WINDOW
        && state_dtype == DType::Bf16
}

/// How one Flash deployment spreads the weights over the GPUs a component
/// spans (a replica, or one pipeline stage).
#[derive(Clone, Debug)]
pub struct Glm53FlashWeightPlacement {
    /// GPUs one replica spans.
    pub gpus: u32,
    /// Pipeline stage of each decoder layer; empty without pipeline
    /// parallelism. Stages are one GPU each.
    pub layer_stages: Vec<u32>,
    /// Ranks the DSA attention heads are cut over.
    pub dsa_tp: u32,
    /// Ranks the KDA heads are cut over.
    pub kda_tp: u32,
    /// Ranks the dense FFN and the shared expert are cut over.
    pub mlp_tp: u32,
    /// Ranks the routed experts are split over by expert (EP).
    pub expert_ep: u32,
    /// Ranks each routed expert is sliced over (MoE TP without EP).
    pub expert_tp: u32,
    /// Ranks the vocabulary of the embedding and LM head is cut over.
    pub vocab_tp: u32,
    /// The KDA recurrent state's element type.
    pub kda_state_dtype: &'static str,
}

impl Glm53FlashWeightPlacement {
    /// vLLM TP: attention, FFN and vocabulary cut over `tp` ranks; experts
    /// split by EP when `expert_parallel`, else sliced.
    pub fn tensor_parallel(tp: u32, expert_parallel: bool) -> Self {
        Self {
            gpus: tp,
            layer_stages: Vec::new(),
            dsa_tp: tp,
            kda_tp: tp,
            mlp_tp: tp,
            expert_ep: if expert_parallel { tp } else { 1 },
            expert_tp: if expert_parallel { 1 } else { tp },
            vocab_tp: tp,
            kda_state_dtype: "fp32",
        }
    }

    /// vLLM DP attention + EP: every rank keeps the whole dense model and
    /// `1 / dp` of the experts; KDA heads cut over groups of `kda_tp` ranks.
    pub fn data_parallel(dp: u32, kda_tp: u32) -> Self {
        Self {
            gpus: dp,
            layer_stages: Vec::new(),
            dsa_tp: 1,
            kda_tp,
            mlp_tp: 1,
            expert_ep: dp,
            expert_tp: 1,
            vocab_tp: 1,
            kda_state_dtype: "fp32",
        }
    }

    /// vLLM PP: one GPU per stage, each holding its layers whole; the
    /// embedding on the first stage, final norm and LM head on the last.
    pub fn pipeline(layer_stages: Vec<u32>) -> Self {
        let stages = layer_stages.iter().max().map_or(1, |s| s + 1);
        Self {
            gpus: stages,
            layer_stages,
            dsa_tp: 1,
            kda_tp: 1,
            mlp_tp: 1,
            expert_ep: 1,
            expert_tp: 1,
            vocab_tp: 1,
            kda_state_dtype: "fp32",
        }
    }

    pub(crate) fn stages(&self) -> u32 {
        self.layer_stages.iter().max().map_or(1, |s| s + 1)
    }

    /// GPUs one component spans: a stage's.
    fn span(&self) -> u32 {
        self.gpus / self.stages()
    }

    pub(crate) fn cut(&self, shards: u32) -> WeightPlacement {
        WeightPlacement::split(shards, self.span() / shards)
    }

    pub(crate) fn whole(&self) -> WeightPlacement {
        WeightPlacement::replicated(self.span())
    }
}

/// A SwiGLU MLP of width `inter`: fused gate/up and down.
pub(crate) fn swiglu(hidden: u64, inter: u64, format: WeightFormat) -> Vec<WeightTensor> {
    vec![
        WeightTensor::matrix("gate_up_proj", 2 * inter, hidden, format),
        WeightTensor::matrix("down_proj", hidden, inter, format),
    ]
}

/// A DFlash2 draft's own weights (`DFlash2DraftModel`), one copy per rank of
/// `ranks` (one TP1 draft per attention DP rank). The draft embeds through and
/// scores with the target's embedding and LM head, so it lists them in
/// `shares_target` rather than keeping its own. Per layer: a Qwen3 sliding-
/// window attention and SwiGLU MLP, each wrapped by a grouped dynamic
/// convolution (a `hidden -> 2·taps·hidden/group` coefficient projection and a
/// learned `[2, taps, hidden]` base); outside them the `fc` fusion of the
/// target's hidden states, its norm, the final norm, and the candidate
/// selector's projection and two `[vocab, rank]` codebooks, read by row.
/// BF16, the checkpoint's dtype.
pub fn dflash2_draft_weights(
    checkpoint: &crate::unison::model::dflash2_draft::checkpoint::Dflash2Checkpoint,
    ranks: u32,
    kv_dtype: &str,
) -> ModelWeights {
    use crate::contract::kv_layout::ModelRole;
    use crate::contract::weight_layout::gqa_attention;
    let f = WeightFormat::Bf16;
    let h = u64::from(checkpoint.hidden_dim);
    let d = u64::from(checkpoint.head_dim);
    let taps = u64::from(checkpoint.conv_taps);
    let conv_n = 2 * taps * (h / u64::from(checkpoint.conv_group_size));
    let everywhere = WeightPlacement::replicated(ranks);
    let attention = AttentionDesc {
        kind: "swa",
        q_heads: checkpoint.num_qo_heads,
        kv_heads: checkpoint.num_kv_heads,
        qk_head_dim: checkpoint.head_dim,
        v_head_dim: checkpoint.head_dim,
        window: Some(checkpoint.sliding_window),
        kv_dtype: kv_dtype.to_string(),
        extra: [(
            "causal",
            "false: block-parallel inside the window".to_string(),
        )]
        .into_iter()
        .collect(),
        ..Default::default()
    };
    let layers = (0..checkpoint.num_draft_layers)
        .map(|index| LayerWeights {
            index,
            kind: "swa+dense_mlp".to_string(),
            attention: attention.clone(),
            components: [
                gqa_attention(
                    h,
                    u64::from(checkpoint.num_qo_heads),
                    u64::from(checkpoint.num_kv_heads),
                    d,
                    f,
                    1,
                    ranks,
                ),
                vec![
                    WeightComponent::new(
                        WeightRole::Attention,
                        vec![
                            WeightTensor::matrix("attention_conv.kernel_projection", conv_n, h, f),
                            WeightTensor::vector("attention_conv.base", 2 * taps * h, f),
                        ],
                    )
                    .placed(everywhere),
                    WeightComponent::new(
                        WeightRole::DenseMlp,
                        [
                            swiglu(h, u64::from(checkpoint.intermediate_dim), f),
                            vec![
                                WeightTensor::matrix("mlp_conv.kernel_projection", conv_n, h, f),
                                WeightTensor::vector("mlp_conv.base", 2 * taps * h, f),
                            ],
                        ]
                        .concat(),
                    )
                    .placed(everywhere),
                    WeightComponent::new(
                        WeightRole::Norms,
                        vec![
                            WeightTensor::vector("input_layernorm", h, f),
                            WeightTensor::vector("post_attention_layernorm", h, f),
                            WeightTensor::vector("q_norm", d, f),
                            WeightTensor::vector("k_norm", d, f),
                        ],
                    )
                    .placed(everywhere),
                ],
            ]
            .concat(),
        })
        .collect();
    let vocab = u64::from(checkpoint.vocab_size);
    let rank = u64::from(checkpoint.selector_rank);
    let outside = vec![
        WeightComponent::new(
            WeightRole::Other,
            vec![
                WeightTensor::matrix("fc", h, u64::from(checkpoint.num_aux_layers) * h, f),
                WeightTensor::matrix("candidate_selector.hidden_projection", rank, h, f),
            ],
        )
        .placed(everywhere),
        WeightComponent::new(
            WeightRole::Norms,
            vec![
                WeightTensor::vector("hidden_norm", h, f),
                WeightTensor::vector("norm", h, f),
            ],
        )
        .placed(everywhere),
        WeightComponent::new(
            WeightRole::Other,
            vec![
                WeightTensor::matrix("candidate_selector.predecessor_codebook", vocab, rank, f),
                WeightTensor::matrix("candidate_selector.successor_codebook", vocab, rank, f),
            ],
        )
        .lookup()
        .placed(everywhere),
    ];
    ModelWeights {
        role: ModelRole::Draft,
        layers,
        outside,
        shares_target: vec![WeightRole::Embedding, WeightRole::LmHead],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::weight_layout::WeightLayout;
    use crate::contract::ArchGroupInput;

    fn config(name: &str) -> Glm53FlashModelCfg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("model/config/{name}.json"));
        Glm53FlashModelCfg::from_json(&path).unwrap()
    }

    fn model_cfg() -> Glm53FlashModelCfg {
        config("glm53_flash")
    }

    fn nvfp4_model_cfg() -> Glm53FlashModelCfg {
        config("glm53_flash_nvfp4")
    }

    fn report(layout: &WeightLayout) -> Value {
        layout.check_placement().unwrap();
        serde_json::to_value(layout.report()).unwrap()
    }

    /// `SSENGINE_PREFILL_KERNELS` is the tuned SSEngine preset's backends file
    /// on the roles it names, on every layer kind that has the role.
    #[test]
    fn ssengine_prefill_kernels_match_the_tuned_engine_file() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml");
        let doc: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let backends = doc["backends"].as_mapping().unwrap();
        let kernels = SSENGINE_PREFILL_KERNELS;
        let expected: [(&str, &[&str]); 5] = [
            (".kda.chunk_prefill", kernels.kda_chunk_prefill),
            (".kda.short_conv_prefill", kernels.kda_conv_prefill),
            (".attn_mhc_post_pre", kernels.mhc_post_pre),
            (".ffn_mhc_post_pre", kernels.mhc_post_pre),
            (".dsa.indexer.topk_prefill", kernels.dsa_topk_prefill),
        ];
        for (suffix, want) in expected {
            let rows: Vec<Vec<String>> = backends
                .iter()
                .filter(|(key, _)| key.as_str().unwrap().ends_with(suffix))
                .map(|(_, value)| serde_yaml::from_value(value.clone()).unwrap())
                .collect();
            assert!(!rows.is_empty(), "no {suffix} role in {}", path.display());
            for row in rows {
                assert_eq!(row, want, "{suffix}");
            }
        }
    }

    #[test]
    fn graph_padding_rounds_up_to_the_next_captured_size() {
        let sizes = [1, 2, 4, 8, 16, 24];
        let padded: Vec<u32> = [1, 3, 5, 16, 17, 24, 25]
            .iter()
            .map(|&t| graph_padded_tokens(&sizes, t))
            .collect();
        assert_eq!(padded, [1, 4, 8, 16, 24, 24, 25]);
        assert_eq!(graph_padded_tokens(&[], 7), 7);
    }

    #[test]
    fn checkpoint_config_parses_to_the_hybrid_schedule() {
        let cfg = model_cfg();
        assert_eq!((cfg.hidden, cfg.num_layers), (4096, 45));
        assert_eq!(cfg.kda_layers.len(), 34);
        assert_eq!(cfg.num_dsa_layers(), 11);
        assert_eq!(cfg.num_moe_layers(), 42);
        assert_eq!(cfg.routed_scaling, (5, 2));
        assert_eq!((cfg.index_topk, cfg.index_kpool), (2048, 4));
    }

    #[test]
    fn hybrid_block_size_follows_vllms_alignment_at_each_tp() {
        // TP1 / TP2 / TP4 / TP8 KDA pages, as the fork's server log derives them.
        assert_eq!(hybrid_block_tokens(4_341_760, 512), 8_576);
        assert_eq!(hybrid_block_tokens(4_341_760 / 2, 512), 4_352);
        assert_eq!(hybrid_block_tokens(4_341_760 / 4, 512), 2_176);
        assert_eq!(hybrid_block_tokens(4_341_760 / 8, 512), 1_152);
    }

    /// The shipped NVFP4 config with its `quantization_config` edited.
    fn nvfp4_config_with(edit: impl FnOnce(&mut Value)) -> Result<Glm53FlashModelCfg> {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash_nvfp4.json");
        let mut root: Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        edit(root.get_mut("quantization_config").unwrap());
        Glm53FlashModelCfg::from_value(&root)
    }

    fn ignore_list(quant: &mut Value) -> &mut Vec<Value> {
        quant["ignore"].as_array_mut().unwrap()
    }

    #[test]
    fn nvfp4_ignore_list_must_match_the_modeled_bf16_set() {
        let error = |edit: fn(&mut Value)| nvfp4_config_with(edit).unwrap_err().to_string();
        assert!(nvfp4_config_with(|_| {}).is_ok());
        // One layer's attention converted to FP4 is not modeled.
        let msg = error(|q| {
            ignore_list(q).retain(|e| e != "model.language_model.layers.7.self_attn*");
        });
        assert!(msg.contains("layer 7 self_attn*"), "{msg}");
        // Nor one MoE layer's shared expert.
        let msg = error(|q| {
            ignore_list(q).retain(|e| e != "model.language_model.layers.30.mlp.shared_experts*");
        });
        assert!(msg.contains("layer 30 mlp.gate"), "{msg}");
        // A whole body layer left BF16, or a dense layer's FFN, is refused.
        for entry in [
            "model.language_model.layers.0*",
            "model.language_model.layers.1.mlp*",
            "model.language_model.layers.12.mlp.experts*",
            "model.language_model.layers.1.mlp.gate",
        ] {
            let msg = nvfp4_config_with(|q| ignore_list(q).push(entry.into()))
                .unwrap_err()
                .to_string();
            assert!(msg.contains(entry), "{entry}: {msg}");
        }
        // MTP layers past num_hidden_layers may be ignored whole.
        assert!(nvfp4_config_with(|q| ignore_list(q).push("model.layers.46*".into())).is_ok());
        let msg = error(|q| q["config_groups"]["group_0"]["weights"]["group_size"] = 32.into());
        assert!(msg.contains("16-element groups"), "{msg}");
        let msg = error(|q| q["kv_cache_scheme"]["num_bits"] = 16.into());
        assert!(msg.contains("8-bit KV cache"), "{msg}");
    }

    #[test]
    fn nvfp4_checkpoint_runs_fp4_dense_and_routed_and_a_bf16_shared_expert() {
        let model = nvfp4_model_cfg();
        assert_eq!(model.quant, Glm53FlashQuant::Nvfp4);
        assert_eq!(model_cfg().quant, Glm53FlashQuant::Fp8Block);
        // Same graph dimensions: only quantization_config differs.
        assert_eq!(
            Glm53FlashModelCfg {
                quant: Glm53FlashQuant::Fp8Block,
                ..model.clone()
            },
            model_cfg()
        );
    }

    #[test]
    fn normalize_splits_the_mixed_capture_shape() {
        let input = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![ArchGroupInput {
                batch_tokens: 2048,
                prefill_tokens: 2019,
                decode_tokens: 29,
                prefill_chunk_pairs: vec![(0, 2019)],
                decode_kv_lens: vec![3000; 29],
                total_kv_len: 0,
            }],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        let batch = normalize_input(&input, 8192, &[]).unwrap();
        assert_eq!((batch.total_tokens, batch.request_count), (2048, 30));
        assert_eq!(batch.kda.prefill_sequence_lengths, [2019]);
        assert_eq!(batch.kda.decode_batch_size, 29);
        assert_eq!(batch.dsa.decode_kv_lens.len(), 29);
        let mut bad = input.clone();
        bad.groups[0].decode_kv_lens = vec![9000; 29];
        assert!(normalize_input(&bad, 8192, &[]).is_err());
    }

    #[test]
    fn a_bf16_sm100_verify_runs_the_fused_conv_verify_and_others_fall_back() {
        // can_use_cute_recoverssm: SM10x, bf16 state and activations, a
        // window up to 8. Anything else keeps the Triton conv + verify.
        let model = model_cfg();
        let serves = |gpu_name: &str, window: u32, state_dtype: DType| {
            cute_recoverssm_serves(
                gpu_name,
                model.kda_head_dim,
                model.short_conv_kernel_size,
                window,
                state_dtype,
            )
        };
        assert!(serves("NVIDIA B200", 8, DType::Bf16));
        assert!(!serves("NVIDIA B200", 8, DType::Fp32));
        assert!(!serves("NVIDIA H100 80GB HBM3", 8, DType::Bf16));
        assert!(!serves("NVIDIA B200", 9, DType::Bf16));
    }

    #[test]
    fn every_placement_holds_the_same_model() {
        let model = model_cfg();
        let mut stages = vec![0; 12];
        stages.extend([1; 11].iter().chain(&[2; 11]).chain(&[3; 11]));
        for placement in [
            Glm53FlashWeightPlacement::tensor_parallel(4, true),
            Glm53FlashWeightPlacement::tensor_parallel(4, false),
            Glm53FlashWeightPlacement::data_parallel(8, 2),
            Glm53FlashWeightPlacement::pipeline(stages.clone()),
        ] {
            let summary = &report(&model.weight_layout(&placement))["models"][0]["summary"];
            // model.work's count of the same checkpoint (MTP layer excluded).
            assert_eq!(summary["params"], 313_326_811_966u64, "{placement:?}");
            assert_eq!(summary["active_params_per_token"], 17_376_721_726u64);
        }
    }

    #[test]
    fn expert_tp_slices_each_expert_and_ep_splits_the_bank() {
        let model = model_cfg();
        let bank = |placement| {
            report(&model.weight_layout(&placement))["models"][0]["decode_reads"]["expert_banks"][0]
                .clone()
        };
        let ep = bank(Glm53FlashWeightPlacement::tensor_parallel(4, true));
        let tp = bank(Glm53FlashWeightPlacement::tensor_parallel(4, false));
        assert_eq!(
            (ep["experts_per_gpu"].clone(), tp["experts_per_gpu"].clone()),
            (72.into(), 288.into())
        );
        let ratio = ep["bytes_per_expert_per_gpu"].as_f64().unwrap()
            / tp["bytes_per_expert_per_gpu"].as_f64().unwrap();
        assert_eq!(ratio, 4.0);
        assert_eq!(ep["layers"], 42);
    }

    #[test]
    fn layers_name_their_mechanism_and_the_dense_prefix() {
        let model = nvfp4_model_cfg();
        let report = report(&model.weight_layout(&Glm53FlashWeightPlacement::data_parallel(8, 1)));
        let layers = &report["models"][0]["layers"];
        assert_eq!(report["models"][0]["summary"]["majority_kind"], "kda+moe");
        assert_eq!(layers[0]["kind"], "kda+dense_mlp");
        assert_eq!(layers[3]["kind"], "dsa+moe");
        assert_eq!(layers[3]["attention"]["indexer"]["top_k"], 2048);
        assert_eq!(
            layers[3]["differs_from_majority"][0],
            "attention dsa (majority kda)"
        );
        assert_eq!(layers[4]["differs_from_majority"], serde_json::json!([]));
    }

    #[test]
    fn the_dflash2_draft_shares_the_targets_vocabulary_tables() {
        let model = nvfp4_model_cfg();
        let draft = dflash2_draft_weights(
            &crate::unison::model::dflash2_draft::checkpoint::GLM53_FLASH_DFLASH2,
            8,
            "fp8_e4m3",
        );
        let layout = model
            .weight_layout(&Glm53FlashWeightPlacement::data_parallel(8, 1))
            .with_draft(draft);
        let report = report(&layout);
        let draft = &report["models"][1];
        assert_eq!(
            draft["shares_target"],
            serde_json::json!(["embedding", "lm_head"])
        );
        assert_eq!(draft["summary"]["layers"], 5);
        assert!(draft["by_role"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["role"] != "embedding" && row["role"] != "lm_head"));
    }
}
