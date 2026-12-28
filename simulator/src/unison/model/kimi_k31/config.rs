//! The Kimi K3.1 target and draft configs, the deployment parameters and the KV cache layout.

use crate::common::Fabric;
use crate::contract::kv_layout::{
    ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvElements, KvPrecision, ModelRole,
};
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

/// Rows per rank up to which the shared experts overlap the routed path on the
/// aux stream (vLLM `shared_experts.py`, as in the GLM-5.3 graphs).
pub const SHARED_STREAM_TOKENS: u32 = 256;

/// Token alignment of vLLM's packed hybrid block row: the 64-token kernel page
/// of the sparse MLA / indexer caches and the KDA prefill checkpoint grid.
pub(crate) const HYBRID_BLOCK_ALIGNMENT_TOKENS: u64 = 64;

/// The TP the packed block is rounded at (`dsa_cache._PD_REFERENCE_TP`), so
/// block sizes of different TPs stay divisible.
pub(crate) const HYBRID_BLOCK_REFERENCE_TP: u64 = 16;

/// MLA latent cache page (fp8 `kv_lora_rank + rope`) and the MXFP4 indexer
/// key with its scales and pad, bytes per token per MLA layer. 646 is
/// calibrated against the B200 capture's `Extended KV cache to 1482 blocks
/// (32.87 GiB)` over 24-layer blocks.
pub const MLA_BYTES_PER_TOKEN_PER_LAYER: u64 = 646;

#[derive(Clone, Debug)]
pub struct KimiK31ModelCfg {
    pub hidden: u32,
    pub num_layers: u32,
    pub vocab_size: u32,
    pub intermediate_size: u32,
    pub first_k_dense_replace: u32,
    pub kda_num_heads: u32,
    pub kda_head_dim: u32,
    pub conv_kernel_size: u32,
    /// 0-based MLA + DSA layers.
    pub mla_layers: Vec<u32>,
    pub num_attention_heads: u32,
    pub q_lora_rank: u32,
    pub kv_lora_rank: u32,
    pub qk_nope_head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub v_head_dim: u32,
    pub index_num_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub num_experts: u32,
    pub experts_per_token: u32,
    pub moe_intermediate_size: u32,
    pub latent_size: u32,
    pub num_shared_experts: u32,
    /// The routed experts' GEMM1 activation as the profiler's
    /// `gated_activation` arg spells it: `hidden_act = "situ"` gives
    /// `situ:beta=<activation_situ_beta>,linear_beta=<activation_situ_linear_beta>`,
    /// what vLLM's TRT-LLM NVFP4 experts pass; `"silu"` leaves it unset (SwiGLU).
    pub routed_gated_activation: Option<String>,
}

/// `gated_activation` for the routed experts: vLLM's `TrtLlmNvFp4ExpertsBase`
/// maps `hidden_act = "situ"` to FlashInfer `ActivationType.Situ` with
/// `gemm1_alpha = activation_situ_beta`, `gemm1_beta = activation_situ_linear_beta`
/// (both asserted > 0), and SiLU to the default SwiGLU.
pub(crate) fn routed_gated_activation(cfg: &Value) -> Result<Option<String>> {
    match cfg
        .get("hidden_act")
        .and_then(Value::as_str)
        .unwrap_or("silu")
    {
        "silu" => Ok(None),
        "situ" => {
            let f = |key: &str| -> Result<f64> {
                let v = cfg
                    .get(key)
                    .and_then(Value::as_f64)
                    .with_context(|| format!("SiTU needs a numeric `{key}`"))?;
                ensure!(
                    v > 0.0,
                    "`{key}` must be > 0 for the TRT-LLM SiTuGlu kernel"
                );
                Ok(v)
            };
            Ok(Some(format!(
                "situ:beta={},linear_beta={}",
                f("activation_situ_beta")?,
                f("activation_situ_linear_beta")?
            )))
        }
        other => anyhow::bail!("Kimi-K3.1 hidden_act {other:?}: only silu and situ are supported"),
    }
}

impl KimiK31ModelCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading Kimi-K3.1 config {}", path.display()))?;
        Self::from_value(&serde_json::from_str(&text)?)
    }

    pub fn from_value(root: &Value) -> Result<Self> {
        let cfg = root.get("text_config").unwrap_or(root);
        let u = |obj: &Value, key: &str| -> Result<u32> {
            let v = obj
                .get(key)
                .and_then(Value::as_u64)
                .with_context(|| format!("Kimi-K3.1 config field `{key}` must be an integer"))?;
            Ok(u32::try_from(v)?)
        };
        let model_type = cfg.get("model_type").and_then(Value::as_str).unwrap_or("");
        ensure!(
            model_type == "kimi_linear",
            "Kimi-K3.1 arches need a kimi_linear text config, got {model_type:?}"
        );
        let linear = cfg
            .get("linear_attn_config")
            .context("needs linear_attn_config")?;
        let dsa = cfg.get("dsa_config").context("needs dsa_config")?;
        let num_layers = u(cfg, "num_hidden_layers")?;
        let one_based = |obj: &Value, key: &str| -> Result<Vec<u32>> {
            obj.get(key)
                .and_then(Value::as_array)
                .with_context(|| format!("`{key}` must be a list"))?
                .iter()
                .map(|v| {
                    let layer = v.as_u64().context("layer ids are integers")? as u32;
                    ensure!(
                        (1..=num_layers).contains(&layer),
                        "layer {layer} out of range"
                    );
                    Ok(layer - 1)
                })
                .collect()
        };
        let mla_layers = one_based(linear, "full_attn_layers")?;
        let kda_layers = one_based(linear, "kda_layers")?;
        ensure!(
            mla_layers == one_based(dsa, "dsa_layers")?,
            "every full-attention layer must be a DSA layer"
        );
        ensure!(
            mla_layers.len() + kda_layers.len() == num_layers as usize,
            "KDA and MLA layers must cover the model"
        );
        ensure!(
            cfg.get("mla_use_nope").and_then(Value::as_bool) == Some(true)
                && u(dsa, "index_rope_dim")? == 0,
            "the modeled MLA is the NoPE variant with a rope-free indexer"
        );
        let model = Self {
            hidden: u(cfg, "hidden_size")?,
            num_layers,
            vocab_size: u(cfg, "vocab_size")?,
            intermediate_size: u(cfg, "intermediate_size")?,
            first_k_dense_replace: u(cfg, "first_k_dense_replace")?,
            kda_num_heads: u(linear, "num_heads")?,
            kda_head_dim: u(linear, "head_dim")?,
            conv_kernel_size: u(linear, "short_conv_kernel_size")?,
            mla_layers,
            num_attention_heads: u(cfg, "num_attention_heads")?,
            q_lora_rank: u(cfg, "q_lora_rank")?,
            kv_lora_rank: u(cfg, "kv_lora_rank")?,
            qk_nope_head_dim: u(cfg, "qk_nope_head_dim")?,
            qk_rope_head_dim: u(cfg, "qk_rope_head_dim")?,
            v_head_dim: u(cfg, "v_head_dim")?,
            index_num_heads: u(dsa, "index_num_heads")?,
            index_head_dim: u(dsa, "index_head_dim")?,
            index_topk: u(dsa, "index_topk")?,
            num_experts: u(cfg, "num_experts")?,
            experts_per_token: u(cfg, "num_experts_per_token")?,
            moe_intermediate_size: u(cfg, "moe_intermediate_size")?,
            latent_size: u(cfg, "routed_expert_hidden_size")?,
            num_shared_experts: u(cfg, "num_shared_experts")?,
            routed_gated_activation: routed_gated_activation(cfg)?,
        };
        ensure!(
            model.first_k_dense_replace == 1 && !model.mla_layers.contains(&0),
            "the modeled schedule has one dense KDA layer 0"
        );
        Ok(model)
    }

    pub fn num_moe_layers(&self) -> u32 {
        self.num_layers - self.first_k_dense_replace
    }

    pub(crate) fn kda_moe_layers(&self) -> Vec<u32> {
        (self.first_k_dense_replace..self.num_layers)
            .filter(|l| !self.mla_layers.contains(l))
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct KimiDsparkCfg {
    pub num_layers: u32,
    pub hidden: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub intermediate_size: u32,
    pub sliding_window: u32,
    pub block_size: u32,
    pub num_aux_layers: u32,
    pub markov_rank: u32,
    pub vocab_size: u32,
}

impl KimiDsparkCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading DSpark config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)?;
        let layer = root
            .get("transformer_layer_config")
            .context("DSpark config needs transformer_layer_config")?;
        let u = |obj: &Value, key: &str| -> Result<u32> {
            Ok(obj
                .get(key)
                .and_then(Value::as_u64)
                .with_context(|| format!("DSpark config field `{key}` must be an integer"))?
                as u32)
        };
        Ok(Self {
            num_layers: u(layer, "num_hidden_layers")?,
            hidden: u(layer, "hidden_size")?,
            num_heads: u(layer, "num_attention_heads")?,
            num_kv_heads: u(layer, "num_key_value_heads")?,
            head_dim: u(layer, "head_dim")?,
            intermediate_size: u(layer, "intermediate_size")?,
            sliding_window: u(layer, "sliding_window")?,
            block_size: u(&root, "block_size")?,
            num_aux_layers: root
                .get("aux_hidden_state_layer_ids")
                .and_then(Value::as_array)
                .context("aux_hidden_state_layer_ids")?
                .len() as u32,
            markov_rank: u(&root, "markov_rank")?,
            vocab_size: u(&root, "draft_vocab_size")?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct KimiK31Parallel {
    pub tp_size: u16,
    pub dp_size: u16,
    pub gpu_name: String,
    /// Fabric of the EP exchange when `dp_size > 1` (the two B200 nodes:
    /// InfiniBand).
    pub ep_fabric: Fabric,
    pub max_model_len: u32,
    /// Token sizes of the captured graphs (piecewise prefill and FULL decode
    /// share one token grid here).
    pub cudagraph_capture_sizes: Vec<u32>,
    pub draft_tokens: u32,
    /// vLLM `attention_config.sparse_mla_shard_q_min_tokens`.
    pub shard_q_min_tokens: u32,
    pub backends: KimiK31Backends,
}

impl KimiK31Parallel {
    pub(crate) fn ep_size(&self) -> u16 {
        self.tp_size * self.dp_size
    }

    /// The most rows one step runs: the largest captured graph, at least 4096.
    pub(crate) fn max_step_rows(&self) -> u32 {
        self.cudagraph_capture_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(4096)
            .max(4096)
    }

    pub(crate) fn sequence_parallel(&self) -> bool {
        self.dp_size > 1
    }
}

/// vLLM's hybrid attention block for Kimi K3 (`_align_hybrid_block_size` ->
/// `kimi_k3/common/dsa_cache.packed_dsa_block_size`). A block row holds every
/// MLA layer's fp8 latent + MXFP4 indexer page and fits as many per-rank KDA
/// states (fp32 conv window of `conv - 1 + num_spec` steps plus the fp32 SSM
/// state) as there are MLA layers. The KDA state shards with TP and the row
/// does not, so the block is rounded at the reference TP and scaled by
/// `reference / tp`: 768 tokens at TP16 and 1536 at TP8, as the captures log
/// (`Setting attention block size to N tokens`).
pub fn hybrid_block_tokens(model: &KimiK31ModelCfg, draft: &KimiDsparkCfg, tp: u32) -> u32 {
    let tp = u64::from(tp.max(1));
    let mla = model.mla_layers.len() as u64;
    let kda = u64::from(model.num_layers) - mla;
    let states_per_row = kda.div_ceil(kda.div_ceil(mla.max(1)).max(1));
    let heads = u64::from(model.kda_num_heads);
    let hd = u64::from(model.kda_head_dim);
    let num_spec = u64::from(draft.block_size);
    let conv = 3 * heads * hd / tp * (u64::from(model.conv_kernel_size) - 1 + num_spec) * 4;
    let ssm = heads / tp * hd * hd * 4;
    let row_bytes_per_token = mla * MLA_BYTES_PER_TOKEN_PER_LAYER;
    let reference_tp = lcm_u64(HYBRID_BLOCK_REFERENCE_TP, tp);
    let units = (states_per_row * (conv + ssm) * tp)
        .div_ceil(HYBRID_BLOCK_ALIGNMENT_TOKENS * reference_tp * row_bytes_per_token);
    u32::try_from(HYBRID_BLOCK_ALIGNMENT_TOKENS * units * (reference_tp / tp))
        .expect("hybrid block size exceeds u32")
}

pub(crate) fn lcm_u64(a: u64, b: u64) -> u64 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

/// One request's cache on the replica, as vLLM's hybrid manager pages it with
/// a [`hybrid_block_tokens`] block: the 24 MLA layers' fp8 latent + MXFP4
/// index pages replicated on every attention rank; the KDA state (fp32 SSM +
/// conv window) split over the TP heads, held as one block per KDA KV-cache
/// group (ceil(69 / 24) = 3) per request; the draft's five sliding-window
/// layers as their own group, one window per request.
pub fn kv_cache_layout(
    model: &KimiK31ModelCfg,
    draft: &KimiDsparkCfg,
    parallel: &KimiK31Parallel,
) -> KvCacheLayout {
    let tp = u32::from(parallel.tp_size);
    let mla = model.mla_layers.len() as u64;
    let kda = u64::from(model.num_layers) - mla;
    let block_tokens = hybrid_block_tokens(model, draft, tp);
    let block_bytes = mla * u64::from(block_tokens) * MLA_BYTES_PER_TOKEN_PER_LAYER;
    let kda_groups = kda.div_ceil(mla.max(1));
    let heads = u64::from(model.kda_num_heads);
    let hd = u64::from(model.kda_head_dim);
    let ssm = heads * hd * hd * 4;
    let conv = 3 * heads * hd * u64::from(model.conv_kernel_size - 1) * 4;
    let draft_kv_per_token =
        u64::from(draft.num_layers) * 2 * u64::from(draft.num_kv_heads) * u64::from(draft.head_dim);
    // The page: the fp8 latent (`kv_lora_rank + rope`, 576 B), the MXFP4
    // index key (128 e2m1 values and four ue8m0 scales, 68 B) and 2 B of pad.
    let mla_precision = KvPrecision::mixed(&[
        ("latent", KvElements::plain(ElementType::Fp8E4m3)),
        (
            "index key",
            KvElements::block_scaled(ElementType::Fp4E2m1, ElementType::Ue8m0, 32),
        ),
    ]);
    let kda_precision = KvPrecision::mixed(&[
        ("ssm state", KvElements::plain(ElementType::Fp32)),
        ("conv window", KvElements::plain(ElementType::Fp32)),
    ]);
    let mut layout = KvCacheLayout::new()
        .with_part(
            KvCachePart::per_token("mla", mla * MLA_BYTES_PER_TOKEN_PER_LAYER, mla_precision)
                .replicated(tp),
        )
        .with_part(
            KvCachePart::per_request("kda", kda * (ssm + conv), kda_precision)
                .padded_to(u64::from(tp) * kda_groups * block_bytes)
                .sharded(tp),
        );
    layout = layout.with_part(
        KvCachePart::sliding_window(
            "dspark_draft",
            draft.sliding_window,
            draft_kv_per_token,
            KvPrecision::FP8_E4M3,
        )
        .held_by(ModelRole::Draft)
        .sharded(tp),
    );
    layout.with_engine(EngineOverhead {
        block_tokens: Some(block_tokens),
        fixed_device_bytes: u64::from(tp) * block_bytes,
    })
}

/// The backends every Kimi-K3.1 sublayer takes. A run config's `backends`
/// map may override any role.
#[derive(Clone, Debug)]
pub struct KimiK31Backends {
    pub bf16_gemm: Vec<&'static str>,
    pub mxfp8_gemm: Vec<&'static str>,
    pub elementwise: Vec<&'static str>,
    pub rms_norm: Vec<&'static str>,
    pub act: Vec<&'static str>,
    pub conv_decode: Vec<&'static str>,
    pub conv_prefill: Vec<&'static str>,
    pub kda_verify: Vec<&'static str>,
    pub kda_prefill: Vec<&'static str>,
    pub gated_norm: Vec<&'static str>,
    pub q_absorb: Vec<&'static str>,
    pub v_up: Vec<&'static str>,
    pub index_cache_append: Vec<&'static str>,
    pub index_decode_logits: Vec<&'static str>,
    pub index_decode_topk: Vec<&'static str>,
    /// Decode top-k above the cooperative kernel's row ceiling, run eagerly.
    pub index_decode_topk_persistent: Vec<&'static str>,
    /// Decode top-k above the cooperative ceiling, replayed from a full graph.
    pub index_decode_topk_graph: Vec<&'static str>,
    pub index_prefill_logits: Vec<&'static str>,
    pub index_prefill_topk: Vec<&'static str>,
    pub mla_cache_append: Vec<&'static str>,
    pub static_quant: Vec<&'static str>,
    pub sparse_attention: Vec<&'static str>,
    pub sparse_prefill: Vec<&'static str>,
    pub shard_q: Vec<&'static str>,
}

impl Default for KimiK31Backends {
    fn default() -> Self {
        Self {
            bf16_gemm: vec!["torch_linear_vllm"],
            mxfp8_gemm: vec!["flashinfer_mxfp8"],
            // Glue between compiled ops runs as Inductor-fused Triton kernels.
            elementwise: vec!["triton_vllm"],
            rms_norm: vec!["vllm_cuda"],
            act: vec!["vllm_cuda"],
            conv_decode: vec!["vllm_triton"],
            conv_prefill: vec!["vllm_triton"],
            kda_verify: vec!["vllm_triton"],
            kda_prefill: vec!["flashkda"],
            gated_norm: vec!["vllm_fla_triton"],
            q_absorb: vec!["torch_mla_q_absorb_nope128_rope64"],
            v_up: vec!["torch_mla_v_up_v128_unpadded"],
            index_cache_append: vec!["vllm_cuda"],
            index_decode_logits: vec!["deepgemm_fp8"],
            // vLLM `indexer_topk.py` picks the decode top-k by row count:
            // cooperative_topk up to 64 rows, persistent_topk above.
            index_decode_topk: vec!["vllm_cuda_cooperative"],
            index_decode_topk_persistent: vec!["vllm_cuda"],
            index_decode_topk_graph: vec!["vllm_cuda_graph"],
            index_prefill_logits: vec!["deepgemm_fp8"],
            index_prefill_topk: vec!["vllm_cuda"],
            mla_cache_append: vec!["vllm_cuda"],
            static_quant: vec!["vllm_cuda"],
            sparse_attention: vec!["flashinfer_trtllm_fp8"],
            sparse_prefill: vec!["flashinfer_trtllm_fp8"],
            shard_q: vec!["vllm_symm_mem"],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> KimiK31ModelCfg {
        let root = env!("CARGO_MANIFEST_DIR");
        KimiK31ModelCfg::from_json(&Path::new(root).join("model/config/kimi_k31_pro_nvfp4.json"))
            .unwrap()
    }

    #[test]
    fn checkpoint_parses_to_the_hybrid_schedule() {
        let m = model();
        assert_eq!(m.num_layers, 93);
        assert_eq!(m.mla_layers.len(), 24);
        assert_eq!(m.mla_layers[0], 3);
        assert_eq!(*m.mla_layers.last().unwrap(), 92);
        assert_eq!(m.kda_moe_layers().len(), 68);
        assert_eq!(m.latent_size, 3584);
        assert_eq!(m.num_moe_layers(), 92);
    }

    #[test]
    fn routed_experts_take_the_checkpoint_situ() {
        // config.json: hidden_act = "situ", activation_situ_beta = 4.0,
        // activation_situ_linear_beta = 25.0; vLLM passes them to the TRT-LLM
        // NVFP4 experts as gemm1_alpha / gemm1_beta (ActivationType.Situ).
        assert_eq!(
            model().routed_gated_activation.as_deref(),
            Some("situ:beta=4,linear_beta=25")
        );
        let mut v: Value = serde_json::from_str(
            &std::fs::read_to_string(
                Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/kimi_k31_pro_nvfp4.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let cfg = v.get_mut("text_config").unwrap();
        cfg["hidden_act"] = Value::from("silu");
        assert_eq!(routed_gated_activation(cfg).unwrap(), None);
        cfg["hidden_act"] = Value::from("gelu");
        assert!(routed_gated_activation(cfg).is_err());
    }

    #[test]
    fn draft_config_parses() {
        let root = env!("CARGO_MANIFEST_DIR");
        let d = KimiDsparkCfg::from_json(
            &Path::new(root).join("model/config/kimi_k31_pro_dspark.json"),
        )
        .unwrap();
        assert_eq!(
            (
                d.num_layers,
                d.hidden,
                d.num_heads,
                d.num_kv_heads,
                d.head_dim
            ),
            (5, 7168, 96, 16, 64)
        );
        assert_eq!((d.block_size, d.markov_rank, d.num_aux_layers), (7, 512, 5));
    }

    #[test]
    fn hybrid_block_matches_the_logged_attention_block_size() {
        // vLLM: "Setting attention block size to 768 tokens" on GB200 TP16 and
        // "... 1536 tokens" on B200 TP8 (DP2), both with DSpark k=7.
        let root = env!("CARGO_MANIFEST_DIR");
        let d = KimiDsparkCfg::from_json(
            &Path::new(root).join("model/config/kimi_k31_pro_dspark.json"),
        )
        .unwrap();
        let m = model();
        assert_eq!(hybrid_block_tokens(&m, &d, 16), 768);
        assert_eq!(hybrid_block_tokens(&m, &d, 8), 1536);
    }
}
