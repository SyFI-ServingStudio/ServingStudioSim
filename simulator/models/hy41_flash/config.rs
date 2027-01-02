//! The checkpoint's `config.json`, as far as it changes what is launched.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use model_shared::spec::{CheckpointFormat, ModelSpec};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct JsonConfig {
    text_config: JsonTextConfig,
    dfly_num_hidden_layers: u32,
    dfly_block_size: u32,
    dfly_intermediate_size: u32,
    dfly_logit_correction_rank: u32,
    dfly_logit_correction_intermediate_size: u32,
    dfly_logit_correction_num_slots: u32,
    dfly_mtp_fusion: String,
    dfly_attn_post_proj_norm: bool,
    dfly_enable_hidden_correction: bool,
    dfly_enable_logit_correction: bool,
    dfly_enable_ihc: bool,
    dfly_enable_lm_head_fp32: bool,
    dfly_has_own_lm_head: bool,
    dfly_target_kv_layers: Vec<u32>,
    dfly_target_index_layer: Vec<u32>,
    dfly_target_index_topk: u32,
}

#[derive(Debug, Deserialize)]
struct JsonTextConfig {
    hidden_size: u32,
    num_hidden_layers: u32,
    layer_types: Vec<String>,
    vocab_size: u32,
    max_position_embeddings: u32,
    hc_mult: u32,
    enable_ihc: bool,
    sandwich_norm: bool,
    enable_lm_head_fp32: bool,
    num_attention_heads: u32,
    swa_num_attention_heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    swa_qk_nope_head_dim: u32,
    swa_qk_rope_head_dim: u32,
    swa_v_head_dim: u32,
    gating_type: String,
    sliding_window: u32,
    index_topk: u32,
    compressed_indexer_compress_ratio: u32,
    compressed_indexer_group_topk: u32,
    compressed_indexer_head_dim: u32,
    compressed_indexer_num_attention_heads: u32,
    first_k_dense_replace: u32,
    intermediate_size: u32,
    moe_intermediate_size: u32,
    routed_expert_hidden_size: u32,
    n_routed_experts: u32,
    n_shared_experts: u32,
    num_experts_per_tok: u32,
    n_group: u32,
    topk_group: u32,
    routed_scaling_factor: f64,
    engram_layer_ids: Vec<u32>,
    engram_n_embed_per_ngram: u32,
    engram_n_head_per_ngram: u32,
    engram_vocab_size: Vec<u64>,
}

/// How a layer chooses the tokens it attends to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKind {
    /// The tokens of the best pools of the index (`deepseek_sparse_attention`).
    Index,
    /// The last `sliding_window` tokens (`sliding_attention`).
    Window,
}

/// The pooled token index of an [`AttentionKind::Index`] layer.
#[derive(Clone, Debug)]
pub struct IndexCfg {
    pub heads: u32,
    pub head_dim: u32,
    pub tokens_per_pool: u32,
    /// Pools a row reads, its own included.
    pub pools: u32,
}

/// The DFly draft: dense layers over the target's KV, and a low-rank correction of each slot's logits by the token drafted before it.
#[derive(Clone, Debug)]
pub struct DraftCfg {
    pub num_layers: u32,
    /// Rows of a verification: the committed token and the drafts.
    pub block_size: u32,
    pub intermediate_size: u32,
    pub correction_rank: u32,
    pub correction_intermediate_size: u32,
    /// Slots at the front of a block that take in the target's last hidden state.
    pub fused_slots: u32,
    /// Target layers whose KV the draft layers read, and whose selected tokens one table for all draft layers is made of.
    pub target_layers: Vec<u32>,
    /// Tokens of the target's selection a draft row reads.
    pub selected_tokens: u32,
}

#[derive(Clone, Debug)]
pub struct Hy41FlashCfg {
    pub hidden_size: u32,
    pub layer_kinds: Vec<AttentionKind>,
    pub vocab_size: u32,
    pub max_position_embeddings: u32,
    pub hc_mult: u32,
    pub index_attention_heads: u32,
    pub window_attention_heads: u32,
    pub q_lora_rank: u32,
    pub kv_lora_rank: u32,
    pub qk_nope_head_dim: u32,
    pub rope_dim: u32,
    pub v_head_dim: u32,
    pub sliding_window: u32,
    pub index_topk: u32,
    pub index: IndexCfg,
    /// Leading layers with a dense MLP instead of experts.
    pub dense_layers: u32,
    pub intermediate_size: u32,
    pub moe_intermediate_size: u32,
    /// Width the routed experts work in.
    pub expert_hidden_size: u32,
    pub num_experts: u32,
    pub num_shared_experts: u32,
    pub top_k: u32,
    pub routed_scaling_factor: f64,
    /// Layers, counted from 0, that first add an Engram entry to the streams.
    pub engram_layers: Vec<u32>,
    /// Hash columns of one Engram layer and the width of each column's entry.
    pub engram_columns: u32,
    pub engram_column_dim: u32,
    /// Rows of one Engram layer's table, over all columns.
    pub engram_table_rows: u64,
    pub draft: DraftCfg,
}

impl Hy41FlashCfg {
    pub fn from_json(spec: &ModelSpec) -> Result<Self> {
        spec.require_full_depth()?;
        spec.require_weights(CheckpointFormat::Nvfp4)?;
        let path = Path::new(&spec.model_config);
        let text = std::fs::read_to_string(path).with_context(|| format!("reading the Hy4.1-flash config {}", path.display()))?;
        let raw: JsonConfig = serde_json::from_str(&text).with_context(|| format!("parsing the Hy4.1-flash config {}", path.display()))?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: JsonConfig) -> Result<Self> {
        let text = raw.text_config;
        // Options that change the forward, and that only these values were captured with.
        for (name, holds) in [
            ("enable_ihc", text.enable_ihc),
            ("sandwich_norm", text.sandwich_norm),
            ("enable_lm_head_fp32", text.enable_lm_head_fp32),
            ("gating_type elementwise", text.gating_type == "elementwise"),
            ("n_group = topk_group = 1", (text.n_group, text.topk_group) == (1, 1)),
            ("one head shape for both attention kinds", (text.qk_nope_head_dim, text.qk_rope_head_dim, text.v_head_dim)
                == (text.swa_qk_nope_head_dim, text.swa_qk_rope_head_dim, text.swa_v_head_dim)),
            ("dfly_attn_post_proj_norm", raw.dfly_attn_post_proj_norm),
            ("dfly_mtp_fusion fuse012", raw.dfly_mtp_fusion == "fuse012"),
            ("dfly_enable_logit_correction", raw.dfly_enable_logit_correction),
            ("no dfly_enable_hidden_correction", !raw.dfly_enable_hidden_correction),
            ("no dfly_enable_ihc", !raw.dfly_enable_ihc),
            ("no dfly_enable_lm_head_fp32", !raw.dfly_enable_lm_head_fp32),
            ("no dfly_has_own_lm_head", !raw.dfly_has_own_lm_head),
            ("one list of target layers for the draft's KV and index", raw.dfly_target_kv_layers == raw.dfly_target_index_layer),
            ("a target layer per draft layer", raw.dfly_target_kv_layers.len() == raw.dfly_num_hidden_layers as usize),
            ("a correction slot per draft", raw.dfly_logit_correction_num_slots + 1 == raw.dfly_block_size),
        ] {
            ensure!(holds, "the Hy4.1-flash program needs {name}");
        }
        let layer_kinds = text.layer_types.iter().map(|kind| match kind.as_str() {
            "deepseek_sparse_attention" => Ok(AttentionKind::Index),
            "sliding_attention" => Ok(AttentionKind::Window),
            other => anyhow::bail!("unknown layer type {other}"),
        }).collect::<Result<Vec<_>>>()?;
        ensure!(layer_kinds.len() == text.num_hidden_layers as usize, "{} layer_types for {} layers", layer_kinds.len(), text.num_hidden_layers);
        ensure!(text.compressed_indexer_group_topk * text.compressed_indexer_compress_ratio == text.index_topk,
            "{} pools of {} tokens are not index_topk {}", text.compressed_indexer_group_topk, text.compressed_indexer_compress_ratio, text.index_topk);
        ensure!(raw.dfly_target_kv_layers.iter().all(|&layer| layer_kinds.get(layer as usize) == Some(&AttentionKind::Index)),
            "the draft reads the selections of layers {:?}, which are not all index layers", raw.dfly_target_kv_layers);
        ensure!(text.engram_layer_ids.iter().all(|&id| (2..=text.num_hidden_layers).contains(&id)),
            "engram_layer_ids {:?} count layers from 1, and the first layer has none", text.engram_layer_ids);
        Ok(Self {
            hidden_size: text.hidden_size,
            layer_kinds,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            hc_mult: text.hc_mult,
            index_attention_heads: text.num_attention_heads,
            window_attention_heads: text.swa_num_attention_heads,
            q_lora_rank: text.q_lora_rank,
            kv_lora_rank: text.kv_lora_rank,
            qk_nope_head_dim: text.qk_nope_head_dim,
            rope_dim: text.qk_rope_head_dim,
            v_head_dim: text.v_head_dim,
            sliding_window: text.sliding_window,
            index_topk: text.index_topk,
            index: IndexCfg {
                heads: text.compressed_indexer_num_attention_heads,
                head_dim: text.compressed_indexer_head_dim,
                tokens_per_pool: text.compressed_indexer_compress_ratio,
                pools: text.compressed_indexer_group_topk,
            },
            dense_layers: text.first_k_dense_replace,
            intermediate_size: text.intermediate_size,
            moe_intermediate_size: text.moe_intermediate_size,
            expert_hidden_size: text.routed_expert_hidden_size,
            num_experts: text.n_routed_experts,
            num_shared_experts: text.n_shared_experts,
            top_k: text.num_experts_per_tok,
            routed_scaling_factor: text.routed_scaling_factor,
            engram_layers: text.engram_layer_ids.iter().map(|id| id - 1).collect(),
            engram_columns: text.engram_n_head_per_ngram * text.engram_vocab_size.len() as u32,
            engram_column_dim: text.engram_n_embed_per_ngram / text.engram_n_head_per_ngram,
            engram_table_rows: text.engram_vocab_size.iter().sum::<u64>() * u64::from(text.engram_n_head_per_ngram),
            draft: DraftCfg {
                num_layers: raw.dfly_num_hidden_layers,
                block_size: raw.dfly_block_size,
                intermediate_size: raw.dfly_intermediate_size,
                correction_rank: raw.dfly_logit_correction_rank,
                correction_intermediate_size: raw.dfly_logit_correction_intermediate_size,
                // `fuse012`.
                fused_slots: 3,
                target_layers: raw.dfly_target_kv_layers,
                selected_tokens: raw.dfly_target_index_topk,
            },
        })
    }

    pub fn num_layers(&self) -> u32 {
        self.layer_kinds.len() as u32
    }

    pub fn attention_heads(&self, kind: AttentionKind) -> u32 {
        match kind {
            AttentionKind::Index => self.index_attention_heads,
            AttentionKind::Window => self.window_attention_heads,
        }
    }

    pub fn index_layers(&self) -> u32 {
        self.layer_kinds.iter().filter(|&&kind| kind == AttentionKind::Index).count() as u32
    }
}
