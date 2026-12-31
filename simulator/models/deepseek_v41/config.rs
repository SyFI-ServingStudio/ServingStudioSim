//! The DeepSeek-V4.1-Flash checkpoint config and what each layer is.
use model_shared::spec::{CheckpointFormat, ModelSpec};
use op::compound::paged_token_indexer::CandidateRole;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepseekV41AttentionEntry {
    /// Layer 0: hc-copy expand (`nvidia/model.py:434`) and the non-fused pre
    /// (`mhc_pre_delayed_tilelang`, `:435`).
    Layer0Pre,
    /// Engram layers: the Engram block already ran the non-fused pre
    /// (`nvidia/model.py:480`).
    AfterEngram,
    /// One DeepGEMM `mega_mhc` (`nvidia/model.py:497`).
    FusedPostPre,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepseekV41IndexRole {
    None,
    /// Owns its index K cache: `wk` + K store on top of the Q path.
    Owner,
    /// Scores against layer 20's K cache: Q path only.
    NonOwner,
}

/// One layer's attention type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepseekV41AttentionLayer {
    pub entry: DeepseekV41AttentionEntry,
    /// 0 (SWA only), 1 or 2.
    pub compress_ratio: u32,
    pub kv_source: bool,
    pub index: DeepseekV41IndexRole,
    pub candidate: CandidateRole,
}

pub(crate) const ARCH_KIND: &str = "deepseek_v41_vllm";

// Checkpoint identity (HF text_config); `from_json` rejects anything else.
pub(crate) const BODY_LAYERS: u32 = 40;

pub(crate) const MTP_LAYERS: u32 = 3;

pub(crate) const HIDDEN: u32 = 5120;

pub(crate) const NUM_EXPERTS: u32 = 384;

pub(crate) const TOP_K: u32 = 6;

pub(crate) const EXPERT_WIDTH: u32 = 2304;

pub(crate) const VOCAB_SIZE: u32 = 129_280;

pub(crate) const KV_SOURCE_LAYERS: [u32; 4] = [2, 8, 14, 20];

pub(crate) const INDEX_SOURCE_LAYERS: [u32; 8] = [2, 8, 14, 20, 24, 28, 32, 36];

pub(crate) const CANDIDATE_SOURCE_LAYER: u32 = 20;

pub(crate) const ENGRAM_LAYERS: [u32; 2] = [1, 14];

/// The checkpoint facts this arch reads, validated against the exact V4.1-Flash
/// identity.
#[derive(Clone, Debug)]
pub struct DeepseekV41ModelCfg {
    pub num_layers: u32,
    pub hidden_size: u32,
    pub hc_mult: u32,
    pub num_attention_heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub q_lora_rank: u32,
    pub o_lora_rank: u32,
    pub o_groups: u32,
    pub sliding_window: u32,
    pub index_num_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub moe_intermediate_size: u32,
    pub num_shared_experts: u32,
    pub vocab_size: u32,
    /// The longest context the checkpoint is trained for, and vLLM's default
    /// `--max-model-len`.
    pub max_position_embeddings: u32,
    /// Body layers only (the three MTP entries are dropped); 0, 1 or 2.
    pub compress_ratios: Vec<u32>,
    pub kv_source_layer_ids: Vec<u32>,
    pub index_source_layer_ids: Vec<u32>,
    pub candidate_source_layer_id: u32,
    /// Candidate blocks the source layer keeps per query row.
    pub candidate_topk_blocks: u32,
    /// Tokens per candidate block before compression.
    pub candidate_block_size: u32,
    pub engram_layer_ids: Vec<u32>,
    /// Hash columns = `(engram_max_ngram_size - 1) * engram_n_heads` (24).
    pub engram_hash_heads: u32,
    /// Prior tokens each request's n-gram hash looks back on:
    /// `engram_max_ngram_size - 1` (fork `common/engram.py:444`).
    pub engram_lookback_depth: u32,
    pub engram_head_dim: u32,
    /// Rows of each Engram layer's table, in the order of `engram_layer_ids`.
    pub engram_table_rows: Vec<u64>,
}

#[derive(Deserialize)]
pub(crate) struct JsonQuantization {
    quant_method: String,
    expert_dtype: String,
}

#[derive(Deserialize)]
pub(crate) struct JsonDeepseekV41Config {
    architectures: Vec<String>,
    model_type: String,
    torch_dtype: String,
    quantization_config: JsonQuantization,
    hidden_size: u32,
    hc_mult: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    qk_rope_head_dim: u32,
    q_lora_rank: u32,
    o_lora_rank: u32,
    o_groups: u32,
    sliding_window: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    index_topk: u32,
    n_routed_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    n_shared_experts: u32,
    vocab_size: u32,
    max_position_embeddings: u32,
    /// Absent on V4.1 (V4 routed its first three layers by token hash).
    #[serde(default)]
    num_hash_layers: u32,
    num_nextn_predict_layers: u32,
    scoring_func: String,
    topk_method: String,
    norm_topk_prob: bool,
    compress_ratios: Vec<u32>,
    kv_source_layer_ids: Vec<u32>,
    index_source_layer_ids: Vec<u32>,
    candidate_source_layer_id: u32,
    candidate_topk_blocks: u32,
    candidate_block_size: u32,
    engram_layer_ids: Vec<u32>,
    engram_max_ngram_size: u32,
    engram_n_heads: u32,
    engram_head_dim: u32,
    engram_num_embeddings: Vec<u64>,
}

impl DeepseekV41ModelCfg {
    pub fn from_json(path: &Path, spec: &ModelSpec) -> Result<Self> {
        spec.require_full_depth()?;
        spec.require_weights(CheckpointFormat::Fp8)?;
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading DeepSeek V4.1 config {}", path.display()))?;
        let raw: JsonDeepseekV41Config = serde_json::from_str(&text).context("parsing JSON")?;
        Self::from_raw(raw)
    }

    pub(crate) fn from_raw(raw: JsonDeepseekV41Config) -> Result<Self> {
        ensure!(raw.architectures == ["DeepseekV41ForCausalLM"]);
        ensure!(raw.model_type == "deepseek_v41_text");
        ensure!(raw.torch_dtype == "bfloat16");
        ensure!(raw.quantization_config.quant_method == "fp8");
        ensure!(raw.quantization_config.expert_dtype == "fp4");
        ensure!(raw.scoring_func == "sqrtsoftplus");
        ensure!(raw.topk_method == "noaux_tc" && raw.norm_topk_prob);
        for (name, actual, expected) in [
            ("hidden_size", raw.hidden_size, HIDDEN),
            ("hc_mult", raw.hc_mult, 4),
            ("num_hidden_layers", raw.num_hidden_layers, BODY_LAYERS),
            ("num_attention_heads", raw.num_attention_heads, 64),
            ("num_key_value_heads", raw.num_key_value_heads, 1),
            ("head_dim", raw.head_dim, 512),
            ("qk_rope_head_dim", raw.qk_rope_head_dim, 64),
            ("q_lora_rank", raw.q_lora_rank, 1280),
            ("o_lora_rank", raw.o_lora_rank, 1024),
            ("o_groups", raw.o_groups, 8),
            ("sliding_window", raw.sliding_window, 128),
            ("index_n_heads", raw.index_n_heads, 32),
            ("index_head_dim", raw.index_head_dim, 128),
            ("index_topk", raw.index_topk, 512),
            ("n_routed_experts", raw.n_routed_experts, NUM_EXPERTS),
            ("num_experts_per_tok", raw.num_experts_per_tok, TOP_K),
            (
                "moe_intermediate_size",
                raw.moe_intermediate_size,
                EXPERT_WIDTH,
            ),
            ("n_shared_experts", raw.n_shared_experts, 1),
            ("vocab_size", raw.vocab_size, VOCAB_SIZE),
            (
                "max_position_embeddings",
                raw.max_position_embeddings,
                1_048_576,
            ),
            ("num_hash_layers", raw.num_hash_layers, 0),
            (
                "num_nextn_predict_layers",
                raw.num_nextn_predict_layers,
                MTP_LAYERS,
            ),
            (
                "candidate_source_layer_id",
                raw.candidate_source_layer_id,
                CANDIDATE_SOURCE_LAYER,
            ),
            ("candidate_topk_blocks", raw.candidate_topk_blocks, 2048),
            ("candidate_block_size", raw.candidate_block_size, 8),
            ("engram_max_ngram_size", raw.engram_max_ngram_size, 4),
            ("engram_n_heads", raw.engram_n_heads, 8),
            ("engram_head_dim", raw.engram_head_dim, 256),
        ] {
            ensure!(
                actual == expected,
                "{name} must be {expected}, got {actual}"
            );
        }
        ensure!(
            raw.kv_source_layer_ids == KV_SOURCE_LAYERS,
            "kv_source_layer_ids must be {KV_SOURCE_LAYERS:?}, got {:?}",
            raw.kv_source_layer_ids
        );
        ensure!(
            raw.index_source_layer_ids == INDEX_SOURCE_LAYERS,
            "index_source_layer_ids must be {INDEX_SOURCE_LAYERS:?}, got {:?}",
            raw.index_source_layer_ids
        );
        ensure!(
            raw.engram_layer_ids == ENGRAM_LAYERS,
            "engram_layer_ids must be {ENGRAM_LAYERS:?}, got {:?}",
            raw.engram_layer_ids
        );
        ensure!(
            raw.engram_num_embeddings.len() == ENGRAM_LAYERS.len(),
            "engram_num_embeddings must have one entry per Engram layer, got {:?}",
            raw.engram_num_embeddings
        );
        let body = BODY_LAYERS as usize;
        ensure!(
            raw.compress_ratios.len() == body + MTP_LAYERS as usize
                && raw.compress_ratios[body..].iter().all(|&r| r == 0),
            "compress_ratios must list 40 body layers then 3 zero MTP entries"
        );
        let ratios = raw.compress_ratios[..body].to_vec();
        ensure!(
            ratios.iter().enumerate().all(|(layer, &ratio)| ratio
                == match layer {
                    0..=1 => 0,
                    2..=19 => 2,
                    _ => 1,
                }),
            "compress_ratios must be 0 x2, 2 x18, 1 x20, got {ratios:?}"
        );
        Ok(Self {
            num_layers: raw.num_hidden_layers,
            hidden_size: raw.hidden_size,
            hc_mult: raw.hc_mult,
            num_attention_heads: raw.num_attention_heads,
            head_dim: raw.head_dim,
            rope_dim: raw.qk_rope_head_dim,
            q_lora_rank: raw.q_lora_rank,
            o_lora_rank: raw.o_lora_rank,
            o_groups: raw.o_groups,
            sliding_window: raw.sliding_window,
            index_num_heads: raw.index_n_heads,
            index_head_dim: raw.index_head_dim,
            index_topk: raw.index_topk,
            num_experts: raw.n_routed_experts,
            top_k: raw.num_experts_per_tok,
            moe_intermediate_size: raw.moe_intermediate_size,
            num_shared_experts: raw.n_shared_experts,
            vocab_size: raw.vocab_size,
            max_position_embeddings: raw.max_position_embeddings,
            compress_ratios: ratios,
            kv_source_layer_ids: raw.kv_source_layer_ids,
            index_source_layer_ids: raw.index_source_layer_ids,
            candidate_source_layer_id: raw.candidate_source_layer_id,
            candidate_topk_blocks: raw.candidate_topk_blocks,
            candidate_block_size: raw.candidate_block_size,
            engram_layer_ids: raw.engram_layer_ids,
            engram_hash_heads: (raw.engram_max_ngram_size - 1) * raw.engram_n_heads,
            engram_lookback_depth: raw.engram_max_ngram_size - 1,
            engram_head_dim: raw.engram_head_dim,
            engram_table_rows: raw.engram_num_embeddings,
        })
    }

    /// One body layer's type, read off the config's layer lists.
    pub fn layer_kind(&self, layer: u32) -> LayerKind {
        let kv_source = self.kv_source_layer_ids.contains(&layer);
        let index_source = self.index_source_layer_ids.contains(&layer);
        let engram = self.engram_layer_ids.contains(&layer);
        LayerKind {
            attention: DeepseekV41AttentionLayer {
                entry: if layer == 0 {
                    DeepseekV41AttentionEntry::Layer0Pre
                } else if engram {
                    DeepseekV41AttentionEntry::AfterEngram
                } else {
                    DeepseekV41AttentionEntry::FusedPostPre
                },
                compress_ratio: self.compress_ratios[layer as usize],
                kv_source,
                index: match (index_source, kv_source) {
                    (false, _) => DeepseekV41IndexRole::None,
                    (true, true) => DeepseekV41IndexRole::Owner,
                    (true, false) => DeepseekV41IndexRole::NonOwner,
                },
                candidate: if layer == self.candidate_source_layer_id {
                    CandidateRole::Writer
                } else if index_source && !kv_source {
                    CandidateRole::Consumer
                } else {
                    CandidateRole::None
                },
            },
            engram,
            candidate_metadata: false,
            paged_metadata: false,
        }
    }
}

/// DeepInfer builds each indexer schedule once per forward and reuses it
/// (`index_attn.py` `_get_sparse_prefill_metadata`, `_get_decode_metadata`):
/// the first candidate consumer builds the sparse one, and the first dense
/// scorer (non-consumer index source) of each compress ratio the paged decode one.
pub fn mark_deepinfer_schedules(layers: &mut [(u32, LayerKind)]) {
    if let Some((_, kind)) = layers
        .iter_mut()
        .find(|(_, kind)| kind.attention.candidate == CandidateRole::Consumer)
    {
        kind.candidate_metadata = true;
    }
    let mut seen = Vec::new();
    for (_, kind) in layers.iter_mut() {
        let a = &kind.attention;
        if a.index != DeepseekV41IndexRole::None
            && a.candidate != CandidateRole::Consumer
            && !seen.contains(&a.compress_ratio)
        {
            seen.push(a.compress_ratio);
            kind.paged_metadata = true;
        }
    }
}

/// Everything that decides a body layer's launches. Equal kinds cost the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerKind {
    pub attention: DeepseekV41AttentionLayer,
    /// An Engram block runs before this layer's attention.
    pub engram: bool,
    /// The layer builds the step's sparse candidate-logits schedule. Only
    /// DeepInfer has one (its first candidate consumer builds it, the later
    /// consumers reuse it); always false under vLLM.
    pub candidate_metadata: bool,
    /// The layer builds its compress ratio's dense decode schedule (DeepInfer
    /// only, see [`mark_deepinfer_schedules`]).
    pub paged_metadata: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use model_testing::test_support::config_file;

    const CONFIG: &str = "deepseek_v41_flash.json";

    fn spec() -> ModelSpec {
        ModelSpec {
            model_config: config_file(CONFIG).display().to_string(),
            num_layers: None,
            fp8: true,
        }
    }

    fn model_cfg() -> DeepseekV41ModelCfg {
        DeepseekV41ModelCfg::from_json(&config_file(CONFIG), &spec()).unwrap()
    }

    fn raw_json() -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(config_file(CONFIG)).unwrap()).unwrap()
    }

    #[test]
    fn checkpoint_config_loads_with_the_exact_v41_identity() {
        let cfg = model_cfg();
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(
            (cfg.num_experts, cfg.top_k, cfg.moe_intermediate_size),
            (384, 6, 2304)
        );
        assert_eq!(
            (cfg.q_lora_rank, cfg.index_num_heads, cfg.index_topk),
            (1280, 32, 512)
        );
        assert_eq!(cfg.compress_ratios.len(), 40);
        assert_eq!(cfg.engram_hash_heads, 24);
        assert_eq!(cfg.engram_layer_ids, [1, 14]);
    }

    #[test]
    fn config_drift_is_rejected() {
        for (field, value) in [
            ("hidden_size", serde_json::json!(4096)),
            ("num_hidden_layers", serde_json::json!(43)),
            ("n_routed_experts", serde_json::json!(256)),
            ("index_n_heads", serde_json::json!(64)),
            ("num_hash_layers", serde_json::json!(3)),
            ("kv_source_layer_ids", serde_json::json!([2, 8, 14])),
            ("index_source_layer_ids", serde_json::json!([2, 8, 14, 20])),
            ("candidate_source_layer_id", serde_json::json!(24)),
            ("engram_layer_ids", serde_json::json!([1])),
            ("engram_n_heads", serde_json::json!(4)),
        ] {
            let mut json = raw_json();
            json[field] = value;
            let raw: JsonDeepseekV41Config = serde_json::from_value(json).unwrap();
            assert!(
                DeepseekV41ModelCfg::from_raw(raw).is_err(),
                "{field} drift must be rejected"
            );
        }
        let mut json = raw_json();
        json["compress_ratios"][5] = serde_json::json!(1);
        let raw: JsonDeepseekV41Config = serde_json::from_value(json).unwrap();
        assert!(DeepseekV41ModelCfg::from_raw(raw).is_err());
        let mut truncated = spec();
        truncated.num_layers = Some(4);
        assert!(DeepseekV41ModelCfg::from_json(&config_file(CONFIG), &truncated).is_err());
    }

    /// Layers whose attention entry is the Engram's non-fused pre.
    const ENGRAM_LAYERS: [u32; 2] = [1, 14];
    /// Layers that own a compressor and the compressed KV cache.
    const KV_SOURCE_LAYERS: [u32; 4] = [2, 8, 14, 20];
    /// Layers that score the indexer. The first four own their index K cache;
    /// 24/28/32/36 share layer 20's.
    const INDEX_SOURCE_LAYERS: [u32; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
    const CANDIDATE_WRITER_LAYER: u32 = 20;

    /// The DeepSeek-V4.1-Flash checkpoint's 40-layer schedule: layers 0-1 ratio 0,
    /// 2-19 ratio 2, 20-39 ratio 1.
    fn production_layer(layer: u32) -> DeepseekV41AttentionLayer {
        assert!(
            layer < 40,
            "DeepSeek-V4.1-Flash has 40 body layers, got {layer}"
        );
        let kv_source = KV_SOURCE_LAYERS.contains(&layer);
        let index_source = INDEX_SOURCE_LAYERS.contains(&layer);
        DeepseekV41AttentionLayer {
            entry: if layer == 0 {
                DeepseekV41AttentionEntry::Layer0Pre
            } else if ENGRAM_LAYERS.contains(&layer) {
                DeepseekV41AttentionEntry::AfterEngram
            } else {
                DeepseekV41AttentionEntry::FusedPostPre
            },
            compress_ratio: match layer {
                0..=1 => 0,
                2..=19 => 2,
                _ => 1,
            },
            kv_source,
            index: match (index_source, kv_source) {
                (false, _) => DeepseekV41IndexRole::None,
                (true, true) => DeepseekV41IndexRole::Owner,
                (true, false) => DeepseekV41IndexRole::NonOwner,
            },
            candidate: if layer == CANDIDATE_WRITER_LAYER {
                CandidateRole::Writer
            } else if index_source && !kv_source {
                CandidateRole::Consumer
            } else {
                CandidateRole::None
            },
        }
    }

    #[test]
    fn production_schedule_matches_the_checkpoint_layer_types() {
        let ratio: Vec<u32> = (0..40)
            .map(|l| production_layer(l).compress_ratio)
            .collect();
        assert_eq!(ratio.iter().filter(|&&r| r == 0).count(), 2);
        assert_eq!(ratio.iter().filter(|&&r| r == 2).count(), 18);
        assert_eq!(ratio.iter().filter(|&&r| r == 1).count(), 20);
        assert_eq!(
            production_layer(0).entry,
            DeepseekV41AttentionEntry::Layer0Pre
        );
        assert_eq!(
            production_layer(14).entry,
            DeepseekV41AttentionEntry::AfterEngram
        );
        assert_eq!(production_layer(14).index, DeepseekV41IndexRole::Owner);
        assert_eq!(
            production_layer(20).candidate,
            CandidateRole::Writer
        );
        assert_eq!(production_layer(28).index, DeepseekV41IndexRole::NonOwner);
        assert_eq!(
            production_layer(28).candidate,
            CandidateRole::Consumer
        );
        assert_eq!(production_layer(21).index, DeepseekV41IndexRole::None);
    }

    #[test]
    fn config_layer_kinds_match_the_production_schedule() {
        let cfg = model_cfg();
        for layer in 0..40 {
            let kind = cfg.layer_kind(layer);
            assert_eq!(kind.attention, production_layer(layer), "layer {layer}");
            assert_eq!(kind.engram, [1, 14].contains(&layer), "layer {layer}");
        }
    }
}
