//! What SGLang's Hy4.1-flash image decides about a deployment before a layer runs. Paths are under `python/sglang/srt`.
//!
//! A step is a prefill or a verification, never both (DFly turns mixed chunks off). A prefill runs without a graph. A verification replays
//! one CUDA graph that holds the draft's forward and then the target's.

use anyhow::{ensure, Result};
use common::Fabric;
use contract::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart, KvElements, KvPrecision};
use contract::SpeculativeArchInput;
use kernel::bridge::DType;
use language::batch::{graph_padded_tokens, DecodeRequest, IterationBatch};

use crate::config::{AttentionKind, Hy41FlashCfg};

// ───── Names of the batches and conditions ─────

/// The rows of the draft's forward: one per draft and request.
pub const DRAFT: &str = "draft";
/// The rows of the target's: the committed token and the drafts of each request.
pub const VERIFY: &str = "verify";
pub const PREFILL: &str = "prefill";
/// The step verifies; otherwise it prefills.
pub const VERIFIES: &str = "verifies";
pub const PREFILLS: &str = "prefills";

/// `page_size` of the KV pool.
pub const PAGE_TOKENS: u32 = 64;

/// The engine's options that change what is launched.
#[derive(Clone, Debug)]
pub struct Engine {
    pub gpu_name: String,
    pub fabric: Fabric,
    /// GPUs that split the attention heads, the width of every MLP and expert, the vocabulary and the Engram columns.
    pub tp_size: u32,
    /// Longest context of a request.
    pub max_model_len: u32,
    pub max_running_requests: u32,
    /// Most tokens of one prefill step.
    pub chunked_prefill_size: u32,
    /// Request counts of the verification graphs, ascending.
    pub verify_graph_sizes: Vec<u32>,
    pub draft_tokens: u32,
}

/// `generate_decode_cuda_graph_batch_sizes` with a draft (`arg_groups/cuda_graph_hook.py`).
pub fn verify_graph_sizes(max_running_requests: u32) -> Vec<u32> {
    let steps = [(1, 9, 1), (10, 33, 2), (40, 65, 4), (72, 257, 8), (272, max_running_requests.saturating_add(1), 16)];
    let mut sizes: Vec<u32> = steps.into_iter()
        .flat_map(|(first, end, step)| (first..end).step_by(step))
        .filter(|&size| size <= max_running_requests)
        .collect();
    if sizes.last() != Some(&max_running_requests) {
        sizes.push(max_running_requests);
    }
    sizes
}

impl Engine {
    pub fn verify_rows(&self) -> u32 {
        self.draft_tokens + 1
    }

    pub fn check(&self, model: &Hy41FlashCfg) -> Result<()> {
        ensure!(self.max_running_requests > 0 && self.chunked_prefill_size > 0 && self.tp_size > 0, "tp_size, max_running_requests and chunked_prefill_size must be positive");
        ensure!(common::gpu::sm_count(&self.gpu_name).is_some(), "gpu/spec.json records no sm_count for {}, which sets how many attention rows run at once", self.gpu_name);
        ensure!(self.verify_rows() == model.draft.block_size, "draft_tokens {} must be the draft's block of {} without the committed token", self.draft_tokens, model.draft.block_size);
        ensure!(self.max_model_len > self.verify_rows() && self.max_model_len <= model.max_position_embeddings,
            "max_model_len {} must hold a verification step and be at most the model's {}", self.max_model_len, model.max_position_embeddings);
        for (what, size) in [("index-layer heads", model.index_attention_heads), ("window-layer heads", model.window_attention_heads), ("vocabulary", model.vocab_size),
            ("dense MLP", model.intermediate_size), ("expert width", model.moe_intermediate_size), ("Engram columns", model.engram_columns),
            ("draft MLP", model.draft.intermediate_size), ("draft correction", model.draft.correction_intermediate_size)] {
            ensure!(size % self.tp_size == 0, "{size} {what} do not split over {} GPUs", self.tp_size);
        }
        Ok(())
    }

    // ───── Batches ─────

    /// The batches of one step. An error for a step this deployment never runs.
    pub fn iteration_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        if input.draft_tokens != self.draft_tokens {
            return Err(format!("input draft_tokens {} must match the deployment's {}", input.draft_tokens, self.draft_tokens));
        }
        let [group] = input.groups.as_slice() else { return Err(format!("TP attention takes one group, got {}", input.groups.len())) };
        let (prefills, verifies) = (group.prefill_chunk_pairs.as_slice(), group.decode_requests.as_slice());
        if !prefills.is_empty() && !verifies.is_empty() {
            return Err("SGLang never mixes prefill and decode requests in one step".into());
        }
        if prefills.is_empty() && verifies.is_empty() {
            return Err("a step needs at least one request".into());
        }
        let mut contexts = Vec::with_capacity(verifies.len());
        for (index, request) in verifies.iter().enumerate() {
            request.check_verify_row(self.draft_tokens, self.max_model_len).map_err(|reason| format!("decode request {index}: {reason}"))?;
            contexts.push(request.kv_len - request.query_len);
        }
        for (index, &(prefix, append)) in prefills.iter().enumerate() {
            if append == 0 || prefix + append > self.max_model_len {
                return Err(format!("prefill request {index}: {append} tokens after {prefix} must be 1..={} together", self.max_model_len));
            }
        }
        let requests = (prefills.len() + verifies.len()) as u32;
        if requests > self.max_running_requests {
            return Err(format!("{requests} requests exceed max_running_requests {}", self.max_running_requests));
        }
        let prefill_tokens: u32 = prefills.iter().map(|&(_, append)| append).sum();
        if prefill_tokens > self.chunked_prefill_size {
            return Err(format!("{prefill_tokens} prefill tokens exceed chunked_prefill_size {}", self.chunked_prefill_size));
        }
        if group.prefill_tokens != prefill_tokens || group.decode_tokens != verifies.iter().map(|request| request.query_len).sum::<u32>()
            || group.batch_tokens != group.prefill_tokens + group.decode_tokens {
            return Err("group token accounting is inconsistent".into());
        }
        Ok(IterationBatch::from_speculative_group(group)
            .with_flag(VERIFIES, !verifies.is_empty())
            .with_flag(PREFILLS, !prefills.is_empty())
            .with_named_batch(DRAFT, self.graph_batch(&contexts, self.draft_tokens))
            .with_named_batch(VERIFY, self.graph_batch(&contexts, self.verify_rows()))
            .with_named_batch(PREFILL, IterationBatch {
                token_count: prefill_tokens,
                padded_token_count: prefill_tokens,
                request_count: prefills.len() as u32,
                prefill_chunk_pairs: prefills.to_vec(),
                ..Default::default()
            }))
    }

    /// A graph of `rows` rows per request. Its launches have the graph's rows. The index and the attention read a request's context, and
    /// the graph's padding requests have none: in the capture 8, 9 and 10 requests in the graphs of 8 and 10 take the same time there
    /// (24.0, 24.3 and 24.4 us for a window layer's attention), so `decode_requests` holds the real ones only.
    fn graph_batch(&self, contexts: &[u32], rows: u32) -> IterationBatch {
        let live = contexts.len() as u32;
        let requests = if live == 0 { 0 } else { graph_padded_tokens(&self.verify_graph_sizes, live) };
        IterationBatch {
            token_count: live * rows,
            padded_token_count: requests * rows,
            request_count: requests,
            decode_requests: contexts.iter()
                .map(|&context| DecodeRequest { kv_len: (context + rows).min(self.max_model_len), query_len: rows, committed_rows: 0 })
                .collect(),
            ..Default::default()
        }
    }

    // ───── KV cache ─────

    /// What a request holds, on every rank: neither the latent nor the index keys are split. Window layers keep every token. The draft
    /// reads and extends the target's cache. The engine allocates an index key per token in every layer, the model needs one per pool in
    /// the index layers.
    pub fn kv_cache_layout(&self, model: &Hy41FlashCfg) -> KvCacheLayout {
        let layers = u64::from(model.num_layers());
        let latent_bytes = layers * u64::from(model.kv_lora_rank + model.rope_dim) * u64::from(DType::Bf16.size_bytes());
        let key_bytes = u64::from(model.index.head_dim * DType::Fp8E4m3.size_bytes() + DType::Fp32.size_bytes());
        let pool = model.index.tokens_per_pool;
        let key = KvPrecision::mixed(&[("key", KvElements::of(DType::Fp8E4m3)), ("scale", KvElements::of(DType::Fp32))]);
        KvCacheLayout::new()
            .with_part(KvCachePart::per_token("latent", latent_bytes, KvPrecision::BF16).replicated(self.tp_size))
            .with_part(KvCachePart::compressed("index_key", pool, u64::from(model.index_layers()) * key_bytes, key)
                .padded_to(u64::from(pool) * layers * key_bytes).replicated(self.tp_size))
            .with_engine(EngineOverhead { block_tokens: Some(PAGE_TOKENS), fixed_device_bytes: 0 })
    }

    /// This rank's heads in a layer.
    pub fn local_heads(&self, model: &Hy41FlashCfg, kind: AttentionKind) -> u32 {
        model.attention_heads(kind) / self.tp_size
    }
}
