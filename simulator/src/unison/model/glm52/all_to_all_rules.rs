//! vLLM's GLM-5.2 with all-to-all experts: the deployment parameters, the KV cache layout and how an iteration is read.

use crate::contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use crate::contract::{split_short_appends, UnifiedArchInput};
use crate::timing::bridge::DType;
use crate::timing::routing::RoutingDistribution;
use crate::unison::model::glm52::batch::{
    VllmGlm52DsaAttnLocalDecodeInput, VllmGlm52DsaAttnLocalWorkletInput,
};
use crate::unison::model::glm52::config::Glm52MtpMode;
use crate::unison::model::glm52::vllm_rules::DSA_INDEX_KEY_PRECISION;

/// Accepted L1 timing domain, in tokens. The checkpoint advertises 1,048,576 and
/// the profiled DSA grids now reach it, so a full-context coding-agent session
/// replays without an extrapolated attention slot. It is a hard bound, not a
/// hint: a request past it bails rather than silently reading off the end of the
/// measured surface.
pub(crate) const TIMING_MAX_MODEL_LEN: u32 = 1_048_576;

pub(crate) const NUM_LAYERS: u32 = 78;

pub(crate) const KV_LORA_RANK: u32 = 512;

pub(crate) const ROPE_DIM: u32 = 64;

pub(crate) const INDEX_HEAD_DIM: u32 = 128;

pub(crate) const ROUTER_TOP_K: u32 = 8;

pub(crate) const FULL_INDEX_LAYERS: [u32; 21] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
];

#[derive(Clone, Debug)]
pub struct Glm52VllmDsaMoeParallel {
    pub ep_size: u16,
    pub nvl_num_gpu: u16,
    pub gpu_name: String,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedGroup {
    pub(crate) batch_tokens: u32,
    pub(crate) decode_tokens: u32,
    pub(crate) request_count: u32,
    decode_context: Option<u32>,
    pub(crate) attention_input: VllmGlm52DsaAttnLocalWorkletInput,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedBatch {
    pub(crate) groups: Vec<NormalizedGroup>,
    pub(crate) total_tokens: u32,
    pub(crate) routed_selections: u32,
}

impl NormalizedBatch {
    pub(crate) fn decode_only(&self) -> Self {
        let groups: Vec<NormalizedGroup> = self
            .groups
            .iter()
            .map(|group| NormalizedGroup {
                batch_tokens: group.decode_tokens,
                decode_tokens: group.decode_tokens,
                request_count: group.decode_tokens,
                decode_context: group.decode_context,
                attention_input: VllmGlm52DsaAttnLocalWorkletInput {
                    num_new_tokens: group.decode_tokens,
                    prefill_query_cache_pairs: Vec::new(),
                    decode: group.decode_context.map(|context_len| {
                        VllmGlm52DsaAttnLocalDecodeInput {
                            batch_size: group.decode_tokens,
                            context_len,
                            context_lens: None,
                            requires_padding: false,
                        }
                    }),
                    indexer_logits_pairs: None,
                },
            })
            .collect();
        let total_tokens: u32 = groups.iter().map(|group| group.batch_tokens).sum();
        let routed_selections = total_tokens
            .checked_mul(ROUTER_TOP_K)
            .expect("validated decode-only routed selections must fit u32");
        Self {
            groups,
            total_tokens,
            routed_selections,
        }
    }
}

/// One group's attention input, with a one-token append after a cached prefix
/// run as a decode the way vLLM's DSA indexer and sparse-MLA metadata split
/// it ([`split_short_appends`]). The decode launch is priced at the batch's
/// longest context, so the appended request joins it at `prefix + 1`.
///
/// `decode_kv_lens` stay the decodes the MTP head drafts for; only attention
/// sees the appended request as a decode.
pub(crate) fn attention_input(
    prefill_chunk_pairs: &[(u32, u32)],
    decode_kv_lens: &[u32],
) -> VllmGlm52DsaAttnLocalWorkletInput {
    let (prefills, appended) = split_short_appends(prefill_chunk_pairs);
    let decode_requests = (decode_kv_lens.len() + appended.len()) as u32;
    let decode_context = decode_kv_lens.iter().chain(&appended).copied().max();
    VllmGlm52DsaAttnLocalWorkletInput {
        num_new_tokens: prefills.iter().map(|&(_, append)| append).sum::<u32>() + decode_requests,
        prefill_query_cache_pairs: prefills
            .into_iter()
            .map(|(prefix, append)| (append, prefix + append))
            .collect(),
        decode: decode_context.map(|context_len| VllmGlm52DsaAttnLocalDecodeInput {
            batch_size: decode_requests,
            context_len,
            context_lens: None,
            requires_padding: false,
        }),
        indexer_logits_pairs: None,
    }
}

pub(crate) fn normalize_input(
    input: &UnifiedArchInput,
    ep_size: u16,
) -> std::result::Result<NormalizedBatch, String> {
    if input.groups.len() != usize::from(ep_size) {
        return Err(format!(
            "expected exactly {ep_size} attention-DP groups, got {}",
            input.groups.len()
        ));
    }
    let mut groups = Vec::with_capacity(input.groups.len());
    let mut total_tokens = 0_u32;
    for (group_index, group) in input.groups.iter().enumerate() {
        let mut prefill_tokens = 0_u32;
        for (request_index, &(prefix, append)) in group.prefill_chunk_pairs.iter().enumerate() {
            if append == 0 {
                return Err(format!(
                    "group {group_index} prefill request {request_index} append must be nonzero"
                ));
            }
            let cache_tokens = prefix.checked_add(append).ok_or_else(|| {
                format!("group {group_index} prefill request {request_index} prefix+append overflows u32")
            })?;
            if cache_tokens > TIMING_MAX_MODEL_LEN {
                return Err(format!(
                    "group {group_index} prefill request {request_index} context {cache_tokens} exceeds timing cap {TIMING_MAX_MODEL_LEN}"
                ));
            }
            prefill_tokens = prefill_tokens
                .checked_add(append)
                .ok_or_else(|| format!("group {group_index} prefill token sum overflows u32"))?;
        }
        if group.prefill_tokens != prefill_tokens {
            return Err(format!(
                "group {group_index} prefill_tokens {} must equal append sum {prefill_tokens}",
                group.prefill_tokens
            ));
        }
        let decode_tokens = u32::try_from(group.decode_kv_lens.len())
            .map_err(|_| format!("group {group_index} decode request count exceeds u32"))?;
        if group.decode_tokens != decode_tokens {
            return Err(format!(
                "group {group_index} decode_tokens {} must equal decode_kv_lens length {decode_tokens}",
                group.decode_tokens
            ));
        }
        for (request_index, &context) in group.decode_kv_lens.iter().enumerate() {
            if !(1..=TIMING_MAX_MODEL_LEN).contains(&context) {
                return Err(format!(
                    "group {group_index} decode request {request_index} context {context} must be in 1..={TIMING_MAX_MODEL_LEN}"
                ));
            }
        }
        let batch_tokens = prefill_tokens
            .checked_add(decode_tokens)
            .ok_or_else(|| format!("group {group_index} batch token sum overflows u32"))?;
        if group.batch_tokens != batch_tokens {
            return Err(format!(
                "group {group_index} batch_tokens {} must equal prefill+decode {batch_tokens}",
                group.batch_tokens
            ));
        }
        let request_count =
            u32::try_from(group.prefill_chunk_pairs.len() + group.decode_kv_lens.len())
                .map_err(|_| format!("group {group_index} request count exceeds u32"))?;
        total_tokens = total_tokens
            .checked_add(batch_tokens)
            .ok_or_else(|| "pooled token count overflows u32".to_string())?;
        groups.push(NormalizedGroup {
            batch_tokens,
            decode_tokens,
            request_count,
            decode_context: group.decode_kv_lens.iter().copied().max(),
            attention_input: attention_input(&group.prefill_chunk_pairs, &group.decode_kv_lens),
        });
    }
    let routed_selections = total_tokens
        .checked_mul(ROUTER_TOP_K)
        .ok_or_else(|| "pooled routed-selection count overflows u32".to_string())?;
    Ok(NormalizedBatch {
        groups,
        total_tokens,
        routed_selections,
    })
}

/// This EP rank's share of the global `(token, expert)` selections, apportioned
/// by its own popularity shard. Same expression the expert worklet uses, so the
/// row counts of `expandInputRows`, the grouped GEMMs and `finalizeMoeRouting`
/// cannot drift apart.
/// Expected distinct destination ranks one token reaches.
///
/// A token picks `top_k` distinct slots out of `slot_count`; a rank owns
/// `slot_count / ep_size` of them and is missed only when all `top_k` picks fall
/// outside its shard. For GLM-5.2 (ep 8, top-8, 256 slots) that is 5.29 of 8 —
/// so a rank sends ~5.3 rows per token, not 8, and not 1.
///
/// This must stay the same formula the profiling runner uses to size its
/// dispatch send buffer (`_destinations_per_token` in
/// `profiling/runners/moe/flashinfer_mnnvl_alltoall.py`); the two are the model
/// and the measurement of one quantity.
pub(crate) fn destinations_per_token(ep_size: u32, top_k: u32, slot_count: u32) -> f64 {
    let experts_per_rank = slot_count / ep_size;
    let mut miss = 1.0_f64;
    for i in 0..top_k {
        let remaining_outside = i64::from(slot_count) - i64::from(experts_per_rank) - i64::from(i);
        if remaining_outside <= 0 {
            return f64::from(ep_size);
        }
        miss *= remaining_outside as f64 / f64::from(slot_count - i);
    }
    f64::from(ep_size) * (1.0 - miss)
}

/// Wire rows for `tokens` tokens at `rows_per_token`, never rounding a live
/// transfer down to nothing.
pub(crate) fn rows_from_tokens(tokens: u32, rows_per_token: f64) -> u32 {
    if tokens == 0 {
        return 0;
    }
    ((f64::from(tokens) * rows_per_token).round() as u32).max(1)
}

pub(crate) fn rows_for_rank(global_expert_selections: u32, local_ppm: &[u32]) -> u32 {
    RoutingDistribution::to_per_expert_counts(global_expert_selections, local_ppm)
        .into_iter()
        .sum()
}

/// One rank's cache: a BF16 (kv_lora_rank + rope_dim) latent in every layer,
/// and an FP8 index key plus FP32 scale in the full-index layers. The MTP layer
/// adds its latent and its key: vLLM always builds the MTP layer's indexer,
/// even when later draft steps share its index.
pub(crate) fn kv_cache_layout(mtp_mode: Glm52MtpMode) -> KvCacheLayout {
    let full_index_layers = FULL_INDEX_LAYERS.len() as u64;
    let (mtp_mla, mtp_index, model) = match mtp_mode {
        Glm52MtpMode::Off => (0, 0, ModelRole::Target),
        Glm52MtpMode::FullIndex | Glm52MtpMode::IndexShare => (1, 1, ModelRole::TargetAndDraft),
    };
    let mla_layer_bytes = u64::from(KV_LORA_RANK + ROPE_DIM) * u64::from(DType::Bf16.size_bytes());
    let index_layer_bytes = u64::from(INDEX_HEAD_DIM + DType::Fp32.size_bytes());
    KvCacheLayout::new()
        .with_part(
            KvCachePart::per_token(
                "mla",
                (u64::from(NUM_LAYERS) + mtp_mla) * mla_layer_bytes,
                KvPrecision::BF16,
            )
            .held_by(model),
        )
        .with_part(
            KvCachePart::per_token(
                "indexer",
                (full_index_layers + mtp_index) * index_layer_bytes,
                DSA_INDEX_KEY_PRECISION,
            )
            .held_by(model),
        )
}
