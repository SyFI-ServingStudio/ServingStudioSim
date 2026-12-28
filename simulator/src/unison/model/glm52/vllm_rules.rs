//! vLLM's GLM-5.2 with TP attention: the deployment parameters, the KV cache layout and how an iteration is read.

use crate::contract::kv_layout::{ElementType, KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use crate::contract::{runs_as_decode, ArchGroupInput, SpeculativeArchInput, UnifiedArchInput};
use crate::timing::bridge::DType;
use crate::timing::kernels::MAX_LAUNCH_QUERY_ROWS;
use crate::unison::model::glm52::batch::{
    VllmGlm52DsaAttnLocalDecodeInput, VllmGlm52DsaAttnLocalWorkletInput,
};
use crate::unison::model::glm52::config::Glm52MtpMode;

pub(crate) const NUM_LAYERS: u32 = 78;

pub(crate) const KV_LORA_RANK: u32 = 512;

pub(crate) const ROPE_DIM: u32 = 64;

pub(crate) const INDEX_HEAD_DIM: u32 = 128;

pub(crate) const NUM_MTP_LAYERS: u32 = 1;

pub(crate) const FULL_INDEX_LAYERS: [u32; 21] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
];

#[derive(Clone, Debug)]
pub struct Glm52VllmNvfp4DsaMoeParallel {
    pub ep_size: u16,
    pub nvl_num_gpu: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedGroup {
    pub(crate) batch_tokens: u32,
    /// Requests in this group, prefilling and decoding alike. An MTP draft pass
    /// forwards exactly this many rows, one endpoint per request.
    pub(crate) request_count: u32,
    /// Rows the sampler needs logits for: one per prefill request, and every
    /// decode query row, because a verify step scores all of them. This exceeds
    /// `request_count` by the drafted positions.
    pub(crate) logits_rows: u32,
    /// One entry per request, at that request's own KV length.
    pub(crate) endpoint_context_lens: Vec<u32>,
    pub(crate) attention_input: VllmGlm52DsaAttnLocalWorkletInput,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedBatch {
    pub(crate) groups: Vec<NormalizedGroup>,
    pub(crate) total_tokens: u32,
}

impl NormalizedBatch {
    /// One query row per request, at that request's KV length advanced by
    /// `context_advance`.
    ///
    /// This is the shape a recurrent draft pass sees: it extends every
    /// scheduled request by one position, whether that request was prefilling
    /// or decoding, so a prefill request contributes one endpoint row here just
    /// like a decode request does.
    pub(crate) fn request_endpoints(&self, context_advance: u32, max_model_len: u32) -> Self {
        let groups: Vec<NormalizedGroup> = self
            .groups
            .iter()
            .map(|group| {
                let context_lens: Vec<u32> = group
                    .endpoint_context_lens
                    .iter()
                    .map(|&context| context.saturating_add(context_advance).min(max_model_len))
                    .collect();
                let decode_context = context_lens.iter().copied().max();
                NormalizedGroup {
                    batch_tokens: group.request_count,
                    request_count: group.request_count,
                    logits_rows: group.request_count,
                    endpoint_context_lens: context_lens.clone(),
                    attention_input: VllmGlm52DsaAttnLocalWorkletInput {
                        num_new_tokens: group.request_count,
                        prefill_query_cache_pairs: Vec::new(),
                        decode: decode_context.map(|context_len| {
                            VllmGlm52DsaAttnLocalDecodeInput {
                                batch_size: group.request_count,
                                context_len,
                                context_lens: Some(context_lens),
                                requires_padding: false,
                            }
                        }),
                        indexer_logits_pairs: None,
                    },
                }
            })
            .collect();
        let total_tokens: u32 = groups.iter().map(|group| group.batch_tokens).sum();
        Self {
            groups,
            total_tokens,
        }
    }
}

pub(crate) fn normalize_input(
    input: &UnifiedArchInput,
    _ep_size: u16,
    max_model_len: u32,
) -> std::result::Result<NormalizedBatch, String> {
    if input.groups.len() != 1 {
        return Err(format!(
            "expected exactly one tensor-parallel attention group, got {}",
            input.groups.len()
        ));
    }
    let group = normalize_group(0, &input.groups[0], 1, max_model_len)?;
    let total_tokens = group.batch_tokens;
    Ok(NormalizedBatch {
        groups: vec![group],
        total_tokens,
    })
}

/// Validate one attention group and lower it to the worklet inputs.
///
/// `group_index` only labels errors. A data-parallel graph lowers each of its
/// attention groups through this, so every group obeys the same rules as the
/// single tensor-parallel group.
///
/// Each decode request presents `verify_width` query rows at its final KV
/// length: 1 for plain decode, `draft_tokens + 1` for the verify of a proposer
/// outside this graph (the data-parallel graph under DFlash2). A one-token
/// append after a cached prefix joins the decodes either way, as the GLM-5.3
/// NVFP4 DFlash2 fork's indexer splits by query length
/// ([`VerifyDecodeSplit::ByQueryLength`]).
pub(crate) fn normalize_group(
    group_index: usize,
    group: &ArchGroupInput,
    verify_width: u32,
    max_model_len: u32,
) -> std::result::Result<NormalizedGroup, String> {
    if verify_width == 0 {
        return Err("verify width must be positive".to_string());
    }
    let mut prefill_tokens = 0_u32;
    let mut prefill_query_cache_pairs = Vec::with_capacity(group.prefill_chunk_pairs.len());
    let mut endpoint_context_lens =
        Vec::with_capacity(group.prefill_chunk_pairs.len() + group.decode_kv_lens.len());
    for (request_index, &(prefix, append)) in group.prefill_chunk_pairs.iter().enumerate() {
        if append == 0 {
            return Err(format!(
                "group {group_index} prefill request {request_index} append must be nonzero"
            ));
        }
        let cache_tokens = prefix.checked_add(append).ok_or_else(|| {
            format!(
                "group {group_index} prefill request {request_index} prefix+append overflows u32"
            )
        })?;
        if cache_tokens > max_model_len {
            return Err(format!(
                "group {group_index} prefill request {request_index} context {cache_tokens} exceeds max_model_len {max_model_len}"
            ));
        }
        prefill_tokens = prefill_tokens
            .checked_add(append)
            .ok_or_else(|| format!("group {group_index} prefill token sum overflows u32"))?;
        prefill_query_cache_pairs.push((append, cache_tokens));
        endpoint_context_lens.push(cache_tokens);
    }
    if group.prefill_tokens != prefill_tokens {
        return Err(format!(
            "group {group_index} prefill_tokens {} must equal append sum {prefill_tokens}",
            group.prefill_tokens
        ));
    }
    let decode_request_count = u32::try_from(group.decode_kv_lens.len())
        .map_err(|_| format!("group {group_index} decode request count exceeds u32"))?;
    let decode_tokens = decode_request_count
        .checked_mul(verify_width)
        .ok_or_else(|| format!("group {group_index} decode token count overflows u32"))?;
    if group.decode_tokens != decode_tokens {
        return Err(format!(
            "group {group_index} decode_tokens {} must equal decode_kv_lens length x verify width \
             {verify_width} = {decode_tokens}",
            group.decode_tokens
        ));
    }
    for (request_index, &context) in group.decode_kv_lens.iter().enumerate() {
        if !(verify_width..=max_model_len).contains(&context) {
            return Err(format!(
                "group {group_index} decode request {request_index} context {context} must be in {verify_width}..={max_model_len}"
            ));
        }
        endpoint_context_lens.push(context);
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
    check_sparse_attention_rows(group_index, batch_tokens)?;
    let prefill_request_count = u32::try_from(group.prefill_chunk_pairs.len())
        .map_err(|_| format!("group {group_index} prefill request count exceeds u32"))?;
    let request_count = prefill_request_count
        .checked_add(decode_request_count)
        .ok_or_else(|| format!("group {group_index} request count overflows u32"))?;
    // One row per prefill request and every decode query row: a verify scores
    // all of them, and plain decode submits one per request.
    let logits_rows = prefill_request_count
        .checked_add(decode_tokens)
        .ok_or_else(|| format!("group {group_index} logits row count overflows u32"))?;
    Ok(NormalizedGroup {
        batch_tokens,
        request_count,
        logits_rows,
        endpoint_context_lens,
        attention_input: attention_input(
            prefill_query_cache_pairs,
            group.decode_kv_lens.clone(),
            verify_width,
            true,
        ),
    })
}

/// One group's attention input, with each request classified the way vLLM's
/// DSA indexer metadata does ([`runs_as_decode`]).
///
/// `prefill_query_cache_pairs` are `(append, prefix + append)`. A one-token
/// append after a cached prefix joins the decodes when `appends_join_decodes`:
/// always without speculation, and under a verify when the deployment's
/// indexer splits by query length ([`VerifyDecodeSplit::ByQueryLength`]). It then runs the paged decode indexer
/// instead of the prefill indexer over its whole context. The decode launch
/// here is uniform, so under a verify that request is billed a whole
/// `verify_width` row group.
pub(crate) fn attention_input(
    prefill_query_cache_pairs: Vec<(u32, u32)>,
    mut decode_context_lens: Vec<u32>,
    verify_width: u32,
    appends_join_decodes: bool,
) -> VllmGlm52DsaAttnLocalWorkletInput {
    let mut prefills = Vec::with_capacity(prefill_query_cache_pairs.len());
    for (append, cache) in prefill_query_cache_pairs {
        if appends_join_decodes && runs_as_decode(cache - append, append) {
            decode_context_lens.push(cache.max(verify_width));
        } else {
            prefills.push((append, cache));
        }
    }
    let prefill_rows: u32 = prefills.iter().map(|&(append, _)| append).sum();
    let decode_requests = decode_context_lens.len() as u32;
    let decode = decode_context_lens
        .iter()
        .copied()
        .max()
        .map(|context_len| VllmGlm52DsaAttnLocalDecodeInput {
            batch_size: decode_requests,
            context_len,
            context_lens: Some(decode_context_lens),
            requires_padding: false,
        });
    VllmGlm52DsaAttnLocalWorkletInput {
        num_new_tokens: prefill_rows + decode_requests * verify_width,
        prefill_query_cache_pairs: prefills,
        decode,
        indexer_logits_pairs: None,
    }
}

/// How a deployment's DSA indexer metadata splits a speculative batch into
/// decodes and prefills (`DeepseekV32IndexerMetadataBuilder.build` calling
/// `split_decodes_and_prefills` with `decode_threshold = 1 + k`).
///
/// It decides where a one-token append after a cached prefix runs while the
/// batch also carries `1 + k`-row verifies. The sparse-MLA builder on these
/// deployments (FlashInfer sparse) does not require uniform decodes, but the
/// indexer's decode launch is the one the append's context makes expensive,
/// so the indexer's split decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerifyDecodeSplit {
    /// `require_uniform`: a request whose query length differs from the
    /// leading verify is a prefill, so the append runs the prefill indexer.
    /// Fork 4b0cab646 (the GLM-5.2 NVFP4 MTP capture) on B200 without the FP4
    /// indexer cache (`require_uniform = not use_flattening`).
    UniformQueryLength,
    /// Every request with at most `1 + k` query tokens is a decode, so the
    /// append joins the decodes. Fork 79838a5a18 (the GLM-5.3 NVFP4 DFlash2
    /// capture) on B200 (`require_uniform = not (use_flattening or
    /// supports_varlen)`, varlen paged MQA logits on SM100).
    ByQueryLength,
}

/// vLLM runs sparse attention as one FlashInfer launch over every token row of
/// the batch, prefill and decode alike, so the batch fits that launch or the
/// iteration fails.
pub(crate) fn check_sparse_attention_rows(
    group_index: usize,
    rows: u32,
) -> std::result::Result<(), String> {
    if rows > MAX_LAUNCH_QUERY_ROWS {
        return Err(format!(
            "group {group_index} has {rows} token rows; the sparse attention launch takes at most {MAX_LAUNCH_QUERY_ROWS}"
        ));
    }
    Ok(())
}

pub(crate) fn normalize_speculative_input(
    input: &SpeculativeArchInput,
    draft_tokens: u32,
    max_model_len: u32,
    verify_decodes: VerifyDecodeSplit,
) -> std::result::Result<NormalizedBatch, String> {
    // The compiled tree already assumes a depth. An iteration that drafted a
    // different one would be billed against the wrong measured identities, so
    // the mismatch is an error rather than a reshape.
    if input.draft_tokens != draft_tokens {
        return Err(format!(
            "input draft_tokens {} must match model draft_tokens {draft_tokens}",
            input.draft_tokens
        ));
    }
    if input.groups.len() != 1 {
        return Err(format!(
            "expected exactly one tensor-parallel attention group, got {}",
            input.groups.len()
        ));
    }
    let mut groups = Vec::with_capacity(input.groups.len());
    let mut total_tokens = 0_u32;
    for (group_index, group) in input.groups.iter().enumerate() {
        let mut prefill_tokens = 0_u32;
        let mut prefill_query_cache_pairs = Vec::with_capacity(group.prefill_chunk_pairs.len());
        let mut endpoint_context_lens =
            Vec::with_capacity(group.prefill_chunk_pairs.len() + group.decode_requests.len());
        for (request_index, &(prefix, append)) in group.prefill_chunk_pairs.iter().enumerate() {
            if append == 0 {
                return Err(format!(
                    "group {group_index} prefill request {request_index} append must be nonzero"
                ));
            }
            let cache_tokens = prefix.checked_add(append).ok_or_else(|| {
                format!("group {group_index} prefill request {request_index} prefix+append overflows u32")
            })?;
            if cache_tokens > max_model_len {
                return Err(format!(
                    "group {group_index} prefill request {request_index} context {cache_tokens} exceeds max_model_len {max_model_len}"
                ));
            }
            prefill_tokens = prefill_tokens
                .checked_add(append)
                .ok_or_else(|| format!("group {group_index} prefill token sum overflows u32"))?;
            prefill_query_cache_pairs.push((append, cache_tokens));
            endpoint_context_lens.push(cache_tokens);
        }
        if group.prefill_tokens != prefill_tokens {
            return Err(format!(
                "group {group_index} prefill_tokens {} must equal append sum {prefill_tokens}",
                group.prefill_tokens
            ));
        }

        let decode_request_count = u32::try_from(group.decode_requests.len())
            .map_err(|_| format!("group {group_index} decode request count exceeds u32"))?;
        let mut decode_tokens = 0_u32;
        let mut decode_context_lens = Vec::with_capacity(group.decode_requests.len());
        let mut ragged_verify_pairs = Vec::new();
        for (request_index, decode) in group.decode_requests.iter().enumerate() {
            // A full verify window runs the uniform `k + 1`-row decode kernels;
            // acceptance truncates the output after this compute, not the
            // compute. Only a request at max_model_len verifies fewer rows, and
            // that ragged row cannot share the uniform launch: price it on the
            // prefill-shaped `(query, cache)` path, a profiled shape. Such
            // steps are rare (the last verifies of a request ending within
            // `k` of the limit).
            let clipped = decode
                .check_verify_row(draft_tokens, max_model_len)
                .map_err(|reason| {
                    format!("group {group_index} decode request {request_index}: {reason}")
                })?;
            decode_tokens = decode_tokens
                .checked_add(decode.query_len)
                .ok_or_else(|| format!("group {group_index} decode token sum overflows u32"))?;
            endpoint_context_lens.push(decode.kv_len);
            if clipped {
                ragged_verify_pairs.push((decode.query_len, decode.kv_len));
                continue;
            }
            decode_context_lens.push(decode.kv_len);
        }
        if group.decode_tokens != decode_tokens {
            return Err(format!(
                "group {group_index} decode_tokens {} must equal query_len sum {decode_tokens}",
                group.decode_tokens
            ));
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
        check_sparse_attention_rows(group_index, batch_tokens)?;
        let prefill_request_count = u32::try_from(group.prefill_chunk_pairs.len())
            .map_err(|_| format!("group {group_index} prefill request count exceeds u32"))?;
        let request_count = prefill_request_count
            .checked_add(decode_request_count)
            .ok_or_else(|| format!("group {group_index} request count overflows u32"))?;
        // Every verified row is scored, so the head is wider than the request
        // count by exactly the drafted positions.
        let logits_rows = prefill_request_count
            .checked_add(decode_tokens)
            .ok_or_else(|| format!("group {group_index} logits row count overflows u32"))?;
        total_tokens = total_tokens
            .checked_add(batch_tokens)
            .ok_or_else(|| "pooled token count overflows u32".to_string())?;
        groups.push(NormalizedGroup {
            batch_tokens,
            request_count,
            logits_rows,
            endpoint_context_lens,
            attention_input: {
                let mut attention = attention_input(
                    prefill_query_cache_pairs,
                    decode_context_lens,
                    draft_tokens + 1,
                    verify_decodes == VerifyDecodeSplit::ByQueryLength,
                );
                for &(query, cache) in &ragged_verify_pairs {
                    attention.num_new_tokens += query;
                    attention.prefill_query_cache_pairs.push((query, cache));
                }
                attention
            },
        });
    }
    Ok(NormalizedBatch {
        groups,
        total_tokens,
    })
}

/// One decoder layer's MLA cache for one token on one rank: one FP8
/// (kv_lora_rank + rope_dim) vector.
pub(crate) fn mla_bytes_per_layer_token() -> u64 {
    u64::from(KV_LORA_RANK + ROPE_DIM) * u64::from(DType::Fp8E4m3.size_bytes())
}

/// One indexer layer's DSA index cache for one token on one rank: the FP8
/// index key plus one FP32 scale.
pub(crate) fn indexer_bytes_per_layer_token() -> u64 {
    u64::from(INDEX_HEAD_DIM + DType::Fp32.size_bytes())
}

/// Name of the layout part holding the MLA latent, the part SGLang HiSparse
/// moves to host memory.
pub(crate) const MLA_LATENT_PART: &str = "mla";

/// The MLA latent and DSA index caches of `mla_layers` and `index_layers`
/// layers over an attention TP group of `attn_tp` ranks. vLLM and SGLang
/// replicate both on every rank, so the group keeps `attn_tp` copies.
/// `mla_model` and `index_model` say whose layers each part counts:
/// [`ModelRole::TargetAndDraft`] when it includes an MTP layer.
pub(crate) fn mla_dsa_kv_cache_layout(
    mla_layers: u32,
    index_layers: u32,
    attn_tp: u16,
    mla_model: ModelRole,
    index_model: ModelRole,
) -> KvCacheLayout {
    let replicas = u32::from(attn_tp);
    KvCacheLayout::new()
        .with_part(
            KvCachePart::per_token(
                MLA_LATENT_PART,
                u64::from(mla_layers) * mla_bytes_per_layer_token(),
                KvPrecision::FP8_E4M3,
            )
            .held_by(mla_model)
            .replicated(replicas),
        )
        .with_part(
            KvCachePart::per_token(
                "indexer",
                u64::from(index_layers) * indexer_bytes_per_layer_token(),
                DSA_INDEX_KEY_PRECISION,
            )
            .held_by(index_model)
            .replicated(replicas),
        )
}

/// A DSA index key: FP8 values with one FP32 scale per 128-wide key.
pub(crate) const DSA_INDEX_KEY_PRECISION: KvPrecision =
    KvPrecision::block_scaled(ElementType::Fp8E4m3, ElementType::Fp32, INDEX_HEAD_DIM);

/// The whole model's cache: the latent of all 78 body layers and the index key
/// of the 21 full-index layers, plus the MTP layer's latent and index key.
///
/// vLLM builds an indexer, and so an index cache, only on a layer that
/// computes its own top-k; a shared layer reuses the previous result and has
/// none. The MTP layer always builds one, whether or not its later draft steps
/// share the index (fork `deepseek_v2.py`, `DeepseekV2MLAAttention`).
pub(crate) fn kv_cache_layout(attn_tp: u16, mtp_mode: Glm52MtpMode) -> KvCacheLayout {
    let (mtp, model) = match mtp_mode {
        Glm52MtpMode::Off => (0, ModelRole::Target),
        Glm52MtpMode::FullIndex | Glm52MtpMode::IndexShare => {
            (NUM_MTP_LAYERS, ModelRole::TargetAndDraft)
        }
    };
    mla_dsa_kv_cache_layout(
        NUM_LAYERS + mtp,
        FULL_INDEX_LAYERS.len() as u32 + mtp,
        attn_tp,
        model,
        model,
    )
}
