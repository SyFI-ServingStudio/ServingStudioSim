//! SGLang's GLM-5.2: the deployment parameters, the KV cache layout and how an iteration is read.

use crate::contract::kv_layout::{KvCacheLayout, ModelRole};
use crate::contract::UnifiedArchInput;
use crate::unison::model::glm52::batch::{
    SglangGlm52DsaAttnLocalDecodeInput, SglangGlm52DsaAttnLocalWorkletInput,
};
use crate::unison::model::glm52::config::Glm52MtpMode;
use crate::unison::model::glm52::vllm_rules::mla_dsa_kv_cache_layout;

pub(crate) const NUM_LAYERS: u32 = 78;

/// SGLang runs the FlashInfer fused all-reduce for any batch of at most this
/// many tokens, with no byte limit (`FUSE_ALLREDUCE_MAX_BATCH_SIZE`,
/// `layers/communicator.py:162-179`); the workspace is pre-sized for it
/// (`model_executor/runner/base_runner.py:265-276`). vLLM's byte cap (1 MiB =
/// 85 tokens at TP8) does not apply to SGLang.
pub(crate) const SGLANG_MAX_FUSED_TOKENS: u32 = 2_048;

#[derive(Clone, Debug)]
pub struct Glm52SglangNvfp4TpDsaMoeParallel {
    pub tp_size: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedGroup {
    pub(crate) batch_tokens: u32,
    pub(crate) decode_tokens: u32,
    pub(crate) request_count: u32,
    decode_context: Option<u32>,
    pub(crate) attention_input: SglangGlm52DsaAttnLocalWorkletInput,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedBatch {
    pub(crate) group: NormalizedGroup,
    pub(crate) total_tokens: u32,
}

impl NormalizedBatch {
    pub(crate) fn decode_only(&self) -> Self {
        let context_lens = self
            .group
            .attention_input
            .decode
            .as_ref()
            .and_then(|decode| decode.context_lens.clone());
        let group = NormalizedGroup {
            batch_tokens: self.group.decode_tokens,
            decode_tokens: self.group.decode_tokens,
            request_count: self.group.decode_tokens,
            decode_context: self.group.decode_context,
            attention_input: SglangGlm52DsaAttnLocalWorkletInput {
                num_new_tokens: self.group.decode_tokens,
                prefill_query_cache_pairs: Vec::new(),
                decode: self.group.decode_context.map(|context_len| {
                    SglangGlm52DsaAttnLocalDecodeInput {
                        batch_size: self.group.decode_tokens,
                        context_len,
                        context_lens,
                        requires_padding: false,
                    }
                }),
                indexer_logits_pairs: None,
            },
        };
        Self {
            total_tokens: group.batch_tokens,
            group,
        }
    }
}

pub(crate) fn normalize_input(
    input: &UnifiedArchInput,
    max_model_len: u32,
) -> std::result::Result<NormalizedBatch, String> {
    if input.groups.len() != 1 {
        return Err(format!(
            "expected exactly one attention group, got {}",
            input.groups.len()
        ));
    }
    let source = &input.groups[0];
    let mut prefill_tokens = 0_u32;
    let mut prefill_query_cache_pairs = Vec::with_capacity(source.prefill_chunk_pairs.len());
    for (request, &(prefix, append)) in source.prefill_chunk_pairs.iter().enumerate() {
        if append == 0 {
            return Err(format!("prefill request {request} append must be nonzero"));
        }
        let context = prefix
            .checked_add(append)
            .ok_or_else(|| format!("prefill request {request} context overflows u32"))?;
        if context > max_model_len {
            return Err(format!(
                "prefill request {request} context {context} exceeds {max_model_len}"
            ));
        }
        prefill_tokens = prefill_tokens
            .checked_add(append)
            .ok_or_else(|| "prefill token sum overflows u32".to_string())?;
        prefill_query_cache_pairs.push((append, context));
    }
    if source.prefill_tokens != prefill_tokens {
        return Err(format!(
            "prefill_tokens {} must equal append sum {prefill_tokens}",
            source.prefill_tokens
        ));
    }
    let decode_tokens = u32::try_from(source.decode_kv_lens.len())
        .map_err(|_| "decode request count exceeds u32".to_string())?;
    if source.decode_tokens != decode_tokens {
        return Err(format!(
            "decode_tokens {} must equal context count {decode_tokens}",
            source.decode_tokens
        ));
    }
    let mut decode_context = None;
    for (request, &context) in source.decode_kv_lens.iter().enumerate() {
        if !(1..=max_model_len).contains(&context) {
            return Err(format!(
                "decode request {request} context {context} must be in 1..={max_model_len}"
            ));
        }
        decode_context = Some(decode_context.map_or(context, |current: u32| current.max(context)));
    }
    let batch_tokens = prefill_tokens
        .checked_add(decode_tokens)
        .ok_or_else(|| "batch token sum overflows u32".to_string())?;
    if source.batch_tokens != batch_tokens {
        return Err(format!(
            "batch_tokens {} must equal prefill+decode {batch_tokens}",
            source.batch_tokens
        ));
    }
    let request_count =
        u32::try_from(source.prefill_chunk_pairs.len() + source.decode_kv_lens.len())
            .map_err(|_| "request count exceeds u32".to_string())?;
    Ok(NormalizedBatch {
        total_tokens: batch_tokens,
        group: NormalizedGroup {
            batch_tokens,
            decode_tokens,
            request_count,
            decode_context,
            attention_input: SglangGlm52DsaAttnLocalWorkletInput {
                num_new_tokens: batch_tokens,
                prefill_query_cache_pairs,
                decode: decode_context.map(|context_len| SglangGlm52DsaAttnLocalDecodeInput {
                    batch_size: decode_tokens,
                    context_len,
                    context_lens: Some(source.decode_kv_lens.clone()),
                    requires_padding: false,
                }),
                indexer_logits_pairs: None,
            },
        },
    })
}

/// SGLang's NSA pools keep vLLM's FP8 latent and index key, replicated on
/// every TP rank, but give every layer an index key (`IndexKeyCache` spans the
/// pool's `layer_num`), shared or not. The MTP layer adds its latent and,
/// unless it shares the previous layer's index, its key.
pub(crate) fn kv_cache_layout(tp_size: u16, mtp_mode: Glm52MtpMode) -> KvCacheLayout {
    let (mtp_mla, mtp_index) = match mtp_mode {
        Glm52MtpMode::Off => (0, 0),
        Glm52MtpMode::FullIndex => (1, 1),
        Glm52MtpMode::IndexShare => (1, 0),
    };
    let model = |mtp_layers: u32| {
        if mtp_layers > 0 {
            ModelRole::TargetAndDraft
        } else {
            ModelRole::Target
        }
    };
    mla_dsa_kv_cache_layout(
        NUM_LAYERS + mtp_mla,
        NUM_LAYERS + mtp_index,
        tp_size,
        model(mtp_mla),
        model(mtp_index),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::ArchGroupInput;

    #[test]
    fn topology_state_and_mtp_modes_are_exact() {
        let bytes = |mode| kv_cache_layout(4, mode).per_token_bytes();
        assert_eq!(bytes(Glm52MtpMode::Off), 220_896);
        assert_eq!(bytes(Glm52MtpMode::FullIndex), 223_728);
        assert_eq!(bytes(Glm52MtpMode::IndexShare), 223_200);
    }

    fn group(prefill_tokens: u32, decode_lens: Vec<u32>, pairs: Vec<(u32, u32)>) -> ArchGroupInput {
        let decode_tokens = decode_lens.len() as u32;
        ArchGroupInput {
            batch_tokens: prefill_tokens + decode_tokens,
            prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs: pairs,
            decode_kv_lens: decode_lens,
            total_kv_len: 0,
        }
    }

    #[test]
    fn input_lowering_preserves_exact_request_shapes_without_padding() {
        let input = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![group(5, vec![64, 91], vec![(3, 2), (0, 3)])],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        let normalized = normalize_input(&input, 8_192).unwrap();
        assert_eq!(normalized.total_tokens, 7);
        assert_eq!(
            normalized.group.attention_input.prefill_query_cache_pairs,
            vec![(2, 5), (3, 3)]
        );
        let decode = normalized.group.attention_input.decode.as_ref().unwrap();
        assert_eq!(decode.batch_size, 2);
        assert_eq!(decode.context_len, 91);
        assert_eq!(decode.context_lens.as_deref(), Some(&[64, 91][..]));
        assert!(!decode.requires_padding);
        assert_eq!(normalized.group.request_count, 4);

        let mtp = normalized.decode_only();
        assert_eq!(mtp.total_tokens, 2);
        assert!(mtp
            .group
            .attention_input
            .prefill_query_cache_pairs
            .is_empty());
        assert_eq!(
            mtp.group
                .attention_input
                .decode
                .as_ref()
                .and_then(|value| value.context_lens.as_deref()),
            Some(&[64, 91][..])
        );
    }
}
