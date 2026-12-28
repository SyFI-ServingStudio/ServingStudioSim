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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::ArchGroupInput;

    const NUM_EXPERTS: u32 = 256;

    #[test]
    fn a_token_reaches_fewer_ranks_than_it_picks_experts() {
        // GLM-5.2: 8 picks out of 256 slots over 8 ranks collide often enough
        // that a token crosses the wire ~5.3 times, not 8. Using top_k here
        // would over-count the transfer by 1.5x.
        let glm = destinations_per_token(8, ROUTER_TOP_K, NUM_EXPERTS);
        assert!(
            (glm - 5.2947).abs() < 1e-3,
            "expected ~5.2947 destinations per token, got {glm}"
        );
        assert!(glm < f64::from(ROUTER_TOP_K));

        // The two degenerate ends are exact, not approximated.
        assert_eq!(destinations_per_token(8, 1, 256), 1.0);
        assert_eq!(destinations_per_token(8, 256, 256), 8.0);
        // Wider groups fan out further at the same top_k.
        assert!(destinations_per_token(16, 8, 256) > destinations_per_token(4, 8, 256));
    }

    #[test]
    fn a_live_transfer_never_rounds_down_to_no_rows() {
        assert_eq!(rows_from_tokens(0, 5.29), 0);
        // One token still crosses the wire even if the rate rounds below 1.
        assert_eq!(rows_from_tokens(1, 0.4), 1);
        assert_eq!(rows_from_tokens(1_024, 5.2947), 5_422);
    }

    #[test]
    fn the_two_transfer_axes_agree_on_a_balanced_batch_and_split_on_a_skewed_one() {
        // Balanced: `ep_size` DP groups of equal size against a uniform
        // popularity shard must land on the diagonal, because every row one rank
        // sends is a row another rank receives and nothing breaks the symmetry.
        let ep_size = 8_u32;
        let tokens_per_group = 1_024_u32;
        let rows_per_token = destinations_per_token(ep_size, ROUTER_TOP_K, NUM_EXPERTS);
        let send = rows_from_tokens(tokens_per_group, rows_per_token);

        let selections = tokens_per_group * ep_size * ROUTER_TOP_K;
        let uniform_ppm = vec![1_000_000 / NUM_EXPERTS; (NUM_EXPERTS / ep_size) as usize];
        let recv = rows_from_tokens(
            rows_for_rank(selections, &uniform_ppm),
            rows_per_token / f64::from(ROUTER_TOP_K),
        );
        let drift = (f64::from(send) - f64::from(recv)).abs() / f64::from(send);
        assert!(
            drift < 0.01,
            "balanced batch should be on the diagonal: {send} vs {recv}"
        );

        // A hot shard pulls the receive side up without touching the send side.
        let mut skewed_ppm = uniform_ppm.clone();
        skewed_ppm[0] *= 4;
        let skewed_recv = rows_from_tokens(
            rows_for_rank(selections, &skewed_ppm),
            rows_per_token / f64::from(ROUTER_TOP_K),
        );
        assert!(
            skewed_recv > recv,
            "a hotter shard must receive more rows: {skewed_recv} vs {recv}"
        );
        // ...and the pair stays inside what conservation allows, which is what
        // the kernel's `infeasible_mask` strips from the grid.
        assert!(f64::from(skewed_recv) <= f64::from(send) * f64::from(ep_size));
    }

    #[test]
    fn state_and_topology_contracts_are_exact() {
        let bytes = |mode| kv_cache_layout(mode).per_token_bytes();
        assert_eq!(bytes(Glm52MtpMode::Off), 92_628);
        assert_eq!(bytes(Glm52MtpMode::FullIndex), 93_912);
        assert_eq!(bytes(Glm52MtpMode::IndexShare), 93_912);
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
    fn input_lowering_handles_prefill_decode_mixed_and_empty_groups() {
        let input = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![
                group(5, vec![64, 91], vec![(3, 2), (0, 3)]),
                ArchGroupInput::default(),
            ],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        let normalized = normalize_input(&input, 2).unwrap();
        assert_eq!(normalized.total_tokens, 7);
        assert_eq!(normalized.routed_selections, 56);
        assert_eq!(
            normalized.groups[0]
                .attention_input
                .prefill_query_cache_pairs,
            vec![(2, 5), (3, 3)]
        );
        assert_eq!(
            normalized.groups[0]
                .attention_input
                .decode
                .as_ref()
                .unwrap()
                .batch_size,
            2
        );
        assert_eq!(
            normalized.groups[0]
                .attention_input
                .decode
                .as_ref()
                .unwrap()
                .context_len,
            91
        );
        assert!(
            !normalized.groups[0]
                .attention_input
                .decode
                .as_ref()
                .unwrap()
                .requires_padding
        );
        assert_eq!(normalized.groups[0].request_count, 4);
        assert_eq!(normalized.groups[1].batch_tokens, 0);
        let mtp = normalized.decode_only();
        assert_eq!(mtp.total_tokens, 2);
        assert!(mtp.groups[0]
            .attention_input
            .prefill_query_cache_pairs
            .is_empty());
    }

    #[test]
    fn input_validation_rejects_group_count_counts_context_and_overflow() {
        let empty = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![ArchGroupInput::default(); 2],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        assert!(normalize_input(&empty, 2).is_ok());
        assert!(normalize_input(&empty, 1).is_err());

        let bad_prefill = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![group(1, vec![], vec![(0, 2)])],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        assert!(normalize_input(&bad_prefill, 1).is_err());
        let bad_decode = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![group(0, vec![0], vec![])],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        assert!(normalize_input(&bad_decode, 1).is_err());
        let too_long = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![group(0, vec![TIMING_MAX_MODEL_LEN + 1], vec![])],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        assert!(normalize_input(&too_long, 1).is_err());
        let overflow = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![ArchGroupInput {
                batch_tokens: u32::MAX,
                prefill_tokens: u32::MAX,
                decode_tokens: 1,
                prefill_chunk_pairs: vec![(0, u32::MAX)],
                decode_kv_lens: vec![1],
                total_kv_len: 0,
            }],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        assert!(normalize_input(&overflow, 1).is_err());
    }
}
