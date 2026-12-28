//! Small launches of a speculative step outside the forward, priced by bytes: (name, launches, rows, bytes read / written per row).
//! vLLM: fork MRV2 call sites, `logs/20261106_0_dsv41_dspark_capture`. DeepInfer a679bb8 + CPU-Engram patches: `layers/sampler.py`,
//! `models/mtp/dflash.py` (in `model_executor/`), Slurm job 24554 (`logs/20261120_0_deepinfer_decode_nsys`).

use crate::unison::model::deepseek_v41::config::{DeepseekV41ModelCfg, KV_BLOCK_SIZE, SWA_BLOCK_SIZE};
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Extent};
use crate::unison::op;

use super::attention::{Geometry, ROWS};
use super::batch::{
    has_rows, DraftGroups, BATCH_CAPACITY_ROWS, BLOCK_TABLE_ENTRIES, KV_SLOT_ROWS, REQUEST_OFFSETS, SAMPLED_ROWS, SEQUENCE_SLOTS, STEP_REQUESTS, TARGET_ROWS, UNFILLED_ROWS,
};
use super::draft::DeepInferSampler;

const I32: u32 = 4;
const I64: u32 = 8;
const BF16: u32 = 2;
const FP32: u32 = 4;
const DRAFT_REQUESTS: RowCountSource = RowCountSource::Requests;

type Launch = (&'static str, u32, RowCountSource, u32, u32);

pub fn launch(phase: &str, launches: &[Launch]) {
    for &(local, count, rows, reads, writes) in launches.iter().filter(|(_, count, ..)| *count > 0) {
        let name = format!("{phase}.{local}");
        let once = || {
            let read = (reads > 0).then(|| dsl::omitted_writer(&format!("{name}.read"), &[], vec![Extent::BatchRows(rows), Extent::Fixed(Dim::lit(reads))], DType::Int8,
                "only how many bytes the next launch reads per row is recorded, not which tensors they are"));
            op::row_stream(&name, rows, read.as_slice(), &[("written", vec![Dim::lit(writes)], DType::Int8)]);
        };
        dsl::when(&has_rows(rows), || if count == 1 { once() } else { op::repeat(&name, count, once) });
    }
}

/// How many distinct compression ratios there are; `compressed_only` counts only those above 1.
fn distinct_ratios(model: &DeepseekV41ModelCfg, layers: &[u32], compressed_only: bool) -> u32 {
    let ratios: std::collections::BTreeSet<u32> = layers.iter().map(|&layer| model.compress_ratios[layer as usize]).filter(|&ratio| !compressed_only || ratio > 1).collect();
    ratios.len() as u32
}

/// A vLLM step: metadata before the model, fills in the forward, sampling, the draft's inputs and outputs, bookkeeping.
pub fn vllm(geometry: &Geometry, groups: &DraftGroups, draft_tokens: u32) {
    let model = &geometry.model;
    let window = model.sliding_window;
    let verify = draft_tokens + 1;
    let swa = groups.kv.swa;
    let index_table = geometry.max_model_len.div_ceil(KV_BLOCK_SIZE);
    let index_specs = distinct_ratios(model, &model.index_source_layer_ids, false);
    let compressed_builders = distinct_ratios(model, &model.kv_source_layer_ids, true) + distinct_ratios(model, &model.index_source_layer_ids, true);
    // Under TP the gathered logits are copied once more.
    let gathers = u32::from(geometry.tensor_parallel.rank_count > 1);
    let (logits, hidden) = (BF16 * model.vocab_size, BF16 * model.hidden_size);
    let window_blocks = I32 * window.div_ceil(SWA_BLOCK_SIZE);
    launch("plumbing.preprocess", &[
        ("swa_indices", swa, TARGET_ROWS, I64 + 3 * I32 + window_blocks, I32 * window + I32),
        ("swa_valid_mask", swa, TARGET_ROWS, I64, 1),
        ("swa_lens_tail_fill", swa, UNFILLED_ROWS, 0, I32),
        ("indexer_schedule_metadata", index_specs, TARGET_ROWS, 2 * I32, 1),
        ("indexer_decode_metadata", index_specs, TARGET_ROWS, I32 * index_table, I32 * index_table + 3 * I32),
        ("compressed_slot_fill", compressed_builders, BATCH_CAPACITY_ROWS, 0, I64),
        ("compressed_slot_mapping", compressed_builders, TARGET_ROWS, I64 + I32 / 2, I64),
        ("gather_block_tables", 1, BLOCK_TABLE_ENTRIES, I32, I32),
        ("combine_tokens", 1, STEP_REQUESTS, draft_tokens * I64 + 2 * I64, verify * (I32 + I64)),
        ("slot_mappings", 1, KV_SLOT_ROWS, 0, I64),
        ("engram_lookback", 1, SEQUENCE_SLOTS, 0, I32 * model.engram_lookback_depth),
        ("token_request_mapping", 1, TARGET_ROWS, 0, I32),
    ]);
    launch("plumbing.forward", &[("indexer_topk_fill", model.index_source_layer_ids.len() as u32, TARGET_ROWS, 0, I32 * model.index_topk)]);
    launch("plumbing.sample", &[
        ("logits_gather_copy", gathers, SAMPLED_ROWS, logits, logits),
        ("logits_hidden_gather", 1, SAMPLED_ROWS, hidden + I64, hidden),
        ("gather_draft_sampled", 1, SAMPLED_ROWS, 4 * I64 + I32, I64),
        ("cu_num_logits_offset", 1, REQUEST_OFFSETS, I32, I32),
        ("num_sampled_and_rejected", 1, STEP_REQUESTS, 2 * I64 + I32, 2 * I32),
    ]);
    launch("plumbing.draft", &[
        ("prepare_inputs", groups.draft_kv, STEP_REQUESTS, verify * I64 + 5 * I64, draft_tokens * (I32 + 4 * I64 + 1) + verify * 2 * I64 + 3 * I32 + I64),
        ("swa_indices", groups.draft_kv, ROWS, I64 + 3 * I32 + window_blocks, I32 * (window + draft_tokens) + I32),
        ("swa_valid_mask", groups.draft_kv, ROWS, I64, 1),
        ("token_request_mapping", groups.draft_kv, ROWS, 0, I32),
        ("logits_gather_copy", gathers, ROWS, logits, logits),
        ("hidden_gather", 1, ROWS, hidden + I64, hidden),
        ("token_column_write", draft_tokens, DRAFT_REQUESTS, I64, I64),
        ("anchor_gather", 1, DRAFT_REQUESTS, I64 + I32, I64),
        ("draft_tokens_scatter", 1, STEP_REQUESTS, draft_tokens * I64 + I64, draft_tokens * I64),
    ]);
    launch("plumbing.bookkeep", &[("post_update", 1, STEP_REQUESTS, verify * I64 + I64, verify * I32 + 2 * I64)]);
}

/// A DeepInfer step. The draft's embedding is not here: its forward records it.
pub fn deepinfer(geometry: &Geometry, page_tokens: u32, sampler: &DeepInferSampler, draft_layers: u32, draft_tokens: u32, markov_rank: u32) {
    let model = &geometry.model;
    let hidden = BF16 * model.hidden_size;
    let block_table = I32 * geometry.max_model_len.div_ceil(page_tokens);
    let ngram = model.engram_lookback_depth + 1;
    let (kept, logprobs) = (sampler.kept_logits, sampler.top_logprobs);
    launch("dflash.prep", &[
        ("compute_seqlens_k", 1, STEP_REQUESTS, 3 * I32, 2 * I32),
        ("prepare_decode_metadata", 1, TARGET_ROWS, 2 * I32, 2 * I32 + I64),
        ("copy_block_tables", 1, STEP_REQUESTS, block_table, block_table),
        ("gather_input_ids", 1, TARGET_ROWS, I64 + I32, I32),
        ("gather_engram_tokens", 1, TARGET_ROWS, ngram * I32, ngram * I32),
        ("gather", 1, TARGET_ROWS, I32, I32),
        ("engram_hash", 1, TARGET_ROWS, ngram * I32, model.engram_hash_heads * ngram * I64),
        ("load_kv_index", 1, TARGET_ROWS, I32, model.sliding_window * I32),
    ]);
    launch("dflash.main_cache", &[("dflash_input_store", draft_layers, TARGET_ROWS, hidden, hidden)]);
    launch("dflash.verify", &[
        ("expand_sampling_params", 1, SAMPLED_ROWS, I64 + 3 * I64, 3 * I64),
        ("prepare_verification_metadata", 1, STEP_REQUESTS, I64, (draft_tokens + 1) * (2 * I32 + 1)),
        ("gather", 1, SAMPLED_ROWS, hidden, hidden),
        ("map_lookup_index", 1, SAMPLED_ROWS, I64, I32),
        ("map_lookup_key", 1, SAMPLED_ROWS, kept * I32 + I64, I32),
        ("remap_draft_topk", 1, SAMPLED_ROWS, kept * (FP32 + 2 * I32), kept * (FP32 + I32) + I64),
        ("scatter_gather", u32::from(logprobs > 0), SAMPLED_ROWS, logprobs * I64, logprobs * I32),
        ("get_accept_result", 1, SAMPLED_ROWS, 2 * I64 + 2, 2 * I32 - 2),
        ("finalize_verification", 2, SAMPLED_ROWS, 3 * I64 + logprobs * I64, 6 * I64 + logprobs * I64),
    ]);
    launch("dflash.draft_prep", &[
        ("copy_decode_input", 1, DRAFT_REQUESTS, 2 * I32, 2 * I32),
        ("dflash_get_input", 1, ROWS, 2 * I32, 3 * I32),
    ]);
    launch("dflash.markov", &[
        ("markov_w1_gather", draft_tokens, DRAFT_REQUESTS, markov_rank * BF16 + I32, markov_rank * BF16),
        ("confidence_head", draft_tokens, DRAFT_REQUESTS, hidden + markov_rank * BF16, FP32),
        ("token_scatter", draft_tokens, DRAFT_REQUESTS, I64, I32),
        ("store_mtp_info", 1, ROWS, I64, kept * (FP32 + I32)),
    ]);
}

/// One step's sizes the plumbing reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PlumbingShape {
    pub padded_tokens: u32,
    pub requests: u32,
    /// Context length of each scheduled request (its KV after this step).
    pub contexts: Vec<u32>,
    pub logits_rows: u32,
    pub draft_requests: u32,
    pub draft_rows: u32,
}
