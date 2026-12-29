//! Deployment: checks one iteration's input and builds the batches the forward uses.
//!
//! A verify request normally has draft tokens + 1 rows. Near max_model_len the scheduler shortens it, and each layer type classes the
//! shortened requests differently:
//! - QSA has only full-width decode launches, so shortened requests take the prefill path;
//! - the GDN and PLE convolutions: one that still carries drafts is a verify request (launched at full width), one with a single row
//!   left is a plain decode, which GDN treats as a one-token prefill.

use contract::SpeculativeArchInput;
use language::batch::{fits_capture, BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};

/// The batch GDN sees: its prefill list includes the decodes with a single row left.
pub const GDN: &str = "gdn";
/// The MTP passes after the first: one row per request.
pub const ENDPOINTS: &str = "endpoints";

// Row counts in both the iteration's batch and the ENDPOINTS batch.
/// Rows the kernels outside the graph (eager) launch with: the padded rows when the full graph is replayed, else the real rows.
pub const EAGER_ROWS: RowCountSource = RowCountSource::Named("eager_rows");
/// Requests covered by QSA's decode launch: when the full graph is replayed, the padded rows also make up whole requests.
pub const LAUNCHED_DECODES: RowCountSource = RowCountSource::Named("launched_decodes");
/// Rows of the flattened residual streams: one per stream.
pub const STREAM_ROWS: RowCountSource = RowCountSource::Named("stream_rows");

// Only in the iteration's batch.
/// Rows the target model computes logits for: one per prefill request plus every verify row.
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// Requests searched when computing the n-gram row numbers.
pub const NGRAM_REQUESTS: RowCountSource = RowCountSource::Named("ngram_requests");
/// Requests whose recurrent states are copied because their tokens reach a new cache block.
pub const STATE_COPY_REQUESTS: RowCountSource = RowCountSource::Named("state_copy_requests");

/// One class of requests in the PLE short convolution: the L1 mode and the names of its row counts and condition.
pub struct ShortConvClass {
    pub mode: &'static str,
    requests: &'static str,
    tokens_per_request: &'static str,
    present: &'static str,
}

impl ShortConvClass {
    pub fn requests(&self) -> RowCountSource {
        RowCountSource::Named(self.requests)
    }
    pub fn tokens_per_request(&self) -> RowCountSource {
        RowCountSource::Named(self.tokens_per_request)
    }
    pub fn is_present(&self) -> BatchPredicate {
        BatchPredicate::flag(self.present)
    }
}

pub const SHORT_CONV_CLASSES: [ShortConvClass; 3] = [
    ShortConvClass { mode: "decode", requests: "ple_decode_requests", tokens_per_request: "ple_decode_tokens", present: "ple_has_decode" },
    ShortConvClass { mode: "spec", requests: "ple_verify_requests", tokens_per_request: "ple_verify_tokens", present: "ple_has_verify" },
    ShortConvClass { mode: "prefill", requests: "ple_prefill_requests", tokens_per_request: "ple_prefill_tokens", present: "ple_has_prefill" },
];

// Row counts and conditions in the GDN batch.
pub const VERIFY_REQUESTS: RowCountSource = RowCountSource::Named("verify_requests");
/// Verify requests that take the separate conv + recurrence; 0 when the fused kernel runs.
pub const UNFUSED_VERIFY_REQUESTS: RowCountSource = RowCountSource::Named("unfused_verify_requests");
pub const VERIFY_ROWS: RowCountSource = RowCountSource::Named("verify_rows");
pub const PREFILL_REQUESTS: RowCountSource = RowCountSource::Named("prefill_requests");
pub const PREFILL_ROWS: RowCountSource = RowCountSource::Named("prefill_rows");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    EAGER_ROWS, LAUNCHED_DECODES, STREAM_ROWS, LOGITS_ROWS, NGRAM_REQUESTS, STATE_COPY_REQUESTS, VERIFY_REQUESTS, UNFUSED_VERIFY_REQUESTS, VERIFY_ROWS,
    PREFILL_REQUESTS, PREFILL_ROWS,
];

/// vLLM `_BA_PROJ_OVERLAP_MAX_TOKENS` (`layers/mamba/gdn/qwen_gdn_linear_attn.py:278`).
const BETA_GATE_OVERLAP_MAX_ROWS: u32 = 256;

const FUSED_VERIFY: &str = "fused_verify";
const UNFUSED_VERIFY: &str = "unfused_verify";
const HAS_PREFILL_ROWS: &str = "has_prefill_rows";
const VERIFY_BESIDE_PREFILL: &str = "verify_beside_prefill";
const ONLY_UNFUSED_VERIFY: &str = "only_unfused_verify";
const BETA_GATE_OVERLAPS: &str = "beta_gate_overlaps";
const ONLY_VERIFY: &str = "only_verify";
const GREEDY_TARGET: &str = "greedy_target";
const DRAFTS_USED: &str = "drafts_used";
const FIRST_DRAFT_SAMPLED: &str = "first_draft_sampled";

/// The beta and gate projection runs beside the larger projection of its layer: in a captured graph of at most
/// [`BETA_GATE_OVERLAP_MAX_ROWS`] rows.
pub fn beta_gate_overlaps() -> BatchPredicate {
    BatchPredicate::flag(BETA_GATE_OVERLAPS)
}

/// Only verify requests, and the fused recurrence + norm kernel supports their shape.
pub fn fused_verify() -> BatchPredicate {
    BatchPredicate::flag(FUSED_VERIFY)
}

/// Some verify requests take the separate conv + recurrence.
pub fn unfused_verify() -> BatchPredicate {
    BatchPredicate::flag(UNFUSED_VERIFY)
}

pub fn has_prefill_rows() -> BatchPredicate {
    BatchPredicate::flag(HAS_PREFILL_ROWS)
}

pub fn verify_beside_prefill() -> BatchPredicate {
    BatchPredicate::flag(VERIFY_BESIDE_PREFILL)
}

/// Only verify requests, whichever kernel runs their recurrence.
pub fn only_verify() -> BatchPredicate {
    BatchPredicate::flag(ONLY_VERIFY)
}

pub fn only_unfused_verify() -> BatchPredicate {
    BatchPredicate::flag(ONLY_UNFUSED_VERIFY)
}

/// Argmax over the target's logits. Never true here: vLLM's rejection sampler reads the unreduced logits (fork 892da082,
/// `model_runner.py:1560-1584`).
pub fn greedy_target() -> BatchPredicate {
    BatchPredicate::flag(GREEDY_TARGET)
}

/// Some request can use the drafts of this step. Without one vLLM v0.36.0 proposes none (`Scheduler._drafts_unused`, then K = 0 in
/// `v1/worker/gpu/model_runner.py:2353-2369`): only the first MTP pass runs, to keep the drafter's KV in step.
pub fn drafts_used() -> BatchPredicate {
    BatchPredicate::flag(DRAFTS_USED)
}

/// The first MTP pass runs its head. Without drafts to propose it returns before it (`skip_sample` in
/// `spec_decode/target_dependent_ar/speculator.py` `_prefill`), except in a full graph, which was captured with the head.
pub fn first_draft_sampled() -> BatchPredicate {
    BatchPredicate::flag(FIRST_DRAFT_SAMPLED)
}

/// The numbers of the deployment and the model that shape a batch.
pub struct BatchRules {
    pub draft_tokens: u32,
    pub max_model_len: u32,
    /// Tokens of a cache block; recurrent states are kept at its boundaries.
    pub state_block_tokens: u32,
    /// Ascending without duplicates; empty means no CUDA graph.
    pub capture_sizes: Vec<u32>,
    pub stream_count: u32,
    pub fused_verify_supported: bool,
}

/// The requests of one forward pass, as QSA classes them.
struct Requests {
    prefill_chunk_pairs: Vec<(u32, u32)>,
    /// Contexts of the full-width decode requests, query_len rows each.
    decode_kv_lens: Vec<u32>,
    query_len: u32,
}

/// Verify requests, as GDN and PLE class them.
struct VerifyClasses {
    requests: u32,
    rows: u32,
    /// Shortened to a single row, without drafts.
    single_row: u32,
}

impl BatchRules {
    fn verify_width(&self) -> u32 {
        self.draft_tokens + 1
    }

    /// Checks the input and builds this iteration's batch.
    pub fn iteration_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        let (draft_tokens, max_model_len) = (self.draft_tokens, self.max_model_len);
        if input.draft_tokens != draft_tokens {
            return Err(format!("input draft_tokens {} must match model draft_tokens {draft_tokens}", input.draft_tokens));
        }
        let [group] = input.groups.as_slice() else {
            return Err(format!("expected exactly one attention group, got {}", input.groups.len()));
        };
        let mut contexts = Vec::with_capacity(group.prefill_chunk_pairs.len() + group.decode_requests.len());
        let mut prefill_tokens = 0_u32;
        for (request, &(prefix_tokens, appended_tokens)) in group.prefill_chunk_pairs.iter().enumerate() {
            if appended_tokens == 0 {
                return Err(format!("prefill request {request} append must be nonzero"));
            }
            let context = prefix_tokens.checked_add(appended_tokens).ok_or_else(|| format!("prefill request {request} context overflows u32"))?;
            if context > max_model_len {
                return Err(format!("prefill request {request} context {context} exceeds max_model_len {max_model_len}"));
            }
            prefill_tokens = prefill_tokens.checked_add(appended_tokens).ok_or("prefill token sum overflows u32")?;
            contexts.push(context);
        }
        if group.prefill_tokens != prefill_tokens {
            return Err(format!("prefill_tokens {} must equal append sum {prefill_tokens}", group.prefill_tokens));
        }

        let mut decode_tokens = 0_u32;
        let mut decode_kv_lens = Vec::with_capacity(group.decode_requests.len());
        let mut clipped = Vec::new();
        for (request, decode) in group.decode_requests.iter().enumerate() {
            let is_clipped = decode.check_verify_row(draft_tokens, max_model_len).map_err(|reason| format!("decode request {request}: {reason}"))?;
            decode_tokens = decode_tokens.checked_add(decode.query_len).ok_or("decode token sum overflows u32")?;
            contexts.push(decode.kv_len);
            if is_clipped {
                clipped.push((decode.kv_len - decode.query_len, decode.query_len));
            } else {
                decode_kv_lens.push(decode.kv_len);
            }
        }
        if group.decode_tokens != decode_tokens {
            return Err(format!("decode_tokens {} must equal query_len sum {decode_tokens}", group.decode_tokens));
        }
        let total = prefill_tokens.checked_add(decode_tokens).ok_or("batch token sum overflows u32")?;
        if group.batch_tokens != total {
            return Err(format!("batch_tokens {} must equal prefill+decode {total}", group.batch_tokens));
        }
        if total == 0 {
            return Err("an iteration must carry at least one token".into());
        }

        let full_width = decode_kv_lens.len() as u32;
        let with_draft = clipped.iter().filter(|&&(_, rows)| rows > 1);
        let verify = VerifyClasses {
            requests: full_width + with_draft.clone().count() as u32,
            rows: full_width * self.verify_width() + with_draft.map(|&(_, rows)| rows).sum::<u32>(),
            single_row: clipped.iter().filter(|&&(_, rows)| rows == 1).count() as u32,
        };
        let request_count = contexts.len() as u32;
        // Pass i runs at draft position i; the passes are folded into one, advanced by the mean number of positions (rounded up).
        let mean_advance = draft_tokens.div_ceil(2);
        let endpoint_contexts = contexts.into_iter().map(|context| context.saturating_add(mean_advance).min(max_model_len)).collect();
        let endpoints = self.pass(Requests { prefill_chunk_pairs: Vec::new(), decode_kv_lens: endpoint_contexts, query_len: 1 }, request_count);

        let mut prefill_chunk_pairs = group.prefill_chunk_pairs.clone();
        prefill_chunk_pairs.extend(clipped);
        let batch = self.pass(Requests { prefill_chunk_pairs, decode_kv_lens, query_len: self.verify_width() }, request_count);
        let block_of = |tokens: u32| tokens.div_ceil(self.state_block_tokens);
        let enters_block = |before: u32, after: u32| before > 0 && block_of(after) > block_of(before);
        let state_copy_requests = group.prefill_chunk_pairs.iter().filter(|&&(before, appended)| enters_block(before, before + appended)).count()
            + group.decode_requests.iter().filter(|decode| enters_block(decode.kv_len - decode.query_len, decode.kv_len)).count();
        let state_copy_requests = state_copy_requests as u32;
        let gdn = self.gdn_batch(&batch, &group.prefill_chunk_pairs, &verify);
        let prefill_requests = group.prefill_chunk_pairs.len() as u32;
        let drafts_used = !input.drafts_unused;
        let first_draft_sampled = drafts_used || batch.replays_full_graph;
        Ok(self.with_short_convolutions(batch, prefill_requests, prefill_tokens, &verify)
            .with_row_count("logits_rows", prefill_requests + decode_tokens)
            .with_row_count("state_copy_requests", state_copy_requests)
            .with_flag(GREEDY_TARGET, false)
            .with_flag(DRAFTS_USED, drafts_used)
            .with_flag(FIRST_DRAFT_SAMPLED, first_draft_sampled)
            .with_named_batch(GDN, gdn)
            .with_named_batch(ENDPOINTS, endpoints))
    }

    /// Batch of one forward pass, padded to a capture size. If it is all full-width decode and the padded rows are still whole requests,
    /// the full graph is replayed and the kernels outside the graph also launch with the padded rows.
    fn pass(&self, requests: Requests, request_count: u32) -> IterationBatch {
        let Requests { prefill_chunk_pairs, decode_kv_lens, query_len } = requests;
        let decode_count = decode_kv_lens.len() as u32;
        let decode_requests = decode_kv_lens.into_iter().map(|kv_len| DecodeRequest { kv_len, query_len, committed_rows: query_len }).collect();
        let mut batch = IterationBatch { request_count, prefill_chunk_pairs, decode_requests, ..Default::default() };
        batch.token_count = batch.prefill_token_count() + batch.decode_row_count();
        let mut batch = batch.with_graph_padding(&self.capture_sizes);
        let (tokens, padded) = (batch.token_count, batch.padded_token_count);
        let full_graph = batch.is_pure_decode() && fits_capture(&self.capture_sizes, padded) && padded.is_multiple_of(query_len);
        batch.replays_full_graph = full_graph;
        batch
            .with_row_count("eager_rows", if full_graph { padded } else { tokens })
            .with_row_count("launched_decodes", if full_graph { padded / query_len } else { decode_count })
            .with_row_count("stream_rows", self.stream_count * padded)
    }

    /// The launch of an absent class writes zero; its row counts are recorded as (1, 1).
    fn with_short_convolutions(&self, batch: IterationBatch, prefill_requests: u32, prefill_tokens: u32, verify: &VerifyClasses) -> IterationBatch {
        // All prefills are one launch, priced at their mean length.
        let mean_prefill_length = ((f64::from(prefill_tokens) / f64::from(prefill_requests.max(1))).round() as u32).max(1);
        let launches = [(verify.single_row, 1), (verify.requests, self.verify_width()), (prefill_requests, mean_prefill_length)];
        let searched_requests = launches.iter().map(|&(requests, _)| requests).sum::<u32>();
        let eager_rows = batch.resolve_row_count(EAGER_ROWS);
        let batch = batch.with_row_count("ngram_requests", searched_requests.clamp(1, eager_rows.max(1)));
        SHORT_CONV_CLASSES.iter().zip(launches).fold(batch, |batch, (class, (requests, tokens_per_request))| {
            let present = requests > 0;
            let (requests, tokens_per_request) = if present { (requests, tokens_per_request) } else { (1, 1) };
            batch.with_row_count(class.requests, requests).with_row_count(class.tokens_per_request, tokens_per_request).with_flag(class.present, present)
        })
    }

    /// Decodes with a single row left follow the prefills, each a one-token prefill.
    fn gdn_batch(&self, pass: &IterationBatch, scheduled_prefills: &[(u32, u32)], verify: &VerifyClasses) -> IterationBatch {
        let single_rows = std::iter::repeat_n((self.max_model_len - 2, 1), verify.single_row as usize);
        let prefill_chunk_pairs: Vec<(u32, u32)> = scheduled_prefills.iter().copied().chain(single_rows).collect();
        let prefill_requests = prefill_chunk_pairs.len() as u32;
        let (has_verify, has_prefill) = (verify.requests > 0, prefill_requests > 0);
        let fused = has_verify && !has_prefill && self.fused_verify_supported;
        let unfused = has_verify && !fused;
        let batch = IterationBatch {
            token_count: pass.token_count,
            padded_token_count: pass.padded_token_count,
            request_count: pass.request_count,
            prefill_chunk_pairs,
            ..Default::default()
        };
        let prefill_rows = batch.prefill_token_count();
        let padded = batch.padded_token_count;
        batch
            .with_row_count("verify_requests", verify.requests)
            .with_row_count("unfused_verify_requests", if unfused { verify.requests } else { 0 })
            .with_row_count("verify_rows", verify.rows)
            .with_row_count("prefill_requests", prefill_requests)
            .with_row_count("prefill_rows", prefill_rows)
            .with_flag(BETA_GATE_OVERLAPS, padded <= BETA_GATE_OVERLAP_MAX_ROWS && fits_capture(&self.capture_sizes, padded))
            .with_flag(FUSED_VERIFY, fused)
            .with_flag(UNFUSED_VERIFY, unfused)
            .with_flag(HAS_PREFILL_ROWS, has_prefill)
            .with_flag(VERIFY_BESIDE_PREFILL, has_verify && has_prefill)
            .with_flag(ONLY_VERIFY, has_verify && !has_prefill)
            .with_flag(ONLY_UNFUSED_VERIFY, unfused && !has_prefill)
    }
}
