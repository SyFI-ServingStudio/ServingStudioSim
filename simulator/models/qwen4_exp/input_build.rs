//! The PyTorch launches with which vLLM builds a step's input and stores its drafts, one entry per launch. Most are at the few
//! microseconds any launch takes. Not priced: the small Triton kernels and the scans and sorts of the same step.
//!
//! Sources: `v1/worker/gpu/model_runner.py` `prepare_inputs` and `sample_tokens`, `v1/worker/gpu/model_states/mamba_hybrid.py`,
//! `v1/attention/backends/gdn_attn.py` `build`, `models/qwen4_exp/nvidia/model_state.py` `_prepare_ngram_context`.

use kernel::bridge::DType;
use language::batch::RowCountSource;
use language::dsl::{self, Extent};
use crate::batch::{verify_beside_prefill, GDN, PREFILL_REQUESTS, VERIFY_REQUESTS, VERIFY_ROWS};

const BOOL: u32 = 1;
const INT32: u32 = 4;
const INT64: u32 = 8;

/// What one launch does to each of its rows.
enum Launch {
    /// Reads and writes so many bytes; a fill reads none.
    Map { read: u32, written: u32 },
    /// Takes the row, so many int32, out of a table by index.
    Take { elements: u32 },
    /// Writes the row, so many int32, into a table by index.
    Put { elements: u32 },
}
use Launch::{Map, Put, Take};

fn launch(name: &str, rows: RowCountSource, launch: Launch) {
    match launch {
        Map { read, written } => {
            op::elementwise_with_bytes(name, &[], rows, read.into(), written.into(), written.into(), DType::Fp32);
        }
        Take { elements } | Put { elements } => {
            let operation = if matches!(launch, Take { .. }) { "index_select" } else { "index_copy" };
            // int32 rows, recorded as fp32, which has as many bytes.
            let table = dsl::input_port(&format!("{name}.table"), vec![Extent::BatchRows(rows), Extent::Fixed(elements.into())], DType::Fp32, false);
            op::indexed_row_copy(name, table, rows, operation, op::RowCopyOutput::New);
        }
    }
}

/// Before the forward. `context` is the number of earlier tokens an n-gram reads.
pub fn build_input(draft_tokens: u32, context: u32) {
    use RowCountSource::{PaddedTokens, Requests};
    let verify_width = draft_tokens + 1;
    launch("prep.is_padding", PaddedTokens, Map { read: 0, written: BOOL });
    launch("prep.accepted_tokens", Requests, Take { elements: 1 });
    launch("prep.query_lengths", Requests, Map { read: 2 * INT32, written: INT32 });
    dsl::on_batch(GDN, || dsl::when(&verify_beside_prefill(), || {
        // The recurrent layers and the n-gram convolution each split the step into verify and prefill requests.
        for user in ["gdn", "ple_conv"] {
            let split = |name: &str, rows, kind| launch(&format!("prep.{user}_split.{name}"), rows, kind);
            split("request_mask", Requests, Map { read: BOOL, written: INT64 });
            split("sorted_rows", RowCountSource::Tokens, Map { read: 0, written: INT64 });
            split("verify_states", VERIFY_REQUESTS, Take { elements: verify_width });
            split("prefill_states", PREFILL_REQUESTS, Take { elements: 1 });
            split("verify_starts", VERIFY_REQUESTS, Map { read: 0, written: INT32 });
            split("verify_lengths", VERIFY_REQUESTS, Take { elements: 1 });
            split("prefill_starts", PREFILL_REQUESTS, Map { read: 0, written: INT32 });
            split("prefill_lengths", PREFILL_REQUESTS, Take { elements: 1 });
            split("verify_accepted", VERIFY_REQUESTS, Take { elements: 1 });
            split("query_lengths", Requests, Map { read: 2 * INT32, written: INT32 });
            split("computed_tokens", Requests, Map { read: 2 * INT32, written: INT32 });
            split("has_state", Requests, Map { read: INT32, written: BOOL });
            split("prefill_has_state", PREFILL_REQUESTS, Take { elements: 1 });
        }
    }));
    dsl::on_batch(GDN, || dsl::when(&crate::batch::only_verify(), || {
        launch("prep.verify_rows", VERIFY_ROWS, Map { read: 0, written: INT32 });
        launch("prep.verify_states", VERIFY_REQUESTS, Map { read: verify_width * INT32, written: verify_width * INT32 });
    }));
    // The tokens before each request's first one, for its n-grams.
    let ngram = |name: &str, kind| launch(&format!("prep.ngram.{name}"), Requests, kind);
    ngram("fill", Map { read: 0, written: context * INT32 });
    ngram("computed_tokens", Take { elements: 1 });
    ngram("computed_tokens_int64", Map { read: INT32, written: INT64 });
    ngram("positions", Map { read: INT64, written: context * INT64 });
    ngram("is_valid", Map { read: context * INT64, written: context * BOOL });
    ngram("clamp", Map { read: context * INT64, written: context * INT64 });
    ngram("tokens", Take { elements: context });
    // A masked choice between the tokens and a constant, priced as a map of the tokens: the byte of mask a token also reads is left out.
    ngram("select", Map { read: context * INT32, written: context * INT32 });
    ngram("store", Map { read: context * INT32, written: context * INT32 });
}

/// Before each draft pass after the first.
pub fn build_draft_input() {
    launch("prep.draft.fill", RowCountSource::Requests, Map { read: 0, written: INT64 });
    launch("prep.draft.token_ids", RowCountSource::Requests, Map { read: INT64, written: INT32 });
}

/// After the draft passes: the drafts go into the table of all requests and are read back for the CPU. A step that proposes none stores
/// rows of -1 all the same; the two small fills that write those are not priced.
pub fn store_drafts(draft_tokens: u32) {
    launch("prep.drafts.store", RowCountSource::Requests, Put { elements: draft_tokens });
    launch("prep.drafts.read", RowCountSource::Requests, Take { elements: draft_tokens });
}
