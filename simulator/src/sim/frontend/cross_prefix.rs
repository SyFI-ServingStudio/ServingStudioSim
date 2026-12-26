//! The optional `prefix_from,prefix_from_len` columns of
//! `text-generation-session-execution-v2`: a cross-stream shared prefix.
//!
//! A row naming `prefix_from` (the request id of a row of another session in
//! the same file, issued and finished before this one in the replay: the
//! trace's writer guarantees that, as file order across sessions is not
//! replay order) declares that the first `prefix_from_len` tokens
//! of its prompt equal the leading context that request left (its prompt and
//! output). On a session's first round that is the whole shared prefix; on a
//! later round it exceeds the `prefix_len` the round shares with its own
//! previous context (a "prefix break"). The row itself stays canonical
//! (`prefix_len` the own share, `input_len` the rest of the prompt), so
//! dropping the two columns gives the trace a consumer without them replays;
//! blank cells mean no shared prefix.
//!
//! The Sim turns such a round into a session request whose declared prefix is
//! `prefix_from_len` and whose fresh prompt is the rest, with the source's
//! session and the own share as [`SessionInput::Session::prefix_source`]
//! (crate::common::SessionInput): admission resumes the prefix from that
//! session's retained context (HBM or a host tier) without taking it, and
//! computes whatever is not there.
//!
//! req-frontend verifies an exact header and does not declare these columns.
//! As with [`super::pinned_prefix`], a file without them goes straight through
//! req-frontend's loader; a file with them is checked against the declared
//! schema minus these columns, each row decoded into req-frontend's own row and
//! tag types, and the whole file validated by req-frontend's `validate`.

use anyhow::{anyhow, bail, Context, Result};
use req_frontend::schema::format::text_generation::session::{
    self, ExecutionRow, SessionPlans, SessionRound,
};
use req_frontend::schema::tag::RequestDependency;
use req_frontend::schema::{
    InputFileSchema, RequestPriority, RequestSlo, RequestSpeculative, TraceTag,
};
use serde::de::DeserializeOwned;

pub(super) const PREFIX_FROM_COLUMN: &str = "prefix_from";
pub(super) const PREFIX_FROM_LEN_COLUMN: &str = "prefix_from_len";

/// One row's cross-stream shared prefix, as the file declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CrossPrefix {
    pub(super) source_request_id: String,
    pub(super) tokens: u32,
}

/// The file's sessions, and per row in file order (the sessions' rounds
/// flattened) its shared prefix; empty when the file has no such columns.
pub(super) fn load(
    path: &str,
    declaration: &InputFileSchema,
) -> Result<(SessionPlans, Vec<Option<CrossPrefix>>)> {
    let mut reader = csv::Reader::from_path(path)
        .with_context(|| format!("failed to open input file: {path}"))?;
    let headers = reader
        .headers()
        .with_context(|| format!("failed to read the header of {path}"))?
        .clone();
    let from = headers.iter().position(|c| c == PREFIX_FROM_COLUMN);
    let len = headers.iter().position(|c| c == PREFIX_FROM_LEN_COLUMN);
    let (from, len) = match (from, len) {
        (None, None) => return Ok((session::load(path, declaration)?, Vec::new())),
        (Some(from), Some(len)) => (from, len),
        _ => bail!("{path}: {PREFIX_FROM_COLUMN} and {PREFIX_FROM_LEN_COLUMN} come together"),
    };
    declaration
        .verify_header(
            headers
                .iter()
                .filter(|c| *c != PREFIX_FROM_COLUMN && *c != PREFIX_FROM_LEN_COLUMN),
        )
        .map_err(|mismatch| anyhow!("{path}: {mismatch}"))?;

    let mut rows: Vec<ExecutionRow> = Vec::new();
    let mut tags = Vec::new();
    let mut cross = Vec::new();
    for (index, record) in reader.records().enumerate() {
        let at = format!("{path} line {}", index + 2);
        let record = record.with_context(|| format!("{at}: failed to read row"))?;
        let row: ExecutionRow = record
            .deserialize(Some(&headers))
            .with_context(|| format!("{at}: failed to parse a session-execution-v2 row"))?;
        let slo: RequestSlo = decode_tag(&record, &headers, declaration, TraceTag::Slo, &at)?;
        slo.validate(&at)?;
        let priority: RequestPriority =
            decode_tag(&record, &headers, declaration, TraceTag::Priority, &at)?;
        priority.validate(&at)?;
        let speculative: RequestSpeculative =
            decode_tag(&record, &headers, declaration, TraceTag::Speculative, &at)?;
        speculative.validate(&at)?;
        let dependency: RequestDependency =
            decode_tag(&record, &headers, declaration, TraceTag::Dependency, &at)?;
        if declaration.carries(TraceTag::Dependency) {
            dependency.validate(&at, row.round_idx, &row.request_id)?;
        }
        cross.push(parse_cross(&record[from], &record[len], &row, &at)?);
        rows.push(row);
        tags.push((slo, priority, speculative, dependency));
    }
    session::validate(&rows)
        .with_context(|| format!("{path} is not a canonical {} trace", session::SCHEMA_NAME))?;
    let mut sessions: SessionPlans = Vec::new();
    for (row, (slo, priority, speculative, dependency)) in rows.into_iter().zip(tags) {
        let round = SessionRound {
            request_id: row.request_id,
            session_id: row.session_id,
            arrival_time: row.arrival_time_ms,
            round_idx: row.round_idx,
            prefix_len: row.prefix_len,
            input_len: row.input_len,
            output_len: row.output_len,
            tool_wait_after_ms: row.tool_wait_after_ms,
            slo,
            priority,
            speculative,
            dependency,
        };
        match sessions.last_mut() {
            Some((session_id, rounds)) if *session_id == round.session_id => rounds.push(round),
            _ => sessions.push((round.session_id.clone(), vec![round])),
        }
    }
    Ok((sessions, cross))
}

/// Blank cells (or a zero length) mean no shared prefix.
fn parse_cross(from: &str, len: &str, row: &ExecutionRow, at: &str) -> Result<Option<CrossPrefix>> {
    let (from, len) = (from.trim(), len.trim());
    if from.is_empty() {
        if !len.is_empty() && len != "0" {
            bail!("{at}: {PREFIX_FROM_LEN_COLUMN}={len:?} without a {PREFIX_FROM_COLUMN}");
        }
        return Ok(None);
    }
    let tokens: u32 = len.parse().with_context(|| {
        format!("{at}: {PREFIX_FROM_LEN_COLUMN}={len:?} is not a non-negative u32")
    })?;
    if tokens == 0 {
        return Ok(None);
    }
    if tokens as usize <= row.prefix_len {
        bail!(
            "{at}: {PREFIX_FROM_LEN_COLUMN}={tokens} adds nothing to the prefix_len ({}) the \
             round shares with its own previous context",
            row.prefix_len
        );
    }
    if tokens as usize > row.prefix_len + row.input_len {
        bail!(
            "{at}: {PREFIX_FROM_LEN_COLUMN}={tokens} exceeds the round's prompt ({})",
            row.prefix_len + row.input_len
        );
    }
    Ok(Some(CrossPrefix {
        source_request_id: from.to_string(),
        tokens,
    }))
}

fn decode_tag<Tag: Default + DeserializeOwned>(
    record: &csv::StringRecord,
    headers: &csv::StringRecord,
    declaration: &InputFileSchema,
    tag: TraceTag,
    at: &str,
) -> Result<Tag> {
    if !declaration.carries(tag) {
        return Ok(Tag::default());
    }
    record
        .deserialize(Some(headers))
        .with_context(|| format!("{at}: failed to parse declared tag columns"))
}
