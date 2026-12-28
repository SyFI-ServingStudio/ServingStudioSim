//! Per-table row entry types + their Arrow `RecordBatch` conversions. One
//! `*Entry` struct + one `*_to_record_batch` per logged table; the matching
//! Arrow `Schema` lives in [`crate::log::schemas`].

use std::sync::Arc;

use anyhow::{ensure, Result};
use arrow_array::builder::{
    BooleanBuilder, Float32Builder, ListBuilder, StringBuilder, StructBuilder, UInt16Builder,
    UInt32Builder, UInt8Builder,
};
use arrow_array::{
    BooleanArray, Float32Array, Float64Array, Int16Array, ListArray, RecordBatch, StringArray,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field};

use crate::common::request::SpeculativeProgress;

use crate::log::schemas::{
    cost_log_schema, gpu_cluster_schema, group_input_fields, kv_snapshot_schema,
    prefix_cache_event_schema, request_slo_schema, request_state_schema,
};
use crate::timing::SlotInput;

/// One `request_state` row — an **aggregate** over the admitted set at one
/// snapshot tick (`logging_time_ms`), not a per-request row. `*_tokens_cum` are
/// the cumulative prefill/decode token totals across all admitted requests; the
/// analyzer diffs them between consecutive ticks for per-segment throughput. The
/// counts are diagnostics (admitted = touched-by-a-worker, completed = finished).
#[derive(Clone, Copy, Debug)]
pub struct RequestStateEntry {
    pub logging_time_ms: f64,
    pub prefill_tokens_cum: u64,
    pub decode_tokens_cum: u64,
    pub n_admitted: u64,
    pub n_completed: u64,
}

/// One `request_slo` row — terminal (or sim-end-flush) per-token timing for one
/// request. The full `output_token_times_ms` (absolute sim-time ms) is always
/// carried to the writer thread, which derives the scalar columns from it
/// (`num_output_tokens`, the `tpot_*` percentiles, `finish_decode_time_ms`) in
/// [`slo_to_record_batch`]. The *array column itself* is persisted only when
/// `io.log_output_token_times` is on (it is the dominant size + encode cost); the
/// derived scalars are always written, so dropping the array keeps E2E / TPOT.
/// `ttft_ms` is computed sim-side here (needs `first_token_time`).
#[derive(Clone, Debug)]
pub struct RequestSloEntry {
    pub request_id: u32,
    pub logging_time_ms: f64,
    pub completed: bool,
    pub arrival_time_ms: f64,
    /// Immutable per-request metric bounds declared by the trace. Nullable
    /// independently because a request may owe only a subset of the metrics.
    pub declared_ttft_slo_ms: Option<f32>,
    pub declared_tpot_slo_ms: Option<f32>,
    pub declared_e2e_slo_ms: Option<f32>,
    /// Per-token output timestamps (ms). Only populated when
    /// `io.log_output_token_times` is on; feeds `slo-detailed` ITL. The scalars
    /// below (`slo-general`) are computed sim-side and do NOT depend on it.
    pub output_token_times_ms: Vec<f32>,
    pub ttft_ms: Option<f32>,
    /// Output tokens emitted (`= tokens_emitted`), independent of the array.
    pub num_output_tokens: u32,
    /// Mean inter-token gap (ms) = `(last - first) / (tokens - 1)`; `None` for
    /// fewer than two output tokens. Computed sim-side from scalars.
    pub tpot_mean_ms: Option<f32>,
    /// Absolute sim-time (ms) of the final output token (= `last_token_time`),
    /// so E2E = `finish - arrival` survives `log_output_token_times` off.
    pub finish_decode_time_ms: Option<f32>,
    /// Terminal prefill compute (`= RequestRecord::prefill_processed`): fresh
    /// prompt plus any declared-prefix miss, but never a resident cache hit.
    /// This is complete compute work after the first output token, or partial
    /// work for a sim-end-flush request still in prefill.
    pub prefill_processed: u32,
    /// Per-request stage/location transition timeline: four parallel, equal-length
    /// arrays (`stage_times_ms[i]` the request entered stage `stage_codes[i]` on
    /// pool `stage_pool_ids[i]` / worker `stage_worker_ids[i]`). Only populated
    /// when `io.log_stage_transitions` is on. `code` decodes to a `"category:detail"`
    /// name via the per-deployment table in `run_meta.json`; `(pool_id, worker_id)`
    /// pins the specific worker (`worker_id` alone is only unique within a pool).
    pub stage_times_ms: Vec<f32>,
    pub stage_codes: Vec<u16>,
    pub stage_pool_ids: Vec<u16>,
    pub stage_worker_ids: Vec<u16>,
    /// Immutable reusable-prefix requirement from the request definition.
    pub declared_prefix_tokens: u32,
    /// Prefix tokens physically found at admission. `None` means the request
    /// never reached prefix resolution; `Some(0)` records an actual miss.
    pub prefix_cache_hit_tokens: Option<u32>,
    /// Immutable fresh suffix requested by this text-generation request. Kept
    /// independently from runtime prefill work so conservation can verify
    /// `hit + computed = fresh + declared` instead of deriving its own input.
    pub fresh_prompt_tokens: u32,
    /// Immutable output length the request asks for. `num_output_tokens` is
    /// what it produced, short of this for a request the run stopped.
    pub target_output_tokens: u32,
    pub retraction_count: u32,
    pub reprocessed_prefill_output_tokens_before: Vec<u32>,
    pub reprocessed_prefill_prefix_hit_tokens: Vec<u32>,
    pub reprocessed_prefill_processed_tokens: Vec<u32>,
    pub reprocessed_prefill_completed: Vec<bool>,
    pub speculative_progress: Option<SpeculativeProgress>,
    // Multi-round identity/grouping columns are deliberately NOT carried here
    // today. The prefix fields above are per-request requirement/observation
    // facts and do not imply a multi-round lifecycle.
    // The current request lifecycle is single-round, so `session_id`,
    // `round_idx`, `total_rounds`,
    // `tool_wait_after_ms`, `session_arrival_time_ms`, `preserved_prefix_kv`,
    // and the terminal `final_phase` were either hardcoded constants
    // (`round_idx = 0`, `total_rounds = 1`, ...) or degenerate duplicates of
    // existing columns (`session_id == request_id`,
    // `session_arrival_time_ms == arrival_time_ms`). The analyzer's session-E2E
    // subject treated each request as its own session — i.e. it computed
    // request E2E under a different column name. So adding them as defaults
    // here would be dead schema. When real multi-turn lifecycle lands (the
    // `common/request.rs` "L7 lifecycle" comment), extend `RequestSloEntry`
    // with the actually-populated fields and update the analyzer to read
    // session-grouping columns from `request_slo` (not the per-tick
    // `request_state`, which is now an aggregate).
}

/// Inter-token gaps (ms) → `(mean, p50, p99, max)`, all `None` when fewer than
/// two output tokens (no gap defined). Selecting a percentile from unsorted data
/// is `O(n)` (quickselect, `select_nth_unstable_by`) — a full `O(n log n)` sort
/// is wasteful when only two order statistics are needed. `mean`/`max` are
/// single passes. Each `select_nth` partially reorders `gaps`, but it operates
/// on any order, so two successive selections are both correct (and still `O(n)`
/// each). `f32::total_cmp` gives a total order without the `partial_cmp` unwrap.
fn tpot_stats_ms(times_ms: &[f32]) -> (Option<f32>, Option<f32>, Option<f32>, Option<f32>) {
    if times_ms.len() < 2 {
        return (None, None, None, None);
    }
    let mut gaps: Vec<f32> = times_ms.windows(2).map(|w| w[1] - w[0]).collect();
    let n = gaps.len();
    let mean = gaps.iter().sum::<f32>() / n as f32;
    let max = gaps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let kth = |gaps: &mut [f32], p: f64| -> f32 {
        let idx = ((p * (n - 1) as f64).round() as usize).min(n - 1);
        *gaps.select_nth_unstable_by(idx, f32::total_cmp).1
    };
    let p50 = kth(&mut gaps, 0.5);
    let p99 = kth(&mut gaps, 0.99);
    (Some(mean), Some(p50), Some(p99), Some(max))
}

/// One HP group's input context for a `cost_log` row — the per-iteration
/// `input_section` (see `simulator/src/log/README.md`), one per `ArchGroupInput` the worker
/// fed the model_arch. Prefill is kept full (`prefill_chunk_pairs`, moved over
/// un-split — the writer thread splits `(prefix, append)` into the two parallel
/// list columns); decode is aggregated to `decode_request_count` /
/// `decode_kv_total` (the per-decode KV-length list is the size driver and is
/// dropped). `tokens_per_source_rank` (the ffn/EP routing view) is NOT logged —
/// it is empty for the dense-local model and its layer ownership is unsettled.
#[derive(Clone, Debug)]
pub struct GroupInputLog {
    pub batch_tokens: u32,
    pub prefill_tokens: u32,
    pub decode_request_count: u32,
    pub decode_kv_total: u32,
    /// Per prefill request `(prefix_len, append_len)`, moved from the
    /// `ArchGroupInput`; split into two parallel list columns at serialization.
    pub prefill_chunk_pairs: Vec<(u32, u32)>,
    /// Decode query rows the model actually forwarded. Equal to
    /// `decode_request_count` for an ordinary engine; a speculating engine
    /// submits a whole verify window per request, so the two diverge and only
    /// this one reconstructs `batch_tokens`.
    pub decode_query_rows: u32,
    /// Raw speculative request geometry, absent for ordinary execution.
    pub speculative_geometry: Option<SpeculativeGeometryLog>,
    /// Per decode request KV length, logged only for models that opt in
    /// ([`IterwiseUnifiedModel::logs_decode_kv_lens`](crate::contract::IterwiseUnifiedModel::logs_decode_kv_lens)).
    pub decode_kv_lens: Option<Vec<u32>>,
}

/// Keep serialization on the writer thread, like the surrounding Arrow fields.
#[derive(Clone, Debug)]
pub struct SpeculativeGeometryLog {
    pub draft_tokens: u32,
    pub max_model_len: u32,
    pub decode: Vec<(u32, u32)>,
}

/// One `cost_log` row — a whole-iteration cost query via the compiled CostTree.
/// `groups` is the per-iteration input context (one entry per HP group);
/// `slot_time_ms` / `slot_coverage` are the per-slot cost breakdown (positions
/// named by the matching per-worker `cost_manifest/` sidecar); the scalars are
/// the rolled-up totals.
///
/// Not `Clone`/`Debug`: the row is only ever moved into the writer-thread
/// channel, never cloned or formatted on the sim thread. The row owns **no**
/// `Vec`s — its variable-length data (per-iteration `groups`, the per-slot
/// `time`/`coverage`/`input` breakdowns) lives in the parallel flat buffers on
/// [`CostLogChunk`]; the row carries only the slice lengths. This keeps the
/// per-iteration record allocation-free (the worker appends into the chunk's
/// reused buffers instead of `collect`ing three fresh `Vec`s every forward pass
/// that would then be freed cross-thread on the writer).
pub struct CostLogEntry {
    pub worker_id: u16,
    /// Per-worker iteration index (one forward-pass cycle).
    pub iter_id: u64,
    /// Batch index *within* the iteration. 0 today (one batch per iteration);
    /// 0..k under AFD/TBO where a worker runs several batches in one iteration.
    pub batch_id: u64,
    pub wall_start_ms: f64,
    /// `wall_end_ms` is deliberately not stored — it is derivable as
    /// `wall_start_ms + total_time_ms`, so keeping it duplicated a high-entropy
    /// f64 that barely compressed.
    pub total_time_ms: f64,
    pub energy_j: f64,
    /// Building-block group this row costs: `iter` for the fused unified path, or
    /// `attn` / `prologue` / `pre_attn` / `post_attn` / `epilogue` for the AFD
    /// layer-wise path. Selects which sub-manifest in the `cost_manifest/` sidecar
    /// interprets this row's `slot_*` lists. A `&'static str` (section names are
    /// literals), so the row stays `Copy`-cheap to move to the writer thread.
    pub section: &'static str,
    /// Layer index this row costs; `-1` when the row is whole-iteration (the
    /// iter-wise Scale-folded form, where one row covers all layers).
    pub layer: i16,
    /// Number of entries in [`CostLogChunk::group_logs`] belonging to this row.
    pub group_len: usize,
    /// Number of entries in [`CostLogChunk::slot_times`] / [`CostLogChunk::slot_covs`]
    /// belonging to this row (the per-slot cost breakdown length).
    pub slot_len: usize,
    /// Number of entries in [`CostLogChunk::slot_inputs`] belonging to this row.
    /// Zero only for models that do not expose a compiled CostTree.
    pub slot_input_len: usize,
}

/// A cost-log transfer unit sent from the sim thread to the writer thread.
/// `entries` stores row metadata; every variable-length field is stored
/// back-to-back in a parallel flat buffer (`group_logs` / `slot_times` /
/// `slot_covs` / `slot_inputs`) so the sim thread appends into reused capacity
/// instead of allocating an owned `Vec` per row. The writer walks all four with
/// cursors keyed by each row's `*_len`.
pub struct CostLogChunk {
    /// Stable pool tag for every row in this chunk. A worker owns one CostLogger,
    /// so the whole chunk belongs to one `(pool_tag, worker_id)` stream.
    pub pool_tag: &'static str,
    pub entries: Vec<CostLogEntry>,
    pub group_logs: Vec<GroupInputLog>,
    pub slot_times: Vec<f32>,
    pub slot_covs: Vec<u8>,
    /// Per-slot achieved FLOPs / bytes, parallel to `slot_times` (same cursor,
    /// same `slot_len`). `0` marks a slot whose profile row had no throughput
    /// rate. Surfaced as the `slot_flops` / `slot_bytes` cost-log columns.
    pub slot_flops: Vec<f32>,
    pub slot_bytes: Vec<f32>,
    /// Per-slot selected backend, parallel to `slot_times` (same cursor, same
    /// `slot_len`): the position-local index into the leaf's manifest
    /// `backends`, or `255` (`LeafMetrics::NO_BACKEND`) for a leaf not executed
    /// this row. Surfaced as the `slot_backend` cost-log column.
    pub slot_backends: Vec<u8>,
    /// Per-slot routing imbalance (ms), parallel to `slot_times` (same cursor,
    /// same `slot_len`): `LeafMetrics::routing_imbalance_ms`, `0` for a leaf
    /// that prices none. Surfaced as the `slot_routing_imbalance_ms` column,
    /// null for a row whose slots are all `0`.
    pub slot_routing_imbalance: Vec<f32>,
    pub slot_inputs: Vec<SlotInput>,
}

impl CostLogChunk {
    pub fn with_capacity(
        pool_tag: &'static str,
        row_capacity: usize,
        groups_capacity: usize,
        slot_capacity: usize,
        slot_input_capacity: usize,
    ) -> Self {
        Self {
            pool_tag,
            entries: Vec::with_capacity(row_capacity),
            group_logs: Vec::with_capacity(groups_capacity),
            slot_times: Vec::with_capacity(slot_capacity),
            slot_covs: Vec::with_capacity(slot_capacity),
            slot_flops: Vec::with_capacity(slot_capacity),
            slot_bytes: Vec::with_capacity(slot_capacity),
            slot_backends: Vec::with_capacity(slot_capacity),
            slot_routing_imbalance: Vec::with_capacity(slot_capacity),
            slot_inputs: Vec::with_capacity(slot_input_capacity),
        }
    }

    /// Empty every buffer, keeping its capacity, so the chunk can be filled again.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.group_logs.clear();
        self.slot_times.clear();
        self.slot_covs.clear();
        self.slot_flops.clear();
        self.slot_bytes.clear();
        self.slot_backends.clear();
        self.slot_routing_imbalance.clear();
        self.slot_inputs.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Build the nested `groups` `List<Struct>` column (the per-iteration
/// `input_section`): one list per row holding that iteration's groups, each a
/// struct of one [`GroupInputLog`]. The `(prefix, append)` prefill pairs are
/// split into the two parallel `prefill_*_lens` lists *here*, on the writer
/// thread (the worker hands the pairs over un-split). Item/list fields are
/// non-nullable to match [`group_input_fields`] / `cost_log_schema`.
fn build_groups_column(entries: &[CostLogEntry], group_logs: &[GroupInputLog]) -> ListArray {
    let fields = group_input_fields();
    let u32_item = || Arc::new(Field::new("item", DataType::UInt32, false));
    let new_struct_builder = || {
        StructBuilder::new(
            fields.clone(),
            vec![
                Box::new(UInt32Builder::new()),
                Box::new(UInt32Builder::new()),
                Box::new(UInt32Builder::new()),
                Box::new(UInt32Builder::new()),
                Box::new(ListBuilder::new(UInt32Builder::new()).with_field(u32_item())),
                Box::new(ListBuilder::new(UInt32Builder::new()).with_field(u32_item())),
                Box::new(UInt32Builder::new()),
                Box::new(StringBuilder::new()),
                Box::new(ListBuilder::new(UInt32Builder::new()).with_field(u32_item())),
            ],
        )
    };
    let struct_field = Arc::new(Field::new("item", DataType::Struct(fields.clone()), false));
    let mut groups_builder = ListBuilder::new(new_struct_builder()).with_field(struct_field);
    let mut group_cursor = 0usize;
    for e in entries {
        let sb = groups_builder.values();
        let group_end = group_cursor + e.group_len;
        for g in &group_logs[group_cursor..group_end] {
            sb.field_builder::<UInt32Builder>(0)
                .unwrap()
                .append_value(g.batch_tokens);
            sb.field_builder::<UInt32Builder>(1)
                .unwrap()
                .append_value(g.prefill_tokens);
            sb.field_builder::<UInt32Builder>(2)
                .unwrap()
                .append_value(g.decode_request_count);
            sb.field_builder::<UInt32Builder>(3)
                .unwrap()
                .append_value(g.decode_kv_total);
            {
                let prefix_b = sb.field_builder::<ListBuilder<UInt32Builder>>(4).unwrap();
                for &(prefix, _) in &g.prefill_chunk_pairs {
                    prefix_b.values().append_value(prefix);
                }
                prefix_b.append(true);
            }
            {
                let append_b = sb.field_builder::<ListBuilder<UInt32Builder>>(5).unwrap();
                for &(_, append) in &g.prefill_chunk_pairs {
                    append_b.values().append_value(append);
                }
                append_b.append(true);
            }
            sb.field_builder::<UInt32Builder>(6)
                .unwrap()
                .append_value(g.decode_query_rows);
            let geometry = g.speculative_geometry.as_ref().map(|geometry| {
                serde_json::json!({
                    "draft_tokens": geometry.draft_tokens,
                    "max_model_len": geometry.max_model_len,
                    "prefill": g.prefill_chunk_pairs,
                    "decode": geometry.decode,
                })
                .to_string()
            });
            sb.field_builder::<StringBuilder>(7)
                .unwrap()
                .append_option(geometry.as_deref());
            {
                let kv_b = sb.field_builder::<ListBuilder<UInt32Builder>>(8).unwrap();
                match &g.decode_kv_lens {
                    Some(lens) => {
                        kv_b.values().append_slice(lens);
                        kv_b.append(true);
                    }
                    None => kv_b.append(false),
                }
            }
            sb.append(true);
        }
        group_cursor = group_end;
        groups_builder.append(true);
    }
    groups_builder.finish()
}

/// Most `slot_input` JSON bytes one cost-log record batch may carry. Arrow's
/// `Utf8` column indexes its values with `i32` offsets, so one batch holds at most
/// `i32::MAX` bytes of strings; a chunk is `STREAM_FLUSH_ROWS` rows whatever their
/// size, and on a long-context EP run 8,192 rows of per-slot inputs passed 2 GiB.
/// Half the limit leaves headroom and keeps a batch's builders at a bounded size.
pub(crate) const MAX_SLOT_INPUT_BYTES_PER_BATCH: usize = 1 << 30;

/// Convert one buffered chunk into record batches, cutting it between rows so no
/// batch's `slot_input` strings exceed [`MAX_SLOT_INPUT_BYTES_PER_BATCH`]. Most
/// chunks fit in one batch.
pub(crate) fn cost_to_record_batches(chunk: &CostLogChunk) -> Result<Vec<RecordBatch>> {
    cost_to_record_batches_within(chunk, MAX_SLOT_INPUT_BYTES_PER_BATCH)
}

fn cost_to_record_batches_within(
    chunk: &CostLogChunk,
    max_slot_input_bytes: usize,
) -> Result<Vec<RecordBatch>> {
    let mut lists = SlotListBuilders::new();
    let mut batches = Vec::new();
    let (mut batch_first_row, mut batch_first_group) = (0usize, 0usize);
    let (mut slot_cursor, mut slot_input_cursor, mut group_cursor) = (0usize, 0usize, 0usize);
    // One row's slot inputs as JSON, serialized HERE on the writer thread (the sim
    // thread only handed over the inline `SlotInput` enums), and where each ends.
    let mut row_json = Vec::new();
    let mut row_json_ends = Vec::new();
    for (row, e) in chunk.entries.iter().enumerate() {
        let slot_end = slot_cursor + e.slot_len;
        ensure!(
            slot_end <= chunk.slot_times.len()
                && slot_end <= chunk.slot_covs.len()
                && slot_end <= chunk.slot_flops.len()
                && slot_end <= chunk.slot_bytes.len()
                && slot_end <= chunk.slot_backends.len()
                && slot_end <= chunk.slot_routing_imbalance.len(),
            "cost_log slot slice exceeds chunk buffer"
        );
        let slot_input_end = slot_input_cursor + e.slot_input_len;
        ensure!(
            slot_input_end <= chunk.slot_inputs.len(),
            "cost_log slot_input slice exceeds chunk buffer"
        );
        row_json.clear();
        row_json_ends.clear();
        for slot in &chunk.slot_inputs[slot_input_cursor..slot_input_end] {
            let start = row_json.len();
            if serde_json::to_writer(&mut row_json, slot).is_err() {
                row_json.truncate(start);
                row_json.extend_from_slice(b"null");
            }
            row_json_ends.push(row_json.len());
        }
        ensure!(
            row_json.len() <= max_slot_input_bytes,
            "cost_log row {} (iter {}) has {} bytes of slot_input, over the {} per batch",
            row,
            e.iter_id,
            row_json.len(),
            max_slot_input_bytes
        );
        if row > batch_first_row && lists.slot_input_bytes + row_json.len() > max_slot_input_bytes {
            batches.push(lists.finish(
                chunk,
                batch_first_row..row,
                batch_first_group..group_cursor,
            )?);
            batch_first_row = row;
            batch_first_group = group_cursor;
        }
        lists.append_row(chunk, slot_cursor..slot_end, &row_json, &row_json_ends);
        slot_cursor = slot_end;
        slot_input_cursor = slot_input_end;
        group_cursor += e.group_len;
    }
    ensure!(
        slot_input_cursor == chunk.slot_inputs.len(),
        "cost_log chunk has unused slot_input values"
    );
    ensure!(
        slot_cursor == chunk.slot_times.len()
            && slot_cursor == chunk.slot_covs.len()
            && slot_cursor == chunk.slot_flops.len()
            && slot_cursor == chunk.slot_bytes.len()
            && slot_cursor == chunk.slot_backends.len()
            && slot_cursor == chunk.slot_routing_imbalance.len(),
        "cost_log chunk has unused slot time/coverage/flops/bytes/backend/imbalance values"
    );
    if batch_first_row < chunk.entries.len() || batches.is_empty() {
        batches.push(lists.finish(
            chunk,
            batch_first_row..chunk.entries.len(),
            batch_first_group..group_cursor,
        )?);
    }
    Ok(batches)
}

/// The per-slot list columns of the record batch being built: one (non-null,
/// possibly empty) list per row. `finish` emits the batch and resets the builders
/// for the next one.
struct SlotListBuilders {
    time: ListBuilder<Float32Builder>,
    coverage: ListBuilder<UInt8Builder>,
    /// Achieved FLOPs / bytes, slot-aligned to `time` (same cursor).
    flops: ListBuilder<Float32Builder>,
    bytes: ListBuilder<Float32Builder>,
    /// Selected backend per slot, slot-aligned to `time` (same cursor).
    backend: ListBuilder<UInt8Builder>,
    /// Routing imbalance per slot, slot-aligned to `time`; null for a row
    /// without any.
    routing_imbalance: ListBuilder<Float32Builder>,
    input: ListBuilder<StringBuilder>,
    /// String bytes appended to `input` since the last `finish`.
    slot_input_bytes: usize,
}

impl SlotListBuilders {
    fn new() -> Self {
        // Non-nullable `item` to match the schema (ListBuilder defaults to nullable).
        let item = |data_type| Arc::new(Field::new("item", data_type, false));
        Self {
            time: ListBuilder::new(Float32Builder::new()).with_field(item(DataType::Float32)),
            coverage: ListBuilder::new(UInt8Builder::new()).with_field(item(DataType::UInt8)),
            flops: ListBuilder::new(Float32Builder::new()).with_field(item(DataType::Float32)),
            bytes: ListBuilder::new(Float32Builder::new()).with_field(item(DataType::Float32)),
            backend: ListBuilder::new(UInt8Builder::new()).with_field(item(DataType::UInt8)),
            routing_imbalance: ListBuilder::new(Float32Builder::new())
                .with_field(item(DataType::Float32)),
            input: ListBuilder::new(StringBuilder::new()).with_field(item(DataType::Utf8)),
            slot_input_bytes: 0,
        }
    }

    fn append_row(
        &mut self,
        chunk: &CostLogChunk,
        slots: std::ops::Range<usize>,
        slot_input_json: &[u8],
        slot_input_ends: &[usize],
    ) {
        self.time
            .values()
            .append_slice(&chunk.slot_times[slots.clone()]);
        self.time.append(true);
        self.coverage
            .values()
            .append_slice(&chunk.slot_covs[slots.clone()]);
        self.coverage.append(true);
        self.flops
            .values()
            .append_slice(&chunk.slot_flops[slots.clone()]);
        self.flops.append(true);
        self.bytes
            .values()
            .append_slice(&chunk.slot_bytes[slots.clone()]);
        self.bytes.append(true);
        self.backend
            .values()
            .append_slice(&chunk.slot_backends[slots.clone()]);
        self.backend.append(true);
        let imbalance = &chunk.slot_routing_imbalance[slots];
        if imbalance.iter().any(|&ms| ms != 0.0) {
            self.routing_imbalance.values().append_slice(imbalance);
            self.routing_imbalance.append(true);
        } else {
            self.routing_imbalance.append_null();
        }
        let mut start = 0;
        for &end in slot_input_ends {
            let json = std::str::from_utf8(&slot_input_json[start..end]).unwrap_or("null");
            self.input.values().append_value(json);
            start = end;
        }
        self.input.append(true);
        self.slot_input_bytes += slot_input_json.len();
    }

    fn finish(
        &mut self,
        chunk: &CostLogChunk,
        rows: std::ops::Range<usize>,
        groups: std::ops::Range<usize>,
    ) -> Result<RecordBatch> {
        let entries = &chunk.entries[rows];
        let pool_tag: Vec<&str> = entries.iter().map(|_| chunk.pool_tag).collect();
        let worker_id: Vec<u16> = entries.iter().map(|e| e.worker_id).collect();
        let iter_id: Vec<u64> = entries.iter().map(|e| e.iter_id).collect();
        let batch_id: Vec<u64> = entries.iter().map(|e| e.batch_id).collect();
        let wall_start: Vec<f64> = entries.iter().map(|e| e.wall_start_ms).collect();
        let total_time: Vec<f64> = entries.iter().map(|e| e.total_time_ms).collect();
        let energy: Vec<f64> = entries.iter().map(|e| e.energy_j).collect();
        let section: Vec<&str> = entries.iter().map(|e| e.section).collect();
        let layer: Vec<i16> = entries.iter().map(|e| e.layer).collect();
        // Per-iteration input_section: one List<Struct> entry per row.
        let group_column = build_groups_column(entries, &chunk.group_logs[groups]);
        self.slot_input_bytes = 0;
        Ok(RecordBatch::try_new(
            cost_log_schema(),
            vec![
                Arc::new(StringArray::from(pool_tag)),
                Arc::new(UInt16Array::from(worker_id)),
                Arc::new(UInt64Array::from(iter_id)),
                Arc::new(UInt64Array::from(batch_id)),
                Arc::new(Float64Array::from(wall_start)),
                Arc::new(Float64Array::from(total_time)),
                Arc::new(Float64Array::from(energy)),
                Arc::new(group_column),
                Arc::new(self.time.finish()),
                Arc::new(self.coverage.finish()),
                Arc::new(self.input.finish()),
                Arc::new(StringArray::from(section)),
                Arc::new(Int16Array::from(layer)),
                Arc::new(self.flops.finish()),
                Arc::new(self.bytes.finish()),
                Arc::new(self.backend.finish()),
                Arc::new(self.routing_imbalance.finish()),
            ],
        )?)
    }
}

pub(crate) fn state_to_record_batch(entries: &[RequestStateEntry]) -> Result<RecordBatch> {
    let logging_time: Vec<f64> = entries.iter().map(|e| e.logging_time_ms).collect();
    let prefill_cum: Vec<u64> = entries.iter().map(|e| e.prefill_tokens_cum).collect();
    let decode_cum: Vec<u64> = entries.iter().map(|e| e.decode_tokens_cum).collect();
    let n_admitted: Vec<u64> = entries.iter().map(|e| e.n_admitted).collect();
    let n_completed: Vec<u64> = entries.iter().map(|e| e.n_completed).collect();

    Ok(RecordBatch::try_new(
        request_state_schema(),
        vec![
            Arc::new(Float64Array::from(logging_time)),
            Arc::new(UInt64Array::from(prefill_cum)),
            Arc::new(UInt64Array::from(decode_cum)),
            Arc::new(UInt64Array::from(n_admitted)),
            Arc::new(UInt64Array::from(n_completed)),
        ],
    )?)
}

/// One `kv_snapshot` row — a KV-pool occupancy sample for one group of one worker
/// at `time_ms`. All fields are token counts; `pool_tag` is carried once per chunk
/// (the whole chunk is one worker's stream), not per row. The pool's static
/// `capacity` lives in `run_meta.json` (`kv_pools`) and the occupancy percentages
/// are the analyzer's job, so neither is a column here. Emitted by
/// [`KvSampler`](crate::log::kv_sampler::KvSampler), which owns the throttle +
/// running-max policy deciding which samples become rows.
#[derive(Clone, Copy, Debug)]
pub struct KvSnapshotEntry {
    pub worker_id: u16,
    pub group_id: u16,
    pub time_ms: f64,
    /// Peak committed KV over the throttle window (the "current size").
    pub active_kv: u64,
    /// Prefix-cache component captured at the same submit that set `active_kv`.
    pub retained_prefix_kv: u64,
    /// Peak KV the currently-admitted set will reach as it drains
    /// (the full-attention partition's projected-peak cache) — the "future estimate".
    pub projected_peak: u64,
    /// Admitted-but-not-yet-realized tokens (the `promised` ledger).
    pub promised_kv: u64,
}

/// `pool_tag` is the whole chunk's stream tag (one worker owns one `KvSampler`),
/// so it is passed once here rather than duplicated into every [`KvSnapshotEntry`]
/// — mirrors how `cost_to_record_batches` takes `CostLogChunk::pool_tag`.
pub(crate) fn kv_to_record_batch(
    pool_tag: &str,
    entries: &[KvSnapshotEntry],
) -> Result<RecordBatch> {
    let pool: Vec<&str> = entries.iter().map(|_| pool_tag).collect();
    let worker_id: Vec<u16> = entries.iter().map(|e| e.worker_id).collect();
    let group_id: Vec<u16> = entries.iter().map(|e| e.group_id).collect();
    let time_ms: Vec<f64> = entries.iter().map(|e| e.time_ms).collect();
    let active: Vec<u64> = entries.iter().map(|e| e.active_kv).collect();
    let retained_prefix: Vec<u64> = entries.iter().map(|e| e.retained_prefix_kv).collect();
    let peak: Vec<u64> = entries.iter().map(|e| e.projected_peak).collect();
    let promised: Vec<u64> = entries.iter().map(|e| e.promised_kv).collect();

    Ok(RecordBatch::try_new(
        kv_snapshot_schema(),
        vec![
            Arc::new(StringArray::from(pool)),
            Arc::new(UInt16Array::from(worker_id)),
            Arc::new(UInt16Array::from(group_id)),
            Arc::new(Float64Array::from(time_ms)),
            Arc::new(UInt64Array::from(active)),
            Arc::new(UInt64Array::from(retained_prefix)),
            Arc::new(UInt64Array::from(peak)),
            Arc::new(UInt64Array::from(promised)),
        ],
    )?)
}

/// One exact prefix-cache ownership transition. Rows are ordered by `sequence`
/// within a `(pool_tag, worker_id)` file; token before/after fields make the
/// stream independently replayable without consulting sampled occupancy.
#[derive(Clone, Copy, Debug)]
pub struct PrefixCacheEventEntry {
    pub worker_id: u16,
    pub partition_id: u16,
    pub sequence: u64,
    pub time_ms: f64,
    pub request_id: u32,
    pub session_id: u32,
    pub operation: &'static str,
    pub reason: &'static str,
    pub entry_tokens_before: u64,
    pub entry_tokens_after: u64,
    pub cache_used_before: u64,
    pub cache_used_after: u64,
    pub requested_tokens: u64,
    pub hit_tokens: u64,
    pub full_hit_tokens: u64,
    pub tier: &'static str,
    pub cache_used_units_before: Option<u64>,
    pub cache_used_units_after: Option<u64>,
    pub ready_ms: Option<f64>,
}

pub(crate) fn prefix_cache_event_to_record_batch(
    pool_tag: &str,
    entries: &[PrefixCacheEventEntry],
) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new(
        prefix_cache_event_schema(),
        vec![
            Arc::new(StringArray::from(
                entries.iter().map(|_| pool_tag).collect::<Vec<_>>(),
            )),
            Arc::new(UInt16Array::from(
                entries
                    .iter()
                    .map(|entry| entry.worker_id)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt16Array::from(
                entries
                    .iter()
                    .map(|entry| entry.partition_id)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.sequence)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.time_ms)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                entries
                    .iter()
                    .map(|entry| entry.request_id)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                entries
                    .iter()
                    .map(|entry| entry.session_id)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                entries
                    .iter()
                    .map(|entry| entry.operation)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                entries.iter().map(|entry| entry.reason).collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.entry_tokens_before)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.entry_tokens_after)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.cache_used_before)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.cache_used_after)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.requested_tokens)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.hit_tokens)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.full_hit_tokens)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                entries.iter().map(|entry| entry.tier).collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.cache_used_units_before)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.cache_used_units_after)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                entries
                    .iter()
                    .map(|entry| entry.ready_ms)
                    .collect::<Vec<_>>(),
            )),
        ],
    )?)
}

/// Derive the scalar columns from each row's `output_token_times_ms` (num,
/// `tpot_*` percentiles, `finish_decode_time_ms`) on the writer thread, then
/// transpose into a `RecordBatch`. The per-token array *column* is only
/// materialized when `log_output_token_times` is on — otherwise it is written as empty
/// lists (the scalars, which is all the analyzer needs for E2E / TPOT, are
/// always present). The array still crosses the channel either way; this only
/// skips its (dominant) parquet encode + the on-disk bytes.
pub(crate) fn slo_to_record_batch(
    entries: &[RequestSloEntry],
    log_output_token_times: bool,
    log_stage_transitions: bool,
) -> Result<RecordBatch> {
    let request_id: Vec<u32> = entries.iter().map(|e| e.request_id).collect();
    let logging_time: Vec<f64> = entries.iter().map(|e| e.logging_time_ms).collect();
    let completed: Vec<bool> = entries.iter().map(|e| e.completed).collect();
    let arrival: Vec<f64> = entries.iter().map(|e| e.arrival_time_ms).collect();
    let declared_ttft_slo: Vec<Option<f32>> =
        entries.iter().map(|e| e.declared_ttft_slo_ms).collect();
    let declared_tpot_slo: Vec<Option<f32>> =
        entries.iter().map(|e| e.declared_tpot_slo_ms).collect();
    let declared_e2e_slo: Vec<Option<f32>> =
        entries.iter().map(|e| e.declared_e2e_slo_ms).collect();
    // `slo-general` scalars are sim-computed (independent of the per-token array,
    // which is empty when `log_output_token_times` is off).
    let num_tokens: Vec<u32> = entries.iter().map(|e| e.num_output_tokens).collect();
    let prefill_processed: Vec<u32> = entries.iter().map(|e| e.prefill_processed).collect();
    let declared_prefix_tokens: Vec<u32> =
        entries.iter().map(|e| e.declared_prefix_tokens).collect();
    let prefix_cache_hit_tokens: Vec<Option<u32>> =
        entries.iter().map(|e| e.prefix_cache_hit_tokens).collect();
    let fresh_prompt_tokens: Vec<u32> = entries.iter().map(|e| e.fresh_prompt_tokens).collect();
    let target_output_tokens: Vec<u32> = entries.iter().map(|e| e.target_output_tokens).collect();
    let retraction_count: Vec<u32> = entries.iter().map(|e| e.retraction_count).collect();
    let ttft: Vec<Option<f32>> = entries.iter().map(|e| e.ttft_ms).collect();
    let finish_decode: Vec<Option<f32>> = entries.iter().map(|e| e.finish_decode_time_ms).collect();
    let tpot_mean: Vec<Option<f32>> = entries.iter().map(|e| e.tpot_mean_ms).collect();
    // Per-request TPOT percentiles need the per-token series, so they are derived
    // from the array and are `None` when it was not logged (unused by the current
    // analyzer subjects, which read only `tpot_mean_ms`).
    let mut tpot_p50: Vec<Option<f32>> = Vec::with_capacity(entries.len());
    let mut tpot_p99: Vec<Option<f32>> = Vec::with_capacity(entries.len());
    let mut tpot_max: Vec<Option<f32>> = Vec::with_capacity(entries.len());
    for e in entries {
        let (_, p50, p99, max) = tpot_stats_ms(&e.output_token_times_ms);
        tpot_p50.push(p50);
        tpot_p99.push(p99);
        tpot_max.push(max);
    }

    // List<f32> column: one non-null list per row (may be empty). The item
    // field must match the schema's non-nullable `item` (ListBuilder defaults to
    // nullable items, which fails the RecordBatch schema check otherwise). When
    // `log_output_token_times` is off we still emit one (empty) list per row so the
    // column stays non-null and row-aligned.
    let mut times_builder = ListBuilder::new(Float32Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::Float32, false)));
    for e in entries {
        if log_output_token_times {
            for &t in &e.output_token_times_ms {
                times_builder.values().append_value(t);
            }
        }
        times_builder.append(true);
    }
    let output_token_times = times_builder.finish();

    // Stage-transition list columns (four parallel; one row's four lists are
    // equal length). Gated by `log_stage_transitions` exactly like the token
    // array: when off, one empty (non-null) list per row keeps the columns
    // row-aligned. Items are non-nullable to match the schema.
    let mut stage_times_b = ListBuilder::new(Float32Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::Float32, false)));
    let mut stage_codes_b = ListBuilder::new(UInt16Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::UInt16, false)));
    let mut stage_pool_b = ListBuilder::new(UInt16Builder::new()).with_field(Arc::new(Field::new(
        "item",
        DataType::UInt16,
        false,
    )));
    let mut stage_worker_b = ListBuilder::new(UInt16Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::UInt16, false)));
    for e in entries {
        if log_stage_transitions {
            for &t in &e.stage_times_ms {
                stage_times_b.values().append_value(t);
            }
            for &c in &e.stage_codes {
                stage_codes_b.values().append_value(c);
            }
            for &p in &e.stage_pool_ids {
                stage_pool_b.values().append_value(p);
            }
            for &w in &e.stage_worker_ids {
                stage_worker_b.values().append_value(w);
            }
        }
        stage_times_b.append(true);
        stage_codes_b.append(true);
        stage_pool_b.append(true);
        stage_worker_b.append(true);
    }
    let stage_times = stage_times_b.finish();
    let stage_codes_col = stage_codes_b.finish();
    let stage_pool_ids = stage_pool_b.finish();
    let stage_worker_ids = stage_worker_b.finish();

    let mut reprocessed_output_b = ListBuilder::new(UInt32Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::UInt32, false)));
    let mut reprocessed_hit_b = ListBuilder::new(UInt32Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::UInt32, false)));
    let mut reprocessed_tokens_b = ListBuilder::new(UInt32Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::UInt32, false)));
    let mut reprocessed_completed_b = ListBuilder::new(BooleanBuilder::new())
        .with_field(Arc::new(Field::new("item", DataType::Boolean, false)));
    for entry in entries {
        let episode_count = entry.reprocessed_prefill_output_tokens_before.len();
        ensure!(
            entry.reprocessed_prefill_prefix_hit_tokens.len() == episode_count
                && entry.reprocessed_prefill_processed_tokens.len() == episode_count
                && entry.reprocessed_prefill_completed.len() == episode_count,
            "request {} has unequal reprocessed-prefill episode columns",
            entry.request_id,
        );
        for &value in &entry.reprocessed_prefill_output_tokens_before {
            reprocessed_output_b.values().append_value(value);
        }
        for &value in &entry.reprocessed_prefill_prefix_hit_tokens {
            reprocessed_hit_b.values().append_value(value);
        }
        for &value in &entry.reprocessed_prefill_processed_tokens {
            reprocessed_tokens_b.values().append_value(value);
        }
        for &value in &entry.reprocessed_prefill_completed {
            reprocessed_completed_b.values().append_value(value);
        }
        reprocessed_output_b.append(true);
        reprocessed_hit_b.append(true);
        reprocessed_tokens_b.append(true);
        reprocessed_completed_b.append(true);
    }

    Ok(RecordBatch::try_new(
        request_slo_schema(),
        vec![
            Arc::new(UInt32Array::from(request_id)),
            Arc::new(Float64Array::from(logging_time)),
            Arc::new(BooleanArray::from(completed)),
            Arc::new(Float64Array::from(arrival)),
            Arc::new(output_token_times),
            Arc::new(UInt32Array::from(num_tokens)),
            Arc::new(Float32Array::from(ttft)),
            Arc::new(Float32Array::from(tpot_mean)),
            Arc::new(Float32Array::from(tpot_p50)),
            Arc::new(Float32Array::from(tpot_p99)),
            Arc::new(Float32Array::from(tpot_max)),
            Arc::new(Float32Array::from(finish_decode)),
            Arc::new(UInt32Array::from(prefill_processed)),
            Arc::new(stage_times),
            Arc::new(stage_codes_col),
            Arc::new(stage_pool_ids),
            Arc::new(stage_worker_ids),
            Arc::new(UInt32Array::from(declared_prefix_tokens)),
            Arc::new(UInt32Array::from(prefix_cache_hit_tokens)),
            Arc::new(UInt32Array::from(fresh_prompt_tokens)),
            Arc::new(Float32Array::from(declared_ttft_slo)),
            Arc::new(Float32Array::from(declared_tpot_slo)),
            Arc::new(Float32Array::from(declared_e2e_slo)),
            Arc::new(UInt32Array::from(retraction_count)),
            Arc::new(reprocessed_output_b.finish()),
            Arc::new(reprocessed_hit_b.finish()),
            Arc::new(reprocessed_tokens_b.finish()),
            Arc::new(reprocessed_completed_b.finish()),
            Arc::new(StringArray::from(
                entries
                    .iter()
                    .map(|entry| {
                        entry.speculative_progress.as_ref().map(|progress| {
                            serde_json::to_string(progress).expect("serialize speculative progress")
                        })
                    })
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(target_output_tokens)),
        ],
    )?)
}

/// One `gpu_cluster` row — a single cross-worker transfer submitted to the shared
/// [`GpuCluster`](crate::worker::gpu_cluster::GpuCluster). Both endpoints'
/// identity is resolved from the two comm groups: `src_*` is the `send_gid`
/// group's owner, `dst_*` the `recv_gid` group's owner. Pool tags are `&'static
/// str` (worker pool literals); `tag` is the free-form per-deployment label
/// (owned, since callers may build it from request ids). One row is small and
/// transfers are far rarer than cost-log rows, so — unlike [`CostLogChunk`] —
/// there is no flat-buffer optimization; the [`NetworkLogger`](crate::log::NetworkLogger)
/// just buffers a `Vec<GpuClusterEntry>`.
#[derive(Clone, Debug)]
pub struct GpuClusterEntry {
    pub net_start_ms: f64,
    pub net_end_ms: f64,
    pub src_pool_tag: &'static str,
    pub src_worker_id: u16,
    pub dst_pool_tag: &'static str,
    pub dst_worker_id: u16,
    pub send_gid: u16,
    pub recv_gid: u16,
    /// GPU counts of the send / recv comm groups (`CommGroup::count`). The
    /// per-link share is `bytes / count`, so a consumer derives per-link
    /// effective bandwidth without joining the `run_meta` comm-group table.
    /// Always >= 1 (a transfer with a zero-count endpoint is never logged).
    pub send_count: u16,
    pub recv_count: u16,
    pub bytes: u64,
    /// Stable event category (`pd_kv_pull` / `afd_ffn_pull` / `afd_attn_pull`).
    pub kind: &'static str,
    /// Free-form per-deployment identifier (e.g. a request-id list); may be empty.
    pub tag: String,
    /// When the last byte left: `net_end` less the link latency. The links are
    /// free from here.
    pub send_end_ms: f64,
    /// Fabric of the per-link cost that priced the transfer (`Fabric::as_str`
    /// of the profiled kernel, or `analytic`).
    pub fabric: &'static str,
    /// What the transfer takes on idle links; `net_end - net_start - solo` is
    /// the time it lost to sharing them.
    pub solo_ms: f64,
}

pub(crate) fn gpu_cluster_to_record_batch(entries: &[GpuClusterEntry]) -> Result<RecordBatch> {
    let net_start: Vec<f64> = entries.iter().map(|e| e.net_start_ms).collect();
    let net_end: Vec<f64> = entries.iter().map(|e| e.net_end_ms).collect();
    let src_pool: Vec<&str> = entries.iter().map(|e| e.src_pool_tag).collect();
    let src_worker: Vec<u16> = entries.iter().map(|e| e.src_worker_id).collect();
    let dst_pool: Vec<&str> = entries.iter().map(|e| e.dst_pool_tag).collect();
    let dst_worker: Vec<u16> = entries.iter().map(|e| e.dst_worker_id).collect();
    let send_gid: Vec<u16> = entries.iter().map(|e| e.send_gid).collect();
    let recv_gid: Vec<u16> = entries.iter().map(|e| e.recv_gid).collect();
    let send_count: Vec<u16> = entries.iter().map(|e| e.send_count).collect();
    let recv_count: Vec<u16> = entries.iter().map(|e| e.recv_count).collect();
    let bytes: Vec<u64> = entries.iter().map(|e| e.bytes).collect();
    let kind: Vec<&str> = entries.iter().map(|e| e.kind).collect();
    let tag: Vec<&str> = entries.iter().map(|e| e.tag.as_str()).collect();
    let send_end: Vec<f64> = entries.iter().map(|e| e.send_end_ms).collect();
    let fabric: Vec<&str> = entries.iter().map(|e| e.fabric).collect();
    let solo: Vec<f64> = entries.iter().map(|e| e.solo_ms).collect();

    Ok(RecordBatch::try_new(
        gpu_cluster_schema(),
        vec![
            Arc::new(Float64Array::from(net_start)),
            Arc::new(Float64Array::from(net_end)),
            Arc::new(StringArray::from(src_pool)),
            Arc::new(UInt16Array::from(src_worker)),
            Arc::new(StringArray::from(dst_pool)),
            Arc::new(UInt16Array::from(dst_worker)),
            Arc::new(UInt16Array::from(send_gid)),
            Arc::new(UInt16Array::from(recv_gid)),
            Arc::new(UInt64Array::from(bytes)),
            Arc::new(StringArray::from(kind)),
            Arc::new(StringArray::from(tag)),
            Arc::new(UInt16Array::from(send_count)),
            Arc::new(UInt16Array::from(recv_count)),
            Arc::new(Float64Array::from(send_end)),
            Arc::new(StringArray::from(fabric)),
            Arc::new(Float64Array::from(solo)),
        ],
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, StructArray, UInt8Array};

    fn slo_entry(id: u32, times: Vec<f32>) -> RequestSloEntry {
        // Mirror `sim::run::slo_entry`: the general scalars are computed from
        // first/last/count, not the array, so they survive the array being off.
        let num = times.len() as u32;
        let finish = times.last().copied();
        let tpot_mean = if num > 1 {
            Some((times[num as usize - 1] - times[0]) / (num - 1) as f32)
        } else {
            None
        };
        RequestSloEntry {
            request_id: id,
            logging_time_ms: 100.0,
            completed: true,
            arrival_time_ms: 0.0,
            declared_ttft_slo_ms: None,
            declared_tpot_slo_ms: None,
            declared_e2e_slo_ms: None,
            output_token_times_ms: times,
            ttft_ms: Some(1.0),
            num_output_tokens: num,
            tpot_mean_ms: tpot_mean,
            finish_decode_time_ms: finish,
            prefill_processed: 0,
            stage_times_ms: Vec::new(),
            stage_codes: Vec::new(),
            stage_pool_ids: Vec::new(),
            stage_worker_ids: Vec::new(),
            declared_prefix_tokens: 0,
            prefix_cache_hit_tokens: Some(0),
            fresh_prompt_tokens: 0,
            target_output_tokens: 0,
            retraction_count: 0,
            reprocessed_prefill_output_tokens_before: Vec::new(),
            reprocessed_prefill_prefix_hit_tokens: Vec::new(),
            reprocessed_prefill_processed_tokens: Vec::new(),
            reprocessed_prefill_completed: Vec::new(),
            speculative_progress: None,
        }
    }

    #[test]
    fn cost_log_parallel_list_columns_round_trip() {
        // Flat layout: row metadata in `entries` (carrying the per-row lengths),
        // variable-length data back-to-back in the chunk's parallel buffers.
        let entries = vec![
            CostLogEntry {
                worker_id: 0,
                iter_id: 7,
                batch_id: 0,
                wall_start_ms: 1.0,
                total_time_ms: 2.0,
                energy_j: 0.5,
                section: "iter",
                layer: -1,
                group_len: 2,
                slot_len: 3,
                slot_input_len: 0,
            },
            CostLogEntry {
                worker_id: 0,
                iter_id: 8,
                batch_id: 0,
                wall_start_ms: 3.0,
                total_time_ms: 1.0,
                energy_j: 0.2,
                section: "iter",
                layer: -1,
                group_len: 1,
                slot_len: 3,
                slot_input_len: 0,
            },
        ];
        let group_logs = vec![
            // row 0, group 0: two prefills + a decode aggregate.
            GroupInputLog {
                batch_tokens: 20,
                prefill_tokens: 18,
                decode_request_count: 2,
                decode_kv_total: 100,
                prefill_chunk_pairs: vec![(0, 8), (4, 10)],
                decode_query_rows: 2,
                speculative_geometry: Some(SpeculativeGeometryLog {
                    draft_tokens: 5,
                    max_model_len: 8192,
                    decode: vec![(106, 6)],
                }),
                decode_kv_lens: None,
            },
            // row 0, group 1: pure decode (no prefill pairs).
            GroupInputLog {
                batch_tokens: 3,
                prefill_tokens: 0,
                decode_request_count: 3,
                decode_kv_total: 60,
                prefill_chunk_pairs: vec![],
                decode_query_rows: 3,
                speculative_geometry: None,
                decode_kv_lens: Some(vec![10, 20, 30]),
            },
            // row 1, group 0.
            GroupInputLog {
                batch_tokens: 5,
                prefill_tokens: 5,
                decode_request_count: 0,
                decode_kv_total: 0,
                prefill_chunk_pairs: vec![(0, 5)],
                decode_query_rows: 0,
                speculative_geometry: None,
                decode_kv_lens: None,
            },
        ];
        let mut batches = cost_to_record_batches(&CostLogChunk {
            pool_tag: "decode",
            entries,
            group_logs,
            slot_times: vec![1.0, 0.5, 0.5, 0.4, 0.6, 0.0],
            slot_covs: vec![0, 1, 0, 0, 0, 0],
            slot_flops: vec![10.0, 20.0, 30.0, 40.0, 50.0, 0.0],
            slot_bytes: vec![1.0, 2.0, 3.0, 4.0, 5.0, 0.0],
            slot_backends: vec![0, 1, 0, 2, 0, 255],
            slot_routing_imbalance: vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.0],
            slot_inputs: vec![],
        })
        .unwrap();
        assert_eq!(batches.len(), 1);
        let batch = batches.remove(0);
        assert_eq!(batch.num_rows(), 2);
        // slot_flops / slot_bytes round-trip as the last two List<f32> columns,
        // slot-aligned to slot_time_ms (both rows have slot_len 3).
        let flops_col = batch
            .column_by_name("slot_flops")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let flops0 = flops_col.value(0);
        let flops0 = flops0.as_any().downcast_ref::<Float32Array>().unwrap();
        assert_eq!(flops0.values(), &[10.0, 20.0, 30.0]);
        let bytes_col = batch
            .column_by_name("slot_bytes")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let bytes1 = bytes_col.value(1);
        let bytes1 = bytes1.as_any().downcast_ref::<Float32Array>().unwrap();
        assert_eq!(bytes1.values(), &[4.0, 5.0, 0.0]);
        // slot_backend round-trips as a List<u8> slot-aligned to slot_time_ms;
        // 255 is the "not executed" sentinel.
        let backend_col = batch
            .column_by_name("slot_backend")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let backend0 = backend_col.value(0);
        let backend0 = backend0.as_any().downcast_ref::<UInt8Array>().unwrap();
        assert_eq!(backend0.values(), &[0, 1, 0]);
        let backend1 = backend_col.value(1);
        let backend1 = backend1.as_any().downcast_ref::<UInt8Array>().unwrap();
        assert_eq!(backend1.values(), &[2, 0, 255]);
        // slot_routing_imbalance_ms is null for a row with none, else the
        // slot-aligned values.
        let imbalance_col = batch
            .column_by_name("slot_routing_imbalance_ms")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        assert!(imbalance_col.is_null(0));
        let imbalance1 = imbalance_col.value(1);
        let imbalance1 = imbalance1.as_any().downcast_ref::<Float32Array>().unwrap();
        assert_eq!(imbalance1.values(), &[0.0, 0.25, 0.0]);
        let pool = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(pool.value(0), "decode");
        assert_eq!(pool.value(1), "decode");

        // iter_id column (index 2) carries the per-worker iteration counter.
        let it = batch
            .column(2)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(it.value(0), 7);
        assert_eq!(it.value(1), 8);

        // groups column (index 7): List<Struct>. Row 0 has 2 groups, row 1 has 1.
        let groups_col = batch
            .column(7)
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let row0 = groups_col.value(0);
        let g0 = row0.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(g0.len(), 2);
        let geometry = g0
            .column_by_name("speculative_geometry")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let geometry_value: serde_json::Value = serde_json::from_str(geometry.value(0)).unwrap();
        assert_eq!(geometry_value["draft_tokens"], 5);
        assert_eq!(geometry_value["decode"], serde_json::json!([[106, 6]]));
        assert!(geometry.is_null(1));
        let batch_tokens = g0.column(0).as_any().downcast_ref::<UInt32Array>().unwrap();
        assert_eq!(batch_tokens.value(0), 20);
        assert_eq!(batch_tokens.value(1), 3);
        // decode aggregates land in struct fields 2/3.
        let dec_count = g0.column(2).as_any().downcast_ref::<UInt32Array>().unwrap();
        assert_eq!(dec_count.value(0), 2);
        // prefill split: field 4 = prefix lens, field 5 = append lens.
        let prefix_lists = g0.column(4).as_any().downcast_ref::<ListArray>().unwrap();
        let append_lists = g0.column(5).as_any().downcast_ref::<ListArray>().unwrap();
        let prefix0 = prefix_lists.value(0);
        let append0 = append_lists.value(0);
        let prefix0 = prefix0.as_any().downcast_ref::<UInt32Array>().unwrap();
        let append0 = append0.as_any().downcast_ref::<UInt32Array>().unwrap();
        assert_eq!(prefix0.len(), append0.len());
        assert_eq!(prefix0.values(), &[0, 4]);
        assert_eq!(append0.values(), &[8, 10]);
        // group 1 of row 0 is pure decode: empty prefill lists.
        assert_eq!(prefix_lists.value(1).len(), 0);
        // decode_kv_lens is opt-in per model: null unless the source kept them.
        let kv_lens = g0
            .column_by_name("decode_kv_lens")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        assert!(kv_lens.is_null(0));
        let kv_lens1 = kv_lens.value(1);
        let kv_lens1 = kv_lens1.as_any().downcast_ref::<UInt32Array>().unwrap();
        assert_eq!(kv_lens1.values(), &[10, 20, 30]);

        let row1 = groups_col.value(1);
        let g1 = row1.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(g1.len(), 1);
    }

    /// Four rows, one group and two slot inputs each, `batch_tokens` = row index.
    fn chunk_with_slot_inputs() -> CostLogChunk {
        use crate::timing::kernels::SingleGemmKernelInput;

        let rows = 4u32;
        let mut chunk = CostLogChunk::with_capacity("main", 4, 4, 8, 8);
        for row in 0..rows {
            chunk.entries.push(CostLogEntry {
                worker_id: 0,
                iter_id: u64::from(row),
                batch_id: 0,
                wall_start_ms: f64::from(row),
                total_time_ms: 1.0,
                energy_j: 0.0,
                section: "iter",
                layer: -1,
                group_len: 1,
                slot_len: 2,
                slot_input_len: 2,
            });
            chunk.group_logs.push(GroupInputLog {
                batch_tokens: row,
                prefill_tokens: row,
                decode_request_count: 0,
                decode_kv_total: 0,
                prefill_chunk_pairs: vec![(0, row)],
                decode_query_rows: 0,
                speculative_geometry: None,
                decode_kv_lens: None,
            });
            for slot in 0..2u32 {
                chunk.slot_times.push(row as f32);
                chunk.slot_covs.push(0);
                chunk.slot_flops.push(0.0);
                chunk.slot_bytes.push(0.0);
                chunk.slot_backends.push(0);
                chunk.slot_routing_imbalance.push(0.0);
                // Two-digit `m` so every row's JSON is the same length.
                chunk.slot_inputs.push(
                    SingleGemmKernelInput {
                        m: 10 + 2 * row + slot,
                    }
                    .into(),
                );
            }
        }
        chunk
    }

    fn slot_input_strings(batches: &[RecordBatch]) -> Vec<Vec<String>> {
        batches
            .iter()
            .flat_map(|batch| {
                let column = batch
                    .column_by_name("slot_input")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .unwrap()
                    .clone();
                (0..column.len())
                    .map(|row| {
                        let values = column.value(row);
                        let values = values.as_any().downcast_ref::<StringArray>().unwrap();
                        values.iter().map(|v| v.unwrap().to_owned()).collect()
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// A cleared chunk is refilled by the next flush: every per-slot buffer
    /// empties with it, or the next chunk carries the previous one's values.
    #[test]
    fn cleared_chunk_refills_like_a_fresh_one() {
        let mut chunk = chunk_with_slot_inputs();
        chunk.clear();
        assert!(chunk.is_empty());
        let src = chunk_with_slot_inputs();
        chunk.entries.extend(src.entries);
        chunk.group_logs.extend(src.group_logs);
        chunk.slot_times.extend(src.slot_times);
        chunk.slot_covs.extend(src.slot_covs);
        chunk.slot_flops.extend(src.slot_flops);
        chunk.slot_bytes.extend(src.slot_bytes);
        chunk.slot_backends.extend(src.slot_backends);
        chunk.slot_routing_imbalance.extend(src.slot_routing_imbalance);
        chunk.slot_inputs.extend(src.slot_inputs);
        assert_eq!(
            cost_to_record_batches(&chunk).unwrap(),
            cost_to_record_batches(&chunk_with_slot_inputs()).unwrap()
        );
    }

    #[test]
    fn cost_log_chunk_splits_between_rows_at_the_slot_input_byte_budget() {
        let chunk = chunk_with_slot_inputs();
        let whole = cost_to_record_batches(&chunk).unwrap();
        assert_eq!(whole.len(), 1);
        let row_bytes: usize = slot_input_strings(&whole)[0].iter().map(String::len).sum();

        // Room for two rows, not three: the chunk splits 2 + 2.
        let split = cost_to_record_batches_within(&chunk, 2 * row_bytes + row_bytes / 2).unwrap();
        assert_eq!(
            split.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            vec![2, 2]
        );
        assert_eq!(slot_input_strings(&split), slot_input_strings(&whole));
        // Each batch carries its own rows' groups and per-slot values.
        for (batch, first_row) in split.iter().zip([0u32, 2]) {
            let groups = batch
                .column_by_name("groups")
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            let times = batch
                .column_by_name("slot_time_ms")
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            for row in 0..2 {
                let group = groups.value(row);
                let group = group.as_any().downcast_ref::<StructArray>().unwrap();
                let tokens = group
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap();
                assert_eq!(tokens.values(), &[first_row + row as u32]);
                let time = times.value(row);
                let time = time.as_any().downcast_ref::<Float32Array>().unwrap();
                assert_eq!(time.values(), &[(first_row as usize + row) as f32; 2]);
            }
        }

        // A budget below one row's inputs: one batch per row.
        let per_row = cost_to_record_batches_within(&chunk, row_bytes).unwrap();
        assert_eq!(per_row.len(), 4);
    }

    #[test]
    fn cost_log_row_larger_than_the_byte_budget_is_an_error() {
        let chunk = chunk_with_slot_inputs();
        let error = cost_to_record_batches_within(&chunk, 4).unwrap_err();
        assert!(error.to_string().contains("bytes of slot_input"), "{error}");
    }

    #[test]
    fn speculative_progress_survives_disabled_optional_timing_logs() {
        let mut entry = slo_entry(0, vec![1.0, 2.0]);
        entry.speculative_progress = Some(SpeculativeProgress {
            query_width: 6,
            decode_rounds: 1,
            emitted_tokens: 1,
            ..Default::default()
        });
        let expected = serde_json::to_string(entry.speculative_progress.as_ref().unwrap()).unwrap();
        let batch = slo_to_record_batch(&[entry], false, false).unwrap();
        let column = batch
            .column_by_name("speculative_progress")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(column.value(0), expected);
    }

    #[test]
    fn slo_list_column_round_trips() {
        let entries = vec![slo_entry(0, vec![1.0, 3.0, 5.0]), slo_entry(1, vec![2.0])];
        let batch = slo_to_record_batch(&entries, true, false).unwrap();
        assert_eq!(batch.num_rows(), 2);
        // num_output_tokens column (index 5) reflects the list lengths.
        let n = batch
            .column(5)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(n.value(0), 3);
        assert_eq!(n.value(1), 1);
        // TPOT is derived on the writer thread from the token times. Row 0
        // gaps = [2,2] → mean=p50=p99=max=2; row 1 has <2 tokens → null.
        let mean = batch
            .column(7)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert_eq!(mean.value(0), 2.0);
        assert!(mean.is_null(1));
        let max = batch
            .column(10)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert_eq!(max.value(0), 2.0);
        assert!(max.is_null(1));
        // finish_decode_time_ms (index 11) = last token time; null when no tokens.
        let finish = batch
            .column(11)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert_eq!(finish.value(0), 5.0);
        assert_eq!(finish.value(1), 2.0);
        // List column carries the full per-token times when logging is on.
        let times = batch
            .column(4)
            .as_any()
            .downcast_ref::<arrow_array::ListArray>()
            .unwrap();
        assert_eq!(times.value(0).len(), 3);
    }

    #[test]
    fn slo_list_column_omitted_when_off() {
        // log_output_token_times = false → the array column is empty, but the derived
        // scalars (num, tpot, finish_decode) are still computed from the array.
        let entries = vec![slo_entry(0, vec![1.0, 3.0, 5.0])];
        let batch = slo_to_record_batch(&entries, false, false).unwrap();
        let times = batch
            .column(4)
            .as_any()
            .downcast_ref::<arrow_array::ListArray>()
            .unwrap();
        assert_eq!(times.value(0).len(), 0, "array column must be empty");
        let n = batch
            .column(5)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(n.value(0), 3, "num_output_tokens still from the array");
        let finish = batch
            .column(11)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert_eq!(finish.value(0), 5.0, "E2E scalar survives array-off");
    }

    #[test]
    fn slo_prefix_columns_distinguish_unresolved_miss_and_hit() {
        let mut unresolved = slo_entry(0, Vec::new());
        unresolved.declared_prefix_tokens = 100;
        unresolved.prefix_cache_hit_tokens = None;
        unresolved.fresh_prompt_tokens = 24;
        let mut miss = slo_entry(1, Vec::new());
        miss.declared_prefix_tokens = 100;
        miss.prefix_cache_hit_tokens = Some(0);
        miss.fresh_prompt_tokens = 24;
        let mut partial_hit = slo_entry(2, Vec::new());
        partial_hit.declared_prefix_tokens = 100;
        partial_hit.prefix_cache_hit_tokens = Some(60);
        partial_hit.fresh_prompt_tokens = 24;

        let batch = slo_to_record_batch(&[unresolved, miss, partial_hit], false, false).unwrap();
        let declared = batch
            .column_by_name("declared_prefix_tokens")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let hit = batch
            .column_by_name("prefix_cache_hit_tokens")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let fresh = batch
            .column_by_name("fresh_prompt_tokens")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();

        assert_eq!(declared.values(), &[100, 100, 100]);
        assert_eq!(fresh.values(), &[24, 24, 24]);
        assert!(hit.is_null(0), "never-resolved admission must remain null");
        assert_eq!(hit.value(1), 0, "a resolved cold cache is a real miss");
        assert_eq!(hit.value(2), 60, "partial hits preserve the token count");
    }

    #[test]
    fn slo_reprocessed_prefill_episodes_round_trip_as_parallel_lists() {
        let mut entry = slo_entry(0, vec![1.0, 2.0, 3.0]);
        entry.retraction_count = 2;
        entry.reprocessed_prefill_output_tokens_before = vec![3, 9];
        entry.reprocessed_prefill_prefix_hit_tokens = vec![0, 4];
        entry.reprocessed_prefill_processed_tokens = vec![35, 40];
        entry.reprocessed_prefill_completed = vec![true, false];

        let batch = slo_to_record_batch(&[entry], false, false).unwrap();
        let count = batch
            .column_by_name("retraction_count")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(count.value(0), 2);

        let u32_list = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap()
                .value(0)
        };
        let values = u32_list("reprocessed_prefill_output_tokens_before");
        assert_eq!(
            values
                .as_any()
                .downcast_ref::<UInt32Array>()
                .unwrap()
                .values(),
            &[3, 9]
        );
        let values = u32_list("reprocessed_prefill_prefix_hit_tokens");
        assert_eq!(
            values
                .as_any()
                .downcast_ref::<UInt32Array>()
                .unwrap()
                .values(),
            &[0, 4]
        );
        let values = u32_list("reprocessed_prefill_processed_tokens");
        assert_eq!(
            values
                .as_any()
                .downcast_ref::<UInt32Array>()
                .unwrap()
                .values(),
            &[35, 40]
        );
        let completed = batch
            .column_by_name("reprocessed_prefill_completed")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap()
            .value(0);
        let completed = completed.as_any().downcast_ref::<BooleanArray>().unwrap();
        assert!(completed.value(0));
        assert!(!completed.value(1));
    }

    #[test]
    fn slo_columns_preserve_each_requests_metric_specific_bounds() {
        let mut bounded = slo_entry(0, Vec::new());
        bounded.declared_ttft_slo_ms = Some(300.0);
        bounded.declared_tpot_slo_ms = Some(25.0);
        bounded.declared_e2e_slo_ms = Some(1200.0);
        let unbounded = slo_entry(1, Vec::new());

        let batch = slo_to_record_batch(&[bounded, unbounded], false, false).unwrap();
        for (column, expected) in [
            ("declared_ttft_slo_ms", 300.0),
            ("declared_tpot_slo_ms", 25.0),
            ("declared_e2e_slo_ms", 1200.0),
        ] {
            let values = batch
                .column_by_name(column)
                .unwrap()
                .as_any()
                .downcast_ref::<Float32Array>()
                .unwrap();
            assert_eq!(values.value(0), expected);
            assert!(values.is_null(1), "blank {column} must remain null");
        }
    }

    #[test]
    fn slo_stage_columns_round_trip_and_gate() {
        // Schema column order appends the four stage lists last: 13=times,
        // 14=codes, 15=pool_ids, 16=worker_ids.
        let mut e = slo_entry(0, vec![1.0, 2.0]);
        e.stage_times_ms = vec![0.0, 5.0, 9.0];
        e.stage_codes = vec![0, 1, 2];
        e.stage_pool_ids = vec![0, 0, 1];
        e.stage_worker_ids = vec![3, 3, 7];

        // On: the four parallel lists carry the values, equal length.
        let batch = slo_to_record_batch(std::slice::from_ref(&e), false, true).unwrap();
        let list = |i: usize| {
            batch
                .column(i)
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap()
                .value(0)
        };
        assert_eq!(list(13).len(), 3);
        assert_eq!(list(14).len(), 3);
        assert_eq!(list(15).len(), 3);
        assert_eq!(list(16).len(), 3);
        let codes = list(14);
        assert_eq!(
            codes
                .as_any()
                .downcast_ref::<UInt16Array>()
                .unwrap()
                .values(),
            &[0, 1, 2]
        );
        let workers = list(16);
        assert_eq!(
            workers
                .as_any()
                .downcast_ref::<UInt16Array>()
                .unwrap()
                .values(),
            &[3, 3, 7],
            "worker_id disambiguates same-code stages across pools"
        );

        // Off: all four stage columns are empty (gated exactly like the token array).
        let batch_off = slo_to_record_batch(std::slice::from_ref(&e), false, false).unwrap();
        for col in [13, 14, 15, 16] {
            let l = batch_off
                .column(col)
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            assert_eq!(
                l.value(0).len(),
                0,
                "stage column {col} must be empty when gated off"
            );
        }
    }
}
