//! Per-iteration measured ↔ predicted alignment.
//!
//! The launcher has already normalized the vLLM input into timing-predict cases.
//! This subject owns the actual comparison: join case indices to measured
//! iteration ids, expand the user-labeled folded inventory across every measured
//! phase, attribute sim leaves through the exact CostTree critical path, and
//! emit totals, operation errors, kernel inventory, and plot arrays. Raw folded
//! leaf workload remains separate for mapping-coverage audit.
//!
//! The measured half — validating a capture against the labeled inventory and
//! reducing it to per-kernel-position rows — is shared with [`timeline`], which
//! lays the same rows on a time axis instead of summing them.

mod barrier;
mod clock;
pub(crate) mod host;
mod kernel_rows;
pub(crate) mod timeline;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{ensure, Context, Result};
use datafusion::prelude::SessionContext;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::alignment_input;
use crate::cdf::{clean_nonnegative_sorted, percentile_sorted, stats};
use crate::io::{read_cost_manifests, resolve_artifact_path};
use crate::session::{
    col, collect, register_if_exists, require_columns, value_f32_list, value_f64,
};
use crate::trace::manifest::{
    Attribution, FlatCostNode, Manifest, ManifestDoc, RankFold, TieBreak,
};

/// Sibling of the payload holding one iteration's kernel breakdown per line.
const BREAKDOWN_DETAIL_FILE: &str = "alignment_iteration_breakdowns.jsonl.zst";
/// Run-wide per-position rows are audit data, not a page bootstrap resource.
const KERNEL_INVENTORY_FILE: &str = "alignment_kernel_inventory.jsonl";
/// Full folded programs are selected one at a time by the mapping board.
const SEQUENCE_DETAIL_FILE: &str = "alignment_sequence_programs.jsonl";
/// Version 2 moves both high-cardinality collections out of the report/index.
const ALIGNMENT_ITERATION_SCHEMA_VERSION: u32 = 3;

static SHARD_TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Maximum independent iterations built before the serial fold writes them.
/// This is a live-memory bound; it still supplies enough work for large hosts.
const MEASURE_CHUNK: usize = 256;

/// Stream a JSONL shard into an unpublished temp file and content-address it.
///
/// A subject builds its large shard before `main` publishes the returned payload.
/// Truncating a deterministic file would make an old or cached payload unreadable
/// for the whole run, and permanently so if the run failed. The final filename
/// includes the SHA-256 of the exact bytes: every published generation is
/// immutable, identical reruns reuse it, and concurrent analyzers cannot make an
/// index from one generation address another generation's offsets.
struct JsonlShardWriter {
    base_file: &'static str,
    temp_path: PathBuf,
    writer: Option<BufWriter<std::fs::File>>,
    digest: Sha256,
    offset: usize,
}

impl JsonlShardWriter {
    fn create(log_dir: &Path, base_file: &'static str) -> Result<Self> {
        let base_path = crate::io::payload_path(log_dir, base_file);
        let parent = base_path
            .parent()
            .with_context(|| format!("shard path has no parent: {}", base_path.display()))?;
        fs::create_dir_all(parent)?;
        let file_name = base_path
            .file_name()
            .and_then(|name| name.to_str())
            .with_context(|| format!("invalid shard filename: {}", base_path.display()))?;
        let (temp_path, file) = loop {
            let sequence = SHARD_TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(
                ".{file_name}.{}.{}.tmp",
                std::process::id(),
                sequence
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => break (candidate, file),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(error).with_context(|| format!("create {}", candidate.display()))
                }
            }
        };
        Ok(Self {
            base_file,
            temp_path,
            writer: Some(BufWriter::new(file)),
            digest: Sha256::new(),
            offset: 0,
        })
    }

    /// Append one record already encoded by `encode_record`.
    fn write_record(&mut self, record: &EncodedRecord) -> Result<(usize, usize)> {
        let offset = self.offset;
        let writer = self
            .writer
            .as_mut()
            .context("JSONL shard already finished")?;
        writer.write_all(&record.frame)?;
        self.digest.update(&record.frame);
        self.offset += record.frame.len();
        Ok((offset, record.frame.len()))
    }

    fn finish(mut self, log_dir: &Path) -> Result<(String, PathBuf)> {
        let mut writer = self.writer.take().context("JSONL shard already finished")?;
        writer
            .flush()
            .with_context(|| format!("write {}", self.temp_path.display()))?;
        drop(writer);

        // `rows.jsonl.zst` -> `rows.<sha256>.jsonl.zst`: the hash goes before every extension.
        let (stem, extension) = self
            .base_file
            .split_once('.')
            .context("JSONL shard base has no extension")?;
        let hash = format!("{:x}", self.digest.clone().finalize());
        let file_name = format!("{stem}.{hash}.{extension}");
        let final_path = crate::io::payload_path(log_dir, &file_name);
        if final_path.exists() {
            let existing_len = fs::metadata(&final_path)?.len();
            ensure!(
                existing_len == self.offset as u64,
                "content-addressed shard {} has {} bytes, expected {}",
                final_path.display(),
                existing_len,
                self.offset
            );
            fs::remove_file(&self.temp_path)
                .with_context(|| format!("remove {}", self.temp_path.display()))?;
        } else {
            fs::rename(&self.temp_path, &final_path).with_context(|| {
                format!(
                    "publish {} as {}",
                    self.temp_path.display(),
                    final_path.display()
                )
            })?;
        }
        Ok((file_name, final_path))
    }
}

/// The `encoding` a `.jsonl.zst` shard's detail section declares. The UI
/// service reads it back (`ui_service::alignment`); Python's
/// `analyzer/python/common/layout.py` spells the same wire string.
pub(crate) const ZSTD_FRAMES: &str = "zstd-frames";

/// One record of a `.jsonl.zst` shard: the JSON line and its newline as an
/// independent zstd frame. A reader decodes exactly one record from its byte
/// range, and the concatenated frames still decompress (`zstd -d`) to the plain
/// JSONL the shard replaces. Records are encoded where they are built, inside
/// the parallel map, so the serial writer only appends and hashes ~8% of the
/// bytes: a 4169-iteration TP4 capture's two shards were 19 GB as plain JSONL.
struct EncodedRecord {
    frame: Vec<u8>,
    /// The record plus its newline, decoded.
    decoded_len: usize,
}

fn encode_record(mut line: Vec<u8>) -> Result<EncodedRecord> {
    line.push(b'\n');
    Ok(EncodedRecord {
        frame: zstd::bulk::compress(&line, 3).context("zstd-encode a shard record")?,
        decoded_len: line.len(),
    })
}

impl Drop for JsonlShardWriter {
    fn drop(&mut self) {
        if self.temp_path.exists() {
            let _ = fs::remove_file(&self.temp_path);
        }
    }
}

const PREDICT_TABLE: &str = "alignment_predict_cost";
const PREDICT_COLUMNS: &[&str] = &["iter_id", "total_time_ms", "slot_time_ms", "section"];

#[derive(Deserialize)]
struct ParsedTrace {
    kernel_names: BTreeMap<String, String>,
    iteration_details: Vec<MeasuredIteration>,
    /// Schema 6: the kernel rows live in a parquet sibling instead of inline
    /// under each range (see `kernel_rows`). Consumed while loading.
    #[serde(default)]
    kernel_rows: Option<kernel_rows::KernelRowsRef>,
}

#[derive(Deserialize)]
struct FoldedSequenceDoc {
    schema_version: u32,
    encoding: String,
    #[serde(default)]
    device_ids: Option<Vec<i64>>,
    #[serde(default)]
    representative_device_id: Option<i64>,
    phases: BTreeMap<String, FoldedPhase>,
}

#[derive(Deserialize)]
struct FoldedPhase {
    unique_sequences: Vec<FoldedSequence>,
}

#[derive(Deserialize)]
struct FoldedSequence {
    sequence_id: String,
    /// Schema 2/3: the sequence applies to every measured device. Schema 4
    /// replaces this with `occurrences`, which carries the device axis.
    #[serde(default)]
    iterations: Option<Vec<u64>>,
    #[serde(default)]
    occurrences: Option<Vec<FoldedOccurrence>>,
    expanded_kernel_count: usize,
    /// Schema <=4: the sequence is one implicit track, stated as a bare program.
    #[serde(default)]
    program: Option<Vec<ProgramNode>>,
    /// Schema 5: the sequence's concurrent tracks, one per CUDA stream, in the
    /// canonical order the parser serialized them. Expansion concatenates them,
    /// so `expanded_ordinal` still addresses the flat measured order.
    #[serde(default)]
    tracks: Option<Vec<FoldedTrack>>,
}

#[derive(Deserialize)]
struct FoldedTrack {
    track_index: usize,
    stream_role: String,
    kernel_count: usize,
    program: Vec<ProgramNode>,
}

#[derive(Deserialize)]
struct FoldedOccurrence {
    device_id: i64,
    iterations: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ProgramNode {
    Kernels { kernels: Vec<LabeledKernel> },
    Repeat { repeat: RepeatNode },
}

#[derive(Deserialize)]
struct RepeatNode {
    count: usize,
    body: RepeatBody,
}

#[derive(Deserialize)]
struct RepeatBody {
    kernels: Vec<LabeledKernel>,
}

#[derive(Clone, Deserialize)]
struct LabeledKernel {
    name: String,
    suggested_category: String,
    label: EmbeddedLabel,
}

#[derive(Clone, Deserialize)]
struct EmbeddedLabel {
    status: String,
    operation: Option<String>,
    simulated_slots: Option<Vec<String>>,
    #[serde(rename = "type")]
    kernel_type: Option<String>,
    role: Option<String>,
    /// Per-kernel cross-rank reduction class from the mapping table:
    /// "synchronizing" (a collective barrier) or "independent" (default when
    /// absent, e.g. schema-v2 single-rank captures). The analyzer never derives
    /// this from a category or name; it only consumes what the labeler emits.
    #[serde(default)]
    cross_rank: Option<String>,
    /// Reviewed collective identity without a simulated owner.
    #[serde(default)]
    collective: Option<String>,
}

#[derive(Deserialize)]
struct MeasuredIteration {
    iteration: u64,
    iteration_type: String,
    /// CUDA module/library loads the parser saw inside this iteration
    /// (parsed.json v5+; absent in v4, where it reads as zero).
    #[serde(default)]
    jit_module_loads: u32,
    /// GPU idle, in nanoseconds, inside the gaps those loads landed in. The
    /// load call itself is microseconds and the Python compilation before it is
    /// invisible to CUPTI, so this hole in the device timeline IS the compile's
    /// measured cost. Absent in v4, where it reads as zero.
    #[serde(default)]
    jit_stall_ns: u64,
    /// DP ranks that ran this forward as a dummy (no NVTX window of their own,
    /// but they still join the step's EP collectives). Absent before DP-aware
    /// parses, where it reads as empty.
    #[serde(default)]
    dummy_dp_ranks: Vec<i64>,
    /// Capture devices with no window in this step. Absent before DP-aware
    /// parses, where it reads as empty.
    #[serde(default)]
    devices_absent: Vec<i64>,
    ranges: Vec<MeasuredRange>,
}

#[derive(Deserialize)]
struct MeasuredRange {
    device_id: Option<i64>,
    phase: String,
    /// The NVTX phase marker's own bounds — a HOST fact, and the only one the
    /// device side reads. Under CUDA graphs the range routinely closes before
    /// its own kernels finish, so it bounds nothing on the device; it is here to
    /// widen an iteration's host window, never to measure GPU time.
    start_ns: u64,
    end_ns: u64,
    /// Inline through schema 5; schema 6 omits it and `kernel_rows` fills it.
    #[serde(default)]
    kernels: Vec<MeasuredKernel>,
}

#[derive(Deserialize)]
struct MeasuredKernel {
    name_id: u64,
    category: String,
    start_ns: u64,
    end_ns: u64,
    #[serde(default)]
    correlation_id: Option<u64>,
    /// Which concurrent track this kernel was serialized under. Absent in
    /// pre-schema-5 captures, where a range is one implicit track.
    #[serde(default)]
    track_index: usize,
    /// The CUDA stream the kernel ran on. Absent in older captures, where the
    /// track (derived one-to-one from the stream within a range) stands in.
    #[serde(default)]
    stream_id: Option<u64>,
}

#[derive(Deserialize)]
struct CaseMapDoc {
    schema_version: u32,
    cases: Vec<CaseMap>,
}

#[derive(Deserialize)]
struct CaseMap {
    case_index: u64,
    measured_iteration: u64,
    stage: String,
}

#[derive(Clone)]
struct OperationRule {
    operation: String,
    kernel_type: String,
    role: String,
    simulated_slots: Vec<String>,
    measured_rows: usize,
}

struct CompiledInventory {
    phases: BTreeMap<String, PhaseInventory>,
    operations: BTreeMap<String, OperationRule>,
    /// One simulated slot may be declared by several operations — a fused
    /// boundary owns it together with its norm, while an unfused boundary's
    /// split collective op owns it alone. The claiming operation is resolved
    /// per iteration from the operations actually present that iteration.
    simulated_slots: BTreeMap<String, BTreeSet<String>>,
    device_ids: Option<BTreeSet<i64>>,
    representative_device_id: Option<i64>,
    /// Schema 4: sequences carry a device axis and ranks may diverge.
    is_union_catalog: bool,
}

struct PhaseInventory {
    sequences: Vec<ExpandedSequence>,
    /// `(device, iteration) -> sequence`. A `None` device is the schema-2/3
    /// shape: one labeling decision that every measured device shares. Schema 4
    /// (data-parallel captures) names the device, because ranks schedule their
    /// own batches and so can run different kernel sequences in the same step.
    sequence_by_position: BTreeMap<(Option<i64>, u64), usize>,
}

struct ExpandedSequence {
    sequence_id: String,
    rows: Vec<ExpandedRow>,
    /// Where each concurrent track sits in `rows`. Rows stay one flat list
    /// because that is the order the measured range was serialized in; the
    /// spans are what lets validation and reduction treat the tracks as the
    /// separate execution streams they are.
    track_spans: Vec<TrackSpan>,
}

struct TrackSpan {
    stream_role: String,
    /// Half-open `[start, end)` into `ExpandedSequence::rows`.
    start: usize,
    end: usize,
}

/// One sequence's tracks, with a pre-schema-5 sequence read as a single
/// implicit primary track so both shapes compile to the same thing.
struct InventoryTrack<'a> {
    stream_role: String,
    kernel_count: usize,
    program: &'a [ProgramNode],
}

fn sequence_tracks(sequence: &FoldedSequence) -> Result<Vec<InventoryTrack<'_>>> {
    match (&sequence.tracks, &sequence.program) {
        (Some(tracks), None) => {
            ensure!(
                !tracks.is_empty(),
                "sequence {:?} has an empty track list",
                sequence.sequence_id
            );
            for (index, track) in tracks.iter().enumerate() {
                ensure!(
                    track.track_index == index,
                    "sequence {:?} track_index {} is out of order at position {index}",
                    sequence.sequence_id,
                    track.track_index
                );
                ensure!(
                    matches!(track.stream_role.as_str(), "primary" | "concurrent"),
                    "sequence {:?} track {index} has stream_role {:?}",
                    sequence.sequence_id,
                    track.stream_role
                );
            }
            Ok(tracks
                .iter()
                .map(|track| InventoryTrack {
                    stream_role: track.stream_role.clone(),
                    kernel_count: track.kernel_count,
                    program: &track.program,
                })
                .collect())
        }
        (None, Some(program)) => Ok(vec![InventoryTrack {
            stream_role: "primary".into(),
            kernel_count: sequence.expanded_kernel_count,
            program,
        }]),
        (Some(_), Some(_)) => anyhow::bail!(
            "sequence {:?} carries both tracks and a bare program",
            sequence.sequence_id
        ),
        (None, None) => anyhow::bail!(
            "sequence {:?} carries neither tracks nor a program",
            sequence.sequence_id
        ),
    }
}

#[derive(Clone)]
struct ExpandedRow {
    row_id: String,
    name: String,
    suggested_category: String,
    operation: Option<String>,
    collective: Option<String>,
    synchronizing: bool,
}

#[derive(Default)]
struct KernelAggregate {
    phase: String,
    row_id: String,
    name: String,
    category: String,
    operation: Option<String>,
    calls: usize,
    intervals: Vec<(u64, u64)>,
    iterations: BTreeSet<u64>,
    device_ids: BTreeSet<i64>,
}

/// One rank's launch of one kernel position, kept unreduced.
///
/// The cross-rank reduction is a judgment (`occurrence_ns`), so the raw per-rank
/// interval has to survive up to the point that judgment is made — and the
/// timeline subject needs every rank's real interval, not the reduction.
#[derive(Clone, Copy)]
struct KernelLaunch {
    device_id: i64,
    start_ns: u64,
    end_ns: u64,
    correlation_id: Option<u64>,
    /// The concurrent track this launch ran on. Two launches on different
    /// tracks of one device overlap in wall time, so their durations cannot be
    /// added into a critical path without double-counting the overlap.
    track_index: usize,
    stream_id: Option<u64>,
}

/// One physical inventory row represented by a semantic occurrence.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PhysicalKernelIdentity {
    sequence_id: String,
    row_id: String,
    name: String,
    name_id: u64,
    category: String,
}

#[derive(Clone, Default)]
struct IterationKernelAggregate {
    phase: String,
    sequence_id: String,
    row_id: String,
    name: String,
    name_id: u64,
    /// Exact tuned kernel names represented by this logical occurrence.
    ///
    /// Uneven rank-local shapes may select different physical specializations
    /// for one semantic operation. `inventory_kernels` retains each source row;
    /// this set keeps that provenance visible after the logical cross-rank join.
    physical_kernel_names: BTreeSet<String>,
    /// Exact folded row IDs represented by this logical occurrence.
    source_row_ids: BTreeSet<String>,
    category: String,
    operation: Option<String>,
    collective: Option<String>,
    operation_ordinal: Option<usize>,
    synchronizing: bool,
    launches: Vec<KernelLaunch>,
    first_start_ns: Option<u64>,
    device_ids: BTreeSet<i64>,
    physical_kernels: BTreeMap<PhysicalKernelIdentity, BTreeSet<i64>>,
}

/// One `physical_kernels` entry of a breakdown or timeline row.
///
/// The per-kernel rows of both shards are typed rather than `json!` objects:
/// a 4169-iteration TP4 capture writes ~20M of them, and building each as a
/// `Value` tree spent more CPU in malloc and map inserts than the analysis
/// itself. Fields are declared in the old key order, so the bytes are unchanged.
#[derive(Serialize)]
struct PhysicalKernelRow<'a> {
    sequence_id: &'a str,
    row_id: &'a str,
    name: &'a str,
    name_id: u64,
    category: &'a str,
    device_ids: &'a BTreeSet<i64>,
}

fn physical_kernel_rows(item: &IterationKernelAggregate) -> Vec<PhysicalKernelRow<'_>> {
    item.physical_kernels
        .iter()
        .map(|(identity, device_ids)| PhysicalKernelRow {
            sequence_id: &identity.sequence_id,
            row_id: &identity.row_id,
            name: &identity.name,
            name_id: identity.name_id,
            category: &identity.category,
            device_ids,
        })
        .collect()
}

/// One `(device, phase)` group's GPU occupancy, per measured iteration.
struct PhaseSummary {
    device_id: i64,
    phase: String,
    busy_union_ms: f64,
    kernel_sum_ms: f64,
    kernel_count: usize,
    /// First kernel start and last kernel end on this rank in this phase — the
    /// correlated kernel span. Idle is measured against THIS, never against the
    /// NVTX range: under CUDA graphs the range can close before its own kernels
    /// finish, and the resulting negative idle clamps to zero and hides the stall.
    span_ns: (u64, u64),
}

/// Everything one measured iteration says about the GPU, before any comparison
/// against a simulation. Shared by the `alignment-iteration` report and the
/// `alignment-timeline` payload so the two can never disagree about what was
/// measured — only about what they do with it.
struct IterationMeasurement {
    /// Logical occurrences ordered by first launch start. Mapped rows with the
    /// same semantic-operation ordinal are joined across folded rank sequences.
    kernels: Vec<(String, IterationKernelAggregate)>,
    /// Exact folded-sequence rows retained for mapping and inventory audits.
    inventory_kernels: Vec<(String, IterationKernelAggregate)>,
    phase_summaries: Vec<PhaseSummary>,
    device_ids: BTreeSet<i64>,
    /// Audit-only union across every rank and phase.
    busy_union_ms: f64,
    /// `device -> track -> busy intervals`. The concurrency evidence: how much
    /// of one track ran while another was busy is the difference between the
    /// per-track unions and the union across them.
    track_intervals: BTreeMap<i64, BTreeMap<usize, Vec<(u64, u64)>>>,
    /// `node -> ns` subtracted from that node's timestamps to put it on the
    /// head's clock ([`clock`]). Empty on one clock; a node that neither this
    /// iteration nor the run could align is absent.
    clock_offsets_ns: BTreeMap<i64, i64>,
    /// `node -> which estimate` for every peer node of a multi-node capture.
    clock_offset_sources: BTreeMap<i64, clock::OffsetSource>,
    /// The iteration's own clock evidence, before any run-wide fallback.
    clock_estimate: clock::IterationEstimate,
}

/// Calibrate the run-wide clock fallback ([`clock::ClockDomains::with_run_offsets`])
/// from every measured iteration's own estimate. A one-clock capture returns
/// `clocks` unchanged without measuring anything. Iterations that fail to
/// measure here are skipped; the main pass reports their errors.
fn calibrate_clocks(
    clocks: clock::ClockDomains,
    iterations: &[MeasuredIteration],
    inventory: &CompiledInventory,
    kernel_names: &BTreeMap<u64, &str>,
) -> clock::ClockDomains {
    if !clocks.is_multi_node() {
        return clocks;
    }
    let estimates: Vec<clock::IterationEstimate> = iterations
        .par_iter()
        .filter_map(|iteration| {
            measure_iteration(iteration, inventory, kernel_names, &clocks)
                .ok()
                .map(|measurement| measurement.clock_estimate)
        })
        .collect();
    clocks.with_run_offsets(&estimates)
}

#[derive(Default)]
struct OperationAggregate {
    measured_ms: Vec<f64>,
    simulated_ms: Vec<f64>,
    delta_ms: Vec<f64>,
    relative_pct: Vec<f64>,
    abs_relative_pct: Vec<f64>,
    missing_measured: usize,
    missing_simulated: usize,
    comparison: ComparisonAggregate,
    comparison_by_stage: BTreeMap<String, ComparisonAggregate>,
}

/// Additive error totals. Unlike a mean of per-iteration percentages, these
/// preserve the amount of time each iteration or operation contributes.
#[derive(Clone, Debug, Default, PartialEq)]
struct ComparisonAggregate {
    n: usize,
    measured_ms: f64,
    simulated_ms: f64,
    signed_error_ms: f64,
    absolute_error_ms: f64,
}

impl ComparisonAggregate {
    fn record(&mut self, measured_ms: f64, simulated_ms: f64) {
        let delta_ms = simulated_ms - measured_ms;
        self.n += 1;
        self.measured_ms += measured_ms;
        self.simulated_ms += simulated_ms;
        self.signed_error_ms += delta_ms;
        self.absolute_error_ms += delta_ms.abs();
    }

    fn to_json(&self) -> Value {
        json!({
            "n": self.n,
            "measured_ms": self.measured_ms,
            "simulated_ms": self.simulated_ms,
            "signed_error_ms": self.signed_error_ms,
            "signed_error_pct": ratio_pct(self.signed_error_ms, self.measured_ms),
            "absolute_error_ms": self.absolute_error_ms,
            "absolute_error_pct": ratio_pct(self.absolute_error_ms, self.measured_ms),
        })
    }
}

struct SimCase {
    total_ms: f64,
    slot_ms: Vec<f64>,
}

pub async fn run(ctx: &SessionContext, log_dir: &Path) -> Result<(Value, Value)> {
    let input = alignment_input::read_kernel_align(log_dir)?;
    let measured = parsed_trace(&input.parsed_nsys)?;
    let case_map: CaseMapDoc = read_json(&input.timing_predict_case_map)?;
    ensure!(
        case_map.schema_version == 1,
        "case-map schema_version must be 1"
    );
    let inventory = load_inventory(&input.labeled_kernel_sequences)?;
    let clocks = clock::ClockDomains::from_profile_dir(&input.profile_log_dir)?;

    let manifests = read_cost_manifests(&input.predict_log_dir)?;
    let (pool_tag, worker_id, manifest) = single_iter_manifest(&manifests)?;
    let scales = leaf_scales(manifest)?;
    let slot_contexts = slot_contexts(manifest)?;
    let sim_cases =
        load_sim_cases(ctx, &input.predict_log_dir, pool_tag, worker_id, manifest).await?;

    let measured_by_id: BTreeMap<u64, &MeasuredIteration> = measured
        .iteration_details
        .iter()
        .map(|item| (item.iteration, item))
        .collect();
    let measured_gpu_cycles_ms = measured_gpu_cycles_ms(&measured.iteration_details)?;
    let kernel_names = kernel_name_index(&measured)?;
    inventory.validate_slots(manifest)?;
    let clocks = calibrate_clocks(clocks, &measured.iteration_details, &inventory, &kernel_names);

    let mut iteration_rows = Vec::new();
    // Per-iteration kernel breakdowns are the bulk of this subject — 550 MB of
    // the old single-document payload, for a view that opens one iteration at a
    // time. They are streamed to the shard file as they are built, so neither
    // this process nor a reader ever holds all of them: a full GLM-5.2 capture
    // is 10 k iterations of ~8 k positions, which as one buffer is over a
    // gigabyte of resident JSON for rows nothing reads twice.
    let mut breakdown_writer = JsonlShardWriter::create(log_dir, BREAKDOWN_DETAIL_FILE)?;
    let mut breakdown_ranges = serde_json::Map::new();
    let mut breakdown_decoded_lengths = serde_json::Map::new();
    let mut total_delta = Vec::new();
    let mut total_relative = Vec::new();
    let mut total_abs_relative = Vec::new();
    let mut comparison = ComparisonAggregate::default();
    let mut comparison_by_stage: BTreeMap<String, ComparisonAggregate> = BTreeMap::new();
    let mut cumulative_measured = 0.0;
    let mut cumulative_simulated = 0.0;
    // The GPU-cycle columns depend on the pooled duty-cycle multiplier
    // (Σ measured GPU cycle / Σ measured critical path), known after
    // the loop has seen every iteration. Collect the per-iteration inputs here
    // and fill those columns in a second pass below.
    let mut gpu_cycle_inputs: Vec<(Option<f64>, f64)> = Vec::new();
    let mut duty_cycle_samples: Vec<DutyCycleSample> = Vec::new();
    let mut kernel_inventory: BTreeMap<String, KernelAggregate> = BTreeMap::new();
    let mut operation_stats: BTreeMap<String, OperationAggregate> = BTreeMap::new();
    let mut unmapped_measured: BTreeMap<
        (String, String),
        (String, usize, Vec<(u64, u64)>, BTreeSet<i64>),
    > = BTreeMap::new();
    let mut unmapped_simulated: BTreeMap<String, f64> = BTreeMap::new();
    let mut measured_workload_ms = 0.0;
    let mut measured_mapped_ms = 0.0;
    let mut measured_mapped_critical_ms = 0.0;
    let mut simulated_workload_ms = 0.0;
    let mut simulated_mapped_ms = 0.0;

    // `measure_iteration` is the analyzer's hot path -- 629 s of a 10,707-iteration
    // capture, on a host with 224 idle cores -- and it is a pure function of one
    // case. It runs in parallel here; everything after it stays serial and in
    // case-map order, because the accumulators below (`kernel_inventory`,
    // `unmapped_measured`, the running f64 sums) are order-dependent and the
    // pooled duty-cycle multiplier is compared against `alignment-timeline`'s.
    //
    // Chunked rather than one `par_iter` over every case: an `IterationMeasurement`
    // holds every launch of its iteration, and this subject already peaks near
    // 68 GB. A chunk bounds the extra live set to `MEASURE_CHUNK` of them.
    // Steps whose measured side is missing a participating rank's kernels are
    // left out of every Check 1 statistic: see `incomplete_device_coverage`.
    let mut coverage_excluded_iterations = Vec::new();
    let included_cases: Vec<&CaseMap> = case_map
        .cases
        .iter()
        .filter(|joined| {
            let Some(measured_iter) = measured_by_id.get(&joined.measured_iteration) else {
                return true; // reported as an error by the main pass
            };
            match incomplete_device_coverage(measured_iter, inventory.device_ids.as_ref()) {
                Some(entry) => {
                    coverage_excluded_iterations.push(entry);
                    false
                }
                None => true,
            }
        })
        .collect();
    for chunk in included_cases.chunks(MEASURE_CHUNK) {
        let chunk_outputs = chunk
            .par_iter()
            .map(
                |joined| -> Result<(IterationMeasurement, BreakdownOutput)> {
                    let measured_iter = measured_by_id
                        .get(&joined.measured_iteration)
                        .with_context(|| {
                            format!(
                                "case {} points to missing measured iteration {}",
                                joined.case_index, joined.measured_iteration
                            )
                        })?;
                    let sim = sim_cases.get(&joined.case_index).with_context(|| {
                        format!(
                            "missing timing-predict cost row for case {}",
                            joined.case_index
                        )
                    })?;
                    let measurement = measure_iteration(measured_iter, &inventory, &kernel_names, &clocks)?;
                    let output = build_breakdown(
                        joined,
                        measured_iter,
                        sim,
                        &measurement,
                        &inventory,
                        manifest,
                        &scales,
                        &slot_contexts,
                        measured_gpu_cycles_ms
                            .get(&measured_iter.iteration)
                            .copied(),
                    )?;
                    Ok((measurement, output))
                },
            )
            // Indexed collect preserves case order. Resolve the Results only
            // after the parallel map so invalid input still reports the first
            // case error, as the former serial loop did.
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<Vec<_>>>()?;

        for (joined, (measurement, output)) in chunk.iter().zip(chunk_outputs) {
            let measured_iter = measured_by_id[&joined.measured_iteration];
            // Fold this iteration's rows into the run-wide inventory and the
            // unmapped-kernel audit. Both are order-insensitive (their durations go
            // through `interval_union_ns`, which sorts), so folding per row here is
            // equivalent to folding per launch during the scan.
            for (aggregate_key, item) in &measurement.inventory_kernels {
                if item.operation.is_none() {
                    let entry = unmapped_measured
                        .entry((item.phase.clone(), item.row_id.clone()))
                        .or_insert_with(|| (item.name.clone(), 0, Vec::new(), BTreeSet::new()));
                    entry.1 += item.launches.len();
                    entry
                        .2
                        .extend(item.launches.iter().map(|l| (l.start_ns, l.end_ns)));
                    entry.3.extend(item.device_ids.iter().copied());
                }
                let aggregate = kernel_inventory.entry(aggregate_key.clone()).or_default();
                aggregate.phase = item.phase.clone();
                aggregate.row_id = item.row_id.clone();
                aggregate.name = item.name.clone();
                aggregate.category = item.category.clone();
                aggregate.calls += item.launches.len();
                aggregate
                    .intervals
                    .extend(item.launches.iter().map(|l| (l.start_ns, l.end_ns)));
                aggregate.iterations.insert(measured_iter.iteration);
                aggregate.device_ids.extend(item.device_ids.iter().copied());
                aggregate.operation = item.operation.clone();
            }

            duty_cycle_samples.push(output.duty_cycle_sample);
            gpu_cycle_inputs.push((output.measured_gpu_cycle_ms, output.simulated_total_ms));
            // Folded in slot order, exactly as the single serial loop did: a
            // per-iteration pre-sum would reassociate these and move the
            // reported mapping coverage in the last bits.
            for (folded_ms, mapped) in &output.slot_folded_ms {
                simulated_workload_ms += folded_ms;
                if *mapped {
                    simulated_mapped_ms += folded_ms;
                }
            }
            for (slot, folded_ms) in output.unmapped_simulated {
                *unmapped_simulated.entry(slot).or_default() += folded_ms;
            }
            for (operation, measured_ms, simulated_ms) in output.operation_stat_inputs {
                let aggregate = operation_stats.entry(operation).or_default();
                match (measured_ms, simulated_ms) {
                    (Some(m), Some(s)) => {
                        aggregate.measured_ms.push(m);
                        aggregate.simulated_ms.push(s);
                        aggregate.delta_ms.push(s - m);
                        aggregate.comparison.record(m, s);
                        aggregate
                            .comparison_by_stage
                            .entry(joined.stage.clone())
                            .or_default()
                            .record(m, s);
                        if let Some(rel) = ratio_pct(s - m, m) {
                            aggregate.relative_pct.push(rel);
                            aggregate.abs_relative_pct.push(rel.abs());
                        }
                    }
                    (None, Some(_)) => aggregate.missing_measured += 1,
                    (Some(_), None) => aggregate.missing_simulated += 1,
                    (None, None) => unreachable!(),
                }
            }

            // Coverage compares the segment winners' raw durations. Headline rows
            // use the barrier critical path.
            measured_workload_ms += output.measured_kernel_sum_ms;
            measured_mapped_ms += output.measured_mapped_kernel_sum_ms;
            measured_mapped_critical_ms += output.measured_mapped_critical_ms;
            let measured_critical_path_ms = output.measured_critical_path_ms;
            let simulated_ms = output.simulated_total_ms;
            let delta_ms = simulated_ms - measured_critical_path_ms;
            let relative_pct = ratio_pct(delta_ms, measured_critical_path_ms);
            cumulative_measured += measured_critical_path_ms;
            cumulative_simulated += simulated_ms;
            let cumulative_delta_ms = cumulative_simulated - cumulative_measured;
            let cumulative_relative_pct = ratio_pct(cumulative_delta_ms, cumulative_measured);
            total_delta.push(delta_ms);
            comparison.record(measured_critical_path_ms, simulated_ms);
            comparison_by_stage
                .entry(joined.stage.clone())
                .or_default()
                .record(measured_critical_path_ms, simulated_ms);
            if let Some(value) = relative_pct {
                total_relative.push(value);
                total_abs_relative.push(value.abs());
            }

            let mut row = json!({
                "case_index": joined.case_index,
                "iteration_id": measured_iter.iteration,
                "stage": joined.stage,
                "iteration_type": measured_iter.iteration_type,
                "measured_busy_union_ms": output.measured_busy_union_ms,
                "clock_offset_ns_by_node": measurement.clock_offsets_ns,
                "clock_offset_source_by_node": measurement.clock_offset_sources,
                "simulated_ms": simulated_ms,
                "delta_ms": delta_ms,
                "relative_diff_pct": relative_pct,
                "cumulative_delta_ms": cumulative_delta_ms,
                "cumulative_relative_diff_pct": cumulative_relative_pct,
            });
            row.as_object_mut()
                .expect("iteration row is an object")
                .extend(output.measured_path_fields);
            iteration_rows.push(row);
            let (offset, length) = breakdown_writer.write_record(&output.record)?;
            let iteration_id = measured_iter.iteration.to_string();
            breakdown_decoded_lengths
                .insert(iteration_id.clone(), json!(output.record.decoded_len));
            breakdown_ranges.insert(iteration_id, json!([offset, length]));
        }
    }

    // Physical duty-cycle correction, derived from the measured side only:
    // Σ measured GPU cycle / Σ measured critical path over iterations
    // with a cycle. The denominator matches the kernel path that timing-predict
    // models, so concurrent work is not counted a second time.
    //
    // Screened first: see `screen_duty_cycle_outliers`.
    let (multiplier_excluded_iterations, sum_measured_gpu_cycle, sum_measured_ms) =
        screen_duty_cycle_outliers(&duty_cycle_samples);
    let raw_gpu_time_multiplier =
        pooled_gpu_time_multiplier(sum_measured_gpu_cycle, sum_measured_ms);
    let (recommended_gpu_time_multiplier, duty_cycle_unavailable_reason) =
        duty_cycle_recommendation(raw_gpu_time_multiplier);
    let mut cumulative_measured_gpu_cycle = 0.0;
    let mut cumulative_simulated_gpu_cycle = 0.0;
    for (row, &(measured_gpu_cycle_ms, sim_total_ms)) in
        iteration_rows.iter_mut().zip(&gpu_cycle_inputs)
    {
        let simulated_gpu_cycle_ms = measured_gpu_cycle_ms.and_then(|_| {
            recommended_gpu_time_multiplier.map(|multiplier| sim_total_ms * multiplier)
        });
        let (
            gpu_cycle_delta_ms,
            gpu_cycle_relative_diff_pct,
            gpu_cycle_cumulative_delta_ms,
            gpu_cycle_cumulative_relative_diff_pct,
        ) = match (measured_gpu_cycle_ms, simulated_gpu_cycle_ms) {
            (Some(measured_cycle), Some(simulated_cycle)) => {
                cumulative_measured_gpu_cycle += measured_cycle;
                cumulative_simulated_gpu_cycle += simulated_cycle;
                let delta = simulated_cycle - measured_cycle;
                let cumulative_delta =
                    cumulative_simulated_gpu_cycle - cumulative_measured_gpu_cycle;
                (
                    Some(delta),
                    ratio_pct(delta, measured_cycle),
                    Some(cumulative_delta),
                    ratio_pct(cumulative_delta, cumulative_measured_gpu_cycle),
                )
            }
            _ => (None, None, None, None),
        };
        if let Value::Object(map) = row {
            map.insert("measured_gpu_cycle_ms".into(), json!(measured_gpu_cycle_ms));
            map.insert(
                "simulated_gpu_cycle_ms".into(),
                json!(simulated_gpu_cycle_ms),
            );
            map.insert("gpu_cycle_delta_ms".into(), json!(gpu_cycle_delta_ms));
            map.insert(
                "gpu_cycle_relative_diff_pct".into(),
                json!(gpu_cycle_relative_diff_pct),
            );
            map.insert(
                "gpu_cycle_cumulative_delta_ms".into(),
                json!(gpu_cycle_cumulative_delta_ms),
            );
            map.insert(
                "gpu_cycle_cumulative_relative_diff_pct".into(),
                json!(gpu_cycle_cumulative_relative_diff_pct),
            );
        }
    }

    let mut operation_stats: Vec<_> = operation_stats.into_iter().collect();
    operation_stats.sort_by(|(left_name, left), (right_name, right)| {
        right
            .comparison
            .absolute_error_ms
            .total_cmp(&left.comparison.absolute_error_ms)
            .then_with(|| left_name.cmp(right_name))
    });
    let operation_report: Vec<_> = operation_stats
        .into_iter()
        .enumerate()
        .map(|(index, (operation, samples))| {
            let comparison_by_stage: BTreeMap<_, _> = samples
                .comparison_by_stage
                .iter()
                .map(|(stage, aggregate)| (stage, aggregate.to_json()))
                .collect();
            json!({
                "operation": operation,
                "impact_rank": index + 1,
                "n_paired": samples.delta_ms.len(),
                "missing_measured": samples.missing_measured,
                "missing_simulated": samples.missing_simulated,
                "comparison": samples.comparison.to_json(),
                "comparison_by_stage": comparison_by_stage,
                "measured_ms": signed_stats(&samples.measured_ms),
                "simulated_ms": signed_stats(&samples.simulated_ms),
                "delta_ms": signed_stats(&samples.delta_ms),
                "relative_diff_pct": signed_stats(&samples.relative_pct),
                "abs_relative_error_pct": stats(&clean_nonnegative_sorted(&samples.abs_relative_pct)),
            })
        })
        .collect();
    let comparison_by_stage: BTreeMap<_, _> = comparison_by_stage
        .iter()
        .map(|(stage, aggregate)| (stage, aggregate.to_json()))
        .collect();
    let mut kernel_inventory_bytes = Vec::new();
    let mut sequence_total_ms: BTreeMap<(String, String), f64> = BTreeMap::new();
    let kernel_inventory_rows = kernel_inventory.len();
    for (_, item) in kernel_inventory {
        let device_count = item.device_ids.len().max(1);
        let replica_calls = item.calls as f64 / device_count as f64;
        let total_union_ns = interval_union_ns(&item.intervals) as f64;
        let total_ms = total_union_ns / 1e6;
        if let Some((sequence_id, _ordinal)) = item.row_id.rsplit_once(':') {
            *sequence_total_ms
                .entry((item.phase.clone(), sequence_id.to_owned()))
                .or_default() += total_ms;
        }
        serde_json::to_writer(
            &mut kernel_inventory_bytes,
            &json!({
                "phase": item.phase,
                "row_id": item.row_id,
                "name": item.name,
                "category": item.category,
                "operation": item.operation,
                "calls": item.calls,
                "rank_launches": item.calls,
                "replica_calls": replica_calls,
                "iterations": item.iterations.len(),
                "calls_per_iteration": item.calls as f64 / item.iterations.len().max(1) as f64,
                "replica_calls_per_iteration": replica_calls
                    / item.iterations.len().max(1) as f64,
                "total_ms": total_ms,
                "mean_call_us": total_union_ns / replica_calls.max(1.0) / 1e3,
                "device_ids": item.device_ids,
            }),
        )?;
        kernel_inventory_bytes.push(b'\n');
    }
    let kernel_inventory_path = crate::io::report_path(log_dir, KERNEL_INVENTORY_FILE);
    if let Some(parent) = kernel_inventory_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&kernel_inventory_path, kernel_inventory_bytes)
        .with_context(|| format!("write {}", kernel_inventory_path.display()))?;
    println!("wrote {}", kernel_inventory_path.display());
    let mapping_operations: Vec<_> = inventory
        .operations
        .values()
        .map(|operation| {
            json!({
                "operation": operation.operation,
                "type": operation.kernel_type,
                "role": operation.role,
                "simulated_slots": operation.simulated_slots,
                "measured_rows": operation.measured_rows,
            })
        })
        .collect();

    let definitions = definitions();
    let unmapped_measured_kernel_count = unmapped_measured.len();
    let report = json!({
        "schema_version": ALIGNMENT_ITERATION_SCHEMA_VERSION,
        "meta": {
            "analysis_log_dir": log_dir.display().to_string(),
            "profile_log_dir": input.profile_log_dir.display().to_string(),
            "predict_log_dir": input.predict_log_dir.display().to_string(),
            "measured_phases": inventory.phases.keys().collect::<Vec<_>>(),
            "measured_device_ids": inventory.device_ids,
            "representative_device_id": inventory.representative_device_id,
            "iterations": iteration_rows.len(),
            "raw_gpu_time_multiplier": raw_gpu_time_multiplier,
            "recommended_gpu_time_multiplier": recommended_gpu_time_multiplier,
            "duty_cycle_available": recommended_gpu_time_multiplier.is_some(),
            "duty_cycle_unavailable_reason": duty_cycle_unavailable_reason,
            "multiplier_excluded_iterations": multiplier_excluded_iterations,
            "excluded_iterations": coverage_excluded_iterations,
            "pdl_wait_under_collective_ms": iteration_rows
                .iter()
                .filter_map(|row| row.get("pdl_wait_under_collective_ms").and_then(Value::as_f64))
                .sum::<f64>(),
        },
        "available": true,
        "total_iteration": {
            "delta_ms": signed_stats(&total_delta),
            "relative_diff_pct": signed_stats(&total_relative),
            "abs_relative_error_pct": stats(&clean_nonnegative_sorted(&total_abs_relative)),
        },
        "comparison": {
            "all": comparison.to_json(),
            "by_stage": comparison_by_stage,
        },
        "mapping": {
            "configured": true,
            "operations": mapping_operations,
            "coverage": {
                "measured_duration_fraction": fraction(measured_mapped_ms, measured_workload_ms),
                "measured_critical_path_fraction": fraction(measured_mapped_critical_ms, cumulative_measured),
                "measured_mapped_critical_path_ms": measured_mapped_critical_ms,
                "measured_total_critical_path_ms": cumulative_measured,
                "simulated_workload_fraction": fraction(simulated_mapped_ms, simulated_workload_ms),
                "measured_mapped_ms": measured_mapped_ms,
                "measured_total_kernel_ms": measured_workload_ms,
                "simulated_mapped_ms": simulated_mapped_ms,
                "simulated_total_leaf_workload_ms": simulated_workload_ms,
            },
            "unmapped_measured_kernel_count": unmapped_measured_kernel_count,
            "unmapped_measured_kernels": [],
            "unmapped_simulated_slots": unmapped_simulated.into_iter().map(|(slot, total_ms)| json!({
                "slot": slot, "total_ms": total_ms
            })).collect::<Vec<_>>(),
        },
        "operations": operation_report,
        "kernel_detail": {
            "file": KERNEL_INVENTORY_FILE,
            "encoding": "one JSON object per line, ordered by phase and row_id",
            "rows": kernel_inventory_rows,
        },
        "kernels": [],
        "iterations": iteration_rows,
        "definitions": definitions,
    });
    // Flushed before the payload is returned, so an index can never name a shard
    // whose tail is still in a buffer.
    let (breakdown_file, breakdown_path) = breakdown_writer.finish(log_dir)?;
    println!("wrote {}", breakdown_path.display());

    let (sequences, sequence_detail, sequence_detail_bytes) =
        sequence_catalog(&input.labeled_kernel_sequences, &sequence_total_ms)?;
    let sequence_detail_path = crate::io::payload_path(log_dir, SEQUENCE_DETAIL_FILE);
    std::fs::write(&sequence_detail_path, sequence_detail_bytes)
        .with_context(|| format!("write {}", sequence_detail_path.display()))?;
    println!("wrote {}", sequence_detail_path.display());

    let payload = json!({
        "schema_version": ALIGNMENT_ITERATION_SCHEMA_VERSION,
        "meta": {
            "analysis_log_dir": log_dir.display().to_string(),
            "profile_log_dir": input.profile_log_dir.display().to_string(),
            "measured_phases": inventory.phases.keys().collect::<Vec<_>>(),
            "raw_gpu_time_multiplier": raw_gpu_time_multiplier,
            "recommended_gpu_time_multiplier": recommended_gpu_time_multiplier,
            "duty_cycle_available": recommended_gpu_time_multiplier.is_some(),
            "duty_cycle_unavailable_reason": duty_cycle_unavailable_reason,
            "multiplier_excluded_iterations": multiplier_excluded_iterations,
            "excluded_iterations": coverage_excluded_iterations,
        },
        "iterations": report["iterations"],
        "sequences": sequences,
        "sequence_detail": sequence_detail,
        "breakdown_detail": {
            "file": breakdown_file,
            "encoding": ZSTD_FRAMES,
            "byte_ranges": breakdown_ranges,
            "decoded_lengths": breakdown_decoded_lengths,
        },
        "definitions": definitions,
    });
    Ok((report, payload))
}

/// Split the labeler's folded inventory into a small browse catalog and a
/// seekable program shard. The mapping board ranks every sequence from the
/// catalog, but only needs the selected sequence's kernels.
fn sequence_catalog(
    path: &Path,
    sequence_total_ms: &BTreeMap<(String, String), f64>,
) -> Result<(Value, Value, Vec<u8>)> {
    let mut document: Value = read_json(path)?;
    let document_object = document
        .as_object_mut()
        .context("labeled sequence document must be an object")?;
    let phases = document_object
        .remove("phases")
        .and_then(|value| value.as_object().cloned())
        .context("labeled sequence document phases must be an object")?;
    let mut catalog_phases = serde_json::Map::new();
    let mut byte_ranges = serde_json::Map::new();
    let mut detail_bytes = Vec::new();

    for (phase, phase_value) in phases {
        let mut phase_object = phase_value
            .as_object()
            .cloned()
            .with_context(|| format!("sequence phase {phase:?} must be an object"))?;
        let sequences = phase_object
            .remove("unique_sequences")
            .and_then(|value| value.as_array().cloned())
            .with_context(|| format!("sequence phase {phase:?} must carry unique_sequences"))?;
        let mut summaries = Vec::with_capacity(sequences.len());
        let mut phase_ranges = serde_json::Map::new();
        for mut sequence in sequences {
            let sequence_object = sequence
                .as_object_mut()
                .with_context(|| format!("sequence in phase {phase:?} must be an object"))?;
            let sequence_id = sequence_object
                .get("sequence_id")
                .and_then(Value::as_str)
                .context("sequence_id must be a string")?
                .to_owned();
            let expanded_kernel_count = sequence_object
                .get("expanded_kernel_count")
                .and_then(Value::as_u64)
                .context("expanded_kernel_count must be an integer")?;
            let tracks = sequence_object.get("tracks").and_then(Value::as_array);
            let track_summaries = match tracks {
                Some(tracks) => tracks
                    .iter()
                    .map(|track| {
                        json!({
                            "track_index": track.get("track_index"),
                            "stream_role": track.get("stream_role"),
                            "kernel_count": track.get("kernel_count"),
                        })
                    })
                    .collect::<Vec<_>>(),
                None => vec![json!({
                    "track_index": 0,
                    "stream_role": "primary",
                    "kernel_count": expanded_kernel_count,
                })],
            };
            let mut summary = json!({
                "sequence_id": sequence_id,
                "expanded_kernel_count": expanded_kernel_count,
                "total_ms": sequence_total_ms
                    .get(&(phase.clone(), sequence_id.clone()))
                    .copied()
                    .unwrap_or(0.0),
                "tracks": track_summaries,
            });
            let summary_object = summary
                .as_object_mut()
                .expect("sequence summary is an object");
            for assignment in ["iterations", "occurrences"] {
                if let Some(value) = sequence_object.get(assignment) {
                    summary_object.insert(assignment.to_owned(), value.clone());
                }
            }
            summaries.push(summary);

            sequence_object.insert("phase".into(), Value::String(phase.clone()));
            let offset = detail_bytes.len() as u64;
            serde_json::to_writer(&mut detail_bytes, &sequence)?;
            let length = detail_bytes.len() as u64 - offset;
            detail_bytes.push(b'\n');
            phase_ranges.insert(sequence_id, json!([offset, length]));
        }
        phase_object.insert("unique_sequences".into(), Value::Array(summaries));
        catalog_phases.insert(phase.clone(), Value::Object(phase_object));
        byte_ranges.insert(phase, Value::Object(phase_ranges));
    }

    let catalog = json!({
        "encoding": document_object.get("encoding"),
        "folding_policy": document_object.get("folding_policy"),
        "device_ids": document_object.get("device_ids"),
        "representative_device_id": document_object.get("representative_device_id"),
        "phases": catalog_phases,
    });
    let detail = json!({
        "file": SEQUENCE_DETAIL_FILE,
        "encoding": "one JSON object per line, addressed by phase and sequence_id",
        "byte_ranges": byte_ranges,
    });
    Ok((catalog, detail, detail_bytes))
}

/// One iteration's finished detail line, plus the values the run-wide
/// accumulators and the series row still need from it.
///
/// A full capture's detail shard is ~27 GB of `serde_json::Value`, and building
/// those trees is the bulk of this subject's wall time -- not writing them, which
/// the shard's disk sustains at 1.5 GB/s. All of it is a pure function of one
/// case, so it runs on a rayon worker; only the order-dependent folds in `run`
/// stay serial.
struct BreakdownOutput {
    /// The breakdown line, encoded for the shard.
    record: EncodedRecord,
    duty_cycle_sample: DutyCycleSample,
    measured_gpu_cycle_ms: Option<f64>,
    simulated_total_ms: f64,
    /// `(folded ms, mapped)` per simulated slot, in manifest slot order, so the
    /// caller's run-wide sums keep the serial loop's addition order.
    slot_folded_ms: Vec<(f64, bool)>,
    /// `"{slot} ({kind})" -> folded ms` for slots no operation claimed.
    unmapped_simulated: Vec<(String, f64)>,
    /// `(operation, measured ms, simulated ms)` folded into `operation_stats`.
    operation_stat_inputs: Vec<(String, Option<f64>, Option<f64>)>,
    measured_kernel_sum_ms: f64,
    measured_mapped_kernel_sum_ms: f64,
    measured_mapped_critical_ms: f64,
    measured_critical_path_ms: f64,
    measured_busy_union_ms: f64,
    /// The barrier-path scalars every iteration row carries.
    measured_path_fields: serde_json::Map<String, Value>,
}

/// One line of the breakdown shard. Typed for the reason `PhysicalKernelRow`
/// gives; the field order is the old `json!` key order, and the barrier-path
/// scalars follow it exactly as the old `extend` appended them.
#[derive(Serialize)]
struct Breakdown<'a> {
    case_index: u64,
    iteration_id: u64,
    stage: &'a str,
    measured_kernels: Vec<MeasuredKernelRow<'a>>,
    simulated_kernels: &'a [Value],
    phase_summary: Vec<Value>,
    operation_summary: Vec<Value>,
    measured_track_busy: Vec<Value>,
    critical_busy_ms_by_device: BTreeMap<String, f64>,
    simulated_leaf_workload_ms: f64,
    simulated_critical_path_ms: f64,
    unmapped_measured_ms: f64,
    unmapped_simulated_ms: f64,
    #[serde(flatten)]
    path_fields: serde_json::Map<String, Value>,
}

#[derive(Serialize)]
struct MeasuredKernelRow<'a> {
    phase: &'a str,
    sequence_id: &'a str,
    row_id: &'a str,
    name: &'a str,
    physical_kernel_names: &'a BTreeSet<String>,
    source_row_ids: &'a BTreeSet<String>,
    category: &'a str,
    operation: Option<&'a str>,
    operation_ordinal: Option<usize>,
    physical_kernels: Vec<PhysicalKernelRow<'a>>,
    synchronizing: bool,
    collective: Option<&'a str>,
    calls: usize,
    rank_launches: usize,
    replica_calls: f64,
    duration_ms: f64,
    on_path_kernel_ms: f64,
    reduced_duration_ms: f64,
    overlap: OverlapSummary,
    track_indices: BTreeSet<usize>,
    first_start_ns: Option<u64>,
    device_ids: &'a BTreeSet<i64>,
}

#[allow(clippy::too_many_arguments)]
fn build_breakdown(
    joined: &CaseMap,
    measured_iter: &MeasuredIteration,
    sim: &SimCase,
    measurement: &IterationMeasurement,
    inventory: &CompiledInventory,
    manifest: &Manifest,
    scales: &[u64],
    slot_contexts: &[Option<String>],
    measured_gpu_cycle_ms: Option<f64>,
) -> Result<BreakdownOutput> {
    ensure!(
        sim.slot_ms.len() == manifest.slots.len(),
        "case {} slot_time_ms length {} != manifest slot count {}",
        joined.case_index,
        sim.slot_ms.len(),
        manifest.slots.len()
    );

    let measured_busy_union_ms = measurement.busy_union_ms;

    let mut sim_ops: BTreeMap<String, f64> = BTreeMap::new();
    let mut simulated_kernels = Vec::new();
    let mut iteration_unmapped_simulated_ms = 0.0;
    // Keep folded workload for mapping coverage, but attribute visible
    // simulated time through the CostTree's Sum/Max/Scale semantics. An
    // EP Max branch must contribute only its winning leaf to the UI path.
    let critical_path_ms_by_slot = critical_path_leaf_ms(manifest, &sim.slot_ms)?;
    let attributed_simulated_ms: f64 = critical_path_ms_by_slot.iter().sum();
    ensure!(
        (attributed_simulated_ms - sim.total_ms).abs() <= (sim.total_ms.abs() * 1e-3).max(1e-6),
        "case {}: attributed critical path {:.6} ms != row total {:.6} ms",
        joined.case_index,
        attributed_simulated_ms,
        sim.total_ms,
    );

    let phase_summaries: Vec<_> = measurement
        .phase_summaries
        .iter()
        .map(|summary| {
            json!({
                "device_id": summary.device_id,
                "phase": summary.phase,
                "busy_union_ms": summary.busy_union_ms,
                "kernel_sum_ms": summary.kernel_sum_ms,
                "kernel_count": summary.kernel_count,
            })
        })
        .collect();

    let path = barrier::barrier_path(measurement)
        .with_context(|| format!("measured iteration {}", measured_iter.iteration))?;
    let overlaps = barrier::launch_overlaps(measurement);
    let ms = |ns: u64| ns as f64 / 1e6;
    let mut measured_ops: BTreeMap<String, f64> = BTreeMap::new();
    let mut measured_kernel_rows = Vec::with_capacity(measurement.kernels.len());
    let mut iteration_unmapped_measured_ns = 0;
    let mut measured_mapped_critical_ns = 0;
    let mut measured_mapped_kernel_sum_ns = 0;
    for (kernel_index, (_, item)) in measurement.kernels.iter().enumerate() {
        let device_count = item.device_ids.len().max(1);
        let reduced_duration_ms = occurrence_ns(&item.launches, item.synchronizing) as f64 / 1e6;
        let critical_ns = path.kernel_critical_ns[kernel_index];
        let on_path_ns = path.kernel_on_path_ns[kernel_index];
        if let Some(operation) = &item.operation {
            *measured_ops.entry(operation.clone()).or_default() += ms(critical_ns);
            measured_mapped_critical_ns += critical_ns;
            measured_mapped_kernel_sum_ns += on_path_ns;
        } else {
            iteration_unmapped_measured_ns += critical_ns;
        }
        measured_kernel_rows.push(MeasuredKernelRow {
            phase: &item.phase,
            sequence_id: &item.sequence_id,
            row_id: &item.row_id,
            name: &item.name,
            physical_kernel_names: &item.physical_kernel_names,
            source_row_ids: &item.source_row_ids,
            category: &item.category,
            operation: item.operation.as_deref(),
            operation_ordinal: item.operation_ordinal,
            physical_kernels: physical_kernel_rows(item),
            synchronizing: item.synchronizing,
            collective: item.collective.as_deref(),
            calls: item.launches.len(),
            rank_launches: item.launches.len(),
            replica_calls: item.launches.len() as f64 / device_count as f64,
            duration_ms: ms(critical_ns),
            on_path_kernel_ms: ms(on_path_ns),
            reduced_duration_ms,
            overlap: overlap_summary(&item.launches, &overlaps[kernel_index]),
            track_indices: item.launches.iter().map(|l| l.track_index).collect(),
            first_start_ns: item.first_start_ns,
            device_ids: &item.device_ids,
        });
    }
    let measured_critical_path_ms = ms(path.critical_path_ns());
    let measured_track_busy_ms = track_busy_ms(&measurement.track_intervals);

    // Feed the pooled duty-cycle multiplier. Only iterations that have a
    // measured GPU cycle contribute, so the ratio's numerator and denominator
    // span exactly the same iterations (the final iteration has no cycle).
    // The pooling itself waits until every iteration is seen, because the
    // outlier screen in `run` needs the whole per-stage distribution.
    let duty_cycle_sample = DutyCycleSample {
        iteration: measured_iter.iteration,
        stage: joined.stage.clone(),
        measured_gpu_cycle_ms,
        measured_ms: measured_critical_path_ms,
        measured_busy_union_ms,
        jit_stall_ms: measured_iter.jit_stall_ns as f64 / 1.0e6,
        jit_module_loads: measured_iter.jit_module_loads,
    };

    // Operations that actually appear in this iteration's measured kernels.
    // A sim slot declared by several operations (fused aggregate vs unfused
    // split) resolves to whichever of them is present this iteration.
    let present_operations: BTreeSet<&str> = measured_ops.keys().map(String::as_str).collect();
    let mut slot_folded_ms = Vec::with_capacity(manifest.slots.len());
    let mut unmapped_simulated: Vec<(String, f64)> = Vec::new();
    for (index, (slot, time_ms)) in manifest.slots.iter().zip(&sim.slot_ms).enumerate() {
        let folded_ms = *time_ms * scales[index] as f64;
        let critical_path_ms = critical_path_ms_by_slot[index];
        let operation = inventory.resolve_slot_operation(
            &slot.name,
            &present_operations,
            measured_iter.iteration,
        )?;
        if let Some(operation) = operation {
            *sim_ops.entry(operation.operation.clone()).or_default() += critical_path_ms;
        } else {
            iteration_unmapped_simulated_ms += folded_ms;
            unmapped_simulated.push((format!("{} ({})", slot.name, slot.kind), folded_ms));
        }
        slot_folded_ms.push((folded_ms, operation.is_some()));
        simulated_kernels.push(json!({
            "slot_index": index,
            "name": slot.name,
            "context": slot_contexts[index],
            "kind": slot.kind,
            "operation": operation.map(|value| value.operation.as_str()),
            "multiplicity": scales[index],
            "unit_ms": time_ms,
            "folded_ms": folded_ms,
            "critical_path_ms": critical_path_ms,
        }));
    }

    let operations: BTreeSet<_> = measured_ops.keys().chain(sim_ops.keys()).cloned().collect();
    let mut operation_rows = Vec::new();
    let mut operation_stat_inputs = Vec::new();
    for operation in operations {
        let measured_ms = measured_ops.get(&operation).copied();
        let simulated_ms = sim_ops.get(&operation).copied();
        let (op_delta, op_relative) = match (measured_ms, simulated_ms) {
            (Some(m), Some(s)) => (Some(s - m), ratio_pct(s - m, m)),
            _ => (None, None),
        };
        operation_stat_inputs.push((operation.clone(), measured_ms, simulated_ms));
        operation_rows.push(json!({
            "operation": operation,
            "measured_ms": measured_ms,
            "simulated_ms": simulated_ms,
            "delta_ms": op_delta,
            "relative_diff_pct": op_relative,
        }));
    }

    let simulated_leaf_workload_ms = simulated_kernels
        .iter()
        .filter_map(|row| row["folded_ms"].as_f64())
        .sum::<f64>();
    let simulated_critical_path_ms = simulated_kernels
        .iter()
        .filter_map(|row| row["critical_path_ms"].as_f64())
        .sum::<f64>();

    let breakdown = Breakdown {
        case_index: joined.case_index,
        iteration_id: measured_iter.iteration,
        stage: &joined.stage,
        measured_kernels: measured_kernel_rows,
        simulated_kernels: &simulated_kernels,
        phase_summary: phase_summaries,
        operation_summary: operation_rows,
        measured_track_busy: measured_track_busy_ms,
        critical_busy_ms_by_device: path
            .critical_busy_ns_by_device
            .iter()
            .map(|(device, ns)| (device.to_string(), ms(*ns)))
            .collect(),
        simulated_leaf_workload_ms,
        simulated_critical_path_ms,
        unmapped_measured_ms: ms(iteration_unmapped_measured_ns),
        unmapped_simulated_ms: iteration_unmapped_simulated_ms,
        path_fields: measured_path_fields(&path),
    };

    Ok(BreakdownOutput {
        record: encode_record(serde_json::to_vec(&breakdown)?)?,
        duty_cycle_sample,
        measured_gpu_cycle_ms,
        simulated_total_ms: sim.total_ms,
        slot_folded_ms,
        unmapped_simulated,
        operation_stat_inputs,
        measured_kernel_sum_ms: ms(path.on_path_kernel_sum_ns),
        measured_mapped_kernel_sum_ms: ms(measured_mapped_kernel_sum_ns),
        measured_mapped_critical_ms: ms(measured_mapped_critical_ns),
        measured_critical_path_ms,
        measured_busy_union_ms,
        measured_path_fields: measured_path_fields(&path),
    })
}

/// The one predict worker whose `iter` cost tree the alignment compares against.
/// More than one would make "the simulated iteration" ambiguous, so it is an
/// error rather than a pick.
fn single_iter_manifest(
    manifests: &BTreeMap<(String, u16), ManifestDoc>,
) -> Result<(&str, u16, &Manifest)> {
    let found: Vec<_> = manifests
        .iter()
        .filter_map(|(key, doc)| doc.section("iter").map(|manifest| (key, manifest)))
        .collect();
    ensure!(
        found.len() == 1,
        "alignment v1 expects exactly one predict worker with an iter manifest; found {}",
        found.len()
    );
    let ((pool_tag, worker_id), manifest) = found[0];
    Ok((pool_tag.as_str(), *worker_id, manifest))
}

/// `parsed.json` keys its kernel-name dictionary by stringified id; every consumer
/// wants it back as the numeric id the kernel rows carry.
fn kernel_name_index(measured: &ParsedTrace) -> Result<BTreeMap<u64, &str>> {
    measured
        .kernel_names
        .iter()
        .map(|(id, name)| {
            id.parse::<u64>()
                .map(|id| (id, name.as_str()))
                .with_context(|| format!("parse kernel name id {id:?}"))
        })
        .collect()
}

/// Reduce one measured iteration's NSYS ranges to per-kernel-position rows.
///
/// This is the whole measured side of alignment: validate the capture against the
/// labeled inventory, group launches by `{phase}/{row_id}`, and keep every rank's
/// raw interval. It deliberately stops before any comparison — `run` turns these
/// rows into operation totals, `timeline` turns the same rows into slices, and
/// neither can drift from the other about what the GPU did.
fn measure_iteration(
    measured_iter: &MeasuredIteration,
    inventory: &CompiledInventory,
    kernel_names: &BTreeMap<u64, &str>,
    clocks: &clock::ClockDomains,
) -> Result<IterationMeasurement> {
    let ranges: Vec<_> = measured_iter
        .ranges
        .iter()
        .filter(|range| !range.kernels.is_empty())
        .collect();
    ensure!(
        !ranges.is_empty(),
        "measured iteration {} has no GPU kernel ranges",
        measured_iter.iteration
    );
    let device_ids: BTreeSet<_> = ranges.iter().filter_map(|range| range.device_id).collect();
    if let Some(expected_devices) = &inventory.device_ids {
        // A data-parallel rank can sit out a step entirely (it has no work to
        // schedule), so under the union catalog the measured devices are a
        // non-empty SUBSET of the labeled population, not necessarily all of it.
        // Symmetric captures still demand every rank every step.
        if inventory.is_union_catalog {
            ensure!(
                device_ids.is_subset(expected_devices),
                "measured iteration {} devices {:?} are not all in the labeled inventory {:?}",
                measured_iter.iteration,
                device_ids,
                expected_devices
            );
        } else {
            ensure!(
                &device_ids == expected_devices,
                "measured iteration {} devices {:?} != labeled inventory devices {:?}",
                measured_iter.iteration,
                device_ids,
                expected_devices
            );
        }
    } else {
        ensure!(
            device_ids.len() <= 1,
            "schema-v2 labeled inventory supports one measured device; iteration {} has {:?}",
            measured_iter.iteration,
            device_ids
        );
    }

    // Audit-only replica GPU-busy union (every rank, every kernel, once). The
    // headline `measured_ms` is the critical-path sum the caller builds from
    // per-occurrence cross-rank reductions; the two differ by cross-op rank skew
    // and are both reported.
    let measured_intervals: Vec<_> = ranges
        .iter()
        .flat_map(|range| {
            range
                .kernels
                .iter()
                .map(|kernel| (kernel.start_ns, kernel.end_ns))
        })
        .collect();
    let busy_union_ms = interval_union_ns(&measured_intervals) as f64 / 1e6;

    let mut ranges_by_device_phase: BTreeMap<(i64, &str), Vec<&MeasuredRange>> = BTreeMap::new();
    for range in &ranges {
        let device_id = range.device_id.context("measured range has no device_id")?;
        ranges_by_device_phase
            .entry((device_id, &range.phase))
            .or_default()
            .push(range);
    }
    let mut phase_order: Vec<_> = ranges_by_device_phase
        .iter()
        .map(|((device_id, phase), phase_ranges)| {
            let first_start = phase_ranges
                .iter()
                .flat_map(|range| range.kernels.iter().map(|kernel| kernel.start_ns))
                .min()
                .unwrap_or(u64::MAX);
            (*device_id, *phase, first_start)
        })
        .collect();
    phase_order.sort_by_key(|(device_id, _, first_start)| (*first_start, *device_id));

    let mut kernels: BTreeMap<String, IterationKernelAggregate> = BTreeMap::new();
    let mut phase_summaries = Vec::new();
    let mut track_intervals: BTreeMap<i64, BTreeMap<usize, Vec<(u64, u64)>>> = BTreeMap::new();
    for (device_id, phase, _) in phase_order {
        let phase_ranges = &ranges_by_device_phase[&(device_id, phase)];
        let phase_inventory = inventory
            .phases
            .get(phase)
            .with_context(|| format!("labeled inventory has no phase {phase:?}"))?;
        // Prefer this device's own labeling decision (schema 4); fall back to
        // the device-agnostic one that schema 2/3 records for all ranks.
        let sequence_index = phase_inventory
            .sequence_by_position
            .get(&(Some(device_id), measured_iter.iteration))
            .or_else(|| {
                phase_inventory
                    .sequence_by_position
                    .get(&(None, measured_iter.iteration))
            })
            .with_context(|| {
                format!(
                    "phase {phase:?} has no sequence for measured iteration {} on device \
                     {device_id}",
                    measured_iter.iteration
                )
            })?;
        let sequence = &phase_inventory.sequences[*sequence_index];
        let phase_kernels: Vec<_> = phase_ranges
            .iter()
            .flat_map(|range| range.kernels.iter())
            .collect();
        ensure!(
            phase_kernels.len() == sequence.rows.len(),
            "iteration {} phase {phase:?} has {} kernels but sequence {:?} has {} rows",
            measured_iter.iteration,
            phase_kernels.len(),
            sequence.sequence_id,
            sequence.rows.len()
        );
        // The measured side must agree with the inventory on where the
        // concurrency boundaries are, not only on the kernel names: a track
        // split that drifted would silently re-point every label after it.
        for (track_index, span) in sequence.track_spans.iter().enumerate() {
            for (offset, kernel) in phase_kernels[span.start..span.end].iter().enumerate() {
                ensure!(
                    kernel.track_index == track_index,
                    "iteration {} phase {phase:?} sequence {:?} expects track {track_index} at \
                     ordinal {} ({} role) but the capture serialized it on track {}",
                    measured_iter.iteration,
                    sequence.sequence_id,
                    span.start + offset + 1,
                    span.stream_role,
                    kernel.track_index,
                );
            }
        }

        let phase_intervals: Vec<_> = phase_kernels
            .iter()
            .map(|kernel| (kernel.start_ns, kernel.end_ns))
            .collect();
        let device_tracks = track_intervals.entry(device_id).or_default();
        for kernel in &phase_kernels {
            device_tracks
                .entry(kernel.track_index)
                .or_default()
                .push((kernel.start_ns, kernel.end_ns));
        }
        let phase_kernel_sum_ms = phase_kernels
            .iter()
            .map(|kernel| (kernel.end_ns - kernel.start_ns) as f64 / 1e6)
            .sum::<f64>();
        phase_summaries.push(PhaseSummary {
            device_id,
            phase: phase.to_string(),
            busy_union_ms: interval_union_ns(&phase_intervals) as f64 / 1e6,
            kernel_sum_ms: phase_kernel_sum_ms,
            kernel_count: phase_kernels.len(),
            span_ns: (
                phase_intervals
                    .iter()
                    .map(|(start, _)| *start)
                    .min()
                    .unwrap_or(0),
                phase_intervals
                    .iter()
                    .map(|(_, end)| *end)
                    .max()
                    .unwrap_or(0),
            ),
        });

        for (kernel, sequence_row) in phase_kernels.into_iter().zip(&sequence.rows) {
            ensure!(
                kernel.end_ns >= kernel.start_ns,
                "kernel has negative duration"
            );
            let name = kernel_names.get(&kernel.name_id).with_context(|| {
                format!(
                    "kernel name_id {} missing from kernel_names",
                    kernel.name_id
                )
            })?;
            ensure!(
                sequence_row.name == *name,
                "iteration {} phase {phase:?} row {} (track {}) name mismatch: \
                 inventory {:?}, capture {:?}",
                measured_iter.iteration,
                sequence_row.row_id,
                kernel.track_index,
                sequence_row.name,
                name,
            );
            ensure!(
                sequence_row.suggested_category == kernel.category,
                "iteration {} phase {phase:?} row {} category {:?} != {:?}",
                measured_iter.iteration,
                sequence_row.row_id,
                sequence_row.suggested_category,
                kernel.category,
            );
            let operation = sequence_row
                .operation
                .as_ref()
                .map(|operation| {
                    inventory
                        .operations
                        .get(operation)
                        .with_context(|| format!("unknown operation {operation:?}"))
                })
                .transpose()?;

            // One row per actual NSYS kernel identity, aggregating only repeated
            // launches of that exact position within this iteration.
            let item = kernels
                .entry(format!("{phase}/{}", sequence_row.row_id))
                .or_default();
            item.phase = phase.to_string();
            item.sequence_id = sequence.sequence_id.clone();
            item.row_id = sequence_row.row_id.clone();
            item.name = sequence_row.name.clone();
            item.name_id = kernel.name_id;
            item.physical_kernel_names.insert(sequence_row.name.clone());
            item.source_row_ids.insert(sequence_row.row_id.clone());
            item.category = kernel.category.clone();
            item.synchronizing = sequence_row.synchronizing;
            item.collective = sequence_row.collective.clone();
            item.launches.push(KernelLaunch {
                device_id,
                start_ns: kernel.start_ns,
                end_ns: kernel.end_ns,
                correlation_id: kernel.correlation_id,
                track_index: kernel.track_index,
                stream_id: kernel.stream_id,
            });
            item.device_ids.insert(device_id);
            item.physical_kernels
                .entry(PhysicalKernelIdentity {
                    sequence_id: sequence.sequence_id.clone(),
                    row_id: sequence_row.row_id.clone(),
                    name: sequence_row.name.clone(),
                    name_id: kernel.name_id,
                    category: kernel.category.clone(),
                })
                .or_default()
                .insert(device_id);
            item.first_start_ns = Some(
                item.first_start_ns
                    .map_or(kernel.start_ns, |old| old.min(kernel.start_ns)),
            );
            item.operation = operation.map(|value| value.operation.clone());
        }
    }

    // Put every node on the head's clock before anything compares launches
    // across ranks: the order of positions and the barrier windows both do.
    let clock_estimate = clock::estimate_iteration(&kernels, clocks);
    let resolved = clocks.resolve(&clock_estimate);
    let clock_offset_sources: BTreeMap<i64, clock::OffsetSource> =
        resolved.iter().map(|(node, (_, source))| (*node, *source)).collect();
    let clock_offsets_ns: BTreeMap<i64, i64> = resolved
        .into_iter()
        .filter(|(_, (_, source))| *source != clock::OffsetSource::None)
        .map(|(node, (offset, _))| (node, offset))
        .collect();
    let mut busy_union_ms = busy_union_ms;
    if !clock_offsets_ns.is_empty() {
        let offset_of =
            |device: i64| clock_offsets_ns.get(&clocks.node_of(device)).copied().unwrap_or(0);
        for item in kernels.values_mut() {
            for launch in &mut item.launches {
                let offset = offset_of(launch.device_id);
                launch.start_ns = clock::shift(launch.start_ns, offset);
                launch.end_ns = clock::shift(launch.end_ns, offset);
            }
            item.first_start_ns = item.launches.iter().map(|launch| launch.start_ns).min();
        }
        for (device, tracks) in &mut track_intervals {
            let offset = offset_of(*device);
            for intervals in tracks.values_mut() {
                for interval in intervals.iter_mut() {
                    *interval = (clock::shift(interval.0, offset), clock::shift(interval.1, offset));
                }
            }
        }
        for summary in &mut phase_summaries {
            let offset = offset_of(summary.device_id);
            summary.span_ns = (
                clock::shift(summary.span_ns.0, offset),
                clock::shift(summary.span_ns.1, offset),
            );
        }
        let shifted: Vec<(u64, u64)> = track_intervals
            .values()
            .flat_map(|tracks| tracks.values().flatten().copied())
            .collect();
        busy_union_ms = interval_union_ns(&shifted) as f64 / 1e6;
    }

    let mut inventory_kernels: Vec<_> = kernels.into_iter().collect();
    inventory_kernels.sort_by_key(|(_, item)| item.first_start_ns.unwrap_or(u64::MAX));
    let kernels = join_mapped_occurrences(&inventory_kernels)?;
    Ok(IterationMeasurement {
        kernels,
        inventory_kernels,
        phase_summaries,
        device_ids,
        busy_union_ms,
        track_intervals,
        clock_offsets_ns,
        clock_offset_sources,
        clock_estimate,
    })
}

/// Reassemble mapped logical occurrences split across schema-v4 rank sequences.
///
/// A folded row identifies a sequence shape, not a communicator. Within each
/// `(device, phase, operation, physical category)` timeline, the zero-based
/// ordinal identifies the logical occurrence shared by other rank sequences.
/// The category boundary prevents a rank that skips an auxiliary kernel from
/// shifting every later position onto a different kind of physical work.
/// An explicitly identified unmapped collective is joined too, but retains no
/// simulated owner. Other unmapped rows have no justified cross-rank identity.
fn join_mapped_occurrences(
    inventory_kernels: &[(String, IterationKernelAggregate)],
) -> Result<Vec<(String, IterationKernelAggregate)>> {
    let mut next_ordinal: BTreeMap<(i64, String, String, String), usize> = BTreeMap::new();
    let mut joined_index: BTreeMap<(String, String, String, usize), usize> = BTreeMap::new();
    let mut joined = Vec::with_capacity(inventory_kernels.len());

    for (aggregate_key, item) in inventory_kernels {
        let identity = item.operation.clone().or_else(|| {
            item.collective
                .as_ref()
                .map(|name| format!("unmapped-collective/{name}"))
        });
        let Some(operation) = identity.as_ref() else {
            joined.push((aggregate_key.clone(), item.clone()));
            continue;
        };

        let mut occurrence_ordinal = None;
        let mut occurrence_devices = BTreeSet::new();
        for launch in &item.launches {
            ensure!(
                occurrence_devices.insert(launch.device_id),
                "mapped row {:?} contains multiple launches on device {}",
                item.row_id,
                launch.device_id,
            );
            let next_device_ordinal = next_ordinal
                .entry((
                    launch.device_id,
                    item.phase.clone(),
                    operation.clone(),
                    item.category.clone(),
                ))
                .or_default();
            let device_ordinal = *next_device_ordinal;
            *next_device_ordinal += 1;
            ensure!(
                occurrence_ordinal.map_or(true, |ordinal| ordinal == device_ordinal),
                "mapped row {:?} has inconsistent per-device occurrence ordinals",
                item.row_id,
            );
            occurrence_ordinal = Some(device_ordinal);
        }
        let occurrence_ordinal = occurrence_ordinal.context("mapped row has no launches")?;
        let occurrence_key = (
            item.phase.clone(),
            operation.clone(),
            item.category.clone(),
            occurrence_ordinal,
        );

        if let Some(index) = joined_index.get(&occurrence_key).copied() {
            let existing: &mut IterationKernelAggregate = &mut joined[index].1;
            ensure!(
                existing.synchronizing == item.synchronizing,
                "operation {operation:?} category {:?} occurrence {occurrence_ordinal} has incompatible cross-rank semantics across rank sequences",
                item.category,
            );
            ensure!(
                existing.device_ids.is_disjoint(&item.device_ids),
                "operation {operation:?} occurrence {occurrence_ordinal} repeats a device across rank sequences",
            );
            existing.launches.extend(item.launches.iter().copied());
            existing.device_ids.extend(item.device_ids.iter().copied());
            existing
                .physical_kernel_names
                .extend(item.physical_kernel_names.iter().cloned());
            existing
                .source_row_ids
                .extend(item.source_row_ids.iter().cloned());
            for (identity, device_ids) in &item.physical_kernels {
                existing
                    .physical_kernels
                    .entry(identity.clone())
                    .or_default()
                    .extend(device_ids.iter().copied());
            }
            existing.sequence_id = "joined-rank-sequences".into();
            existing.row_id = format!(
                "logical/{}/{operation}/{}/{occurrence_ordinal}",
                item.phase, item.category
            );
            if existing.physical_kernel_names.len() > 1 {
                existing.name = format!("{operation} [rank-specific physical kernels]");
                existing.name_id = u64::MAX;
            }
            existing.first_start_ns = match (existing.first_start_ns, item.first_start_ns) {
                (Some(left), Some(right)) => Some(left.min(right)),
                (left, right) => left.or(right),
            };
        } else {
            joined_index.insert(occurrence_key, joined.len());
            let mut joined_item = item.clone();
            joined_item.operation_ordinal = Some(occurrence_ordinal);
            joined.push((
                format!("{}/{operation}:{occurrence_ordinal}", item.phase),
                joined_item,
            ));
        }
    }

    joined.sort_by_key(|(_, item)| item.first_start_ns.unwrap_or(u64::MAX));
    Ok(joined)
}

async fn load_sim_cases(
    ctx: &SessionContext,
    predict_log_dir: &Path,
    pool_tag: &str,
    worker_id: u16,
    manifest: &Manifest,
) -> Result<BTreeMap<u64, SimCase>> {
    let path = resolve_artifact_path(predict_log_dir, "cost_log");
    ensure!(
        register_if_exists(ctx, PREDICT_TABLE, path).await?,
        "timing-predict cost_log not found under {}",
        predict_log_dir.display()
    );
    require_columns(ctx, PREDICT_TABLE, PREDICT_COLUMNS).await?;
    let safe_pool = pool_tag.replace('\'', "''");
    let sql = format!(
        "SELECT iter_id, total_time_ms, slot_time_ms FROM {PREDICT_TABLE} \
         WHERE CAST(section AS VARCHAR) = 'iter' \
           AND CAST(pool_tag AS VARCHAR) = '{safe_pool}' AND worker_id = {worker_id} \
         ORDER BY iter_id"
    );
    let batches = collect(ctx, &sql).await?;
    let mut out = BTreeMap::new();
    for batch in &batches {
        let ids = col(batch, "iter_id")?;
        let totals = col(batch, "total_time_ms")?;
        let slots = col(batch, "slot_time_ms")?;
        for row in 0..batch.num_rows() {
            let case_index = value_f64(ids, row)? as u64;
            let total_ms = value_f64(totals, row)?;
            let slot_ms = value_f32_list(slots, row)?;
            let slot_ns: Vec<i64> = slot_ms.iter().map(|v| (v * 1e6).round() as i64).collect();
            let reconstructed_ms = manifest.node_time_ns(0, &slot_ns) as f64 / 1e6;
            ensure!(
                (reconstructed_ms - total_ms).abs() <= (total_ms.abs() * 1e-3).max(1e-6),
                "case {case_index}: cost-tree total {reconstructed_ms:.6} ms != row total {total_ms:.6} ms"
            );
            ensure!(
                out.insert(case_index, SimCase { total_ms, slot_ms })
                    .is_none(),
                "duplicate timing-predict case {case_index}"
            );
        }
    }
    Ok(out)
}

/// What tells two same-named slots apart, or `None` when the name is unique.
///
/// A worklet is built once and compiled into every tree position that runs it,
/// so its slot names carry no layer context: Qwen3.6's one MoE worklet appears
/// under both the GDN layer and the gated-GQA layer, and its fifteen slots each
/// have a twin with a byte-identical name. Ownership resolves by name and is
/// unaffected — both nodes get the same operation, which is the point of sharing
/// the worklet — but a reader looking at two identical legend rows has no way to
/// tell which segment is which.
///
/// The tree already carries the answer: those twins differ in their chain of
/// `Labeled` ancestors (`GDN layer` vs `gated-GQA layer`). This returns the
/// shallowest ancestor label that actually separates one occurrence from the
/// others with its name, so the qualifier is the shortest one that does the job.
/// Renaming the slots would do it too, at the cost of splitting one worklet in
/// two and every labeling rule that claims its suffix with it; this is display,
/// and stays out of the join key.
fn slot_contexts(manifest: &Manifest) -> Result<Vec<Option<String>>> {
    let mut ancestry: Vec<Option<Vec<&str>>> = vec![None; manifest.slots.len()];
    fn visit<'a>(
        manifest: &'a Manifest,
        index: usize,
        chain: &mut Vec<&'a str>,
        out: &mut [Option<Vec<&'a str>>],
    ) -> Result<()> {
        let pushed = match manifest.node_labels.get(index).and_then(Option::as_deref) {
            Some(label) => {
                chain.push(label);
                true
            }
            None => false,
        };
        match manifest
            .nodes
            .get(index)
            .context("cost-tree node index out of bounds")?
        {
            FlatCostNode::Leaf(slot) => {
                *out.get_mut(*slot)
                    .context("cost-tree leaf slot out of bounds")? = Some(chain.clone());
            }
            FlatCostNode::Scale { children, .. }
            | FlatCostNode::Sum { children }
            | FlatCostNode::Max { children, .. }
            | FlatCostNode::Parallel { children, .. } => {
                for child in children.clone() {
                    visit(manifest, child, chain, out)?;
                }
            }
        }
        if pushed {
            chain.pop();
        }
        Ok(())
    }
    visit(manifest, 0, &mut Vec::new(), &mut ancestry)?;

    let mut by_name: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, slot) in manifest.slots.iter().enumerate() {
        by_name.entry(slot.name.as_str()).or_default().push(index);
    }
    let mut contexts = vec![None; manifest.slots.len()];
    for indices in by_name.values().filter(|indices| indices.len() > 1) {
        let chains: Vec<&[&str]> = indices
            .iter()
            .map(|index| ancestry[*index].as_deref().unwrap_or(&[]))
            .collect();
        let depth = (0..chains.iter().map(|chain| chain.len()).min().unwrap_or(0)).find(|depth| {
            chains
                .iter()
                .any(|chain| chain[*depth] != chains[0][*depth])
        });
        if let Some(depth) = depth {
            for (index, chain) in indices.iter().zip(&chains) {
                contexts[*index] = Some(chain[depth].to_owned());
            }
            continue;
        }
        // Every layer of a recorded (Unison) tree is labeled "layer"; the slot's origin
        // says which ones it prices.
        for &index in indices {
            if let Some(origin) = manifest.slot_origins.get(index) {
                if !origin.layers.is_empty() {
                    contexts[index] = Some(format!("layers {:?}", origin.layers));
                }
            }
        }
    }
    Ok(contexts)
}

fn leaf_scales(manifest: &Manifest) -> Result<Vec<u64>> {
    let mut scales = vec![None; manifest.slots.len()];
    fn visit(manifest: &Manifest, index: usize, scale: u64, out: &mut [Option<u64>]) -> Result<()> {
        match manifest
            .nodes
            .get(index)
            .context("cost-tree node index out of bounds")?
        {
            FlatCostNode::Leaf(slot) => {
                let target = out
                    .get_mut(*slot)
                    .context("cost-tree leaf slot out of bounds")?;
                ensure!(
                    target.replace(scale).is_none(),
                    "cost-tree slot {slot} appears twice"
                );
            }
            FlatCostNode::Scale { n, children } => {
                ensure!(
                    children.len() == 1,
                    "Scale node must have exactly one child"
                );
                visit(manifest, children.start, scale * u64::from(*n), out)?;
            }
            FlatCostNode::Sum { children }
            | FlatCostNode::Max { children, .. }
            | FlatCostNode::Parallel { children, .. } => {
                for child in children.clone() {
                    visit(manifest, child, scale, out)?;
                }
            }
        }
        Ok(())
    }
    visit(manifest, 0, 1, &mut scales)?;
    scales
        .into_iter()
        .enumerate()
        .map(|(index, value)| value.with_context(|| format!("manifest slot {index} unreachable")))
        .collect()
}

/// Attribute one prediction row back to leaf slots while exactly preserving
/// the CostTree root. A `Max` selects its slowest child; exact ties retain the
/// first child, which is the stable rank-0 branch for EP fan-out trees.
fn critical_path_leaf_ms(manifest: &Manifest, slot_ms: &[f64]) -> Result<Vec<f64>> {
    ensure!(!manifest.nodes.is_empty(), "cost manifest has no root node");
    ensure!(
        slot_ms.len() == manifest.slots.len(),
        "slot_time_ms length {} != manifest slot count {}",
        slot_ms.len(),
        manifest.slots.len(),
    );

    for (index, node) in manifest.nodes.iter().enumerate() {
        match node {
            FlatCostNode::Leaf(slot) => {
                let value = *slot_ms.get(*slot).with_context(|| {
                    format!("cost-tree leaf node {index} references missing slot {slot}")
                })?;
                ensure!(
                    value.is_finite() && value >= 0.0,
                    "slot {slot} has invalid time {value}"
                );
            }
            FlatCostNode::Sum { children } => {
                validate_child_range(manifest, index, children, "Sum")?;
            }
            FlatCostNode::Max { children, .. } | FlatCostNode::Parallel { children, .. } => {
                validate_child_range(manifest, index, children, "Max")?;
            }
            FlatCostNode::Scale { children, .. } => {
                validate_child_range(manifest, index, children, "Scale")?;
                ensure!(
                    children.len() == 1,
                    "Scale node {index} must own exactly one child"
                );
            }
        }
    }

    let mut leaf_ms = vec![0.0; slot_ms.len()];
    let [root_ms] = manifest.attribute(
        &mut Attribution::default(),
        0,
        RankFold::Slowest,
        TieBreak::First,
        1.0,
        |slot| [slot_ms[slot]],
        |slot, [contribution_ms]| leaf_ms[slot] += contribution_ms,
    );
    let attributed_ms: f64 = leaf_ms.iter().sum();
    ensure!(
        (attributed_ms - root_ms).abs() <= (root_ms.abs() * 1e-9).max(1e-9),
        "critical-path leaf attribution {attributed_ms:.9} ms != root {root_ms:.9} ms"
    );
    Ok(leaf_ms)
}

fn validate_child_range(
    manifest: &Manifest,
    index: usize,
    children: &std::ops::Range<usize>,
    kind: &str,
) -> Result<()> {
    ensure!(
        !children.is_empty() && children.start > index && children.end <= manifest.nodes.len(),
        "{kind} node {index} has invalid children {children:?}"
    );
    Ok(())
}

impl CompiledInventory {
    /// Which operation owns a simulated slot **this iteration**.
    ///
    /// A slot may be declared by several operations — a fused boundary owns it
    /// together with its norm, an unfused boundary's split collective owns it
    /// alone — so ownership is only decided once the iteration's measured
    /// operations are known. Two present claimants would make the attribution
    /// ambiguous, and that is an error, not a tie to break.
    fn resolve_slot_operation(
        &self,
        slot_name: &str,
        present_operations: &BTreeSet<&str>,
        iteration: u64,
    ) -> Result<Option<&OperationRule>> {
        let Some(declaring) = self.simulated_slots.get(slot_name) else {
            return Ok(None);
        };
        let present: Vec<&String> = declaring
            .iter()
            .filter(|op| present_operations.contains(op.as_str()))
            .collect();
        ensure!(
            present.len() <= 1,
            "iteration {iteration} simulated slot {slot_name:?} is claimed by multiple present \
             operations {present:?}"
        );
        Ok(present.first().and_then(|op| self.operations.get(*op)))
    }

    /// The folded sequence a phase ran for one iteration — the identity that makes
    /// two iterations comparable (same kernel program, different measurements).
    ///
    /// Schema 2/3 records one device-agnostic decision per iteration. Schema 4
    /// records one per device, and data-parallel ranks may diverge within a
    /// step; this returns the LOWEST device's sequence so the identity stays
    /// deterministic. Two iterations that agree on rank 0 but differ on a higher
    /// rank therefore share an identity — acceptable for the timeline's
    /// comparability grouping, but not a claim that every rank matched.
    fn sequence_id(&self, phase: &str, iteration: u64) -> Option<&str> {
        let phase_inventory = self.phases.get(phase)?;
        let index = phase_inventory
            .sequence_by_position
            .get(&(None, iteration))
            .or_else(|| {
                phase_inventory
                    .sequence_by_position
                    .iter()
                    .find(|((_, sequence_iteration), _)| *sequence_iteration == iteration)
                    .map(|(_, index)| index)
            })?;
        Some(phase_inventory.sequences[*index].sequence_id.as_str())
    }

    fn validate_slots(&self, manifest: &Manifest) -> Result<()> {
        let known_slots: BTreeSet<_> = manifest
            .slots
            .iter()
            .map(|slot| slot.name.as_str())
            .collect();
        for operation in self.operations.values() {
            for simulated_slot in &operation.simulated_slots {
                ensure!(
                    known_slots.contains(simulated_slot.as_str()),
                    "operation {:?} references unknown simulated slot {:?}",
                    operation.operation,
                    simulated_slot
                );
            }
        }
        Ok(())
    }
}

fn load_inventory(path: &Path) -> Result<CompiledInventory> {
    compile_inventory(read_json(path)?)
}

fn compile_inventory(doc: FoldedSequenceDoc) -> Result<CompiledInventory> {
    ensure!(
        matches!(doc.schema_version, 2 | 3 | 4 | 5),
        "labeled kernel sequences schema_version must be 2, 3, 4 or 5"
    );
    ensure!(
        matches!(
            doc.encoding.as_str(),
            "folded-v1" | "folded-v2" | "literal-v1"
        ),
        "unsupported kernel sequence encoding"
    );
    ensure!(
        !doc.phases.is_empty(),
        "labeled kernel sequences has no phases"
    );

    let device_ids = doc
        .device_ids
        .as_ref()
        .map(|ids| ids.iter().copied().collect::<BTreeSet<_>>());
    if doc.schema_version == 3 {
        let ids = device_ids
            .as_ref()
            .context("schema-v3 labeled inventory requires device_ids")?;
        ensure!(!ids.is_empty(), "schema-v3 device_ids cannot be empty");
        ensure!(
            doc.representative_device_id == ids.first().copied(),
            "schema-v3 representative_device_id must be the smallest device id"
        );
    } else if doc.schema_version >= 4 {
        let ids = device_ids.as_ref().with_context(|| {
            format!(
                "schema-v{} labeled inventory requires device_ids",
                doc.schema_version
            )
        })?;
        ensure!(
            !ids.is_empty(),
            "schema-v{} device_ids cannot be empty",
            doc.schema_version
        );
        // Schema 4 and up are union catalogs: no device is representative,
        // because ranks may run different sequences in the same iteration.
        ensure!(
            doc.representative_device_id.is_none(),
            "schema-v{} labeled inventory cannot declare a representative device",
            doc.schema_version
        );
    } else {
        ensure!(
            device_ids.is_none() && doc.representative_device_id.is_none(),
            "schema-v2 labeled inventory cannot declare device metadata"
        );
    }

    let mut phases = BTreeMap::new();
    let mut operations: BTreeMap<String, OperationRule> = BTreeMap::new();
    let mut simulated_slots = BTreeMap::new();
    for (phase_name, phase) in doc.phases {
        ensure!(
            !phase.unique_sequences.is_empty(),
            "phase {phase_name:?} has no sequences"
        );
        let mut sequences = Vec::new();
        let mut sequence_by_position = BTreeMap::new();
        for sequence in phase.unique_sequences {
            let tracks = sequence_tracks(&sequence)?;
            let mut rows = Vec::with_capacity(sequence.expanded_kernel_count);
            let mut track_spans = Vec::with_capacity(tracks.len());
            for (track_index, track) in tracks.iter().enumerate() {
                let kernels = expand_nodes(track.program)?;
                ensure!(
                    kernels.len() == track.kernel_count,
                    "sequence {:?} track {} expands to {} kernels, expected {}",
                    sequence.sequence_id,
                    track_index,
                    kernels.len(),
                    track.kernel_count
                );
                let start = rows.len();
                for kernel in kernels {
                    let synchronizing = label_is_synchronizing(&kernel.label)?;
                    let operation =
                        compile_label(&kernel.label, &mut operations, &mut simulated_slots)?;
                    // The ordinal is the position in the *flat* expansion, which
                    // is exactly the order `parse` serialized the range in, so
                    // `sequence_id:expanded_ordinal` keeps addressing the same
                    // measured kernel whether or not the capture has tracks.
                    rows.push(ExpandedRow {
                        row_id: format!("{}:{}", sequence.sequence_id, rows.len() + 1),
                        name: kernel.name,
                        suggested_category: kernel.suggested_category,
                        operation,
                        collective: kernel.label.collective.clone(),
                        synchronizing,
                    });
                }
                track_spans.push(TrackSpan {
                    stream_role: track.stream_role.clone(),
                    start,
                    end: rows.len(),
                });
            }
            ensure!(
                rows.len() == sequence.expanded_kernel_count,
                "sequence {:?} expands to {} kernels, expected {}",
                sequence.sequence_id,
                rows.len(),
                sequence.expanded_kernel_count
            );
            let sequence_index = sequences.len();
            let positions: Vec<(Option<i64>, u64)> = if doc.schema_version >= 4 {
                ensure!(
                    sequence.iterations.is_none(),
                    "schema-v{} sequence {:?} must carry occurrences, not iterations",
                    doc.schema_version,
                    sequence.sequence_id
                );
                let occurrences = sequence.occurrences.as_ref().with_context(|| {
                    format!(
                        "schema-v{} sequence {:?} has no occurrences",
                        doc.schema_version, sequence.sequence_id
                    )
                })?;
                ensure!(
                    !occurrences.is_empty(),
                    "schema-v{} sequence {:?} has an empty occurrence list",
                    doc.schema_version,
                    sequence.sequence_id
                );
                occurrences
                    .iter()
                    .flat_map(|occurrence| {
                        occurrence
                            .iterations
                            .iter()
                            .map(|iteration| (Some(occurrence.device_id), *iteration))
                    })
                    .collect()
            } else {
                ensure!(
                    sequence.occurrences.is_none(),
                    "schema-v{} sequence {:?} cannot carry occurrences",
                    doc.schema_version,
                    sequence.sequence_id
                );
                let iterations = sequence.iterations.as_ref().with_context(|| {
                    format!("sequence {:?} has no iterations", sequence.sequence_id)
                })?;
                iterations
                    .iter()
                    .map(|iteration| (None, *iteration))
                    .collect()
            };
            for position in positions {
                ensure!(
                    sequence_by_position
                        .insert(position, sequence_index)
                        .is_none(),
                    "phase {phase_name:?} assigns iteration {} twice{}",
                    position.1,
                    position
                        .0
                        .map(|device| format!(" on device {device}"))
                        .unwrap_or_default()
                );
            }
            sequences.push(ExpandedSequence {
                sequence_id: sequence.sequence_id,
                rows,
                track_spans,
            });
        }
        ensure!(
            phases
                .insert(
                    phase_name,
                    PhaseInventory {
                        sequences,
                        sequence_by_position,
                    },
                )
                .is_none(),
            "duplicate phase"
        );
    }
    Ok(CompiledInventory {
        phases,
        operations,
        simulated_slots,
        device_ids,
        representative_device_id: doc.representative_device_id,
        is_union_catalog: doc.schema_version >= 4,
    })
}

fn expand_nodes(nodes: &[ProgramNode]) -> Result<Vec<LabeledKernel>> {
    ensure!(!nodes.is_empty(), "folded sequence program is empty");
    let mut kernels = Vec::new();
    for node in nodes {
        match node {
            ProgramNode::Kernels { kernels: literal } => {
                ensure!(!literal.is_empty(), "literal kernel node is empty");
                kernels.extend(literal.iter().cloned());
            }
            ProgramNode::Repeat { repeat } => {
                ensure!(repeat.count >= 2, "repeat count must be >= 2");
                ensure!(!repeat.body.kernels.is_empty(), "repeat body is empty");
                for _ in 0..repeat.count {
                    kernels.extend(repeat.body.kernels.iter().cloned());
                }
            }
        }
    }
    Ok(kernels)
}

/// Read the mapping table's per-kernel cross-rank class. Absent defaults to
/// independent so schema-v2 single-rank captures keep working unchanged.
fn label_is_synchronizing(label: &EmbeddedLabel) -> Result<bool> {
    match label.cross_rank.as_deref() {
        None | Some("independent") => Ok(false),
        Some("synchronizing") => Ok(true),
        Some(other) => {
            anyhow::bail!("label cross_rank must be synchronizing or independent, got {other:?}")
        }
    }
}

fn compile_label(
    label: &EmbeddedLabel,
    operations: &mut BTreeMap<String, OperationRule>,
    simulated_slots: &mut BTreeMap<String, BTreeSet<String>>,
) -> Result<Option<String>> {
    if let Some(collective) = &label.collective {
        ensure!(
            label.status == "unmapped"
                && label_is_synchronizing(label)?
                && !collective.trim().is_empty(),
            "collective identity requires an unmapped synchronizing label"
        );
    }
    if label.status == "unmapped" {
        ensure!(
            label.operation.is_none()
                && label.simulated_slots.is_none()
                && label.kernel_type.is_none()
                && label.role.is_none(),
            "unmapped label cannot contain mapping fields"
        );
        return Ok(None);
    }
    ensure!(
        label.status == "mapped",
        "label status must be mapped or unmapped"
    );
    let operation = label
        .operation
        .as_ref()
        .context("mapped label missing operation")?;
    let operation_slots = label
        .simulated_slots
        .as_ref()
        .context("mapped label missing simulated_slots")?;
    let kernel_type = label
        .kernel_type
        .as_ref()
        .context("mapped label missing type")?;
    let role = label.role.as_ref().context("mapped label missing role")?;
    ensure!(
        !operation.is_empty()
            && !operation_slots.is_empty()
            && operation_slots.iter().all(|slot| !slot.is_empty())
            && !kernel_type.is_empty()
            && !role.is_empty(),
        "mapped label fields must be non-empty"
    );
    let unique_slots: BTreeSet<_> = operation_slots.iter().collect();
    ensure!(
        unique_slots.len() == operation_slots.len(),
        "operation {operation:?} has duplicate simulated slots"
    );
    if let Some(existing) = operations.get_mut(operation) {
        ensure!(
            existing.simulated_slots == *operation_slots
                && existing.kernel_type == *kernel_type
                && existing.role == *role,
            "operation {operation:?} has inconsistent label metadata"
        );
        existing.measured_rows += 1;
    } else {
        operations.insert(
            operation.clone(),
            OperationRule {
                operation: operation.clone(),
                kernel_type: kernel_type.clone(),
                role: role.clone(),
                simulated_slots: operation_slots.clone(),
                measured_rows: 1,
            },
        );
    }
    for simulated_slot in operation_slots {
        // A slot may be declared by several operations (fused aggregate vs
        // unfused split); per-iteration resolution picks the one present.
        simulated_slots
            .entry(simulated_slot.clone())
            .or_default()
            .insert(operation.clone());
    }
    Ok(Some(operation.clone()))
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    // Parse bytes directly: validating a multi-gigabyte trace into a String is
    // a redundant second pass before serde sees the same UTF-8 JSON.
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

/// Parse one normalized NSYS trace once per process.
///
/// `alignment-iteration` and `alignment-timeline` run concurrently and both
/// consume the same multi-gigabyte document. The mutex intentionally covers the
/// parse: this is a single-flight cache, so the second subject waits instead of
/// doubling peak memory and repeating the parse. Paths keep independent runs
/// independent.
fn parsed_trace(path: &Path) -> Result<Arc<ParsedTrace>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<ParsedTrace>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().expect("parsed-trace cache poisoned");
    if let Some(hit) = guard.get(path) {
        return Ok(Arc::clone(hit));
    }
    let mut trace: ParsedTrace = read_json(path)?;
    if let Some(rows) = trace.kernel_rows.take() {
        kernel_rows::attach(&mut trace, path, &rows)?;
    }
    let trace = Arc::new(trace);
    guard.insert(path.to_path_buf(), Arc::clone(&trace));
    Ok(trace)
}

/// One iteration's contribution to the duty-cycle pool, plus the evidence the
/// outlier screen and its report need. The denominator is Check 1's
/// barrier critical path, which is the quantity timing-predict
/// models before the multiplier expands it to the observed GPU cycle.
struct DutyCycleSample {
    iteration: u64,
    stage: String,
    /// `None` for the terminal iteration on a device, which has no next
    /// first-kernel boundary. Such a sample never contributes and is never
    /// screened.
    measured_gpu_cycle_ms: Option<f64>,
    measured_ms: f64,
    /// Audit-only physical interval union retained in excluded-report rows. It
    /// is deliberately not used by either the screen or the pooled ratio.
    measured_busy_union_ms: f64,
    /// GPU idle inside the gaps a CUDA module/library load landed in. Reported
    /// as an EXPLANATION for an exclusion, never as its criterion -- on a
    /// Qwen3.6 capture the two excluded iterations had wildly different causes
    /// (1589 ms of Triton compilation; a single 162 ms `cudaMalloc`), and only
    /// the first leaves a load behind.
    jit_stall_ms: f64,
    jit_module_loads: u32,
}

/// Minimum per-stage population before the screen will exclude anything. Below
/// this a median and MAD describe the noise rather than the distribution.
const DUTY_CYCLE_MIN_STAGE_SAMPLES: usize = 8;
/// Iglewicz-Hoaglin: |modified z| > 3.5 is the published outlier cut for a
/// MAD-based score.
const DUTY_CYCLE_MODIFIED_Z_CUT: f64 = 3.5;
/// Hard floor on the duty-cycle factor itself. The modified z-score alone is
/// not enough: a well-behaved decode population is nearly deterministic (MAD
/// 3e-4 on the capture this was built against), so ordinary jitter reaches z in
/// the hundreds. An iteration whose GPU cycle is under twice its kernel time
/// spent most of that cycle computing, whatever its z, and stays in the pool.
const DUTY_CYCLE_FACTOR_FLOOR: f64 = 2.0;

/// Drop iterations whose duty-cycle factor is both extreme in absolute terms
/// and an outlier within its own stage, then pool the rest.
///
/// The multiplier is a single constant baked into every simulated iteration, so
/// a one-off host stall inside one measured iteration propagates to all of them.
/// On the 966-iteration Qwen3.6 capture, one iteration carrying 1.77 s of GPU
/// idle supplied 41% of the whole correction.
///
/// Stratified by stage because the factor is genuinely multi-modal: CUDA-graph
/// decode iterations launch the whole step at once and idle ~0.5 ms, while eager
/// mixed iterations idle ~34 ms. Pooling both into one median makes every mixed
/// iteration an outlier against a decode-dominated centre.
///
/// The cause is deliberately not part of the test. The two iterations this
/// screened on its first capture failed for unrelated reasons -- Triton JIT
/// compilation and a caching-allocator miss that fell through to a synchronous
/// `cudaMalloc` -- and enumerating causes would have caught only the first.
///
/// Returns `(excluded_report_rows, Σ measured_gpu_cycle_ms, Σ measured_ms)`.
fn screen_duty_cycle_outliers(samples: &[DutyCycleSample]) -> (Vec<serde_json::Value>, f64, f64) {
    let mut factors_by_stage: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for sample in samples {
        if let Some(cycle) = sample.measured_gpu_cycle_ms {
            if sample.measured_ms > 0.0 {
                factors_by_stage
                    .entry(sample.stage.as_str())
                    .or_default()
                    .push(cycle / sample.measured_ms);
            }
        }
    }

    let statistics: BTreeMap<&str, (f64, f64, usize)> = factors_by_stage
        .iter()
        .map(|(stage, factors)| {
            let centre = median(factors);
            let deviations: Vec<f64> = factors
                .iter()
                .map(|factor| (factor - centre).abs())
                .collect();
            (*stage, (centre, median(&deviations), factors.len()))
        })
        .collect();

    let mut excluded = Vec::new();
    let mut sum_cycle = 0.0;
    let mut sum_measured = 0.0;
    for sample in samples {
        let Some(cycle) = sample.measured_gpu_cycle_ms else {
            continue;
        };
        if sample.measured_ms <= 0.0 {
            continue;
        }
        let factor = cycle / sample.measured_ms;
        let (centre, deviation, population) = statistics
            .get(sample.stage.as_str())
            .copied()
            .unwrap_or((factor, 0.0, 0));
        // A zero MAD means over half the stage shares one factor exactly; any
        // departure from it is then unboundedly unusual, which the factor floor
        // still has to agree with before anything is dropped.
        let modified_z = if deviation > 0.0 {
            0.6745 * (factor - centre) / deviation
        } else if factor > centre {
            f64::INFINITY
        } else {
            0.0
        };
        let screened = population >= DUTY_CYCLE_MIN_STAGE_SAMPLES
            && factor > DUTY_CYCLE_FACTOR_FLOOR
            && modified_z > DUTY_CYCLE_MODIFIED_Z_CUT;
        if screened {
            excluded.push(json!({
                "iteration": sample.iteration,
                "stage": sample.stage,
                "duty_cycle_factor": factor,
                "stage_median_factor": centre,
                "modified_z_score": modified_z,
                "measured_gpu_cycle_ms": cycle,
                "measured_ms": sample.measured_ms,
                "measured_busy_union_ms": sample.measured_busy_union_ms,
                "jit_stall_ms": sample.jit_stall_ms,
                "jit_module_loads": sample.jit_module_loads,
            }));
        } else {
            sum_cycle += cycle;
            sum_measured += sample.measured_ms;
        }
    }
    (excluded, sum_cycle, sum_measured)
}

/// Median of an unsorted slice; 0.0 for an empty one. Even lengths average the
/// two central values, matching the convention the report's percentiles use.
fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

/// Pooled duty-cycle correction: Σ measured GPU cycle / Σ measured kernel path.
///
/// With no measured cycle at all (e.g. a single-iteration capture) it degrades to
/// the identity 1.0.
fn pooled_gpu_time_multiplier(sum_measured_gpu_cycle_ms: f64, sum_measured_ms: f64) -> f64 {
    if sum_measured_ms > 0.0 {
        sum_measured_gpu_cycle_ms / sum_measured_ms
    } else {
        1.0
    }
}

/// Publish only a finite multiplier that can scale kernel time up to wall time.
fn duty_cycle_recommendation(raw: f64) -> (Option<f64>, Option<String>) {
    if raw.is_finite() && raw >= 1.0 {
        (Some(raw), None)
    } else {
        (
            None,
            Some(format!(
                "raw GPU-time multiplier must be finite and >= 1.0; found {raw}"
            )),
        )
    }
}

/// Build first-kernel(i) -> first-kernel(i+1) GPU cycles in execution order.
/// The final valid iteration intentionally has no entry because its next GPU
/// boundary is unknown; the overview renderer excludes that row.
fn measured_gpu_cycles_ms(iterations: &[MeasuredIteration]) -> Result<BTreeMap<u64, f64>> {
    let mut starts = Vec::new();
    let mut seen_iterations = BTreeSet::new();
    for iteration in iterations {
        ensure!(
            seen_iterations.insert(iteration.iteration),
            "duplicate measured iteration {}",
            iteration.iteration
        );
        let first_start_ns = iteration
            .ranges
            .iter()
            .flat_map(|range| range.kernels.iter().map(|kernel| kernel.start_ns))
            .min();
        if let Some(first_start_ns) = first_start_ns {
            starts.push((first_start_ns, iteration.iteration));
        }
    }
    starts.sort_unstable();

    let mut cycles = BTreeMap::new();
    for pair in starts.windows(2) {
        let (start_ns, iteration_id) = pair[0];
        let (next_start_ns, next_iteration_id) = pair[1];
        ensure!(
            next_start_ns > start_ns,
            "measured iterations {iteration_id} and {next_iteration_id} have non-increasing first-kernel timestamps"
        );
        cycles.insert(iteration_id, (next_start_ns - start_ns) as f64 / 1e6);
    }
    Ok(cycles)
}

/// One measured occurrence's critical-path contribution, reducing its per-rank
/// intervals for a single replica-worker timeline.
///
/// `synchronizing` collectives (all-reduce / all-gather / all-to-all, or a fused
/// all-reduce+norm) are barriers: every rank's kernel ends together, so each
/// rank's measured duration is inflated by how long it waited for the slowest
/// rank to arrive. `max(end) - max(start)` measures from "last rank arrived"
/// (barrier satisfied) to "collective truly done", dropping the arrival wait
/// while keeping a self-imbalanced collective's bottleneck rank. For a symmetric
/// all-reduce this equals `min(duration)`; for an imbalanced all-to-all it does
/// not, which is the point.
///
/// Independent ops have no cross-rank sync, so the occurrence costs the slowest
/// rank's own duration — real compute imbalance stays real work on the path.
fn occurrence_ns(launches: &[KernelLaunch], synchronizing: bool) -> u64 {
    if synchronizing {
        let max_start = launches.iter().map(|l| l.start_ns).max().unwrap_or(0);
        let max_end = launches.iter().map(|l| l.end_ns).max().unwrap_or(0);
        max_end.saturating_sub(max_start)
    } else {
        launches
            .iter()
            .map(|l| l.end_ns.saturating_sub(l.start_ns))
            .max()
            .unwrap_or(0)
    }
}

/// The barrier-path scalars, shared by the iteration row, its breakdown, and
/// the timeline so the three can never disagree.
fn measured_path_fields(path: &barrier::BarrierPath) -> serde_json::Map<String, Value> {
    let ms = |ns: u64| json!(ns as f64 / 1e6);
    let fields = json!({
        "measured_ms": ms(path.critical_path_ns()),
        "measured_kernel_sum_ms": ms(path.on_path_kernel_sum_ns),
        "all_rank_kernel_sum_ms": ms(path.all_rank_kernel_sum_ns),
        "critical_busy_ms": ms(path.critical_busy_ns),
        "collective_ms": ms(path.collective_ns),
        "collective_skew_ms": ms(path.collective_skew_ns),
        "idle_internal_ms": ms(path.idle_internal_ns),
        "idle_boundary_ms": ms(path.idle_boundary_ns),
        "wall_ms": ms(path.wall_ns),
        "hidden_same_stream_ms": ms(path.hidden_same_stream_ns),
        "hidden_cross_stream_ms": ms(path.hidden_cross_stream_ns),
        "hidden_under_collective_same_stream_ms": ms(path.hidden_under_collective_same_stream_ns),
        "hidden_under_collective_cross_stream_ms": ms(path.hidden_under_collective_cross_stream_ns),
        "pdl_wait_under_collective_ms": ms(path.pdl_wait_under_collective_ns),
        "critical_rank_switches": path.critical_rank_switches,
    });
    match fields {
        Value::Object(map) => map,
        _ => unreachable!(),
    }
}

/// One position's overlap with the rest of its devices, summed over its launches.
#[derive(Serialize)]
struct OverlapSummary {
    duration_ms: f64,
    overlap_ms: f64,
    overlap_pct: Option<f64>,
    same_stream_ms: f64,
    cross_stream_ms: f64,
}

fn overlap_summary(
    launches: &[KernelLaunch],
    overlaps: &[barrier::LaunchOverlap],
) -> OverlapSummary {
    let duration_ns: u64 = launches
        .iter()
        .map(|l| l.end_ns.saturating_sub(l.start_ns))
        .sum();
    let overlap_ns: u64 = overlaps.iter().map(|o| o.overlap_ns).sum();
    OverlapSummary {
        duration_ms: duration_ns as f64 / 1e6,
        overlap_ms: overlap_ns as f64 / 1e6,
        overlap_pct: ratio_pct(overlap_ns as f64, duration_ns as f64),
        same_stream_ms: overlaps.iter().map(|o| o.same_stream_ns).sum::<u64>() as f64 / 1e6,
        cross_stream_ms: overlaps.iter().map(|o| o.cross_stream_ns).sum::<u64>() as f64 / 1e6,
    }
}

/// Each track's own busy time, reported per device so a reader can see which
/// track the hidden time came from rather than only that some of it was hidden.
fn track_busy_ms(
    track_intervals: &BTreeMap<i64, BTreeMap<usize, Vec<(u64, u64)>>>,
) -> Vec<serde_json::Value> {
    let mut rows = Vec::new();
    for (device_id, tracks) in track_intervals {
        for (track_index, intervals) in tracks {
            rows.push(json!({
                "device_id": device_id,
                "track_index": track_index,
                "busy_union_ms": interval_union_ns(intervals) as f64 / 1e6,
                "kernel_launches": intervals.len(),
            }));
        }
    }
    rows
}

/// Sort and coalesce, dropping reversed intervals rather than trusting them.
fn merge_intervals(intervals: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut sorted: Vec<_> = intervals
        .iter()
        .copied()
        .filter(|(start, end)| end >= start)
        .collect();
    sorted.sort_unstable_by_key(|(start, end)| (*start, *end));
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(sorted.len());
    for (start, end) in sorted {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

fn interval_union_ns(intervals: &[(u64, u64)]) -> u64 {
    merge_intervals(intervals)
        .into_iter()
        .map(|(start, end)| end - start)
        .sum()
}

fn ratio_pct(delta: f64, reference: f64) -> Option<f64> {
    (reference.is_finite() && reference.abs() > 1e-12).then_some(delta / reference * 100.0)
}

fn fraction(part: f64, total: f64) -> Option<f64> {
    (total.is_finite() && total > 0.0).then_some(part / total)
}

fn signed_stats(samples: &[f64]) -> Value {
    let mut sorted: Vec<_> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    if sorted.is_empty() {
        return json!({"n": 0, "mean": null, "p50": null, "p90": null, "p99": null, "min": null, "max": null});
    }
    json!({
        "n": sorted.len(),
        "mean": sorted.iter().sum::<f64>() / sorted.len() as f64,
        "p50": percentile_sorted(&sorted, 50.0),
        "p90": percentile_sorted(&sorted, 90.0),
        "p99": percentile_sorted(&sorted, 99.0),
        "min": sorted.first(),
        "max": sorted.last(),
    })
}

fn definitions() -> Value {
    // Built from pairs: one `json!` literal this long exceeds the macro's
    // recursion limit.
    let pairs: &[(&str, &str)] = &[
        ("measured_ms", "the barrier-model critical path = critical_busy_ms + collective_ms. A synchronizing collective is a barrier; the windows between barriers are raced separately and each is won by the rank with the largest busy union in it, so a different rank can own each window. Every kernel and operation contribution adds to this value"),
        ("critical_busy_ms", "sum over segments of the winning rank's non-collective busy union, clipped to the segment"),
        ("collective_ms", "sum over barriers (maximal runs of consecutive synchronizing positions) of last-rank-exit minus last-rank-arrival, never starting before the previous barrier's exit"),
        ("collective_skew_ms", "sum over barriers of last arrival minus first arrival. Off the path: an early rank's wait coincides with the slow rank's busy time, which is already counted"),
        ("idle_internal_ms", "the segment winners' gaps between their first and last busy instant (launch gaps)"),
        ("idle_boundary_ms", "the segment winners' time before their first and after their last busy instant (the wait for the barrier)"),
        ("wall_ms", "last kernel end minus first kernel start over every rank = measured_ms + idle_internal_ms + idle_boundary_ms exactly. measured_gpu_cycle_ms - wall_ms is the inter-iteration gap, which can be negative when iterations overlap"),
        ("measured_kernel_sum_ms", "the segment winners' own launch durations clipped to their segments. critical_busy_ms = measured_kernel_sum_ms - hidden_same_stream_ms - hidden_cross_stream_ms exactly"),
        ("all_rank_kernel_sum_ms", "every launch on every rank, collectives included"),
        ("hidden_same_stream_ms", "winner launch time already covered by an earlier launch on the same stream (PDL). May include griddepcontrol.wait residency, i.e. launch latency hidden rather than compute overlapped"),
        ("hidden_cross_stream_ms", "winner launch time already covered by an earlier launch on another stream (multi-stream concurrency)"),
        ("hidden_under_collective_same_stream_ms", "non-collective launch time inside barrier windows on the last rank to leave, on the stream the collective ran on. Already inside collective_ms and not subtracted again"),
        ("hidden_under_collective_cross_stream_ms", "the same on other streams (compute overlapped with communication)"),
        ("pdl_wait_under_collective_ms", "every rank's non-collective launch time that started inside a collective on its own device and stream, up to that collective's end: a PDL dependent resident on griddepcontrol.wait while its rank spins at the barrier. Trimmed from the launch before the segment race, so it is not busy: the winner's window counts it as idle and it is off the path, like collective_skew_ms. Cross-stream launches are not trimmed. The per-kernel overlap diagnostic still reports it"),
        ("critical_rank_switches", "how many times the segment winner changes between consecutive non-empty segments"),
        ("critical_busy_ms_by_device", "each rank's share of critical_busy_ms, from the segments it won"),
        ("measured_track_busy", "per device and concurrent track, that track own busy union and launch count"),
        ("measured_kernel_overlap", "per position, summed over its launches: duration, overlap with the union of every other launch on the same device, and the same with only same-stream or only other-stream launches. A pair of overlapping launches reports the shared stretch on both sides, so these do not sum to any hidden total. same_stream_ms may be griddepcontrol.wait residency"),
        ("clock_offset_ns_by_node", "per peer node, nanoseconds subtracted from its timestamps to put it on the head node's clock; see clock_offset_source_by_node for which estimate was used; empty on one clock"),
        ("clock_offset_source_by_node", "per peer node, where its offset came from: iteration (median exit difference over this iteration's node-spanning synchronizing collectives, at least three), run_median (the iteration had too few such collectives or an implausible estimate, so the median of the per-iteration estimates over the whole capture was used), or none (no estimate, left unshifted)"),
        ("measured_busy_union_ms", "audit-only physical union of CUDA kernel intervals across every NSYS phase and rank; it is independent of the measured_ms path and is not the multiplier denominator"),
        ("total_simulated_ms", "timing-predict cost-tree total_time_ms (Sum/Max/Scale semantics preserved)"),
        ("relative_diff_pct", "(simulated - measured) / measured * 100; positive means overprediction"),
        ("comparison.signed_error_pct", "aggregate signed error = sum(simulated_ms - measured_ms) / sum(measured_ms) * 100. This is duration-weighted and is not the mean of per-iteration relative_diff_pct"),
        ("comparison.absolute_error_pct", "aggregate absolute error = sum(abs(simulated_ms - measured_ms)) / sum(measured_ms) * 100. This is duration-weighted and differs from the unweighted abs_relative_error_pct mean"),
        ("operation_impact_rank", "semantic operations ordered by descending aggregate absolute_error_ms, then operation name. Physical kernels and simulated slots are not forced into a false one-to-one join"),
        ("measured_gpu_cycle_ms", "CUPTI first-kernel start of the next valid measured iteration minus first-kernel start of this iteration; the final valid iteration has no cycle. Idle, collective skew, and the inter-iteration gap live here, not in measured_ms; the recommended_gpu_time_multiplier is the correction that spans them"),
        ("excluded_iterations", "one entry per measured step left out of every Check 1 statistic (no iteration row, no aggregate), with the evidence. reason incomplete_device_coverage: a DP rank ran the forward as a dummy, but its devices have no captured kernels, so the step's EP collectives cover fewer devices than the world size"),
        ("multiplier_excluded_iterations", "one entry per iteration left out of the pooled duty-cycle multiplier, with the evidence that excluded it. An iteration is excluded when measured_gpu_cycle_ms / measured_ms both exceeds 2.0 and is an Iglewicz-Hoaglin outlier within its own stage"),
        ("recommended_gpu_time_multiplier", "validated physical duty-cycle correction = Σ measured_gpu_cycle_ms / Σ measured_ms after the per-stage outlier screen. measured_ms is the barrier critical path (busy + collective) that timing-predict models. Null when the raw ratio is non-finite or below one"),
        ("raw_gpu_time_multiplier", "the physical duty-cycle ratio before validation; retained when no recommendation can safely be injected into simulation"),
        ("simulated_gpu_cycle_ms", "timing-predict total_time_ms multiplied by recommended_gpu_time_multiplier (the measured pooled duty-cycle correction), i.e. the kernel-only prediction scaled up to wall-clock"),
        ("gpu_cycle_relative_diff_pct", "(scaled timing-predict GPU cycle - measured GPU cycle) / measured GPU cycle * 100; positive means overprediction"),
        ("operation_measured_ms", "the operation's share of measured_ms: its positions' slices of each segment winner's busy union, plus its share of each barrier's net. A barrier spanning several operations divides its net by each operation's own last-arrival-to-last-exit extent, losing nothing to rounding"),
        ("operation_simulated_ms", "mapped sim leaf contribution after exact CostTree Sum/Scale/Max/overlap attribution; operation contributions plus unmapped critical-path leaves add to total_simulated_ms"),
        ("measured_kernel_duration_ms", "one position's share of measured_ms (see operation_measured_ms). on_path_kernel_ms is its segment winners' clipped durations; reduced_duration_ms is the per-occurrence cross-rank reduction (independent = slowest rank, synchronizing = max(end) - max(start)), kept for audit. rank_launches counts raw launches; replica_calls divides symmetric launches by captured device count"),
        ("cross_rank", "the mapping table's per-kernel class: synchronizing (a collective barrier) or independent; the analyzer places barriers from this, never from a category or name"),
        ("operation_ordinal", "zero-based occurrence of one semantic operation within a phase and device timeline. Rank-specific folded sequences join only when phase, operation, physical category, and this ordinal agree"),
        ("physical_kernels", "all physical inventory rows represented by one semantic occurrence, including each row's identity and the devices that launched it. Singular row and name fields remain for backward compatibility"),
        ("simulated_kernel_folded_ms", "one L1 leaf slot time multiplied by its exact CostTree Scale multiplicity"),
        ("simulated_kernel_context", "present only when a slot name is not unique, and then it is the shallowest CostTree label that separates this occurrence from its namesakes (for Qwen3.6, `GDN layer` vs `gated-GQA layer`). One worklet built once and compiled into several tree positions gives its slots identical names by design -- ownership resolves by name, so both nodes get the same operation -- and this is what a reader needs to tell two identical rows apart. It is display context, never a join key"),
        ("simulated_kernel_critical_path_ms", "the leaf's contribution to timing-predict total_time_ms after exact CostTree Sum/Scale/Max/overlap attribution; an exact Max tie selects the first child"),
        ("mapping_coverage", "duration/workload fraction assigned by embedded labels; unmatched entries stay explicit and are never filled with zero. Measured coverage is scored against measured_kernel_sum_ms, NOT the concurrency-deducted critical path, so a fully-labeled concurrent capture reports 100% rather than more"),
        ("measured_critical_path_fraction", "mapped contribution divided by the complete barrier critical path; reported separately from raw residency coverage"),
        ("sequences", "the labelled kernel programs as the labeler wrote them, still folded: a `repeat{n}` band is one layer repeated, not n rows. Joined to a breakdown by row_id, which is `sequence_id:expanded_ordinal`"),
        ("breakdown_detail.byte_ranges", "iteration_id -> [byte offset, byte length] into the sibling .jsonl.zst holding that iteration's measured and simulated kernel rows. The range is one zstd frame (`encoding: zstd-frames`) that decodes to decoded_lengths[iteration_id] bytes: one JSON object and its newline. The whole file is never needed at once, and `zstd -d` turns it into plain JSONL"),
    ];
    Value::Object(
        pairs
            .iter()
            .map(|(key, text)| ((*key).to_owned(), json!(text)))
            .collect(),
    )
}

/// Reason tag of [`incomplete_device_coverage`] exclusions.
const INCOMPLETE_DEVICE_COVERAGE: &str = "incomplete_device_coverage";

/// Whether a measured step lacks the kernels of a rank that took part in it.
///
/// Under data parallelism with expert parallelism every rank runs one forward
/// per global step; a rank with no scheduled work runs a dummy forward that
/// still joins the step's EP collectives, but opens no NVTX window, so the
/// parse attributes none of its kernels to the step. The measured side then
/// holds only part of the collective's participants: the barrier model sees
/// fewer devices than the world size and the step's measured time is not the
/// step the simulator predicts. Such a step is excluded (with the evidence)
/// rather than compared. A step with every device present, or a capture
/// without a labeled device population, is kept.
fn incomplete_device_coverage(
    measured_iter: &MeasuredIteration,
    world: Option<&BTreeSet<i64>>,
) -> Option<Value> {
    let world = world?;
    if measured_iter.dummy_dp_ranks.is_empty() {
        return None;
    }
    let present: BTreeSet<i64> = measured_iter
        .ranges
        .iter()
        .filter_map(|range| range.device_id)
        .collect();
    let absent: BTreeSet<i64> = world
        .iter()
        .copied()
        .filter(|device| !present.contains(device))
        .chain(measured_iter.devices_absent.iter().copied().filter(|d| world.contains(d)))
        .collect();
    if absent.is_empty() {
        return None;
    }
    let covered = world.len() - absent.len();
    Some(json!({
        "iteration": measured_iter.iteration,
        "reason": INCOMPLETE_DEVICE_COVERAGE,
        "detail": format!(
            "DP rank(s) {:?} ran this forward as a dummy but devices {:?} have no captured kernels, so its EP collectives cover {} of {} devices",
            measured_iter.dummy_dp_ranks, absent, covered, world.len()
        ),
        "dummy_dp_ranks": measured_iter.dummy_dp_ranks,
        "devices_absent": absent,
        "covered_devices": covered,
        "world_size": world.len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cost_tree::LeafDesc;

    fn record(value: Value) -> EncodedRecord {
        encode_record(serde_json::to_vec(&value).unwrap()).unwrap()
    }

    #[test]
    fn jsonl_shard_writer_records_seekable_frames() {
        let log_dir = tempfile::tempdir().unwrap();
        let mut writer = JsonlShardWriter::create(log_dir.path(), "rows.jsonl.zst").unwrap();
        let first = record(json!({"row": 1}));
        let second = record(json!({"row": 2, "wide": true}));
        let first_range = writer.write_record(&first).unwrap();
        let second_range = writer.write_record(&second).unwrap();
        let (file_name, path) = writer.finish(log_dir.path()).unwrap();

        let bytes = fs::read(path).unwrap();
        assert_eq!(bytes, [first.frame.as_slice(), &second.frame].concat());
        let decode = |(offset, length): (usize, usize), decoded_len: usize| {
            zstd::bulk::decompress(&bytes[offset..offset + length], decoded_len).unwrap()
        };
        assert_eq!(
            decode(first_range, first.decoded_len),
            b"{\"row\":1}\n".to_vec()
        );
        assert_eq!(
            decode(second_range, second.decoded_len),
            b"{\"row\":2,\"wide\":true}\n".to_vec()
        );
        // The concatenated frames are one stream of the plain JSONL.
        assert_eq!(
            zstd::stream::decode_all(bytes.as_slice()).unwrap(),
            b"{\"row\":1}\n{\"row\":2,\"wide\":true}\n".to_vec()
        );
        assert!(file_name.starts_with("rows."));
        assert!(file_name.ends_with(".zst"));

        // Re-emitting byte-identical content reuses the immutable generation.
        let mut same = JsonlShardWriter::create(log_dir.path(), "rows.jsonl.zst").unwrap();
        same.write_record(&first).unwrap();
        same.write_record(&second).unwrap();
        let (same_file_name, _) = same.finish(log_dir.path()).unwrap();
        assert_eq!(same_file_name, file_name);

        // Different content cannot overwrite the generation an old index names.
        let mut different = JsonlShardWriter::create(log_dir.path(), "rows.jsonl.zst").unwrap();
        different.write_record(&record(json!({"row": 3}))).unwrap();
        let (different_file_name, _) = different.finish(log_dir.path()).unwrap();
        assert_ne!(different_file_name, file_name);
        assert_eq!(
            fs::read(log_dir.path().join("payloads").join(file_name)).unwrap(),
            bytes
        );
    }

    #[test]
    fn failed_shard_generation_keeps_published_content_and_removes_its_temp() {
        let log_dir = tempfile::tempdir().unwrap();
        let payload_dir = log_dir.path().join("payloads");
        fs::create_dir_all(&payload_dir).unwrap();
        let published_path = payload_dir.join("rows.published.jsonl.zst");
        fs::write(&published_path, b"old generation\n").unwrap();

        let mut failed = JsonlShardWriter::create(log_dir.path(), "rows.jsonl.zst").unwrap();
        let temp_path = failed.temp_path.clone();
        failed
            .write_record(&record(json!({"partial": true})))
            .unwrap();
        drop(failed);

        assert_eq!(fs::read(published_path).unwrap(), b"old generation\n");
        assert!(!temp_path.exists());
    }

    #[test]
    fn parsed_trace_cache_reuses_success_and_does_not_cache_failure() {
        let log_dir = tempfile::tempdir().unwrap();
        let path = log_dir.path().join("parsed.json");

        fs::write(&path, b"not json").unwrap();
        assert!(parsed_trace(&path).is_err());

        fs::write(&path, br#"{"kernel_names":{},"iteration_details":[]}"#).unwrap();
        let first = parsed_trace(&path).unwrap();
        let second = parsed_trace(&path).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    fn test_leaf(name: &str) -> LeafDesc {
        LeafDesc {
            name: name.into(),
            kind: "test".into(),
            kernel_config: json!({"backends": []}),
        }
    }

    #[test]
    fn aggregate_error_keeps_cancellation_visible() {
        let mut aggregate = ComparisonAggregate::default();
        aggregate.record(10.0, 12.0);
        aggregate.record(10.0, 8.0);

        assert_eq!(aggregate.signed_error_ms, 0.0);
        assert_eq!(aggregate.absolute_error_ms, 4.0);
        assert_eq!(aggregate.to_json()["signed_error_pct"], json!(0.0));
        assert_eq!(aggregate.to_json()["absolute_error_pct"], json!(20.0));
    }

    #[test]
    fn critical_path_leaf_ms_preserves_sum_scale_and_max() {
        let manifest = Manifest {
            slots: vec![test_leaf("a"), test_leaf("b"), test_leaf("c")],
            // Sum(Leaf a, Scale{2}(Max(Leaf b, Leaf c))).
            nodes: vec![
                FlatCostNode::Sum { children: 1..3 },
                FlatCostNode::Leaf(0),
                FlatCostNode::Scale {
                    n: 2,
                    children: 3..4,
                },
                FlatCostNode::Max {
                    overlap: 2.0,
                    children: 4..6,
                },
                FlatCostNode::Leaf(1),
                FlatCostNode::Leaf(2),
            ],
            node_labels: vec![None; 6],
            contention_rule: cost_tree::ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        };

        // Root = 4 + 2 * (max(6, 10) / 2) = 14. Only c is critical.
        assert_eq!(
            critical_path_leaf_ms(&manifest, &[4.0, 6.0, 10.0]).unwrap(),
            vec![4.0, 0.0, 10.0]
        );
    }

    #[test]
    fn critical_path_leaf_ms_breaks_exact_max_tie_to_first_child() {
        let manifest = Manifest {
            slots: vec![test_leaf("rank0"), test_leaf("rank1")],
            nodes: vec![
                FlatCostNode::Max {
                    overlap: 1.0,
                    children: 1..3,
                },
                FlatCostNode::Leaf(0),
                FlatCostNode::Leaf(1),
            ],
            node_labels: vec![None; 3],
            contention_rule: cost_tree::ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        };

        assert_eq!(
            critical_path_leaf_ms(&manifest, &[5.0, 5.0]).unwrap(),
            vec![5.0, 0.0]
        );
    }

    #[test]
    fn a_shared_worklet_slot_is_qualified_by_the_label_that_separates_its_copies() {
        // One `moe.gemm` slot compiled under two labelled layer bodies, plus a
        // `gdn.gemm` that exists once. Shape:
        //   0 Sum <model>
        //     1 Sum <GDN layer> -> 3 gdn.gemm, 4 moe.gemm
        //     2 Sum <gated-GQA layer> -> 5 moe.gemm
        let manifest = Manifest {
            slots: vec![
                LeafDesc {
                    name: "gdn.gemm".into(),
                    kind: "single_gemm".into(),
                    kernel_config: json!({}),
                },
                LeafDesc {
                    name: "moe.gemm".into(),
                    kind: "grouped_gemm".into(),
                    kernel_config: json!({}),
                },
                LeafDesc {
                    name: "moe.gemm".into(),
                    kind: "grouped_gemm".into(),
                    kernel_config: json!({}),
                },
            ],
            nodes: vec![
                FlatCostNode::Sum { children: 1..3 },
                FlatCostNode::Sum { children: 3..5 },
                FlatCostNode::Sum { children: 5..6 },
                FlatCostNode::Leaf(0),
                FlatCostNode::Leaf(1),
                FlatCostNode::Leaf(2),
            ],
            node_labels: vec![
                Some("model".into()),
                Some("GDN layer".into()),
                Some("gated-GQA layer".into()),
                None,
                None,
                None,
            ],
            contention_rule: cost_tree::ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        };

        assert_eq!(
            slot_contexts(&manifest).unwrap(),
            vec![
                // unique name: nothing to disambiguate, so no noise added
                None,
                Some("GDN layer".to_owned()),
                Some("gated-GQA layer".to_owned()),
            ]
        );
    }

    #[test]
    fn slots_under_one_label_are_told_apart_by_their_layers() {
        let slot = LeafDesc {
            name: "unified.norm".into(),
            kind: "rms_norm".into(),
            kernel_config: json!({}),
        };
        let origin = |layers: &[u32]| cost_tree::SlotOrigin {
            call: "norm".into(),
            layers: layers.to_vec(),
            ..Default::default()
        };
        let manifest = Manifest {
            slots: vec![slot.clone(), slot],
            nodes: vec![
                FlatCostNode::Sum { children: 1..3 },
                FlatCostNode::Leaf(0),
                FlatCostNode::Leaf(1),
            ],
            node_labels: vec![None, Some("layer".into()), Some("layer".into())],
            contention_rule: cost_tree::ContentionRule::CURRENT,
            slot_origins: vec![origin(&[0]), origin(&[1, 2])],
        };
        let contexts = slot_contexts(&manifest).unwrap();
        assert_eq!(
            contexts,
            [
                Some("layers [0]".to_owned()),
                Some("layers [1, 2]".to_owned())
            ]
        );
    }

    #[test]
    fn interval_union_merges_overlap_across_phases() {
        assert_eq!(interval_union_ns(&[(10, 20), (15, 30), (40, 45)]), 25);
    }

    /// Two ranks of one kernel position, given as `(device, start, end)`.
    fn launches(rows: &[(i64, u64, u64)]) -> Vec<KernelLaunch> {
        rows.iter()
            .map(|(device_id, start_ns, end_ns)| KernelLaunch {
                device_id: *device_id,
                start_ns: *start_ns,
                end_ns: *end_ns,
                correlation_id: None,
                track_index: 0,
                stream_id: None,
            })
            .collect()
    }

    #[test]
    fn occurrence_independent_takes_slowest_rank_duration() {
        // Two ranks, unbalanced compute: the critical path is the slower one.
        assert_eq!(occurrence_ns(&launches(&[(0, 0, 3), (1, 0, 5)]), false), 5);
    }

    #[test]
    fn occurrence_synchronizing_drops_arrival_wait() {
        // rank0 launches at 0 and waits inside the barrier to 7; rank1 arrives
        // at 3 and the collective completes at 7. The barrier-to-done cost is
        // 7 - 3 = 4, not rank0's inflated 7 and not a summed union.
        assert_eq!(occurrence_ns(&launches(&[(0, 0, 7), (1, 3, 7)]), true), 4);
    }

    #[test]
    fn occurrence_synchronizing_keeps_imbalanced_bottleneck() {
        // Self-imbalanced all-to-all: rank1 arrives last (start 3) but rank0
        // moves the most data and ends last (9). max(end)-max(start)=9-3=6
        // keeps the bottleneck while still removing the arrival skew; a plain
        // min(duration)=min(9,6)=6 would only coincide here, and undercount if
        // the bottleneck rank were also the last to arrive.
        assert_eq!(occurrence_ns(&launches(&[(0, 0, 9), (1, 3, 9)]), true), 6);
    }

    #[test]
    fn occurrence_single_rank_is_identity() {
        assert_eq!(occurrence_ns(&launches(&[(0, 10, 25)]), false), 15);
        assert_eq!(occurrence_ns(&launches(&[(0, 10, 25)]), true), 15);
    }

    fn mapped_row(
        row_id: &str,
        kernel_launches: &[(i64, u64, u64)],
        synchronizing: bool,
    ) -> (String, IterationKernelAggregate) {
        mapped_named_row(row_id, "mapped_kernel", 7, kernel_launches, synchronizing)
    }

    fn mapped_named_row(
        row_id: &str,
        name: &str,
        name_id: u64,
        kernel_launches: &[(i64, u64, u64)],
        synchronizing: bool,
    ) -> (String, IterationKernelAggregate) {
        let kernel_launches = launches(kernel_launches);
        let device_ids = kernel_launches
            .iter()
            .map(|launch| launch.device_id)
            .collect::<BTreeSet<_>>();
        let physical_identity = PhysicalKernelIdentity {
            sequence_id: row_id.split('/').next().unwrap_or(row_id).into(),
            row_id: row_id.into(),
            name: name.into(),
            name_id,
            category: "test".into(),
        };
        (
            format!("forward/{row_id}"),
            IterationKernelAggregate {
                phase: "forward".into(),
                sequence_id: physical_identity.sequence_id.clone(),
                row_id: row_id.into(),
                name: name.into(),
                name_id,
                physical_kernel_names: BTreeSet::from([name.into()]),
                source_row_ids: BTreeSet::from([row_id.into()]),
                category: "test".into(),
                operation: Some("moe.combine".into()),
                synchronizing,
                first_start_ns: kernel_launches.iter().map(|launch| launch.start_ns).min(),
                launches: kernel_launches,
                device_ids: device_ids.clone(),
                physical_kernels: BTreeMap::from([(physical_identity, device_ids)]),
                ..Default::default()
            },
        )
    }

    #[test]
    fn synchronizing_occurrence_joins_folded_rank_sequences_before_reduction() {
        let rows = vec![
            mapped_row("sequence-a/0", &[(1, 0, 10), (3, 3, 10)], true),
            mapped_row("sequence-b/0", &[(0, 0, 10), (2, 4, 10)], true),
        ];

        let joined = join_mapped_occurrences(&rows).unwrap();

        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].1.device_ids, BTreeSet::from([0, 1, 2, 3]));
        assert_eq!(occurrence_ns(&joined[0].1.launches, true), 6);
    }

    #[test]
    fn independent_occurrence_joins_folded_rank_sequences_before_reduction() {
        let rows = vec![
            mapped_row("sequence-a/0", &[(1, 0, 10), (3, 0, 12)], false),
            mapped_row("sequence-b/0", &[(0, 0, 9), (2, 0, 11)], false),
        ];

        let joined = join_mapped_occurrences(&rows).unwrap();

        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].1.device_ids, BTreeSet::from([0, 1, 2, 3]));
        assert_eq!(occurrence_ns(&joined[0].1.launches, false), 12);
    }

    #[test]
    fn unmapped_collective_removes_arrival_wait_without_claiming_simulated_work() {
        let mut rows = vec![
            mapped_row("early/0", &[(1, 0, 3_000_010)], true),
            mapped_row("late/0", &[(0, 3_000_000, 3_000_011)], true),
        ];
        for (_, row) in &mut rows {
            row.operation = None;
            row.collective = Some("draft.embedding".into());
        }
        let joined = join_mapped_occurrences(&rows).unwrap();
        assert_eq!(joined.len(), 1);
        assert!(joined[0].1.operation.is_none());
        assert_eq!(occurrence_ns(&joined[0].1.launches, true), 11);
        assert_eq!(joined[0].1.source_row_ids.len(), 2);

        rows[1].1.collective = Some("draft.other".into());
        assert_eq!(join_mapped_occurrences(&rows).unwrap().len(), 2);
        rows[0].1.collective = None;
        rows[1].1.collective = None;
        assert_eq!(join_mapped_occurrences(&rows).unwrap().len(), 2);
    }

    #[test]
    fn occurrence_keeps_source_identity_and_adds_semantic_ordinal() {
        let joined = join_mapped_occurrences(&[mapped_row(
            "sequence-a/0",
            &[(0, 0, 10), (1, 0, 12)],
            false,
        )])
        .unwrap();

        assert_eq!(joined[0].0, "forward/moe.combine:0");
        assert_eq!(joined[0].1.sequence_id, "sequence-a");
        assert_eq!(joined[0].1.row_id, "sequence-a/0");
        assert_eq!(joined[0].1.operation_ordinal, Some(0));
    }

    #[test]
    fn occurrence_preserves_rank_specialized_physical_kernels() {
        let rows = vec![
            mapped_named_row(
                "sequence-a/0",
                "tuned_kernel_for_large_rank_shape",
                11,
                &[(1, 0, 10), (3, 0, 12)],
                false,
            ),
            mapped_named_row(
                "sequence-b/0",
                "tuned_kernel_for_small_rank_shape",
                12,
                &[(0, 0, 9), (2, 0, 11)],
                false,
            ),
        ];

        let joined = join_mapped_occurrences(&rows).unwrap();

        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].1.row_id, "logical/forward/moe.combine/test/0");
        assert_eq!(joined[0].1.sequence_id, "joined-rank-sequences");
        assert_eq!(joined[0].1.operation_ordinal, Some(0));
        assert_eq!(
            joined[0].1.physical_kernel_names,
            BTreeSet::from([
                "tuned_kernel_for_large_rank_shape".into(),
                "tuned_kernel_for_small_rank_shape".into(),
            ])
        );
        assert_eq!(
            joined[0].1.source_row_ids,
            BTreeSet::from(["sequence-a/0".into(), "sequence-b/0".into()])
        );
        assert_eq!(
            serde_json::to_value(physical_kernel_rows(&joined[0].1)).unwrap(),
            json!([
                {
                    "sequence_id": "sequence-a",
                    "row_id": "sequence-a/0",
                    "name": "tuned_kernel_for_large_rank_shape",
                    "name_id": 11,
                    "category": "test",
                    "device_ids": [1, 3],
                },
                {
                    "sequence_id": "sequence-b",
                    "row_id": "sequence-b/0",
                    "name": "tuned_kernel_for_small_rank_shape",
                    "name_id": 12,
                    "category": "test",
                    "device_ids": [0, 2],
                },
            ])
        );
        assert_eq!(occurrence_ns(&joined[0].1.launches, false), 12);
    }

    #[test]
    fn category_local_ordinals_do_not_shift_after_rank_specific_auxiliary_work() {
        let mut rank_0_main_0 = mapped_row("sequence-a/0", &[(0, 0, 5)], false);
        rank_0_main_0.1.category = "main".into();
        let mut rank_1_main_0 = mapped_row("sequence-b/0", &[(1, 0, 6)], false);
        rank_1_main_0.1.category = "main".into();
        let mut rank_0_aux = mapped_row("sequence-a/1", &[(0, 6, 8)], false);
        rank_0_aux.1.category = "auxiliary".into();
        let mut rank_0_main_1 = mapped_row("sequence-a/2", &[(0, 9, 14)], false);
        rank_0_main_1.1.category = "main".into();
        let mut rank_1_main_1 = mapped_row("sequence-b/1", &[(1, 9, 15)], false);
        rank_1_main_1.1.category = "main".into();

        let joined = join_mapped_occurrences(&[
            rank_0_main_0,
            rank_1_main_0,
            rank_0_aux,
            rank_0_main_1,
            rank_1_main_1,
        ])
        .unwrap();

        assert_eq!(joined.len(), 3);
        assert_eq!(joined[0].1.device_ids, BTreeSet::from([0, 1]));
        assert_eq!(joined[1].1.device_ids, BTreeSet::from([0]));
        assert_eq!(joined[2].1.device_ids, BTreeSet::from([0, 1]));
    }

    #[test]
    fn occurrence_rejects_incompatible_cross_rank_semantics() {
        let first = mapped_row("sequence-a/0", &[(1, 0, 10)], false);
        let incompatible = mapped_row("sequence-b/0", &[(0, 0, 9)], true);

        let error = match join_mapped_occurrences(&[first, incompatible]) {
            Ok(_) => panic!("incompatible mapped rows should be rejected"),
            Err(error) => error,
        };

        assert!(error
            .to_string()
            .contains("incompatible cross-rank semantics"));
    }

    #[test]
    fn occurrence_ordinal_keeps_repeated_collectives_separate() {
        let rows = vec![
            mapped_row("sequence-a/0", &[(1, 0, 10), (3, 3, 10)], true),
            mapped_row("sequence-b/0", &[(0, 0, 10), (2, 4, 10)], true),
            mapped_row("sequence-a/1", &[(1, 20, 30), (3, 22, 30)], true),
            mapped_row("sequence-b/1", &[(0, 20, 31), (2, 23, 31)], true),
        ];

        let joined = join_mapped_occurrences(&rows).unwrap();

        assert_eq!(joined.len(), 2);
        assert_eq!(occurrence_ns(&joined[0].1.launches, true), 6);
        assert_eq!(occurrence_ns(&joined[1].1.launches, true), 8);
    }

    #[test]
    fn pooled_multiplier_is_cycle_over_measured_path() {
        // Wall-clock cycle exceeds critical-path work by the duty-cycle factor.
        assert_eq!(pooled_gpu_time_multiplier(1200.0, 1000.0), 1.2);
        // No measured cycle (single-iteration capture) → identity, not a NaN.
        assert_eq!(pooled_gpu_time_multiplier(0.0, 0.0), 1.0);
    }

    fn coverage_iteration(devices: &[i64], dummy: &[i64], absent: &[i64]) -> MeasuredIteration {
        MeasuredIteration {
            iteration: 16,
            iteration_type: "prefill".into(),
            jit_module_loads: 0,
            jit_stall_ns: 0,
            dummy_dp_ranks: dummy.to_vec(),
            devices_absent: absent.to_vec(),
            ranges: devices
                .iter()
                .map(|&device| MeasuredRange {
                    device_id: Some(device),
                    phase: "forward".into(),
                    start_ns: 0,
                    end_ns: 100,
                    kernels: Vec::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn dummy_rank_without_captured_kernels_is_excluded_with_evidence() {
        let world: BTreeSet<i64> = (0..4).collect();
        let iteration = coverage_iteration(&[2, 3], &[0], &[0, 1]);
        let entry = incomplete_device_coverage(&iteration, Some(&world)).expect("excluded");
        assert_eq!(entry["iteration"], 16);
        assert_eq!(entry["reason"], INCOMPLETE_DEVICE_COVERAGE);
        assert_eq!(entry["devices_absent"], json!([0, 1]));
        assert_eq!(entry["covered_devices"], 2);
        assert_eq!(entry["world_size"], 4);
        assert_eq!(entry["dummy_dp_ranks"], json!([0]));
    }

    #[test]
    fn absent_devices_are_found_even_without_the_parse_field() {
        // An older parse without `devices_absent`: the missing devices still
        // follow from the ranges against the labeled population.
        let world: BTreeSet<i64> = (0..4).collect();
        let iteration = coverage_iteration(&[0, 1], &[1], &[]);
        let entry = incomplete_device_coverage(&iteration, Some(&world)).expect("excluded");
        assert_eq!(entry["devices_absent"], json!([2, 3]));
    }

    #[test]
    fn complete_or_non_dummy_steps_are_kept() {
        let world: BTreeSet<i64> = (0..4).collect();
        // Every device present, even with a dummy rank: its kernels were captured.
        assert!(incomplete_device_coverage(&coverage_iteration(&[0, 1, 2, 3], &[1], &[]), Some(&world)).is_none());
        // No dummy rank: a partial step is the union catalog's business, not this rule's.
        assert!(incomplete_device_coverage(&coverage_iteration(&[0, 1], &[], &[2, 3]), Some(&world)).is_none());
        // No labeled device population (single-device schema).
        assert!(incomplete_device_coverage(&coverage_iteration(&[0], &[1], &[1]), None).is_none());
    }

    #[test]
    fn gpu_cycles_use_chronological_first_kernel_boundaries() {
        let measured_iteration = |iteration, start_ns| MeasuredIteration {
            iteration,
            iteration_type: "decode".into(),
            jit_module_loads: 0,
            jit_stall_ns: 0,
            dummy_dp_ranks: Vec::new(),
            devices_absent: Vec::new(),
            ranges: vec![MeasuredRange {
                device_id: Some(0),
                phase: "forward".into(),
                start_ns,
                end_ns: start_ns + 100,
                kernels: vec![MeasuredKernel {
                    name_id: 1,
                    category: "gemm".into(),
                    start_ns,
                    end_ns: start_ns + 100,
                    correlation_id: None,
                    track_index: 0,
                    stream_id: None,
                }],
            }],
        };
        let iterations = vec![
            measured_iteration(9, 20_000_000),
            measured_iteration(7, 5_000_000),
            measured_iteration(8, 12_000_000),
        ];

        let cycles = measured_gpu_cycles_ms(&iterations).unwrap();

        assert_eq!(cycles[&7], 7.0);
        assert_eq!(cycles[&8], 8.0);
        assert!(!cycles.contains_key(&9));
    }

    #[test]
    fn repeat_expansion_preserves_embedded_label() {
        let kernel = LabeledKernel {
            name: "kernel".into(),
            suggested_category: "other".into(),
            label: EmbeddedLabel {
                status: "unmapped".into(),
                operation: None,
                simulated_slots: None,
                kernel_type: None,
                role: None,
                cross_rank: None,
                collective: None,
            },
        };
        let expanded = expand_nodes(&[ProgramNode::Repeat {
            repeat: RepeatNode {
                count: 3,
                body: RepeatBody {
                    kernels: vec![kernel],
                },
            },
        }])
        .unwrap();
        assert_eq!(expanded.len(), 3);
        assert!(expanded
            .iter()
            .all(|kernel| kernel.label.status == "unmapped"));
    }

    #[test]
    fn mapped_label_assigns_multiple_simulated_slots_once() {
        let label = EmbeddedLabel {
            status: "mapped".into(),
            operation: Some("attention".into()),
            simulated_slots: Some(vec!["attention.main".into(), "attention.combine".into()]),
            kernel_type: Some("attention".into()),
            role: Some("attention main and combine".into()),
            cross_rank: None,
            collective: None,
        };
        let mut operations = BTreeMap::new();
        let mut slots = BTreeMap::new();

        let operation = compile_label(&label, &mut operations, &mut slots).unwrap();

        assert_eq!(operation.as_deref(), Some("attention"));
        assert_eq!(
            operations["attention"].simulated_slots,
            ["attention.main", "attention.combine"]
        );
        assert_eq!(
            slots["attention.main"],
            BTreeSet::from(["attention".to_string()])
        );
        assert_eq!(
            slots["attention.combine"],
            BTreeSet::from(["attention".to_string()])
        );
    }
    /// One-kernel `forward` sequence carrying an unmapped label, which is
    /// enough to exercise the inventory's device/iteration bookkeeping.
    fn folded_sequence(sequence_id: &str, assignment: serde_json::Value) -> serde_json::Value {
        let mut sequence = json!({
            "sequence_id": sequence_id,
            "expanded_kernel_count": 1,
            "program": [{"kernels": [{
                "name": format!("{sequence_id}_kernel"),
                "suggested_category": "compute",
                "label": {"status": "unmapped"},
            }]}],
        });
        let object = sequence.as_object_mut().unwrap();
        for (key, value) in assignment.as_object().unwrap() {
            object.insert(key.clone(), value.clone());
        }
        sequence
    }

    fn inventory_doc(
        schema_version: u32,
        device_metadata: serde_json::Value,
        sequences: Vec<serde_json::Value>,
    ) -> FoldedSequenceDoc {
        let mut doc = json!({
            "schema_version": schema_version,
            "encoding": "folded-v1",
            "phases": {"forward": {"unique_sequences": sequences}},
        });
        let object = doc.as_object_mut().unwrap();
        for (key, value) in device_metadata.as_object().unwrap() {
            object.insert(key.clone(), value.clone());
        }
        serde_json::from_value(doc).unwrap()
    }

    #[test]
    fn sequence_catalog_keeps_programs_only_in_the_seekable_shard() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("sequences.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&json!({
                "schema_version": 5,
                "encoding": "folded-v2",
                "folding_policy": {"kind": "exact_contiguous_repeat"},
                "device_ids": [0],
                "representative_device_id": 0,
                "phases": {"forward": {"unique_sequences": [{
                    "sequence_id": "sequence_a",
                    "expanded_kernel_count": 2,
                    "occurrences": [{"device_id": 0, "iterations": [7]}],
                    "tracks": [
                        {"track_index": 0, "stream_role": "primary", "kernel_count": 1,
                         "program": [{"kernels": [{"name": "main"}]}]},
                        {"track_index": 1, "stream_role": "concurrent", "kernel_count": 1,
                         "program": [{"kernels": [{"name": "side"}]}]},
                    ],
                }]}}
            }))
            .unwrap(),
        )
        .unwrap();
        let totals = BTreeMap::from([(("forward".into(), "sequence_a".into()), 12.5)]);

        let (catalog, detail, shard) = sequence_catalog(&path, &totals).unwrap();

        let summary = &catalog["phases"]["forward"]["unique_sequences"][0];
        assert_eq!(summary["total_ms"], 12.5);
        assert_eq!(summary["tracks"].as_array().unwrap().len(), 2);
        assert!(summary.get("program").is_none());
        assert!(summary["tracks"][0].get("program").is_none());
        let range = detail["byte_ranges"]["forward"]["sequence_a"]
            .as_array()
            .unwrap();
        let offset = range[0].as_u64().unwrap() as usize;
        let length = range[1].as_u64().unwrap() as usize;
        let selected: Value = serde_json::from_slice(&shard[offset..offset + length]).unwrap();
        assert_eq!(selected["phase"], "forward");
        assert_eq!(
            selected["tracks"][1]["program"][0]["kernels"][0]["name"],
            "side"
        );
    }

    #[test]
    fn schema_four_keeps_each_device_on_its_own_sequence() {
        // Data parallelism: device 0 and device 1 run different kernel
        // sequences in the same iteration. Both labeling decisions survive.
        let inventory = compile_inventory(inventory_doc(
            4,
            json!({"device_ids": [0, 1]}),
            vec![
                folded_sequence(
                    "sequence_aaa",
                    json!({"occurrences": [{"device_id": 0, "iterations": [7]}]}),
                ),
                folded_sequence(
                    "sequence_bbb",
                    json!({"occurrences": [{"device_id": 1, "iterations": [7]}]}),
                ),
            ],
        ))
        .unwrap();

        let phase = &inventory.phases["forward"];
        assert_eq!(
            phase.sequences[phase.sequence_by_position[&(Some(0), 7)]].sequence_id,
            "sequence_aaa"
        );
        assert_eq!(
            phase.sequences[phase.sequence_by_position[&(Some(1), 7)]].sequence_id,
            "sequence_bbb"
        );
        assert_eq!(inventory.representative_device_id, None);
    }

    #[test]
    fn schema_three_labels_stay_device_agnostic() {
        // The pre-DP shape: one decision per iteration, shared by every rank.
        let inventory = compile_inventory(inventory_doc(
            3,
            json!({"device_ids": [0, 1], "representative_device_id": 0}),
            vec![folded_sequence("sequence_aaa", json!({"iterations": [7]}))],
        ))
        .unwrap();

        let phase = &inventory.phases["forward"];
        assert_eq!(phase.sequence_by_position.get(&(Some(0), 7)), None);
        assert_eq!(phase.sequence_by_position[&(None, 7)], 0);
    }

    #[test]
    fn schema_four_rejects_a_representative_device() {
        // A union catalog has no representative: ranks may disagree.
        let error = compile_inventory(inventory_doc(
            4,
            json!({"device_ids": [0, 1], "representative_device_id": 0}),
            vec![folded_sequence(
                "sequence_aaa",
                json!({"occurrences": [{"device_id": 0, "iterations": [7]}]}),
            )],
        ))
        .map(|_| ())
        .unwrap_err();
        assert!(
            error.to_string().contains("representative device"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn schema_four_rejects_device_agnostic_iterations() {
        let error = compile_inventory(inventory_doc(
            4,
            json!({"device_ids": [0]}),
            vec![folded_sequence("sequence_aaa", json!({"iterations": [7]}))],
        ))
        .map(|_| ())
        .unwrap_err();
        assert!(
            error.to_string().contains("must carry occurrences"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn schema_four_rejects_two_sequences_for_one_device_iteration() {
        let error = compile_inventory(inventory_doc(
            4,
            json!({"device_ids": [0]}),
            vec![
                folded_sequence(
                    "sequence_aaa",
                    json!({"occurrences": [{"device_id": 0, "iterations": [7]}]}),
                ),
                folded_sequence(
                    "sequence_bbb",
                    json!({"occurrences": [{"device_id": 0, "iterations": [7]}]}),
                ),
            ],
        ))
        .map(|_| ())
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("assigns iteration 7 twice on device 0"),
            "unexpected error: {error}"
        );
    }

    fn duty_sample(
        iteration: u64,
        stage: &str,
        cycle_ms: f64,
        measured_ms: f64,
    ) -> DutyCycleSample {
        DutyCycleSample {
            iteration,
            stage: stage.into(),
            measured_gpu_cycle_ms: Some(cycle_ms),
            measured_ms,
            measured_busy_union_ms: measured_ms,
            jit_stall_ms: 0.0,
            jit_module_loads: 0,
        }
    }

    /// A stage of steady iterations plus `factor` on one of them.
    fn duty_stage(
        stage: &str,
        first_id: u64,
        steady: f64,
        spike: Option<f64>,
    ) -> Vec<DutyCycleSample> {
        let mut samples: Vec<DutyCycleSample> = (0..12)
            .map(|index| {
                // Vary slightly so the MAD is nonzero, as a real capture's is.
                let jitter = 1.0 + (index % 3) as f64 * 0.001;
                duty_sample(first_id + index, stage, steady * jitter, 1.0)
            })
            .collect();
        if let Some(factor) = spike {
            samples.push(duty_sample(first_id + 100, stage, factor, 1.0));
        }
        samples
    }

    #[test]
    fn the_screen_drops_only_a_stage_outlier_that_also_clears_the_factor_floor() {
        let mut samples = duty_stage("decode", 0, 1.04, Some(9.0));
        samples.extend(duty_stage("mixed", 200, 1.30, None));

        let (excluded, sum_cycle, sum_measured) = screen_duty_cycle_outliers(&samples);

        assert_eq!(
            excluded
                .iter()
                .map(|row| row["iteration"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            vec![100]
        );
        // Everything else pooled: 24 steady samples, none of them dropped.
        assert_eq!(sum_measured, 24.0);
        assert!((sum_cycle - (12.0 * 1.04 + 12.0 * 1.30) * 1.001).abs() < 0.05);
    }

    #[test]
    fn a_tight_stage_does_not_lose_iterations_to_a_huge_z_alone() {
        // A near-deterministic decode population: MAD is ~1e-3, so a 1.3 factor
        // scores z in the hundreds. It is still only 1.3x, so it stays. This is
        // the case the factor floor exists for; the capture that motivated the
        // screen had 908 such iterations.
        let mut samples = duty_stage("decode", 0, 1.04, None);
        samples.push(duty_sample(500, "decode", 1.30, 1.0));

        let (excluded, _, sum_measured) = screen_duty_cycle_outliers(&samples);

        assert!(excluded.is_empty());
        assert_eq!(sum_measured, 13.0);
    }

    #[test]
    fn stages_are_screened_against_their_own_centre_not_a_pooled_one() {
        // Pooled, the 12 mixed iterations at 1.30 would be extreme against a
        // decode-dominated median of 1.04. Stratified, they are the norm.
        let mut samples = duty_stage("decode", 0, 1.04, None);
        samples.extend(duty_stage("mixed", 200, 3.00, None));

        let (excluded, _, sum_measured) = screen_duty_cycle_outliers(&samples);

        assert!(
            excluded.is_empty(),
            "stratified screen must keep both modes"
        );
        assert_eq!(sum_measured, 24.0);
    }

    #[test]
    fn a_stage_too_small_to_characterize_is_never_screened() {
        let samples = vec![
            duty_sample(0, "mixed", 1.0, 1.0),
            duty_sample(1, "mixed", 1.0, 1.0),
            duty_sample(2, "mixed", 50.0, 1.0),
        ];

        let (excluded, _, sum_measured) = screen_duty_cycle_outliers(&samples);

        assert!(excluded.is_empty());
        assert_eq!(sum_measured, 3.0);
    }

    #[test]
    fn an_excluded_row_carries_the_evidence_including_a_cause_it_did_not_use() {
        let mut samples = duty_stage("mixed", 0, 1.28, None);
        samples.push(DutyCycleSample {
            iteration: 64,
            stage: "mixed".into(),
            measured_gpu_cycle_ms: Some(1813.8),
            measured_ms: 45.21,
            measured_busy_union_ms: 99.0,
            jit_stall_ms: 1589.57,
            jit_module_loads: 6,
        });

        let (excluded, _, _) = screen_duty_cycle_outliers(&samples);

        assert_eq!(excluded.len(), 1);
        let row = &excluded[0];
        assert_eq!(row["iteration"], 64);
        assert_eq!(row["stage"], "mixed");
        assert_eq!(row["jit_module_loads"], 6);
        assert_eq!(row["jit_stall_ms"], 1589.57);
        assert_eq!(row["measured_ms"], 45.21);
        assert_eq!(row["measured_busy_union_ms"], 99.0);
        assert!((row["duty_cycle_factor"].as_f64().unwrap() - 1813.8 / 45.21).abs() < 1e-9);
        assert!(row["modified_z_score"].as_f64().unwrap() > 3.5);
    }

    #[test]
    fn an_iteration_without_a_measured_cycle_neither_pools_nor_screens() {
        let mut samples = duty_stage("decode", 0, 1.04, None);
        samples.push(DutyCycleSample {
            iteration: 999,
            stage: "decode".into(),
            measured_gpu_cycle_ms: None,
            measured_ms: 7.0,
            measured_busy_union_ms: 7.0,
            jit_stall_ms: 0.0,
            jit_module_loads: 0,
        });

        let (excluded, _, sum_measured) = screen_duty_cycle_outliers(&samples);

        assert!(excluded.is_empty());
        assert_eq!(sum_measured, 12.0);
    }

    #[test]
    fn invalid_duty_cycle_ratio_does_not_become_a_recommendation() {
        let (recommended, reason) = duty_cycle_recommendation(0.9812);

        assert_eq!(recommended, None);
        assert!(reason.unwrap().contains("0.9812"));
    }

    #[test]
    fn valid_duty_cycle_ratio_is_recommended_unchanged() {
        let (recommended, reason) = duty_cycle_recommendation(1.2);

        assert_eq!(recommended, Some(1.2));
        assert_eq!(reason, None);
    }
}
