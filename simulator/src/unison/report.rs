//! Reads a recording: consistency checks, each program's memory timeline, and the resident account.
//!
//! Dimensions that change per iteration (`RowCountSource`) become bytes on one concrete [`IterationBatch`].
//!
//! The memory timeline ([`program_memory`]) puts a program's calls in recording order; a tensor lives from the call that writes it to the
//! last call that reads it. That only holds for sequential programs, and [`MemoryAccuracy`] in the result says which kind it is:
//! - sequential (only op calls, `dsl::in_layer` and `dsl::include_cost_if`, such as the three programs of llama3_dense_tp_train):
//!   reliable;
//! - with `dsl::when`: the calls of exclusive branches are all on the timeline, so both branches' tensors count (too high);
//! - with `dsl::if_else` or `dsl::select`: the join's storage is looked up only on the when_true side (`Recording::storage_of`), so the when_false tensor
//!   no longer counts as in use after the join (too low);
//! - with `dsl::per_rank` / `dsl::per_rank_with_local_batch`: all ranks' calls share one timeline, which is no single GPU's memory;
//! - with `dsl::start_async`: calls on async streams sit between compute calls in recording order, and tensors alive at the same time as
//!   compute are not added up (too low).
//!
//! Programs with any of the last four are marked approximate, with the reasons.
//!
//! The account by time ([`scheduled_memory`]) uses the times of
//! [`CompiledProgram::schedule`](crate::unison::compile::CompiledProgram::schedule): a tensor is allocated when the call that produces it
//! starts and freed when the last call that reads or writes it ends, on any stream. Tensors alive on two streams at once therefore add
//! up, and a program with only sequential calls and start_async / wait is reliable. Fragmentation of the PyTorch caching allocator and
//! its pools per stream (`record_stream`) are not counted.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::timing::bridge::DType;
use crate::unison::batch::IterationBatch;
use crate::unison::compile::ScheduleResult;
use crate::unison::dsl::{async_scope_of, strip_layer_prefix, CallKind, Extent, RecordedCall, Recording, Scope, Tensor, TensorInfo, TensorKind, View};

/// The bytes of a tensor that owns its storage, or None when the deployment did not give its row count.
pub fn value_bytes(value: &TensorInfo, batch: &IterationBatch) -> Option<u64> {
    let elements: u64 = value.shape.iter().map(|extent| extent.resolve(batch).map(u64::from)).product::<Option<u64>>()?;
    Some(data_bytes(elements, value.dtype))
}

/// The bytes of `elements` values, two 4-bit values to a byte ([`DType::size_bytes`] rounds those up to a byte each). The scales of a
/// block format are a storage of their own ([`crate::unison::dsl::AttachedBuffer`]).
fn data_bytes(elements: u64, dtype: DType) -> u64 {
    match dtype {
        DType::Int4 | DType::Nvfp4E2m1 | DType::Mxfp4E2m1 => elements.div_ceil(2),
        _ => elements * u64::from(dtype.size_bytes()),
    }
}

/// The bytes of each storage, and the names of those with an unknown row count (sorted).
fn known_bytes<'a>(recording: &Recording, storages: impl Iterator<Item = &'a Tensor>, batch: &IterationBatch) -> (HashMap<Tensor, u64>, Vec<String>) {
    let (mut bytes, mut unknown) = (HashMap::new(), Vec::new());
    for &storage in storages {
        let value = recording.tensor_info(storage);
        match value_bytes(value, batch) {
            Some(size) => { bytes.insert(storage, size); }
            None => unknown.push(value.name.clone()),
        }
    }
    unknown.sort();
    (bytes, unknown)
}

// ───────────────────────── Relations between programs ─────────────────────────

/// The tensors in a program's output ports, by storage. All ports when port is None.
fn output_storages(recording: &Recording, program: usize, port: Option<&str>) -> HashSet<Tensor> {
    recording.programs[program]
        .output_ports
        .iter()
        .filter(|(name, _)| port.is_none_or(|port| port == name))
        .flat_map(|(_, values)| values.iter().map(|value| recording.storage_of(*value)))
        .collect()
}

/// The program whose stash this one reads, which is its forward. None for one that reads no stash (forward, optimizer).
fn forward_of(recording: &Recording, program: usize) -> Option<usize> {
    let read: HashSet<Tensor> = recording.calls.iter().filter(|call| call.program_index == program)
        .flat_map(|call| call.reads.iter().map(|read| recording.storage_of(*read))).collect();
    (0..recording.programs.len())
        .find(|other| *other != program && !output_storages(recording, *other, Some("stash")).is_disjoint(&read))
}

// ───────────────────────── Consistency checks ─────────────────────────

pub struct CheckResult {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

pub fn check(recording: &Recording) -> CheckResult {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut read_storages: HashSet<Tensor> = HashSet::new();
    let mut read_by_other_program: HashSet<Tensor> = HashSet::new();

    // A program gets another program's tensors only through output ports. Resident tensors (parameters, gradient buffers, optimizer
    // state) belong to no program and anyone may read them.
    for call in &recording.calls {
        for read in &call.reads {
            let storage = recording.storage_of(*read);
            read_storages.insert(storage);
            if let Some(producer) = recording.tensor_info(storage).program_index {
                if producer != call.program_index {
                    read_by_other_program.insert(storage);
                    if !output_storages(recording, producer, None).contains(&storage) {
                        errors.push(format!("program {}: {} reads, from program {}, {}, which is not in that program's output ports",
                            recording.programs[call.program_index].name, call.name, recording.programs[producer].name,
                            recording.tensor_info(storage).name));
                    }
                }
            }
        }
    }

    // A backward writes each parameter's gradient once: every parameter its forward reads has exactly one write in it that turns
    // gradients into a parameter gradient (reads a gradient, writes the buffer). Gradient communication only moves the buffer in place
    // and does not count.
    for backward in 0..recording.programs.len() {
        let Some(forward) = forward_of(recording, backward) else { continue };
        let parameters: BTreeSet<Tensor> = recording.calls.iter().filter(|call| call.program_index == forward)
            .flat_map(|call| call.reads.iter().copied())
            .filter(|read| recording.tensor_info(*read).kind == TensorKind::Parameter)
            .collect();
        let mut gradient_write_count: HashMap<Tensor, usize> = HashMap::new();
        for call in recording.calls.iter().filter(|call| call.program_index == backward) {
            let reads_gradient = call.reads.iter().any(|read| recording.tensor_info(*read).is_gradient);
            for written in &call.writes {
                if let (TensorKind::ParameterGradient { parameter }, true) = (recording.tensor_info(*written).kind, reads_gradient) {
                    *gradient_write_count.entry(parameter).or_default() += 1;
                }
            }
        }
        for parameter in &parameters {
            let count = gradient_write_count.get(parameter).copied().unwrap_or(0);
            if count != 1 {
                errors.push(format!("{}: parameter {} has {count} gradient writes (expected 1)", recording.programs[backward].name, recording.tensor_info(*parameter).name));
            }
        }
    }

    // A program with gradient inputs that reads no forward's stash would not be recognized as a backward, and the check above would miss
    // it. A program that contains its own forward (forward + backward of several micro-batches, as in GLM's train_step: it has calls that
    // read parameters but no gradient) is fine: its gradients come from that forward. The per-parameter check does not cover such a
    // program; the separate forward / backward programs do.
    for program in 0..recording.programs.len() {
        let has_gradient_port = recording.tensors.iter()
            .any(|value| value.program_index == Some(program) && value.kind == TensorKind::InputPort && value.is_gradient);
        let has_own_forward = recording.calls.iter().filter(|call| call.program_index == program).any(|call| {
            call.reads.iter().any(|read| recording.tensor_info(*read).kind == TensorKind::Parameter)
                && !call.reads.iter().any(|read| recording.tensor_info(*read).is_gradient)
        });
        if has_gradient_port && forward_of(recording, program).is_none() && !has_own_forward {
            errors.push(format!("program {} has gradient inputs but reads no forward's stash", recording.programs[program].name));
        }
    }

    // Gradients computed and never used.
    let all_outputs: HashSet<Tensor> = (0..recording.programs.len()).flat_map(|program| output_storages(recording, program, None)).collect();
    for (index, value) in recording.tensors.iter().enumerate() {
        let id = Tensor(index);
        if value.is_gradient && value.view.is_none() && value.kind == TensorKind::Activation
            && !read_storages.contains(&id) && !all_outputs.contains(&id)
        {
            errors.push(format!("gradient {} is not read by any call", value.name));
        }
    }

    // Async streams: a call on the default stream that reads what an async call wrote, without an earlier wait for that handle, is a race
    // (CUDA does not synchronize two streams). An async call reading the default stream's tensors needs no wait: they were written before
    // it started. Waiting for a handle also covers the earlier handles of its stream, which runs in order. A handle without calls (such
    // as a group of one rank, where no communication launches) does not count as started. A handle not awaited by the end of the program
    // is a warning: the next program cannot tell whether it is done.
    for program in 0..recording.programs.len() {
        let mut pending_writer: HashMap<Tensor, (usize, String)> = HashMap::new();
        let mut waited: HashSet<usize> = HashSet::new();
        let mut issued: Vec<(usize, String)> = Vec::new();
        for call in recording.calls.iter().filter(|call| call.program_index == program) {
            if let CallKind::Wait { handle_id } = call.kind {
                // A stream runs in the order of the starts, so waiting for a handle also waits for the earlier ones on its stream.
                if let Some((_, stream)) = issued.iter().find(|(issued_id, _)| *issued_id == handle_id) {
                    let stream = stream.clone();
                    waited.extend(issued.iter().filter(|(issued_id, issued_stream)| *issued_id <= handle_id && *issued_stream == stream)
                        .map(|(issued_id, _)| *issued_id));
                }
                continue;
            }
            match async_scope_of(call) {
                None => {
                    for read in &call.reads {
                        let storage = recording.storage_of(*read);
                        if let Some((handle_id, stream)) = pending_writer.get(&storage) {
                            if !waited.contains(handle_id) {
                                errors.push(format!("program {}: {} (default stream) reads {}, written by an async call on stream {stream} (handle #{handle_id}), \
                                    without an earlier wait for this handle", recording.programs[program].name, describe_call_name(call),
                                    recording.tensor_info(storage).name));
                            }
                        }
                    }
                    for written in &call.writes {
                        pending_writer.remove(&recording.storage_of(*written));
                    }
                }
                Some((handle_id, stream)) => {
                    if !issued.iter().any(|(issued_id, _)| *issued_id == handle_id) {
                        issued.push((handle_id, stream.to_string()));
                    }
                    for written in &call.writes {
                        pending_writer.insert(recording.storage_of(*written), (handle_id, stream.to_string()));
                    }
                }
            }
        }
        for (handle_id, stream) in issued.iter().filter(|(handle_id, _)| !waited.contains(handle_id)) {
            warnings.push(format!("program {} ends without a wait on stream {stream} for handle #{handle_id}", recording.programs[program].name));
        }
    }

    // Stashed tensors that nobody reads.
    for program in 0..recording.programs.len() {
        for storage in output_storages(recording, program, Some("stash")) {
            if !read_by_other_program.contains(&storage) {
                warnings.push(format!("the stash of {} has {}, but backward does not read it", recording.programs[program].name, recording.tensor_info(storage).name));
            }
        }
    }
    CheckResult { errors, warnings }
}

/// The call's name with its layer number, without the program's name.
pub fn describe_call_name(call: &RecordedCall) -> String {
    let in_layer = match call.layer_index {
        Some(layer) => format!("layers.{layer}.{}", call.name),
        None => call.name.clone(),
    };
    match call.micro_batch_index {
        Some(micro_batch_index) => format!("micro_batch.{micro_batch_index}.{in_layer}"),
        None => in_layer,
    }
}

// ───────────────────────── Memory ─────────────────────────

pub fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Whether the memory timeline is reliable for this program (the rules are in the module comment).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryAccuracy {
    /// Sequential: recording order is execution order, and the peak is reliable.
    Reliable,
    /// The program has structures the timeline does not model. Each reason names one and how it is off.
    Approximate { reasons: Vec<String> },
}

impl fmt::Display for MemoryAccuracy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryAccuracy::Reliable => write!(formatter, "reliable (a sequential program, or scheduled by stream)"),
            MemoryAccuracy::Approximate { reasons } => write!(formatter, "approximate: {}", reasons.join("; ")),
        }
    }
}

/// Looks for structures the timeline does not model: `dsl::when`, `dsl::select`, `dsl::per_rank`, `dsl::start_async`.
pub fn memory_accuracy(recording: &Recording, program: usize) -> MemoryAccuracy {
    let calls: Vec<_> = recording.calls.iter().filter(|call| call.program_index == program).collect();
    let has_when = calls.iter().any(|call| !call.predicates.is_empty());
    let has_select = calls.iter()
        .flat_map(|call| call.reads.iter().chain(&call.writes))
        .any(|value| passes_through_select(recording, *value));
    let has_per_rank = calls.iter().any(|call| call.scopes.iter().any(|scope| matches!(scope, Scope::Rank { .. })));
    let has_async = calls.iter().any(|call| async_scope_of(call).is_some());
    let mut reasons = Vec::new();
    if has_when {
        reasons.push("uses dsl::when: the calls of exclusive branches are all on the timeline, so the tensors of both branches count".to_string());
    }
    if has_select {
        reasons.push("uses dsl::select: the join's storage is looked up only on the when_true side, so the when_false tensors do not count after it".to_string());
    }
    if has_per_rank {
        reasons.push("uses dsl::per_rank: all ranks' calls share one timeline, which is not the memory of one GPU".to_string());
    }
    if has_async {
        reasons.push("uses dsl::start_async: calls on async streams sit between compute calls in recording order, and tensors alive at the same time as compute are not added up; use scheduled_memory".to_string());
    }
    if reasons.is_empty() { MemoryAccuracy::Reliable } else { MemoryAccuracy::Approximate { reasons } }
}

/// Whether the account by time is reliable. It does not depend on recording order, so the async reason does not apply; those for
/// `dsl::when`, `dsl::select` and `dsl::per_rank` (the ranks' tensors pile up) have nothing to do with order and stay.
fn scheduled_memory_accuracy(recording: &Recording, program: usize) -> MemoryAccuracy {
    match memory_accuracy(recording, program) {
        MemoryAccuracy::Reliable => MemoryAccuracy::Reliable,
        MemoryAccuracy::Approximate { reasons } => {
            let kept: Vec<String> = reasons.into_iter()
                .filter(|reason| !reason.starts_with("uses dsl::start_async"))
                .collect();
            if kept.is_empty() { MemoryAccuracy::Reliable } else { MemoryAccuracy::Approximate { reasons: kept } }
        }
    }
}

impl MemoryAccuracy {
    fn with_unknown_sizes(self, unknown: &[String]) -> Self {
        if unknown.is_empty() {
            return self;
        }
        let mut reasons = match self {
            MemoryAccuracy::Reliable => Vec::new(),
            MemoryAccuracy::Approximate { reasons } => reasons,
        };
        reasons.push(format!("{} tensors have no row count on this batch and are not counted: {}", unknown.len(), unknown.join(", ")));
        MemoryAccuracy::Approximate { reasons }
    }
}

/// Whether this tensor, or a view underneath it, is the join of a select.
fn passes_through_select(recording: &Recording, id: Tensor) -> bool {
    match &recording.tensor_info(id).view {
        None => false,
        Some(View::Select { .. }) => true,
        Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base, .. }) => passes_through_select(recording, *base),
    }
}

pub struct ProgramMemory {
    /// Whether the result is reliable: approximate, with reasons, if the program has when / select / per_rank / start_async.
    pub accuracy: MemoryAccuracy,
    pub peak: u64,
    /// The call at the peak, an index into `recording.calls`.
    pub peak_call: usize,
    /// Storage in use at the peak: (name, bytes, whether it comes from another program).
    pub live_at_peak: Vec<(String, u64, bool)>,
}

/// One program's own timeline. A tensor it allocates lives from the call that writes it to the last call that reads it or a view of it;
/// one handed to later programs lives to the end; one from another program (stash, port) from the start to its last read. Resident
/// tensors are not counted. Reliable only for sequential programs: see the module comment and `accuracy` in the result.
pub fn program_memory(recording: &Recording, program: usize, batch: &IterationBatch) -> ProgramMemory {
    let timeline = usage_timeline(recording, program, batch);
    let (peak_position, _) = timeline.usage.iter().copied().enumerate().max_by_key(|(_, bytes)| *bytes).unwrap();
    memory_at(recording, program, &timeline, peak_position)
}

/// [`program_memory`] with the peak only among the calls of layer layer_index, for example to see how many layers' full weights are alive
/// with FSDP prefetch. The whole program's peak may be outside the layers, such as at lm_head's logits.
pub fn layer_memory(recording: &Recording, program: usize, layer_index: usize, batch: &IterationBatch) -> ProgramMemory {
    let timeline = usage_timeline(recording, program, batch);
    let (peak_position, _) = timeline.usage.iter().copied().enumerate()
        .filter(|(position, _)| recording.calls[timeline.calls[*position]].layer_index == Some(layer_index))
        .max_by_key(|(_, bytes)| *bytes)
        .unwrap_or_else(|| panic!("program {} has no calls in layer {layer_index}", recording.programs[program].name));
    memory_at(recording, program, &timeline, peak_position)
}

/// Storage in use at call call_index (an index into `recording.calls`): (name, bytes, whether from another program), largest first.
pub fn live_at_call(recording: &Recording, program: usize, call_index: usize, batch: &IterationBatch) -> Vec<(String, u64, bool)> {
    let timeline = usage_timeline(recording, program, batch);
    let position = timeline.calls.iter().position(|index| *index == call_index).expect("the call is not in this program");
    memory_at(recording, program, &timeline, position).live_at_peak
}

struct UsageTimeline {
    /// This program's calls, as indices into `recording.calls`, in recording order.
    calls: Vec<usize>,
    start: HashMap<Tensor, usize>,
    end: HashMap<Tensor, usize>,
    bytes: HashMap<Tensor, u64>,
    /// Tensors with an unknown row count; not in the three tables above.
    unknown: Vec<String>,
    /// Bytes in use at each call.
    usage: Vec<u64>,
}

/// An operand of a call whose row count is another number on the batch the op runs on.
pub struct RowMismatch {
    pub operand: Tensor,
    pub tensor_rows: u32,
    pub op_rows: u32,
}

/// The operands whose rows the op does not launch. A count the op's own batch does not have is not compared.
pub fn row_mismatches(recording: &Recording, call: &RecordedCall, batch: &IterationBatch) -> Vec<RowMismatch> {
    let Some(op_batch) = batch.find_at_path(&call.batch_path) else { return Vec::new() };
    let operands: BTreeSet<Tensor> = call.reads.iter().chain(&call.writes).copied().collect();
    operands.into_iter().filter_map(|operand| {
        let info = recording.tensor_info(operand);
        let rows = info.shape.first().filter(|extent| matches!(extent, Extent::BatchRowsOn(..)) && info.kind != TensorKind::RequestState)?;
        let (tensor_rows, op_rows) = (rows.resolve(batch)?, op_batch.find_row_count(rows.row_count_source())?);
        (tensor_rows != op_rows).then_some(RowMismatch { operand, tensor_rows, op_rows })
    }).collect()
}

/// How the calls of one program use one storage, resident ones included.
pub struct StorageUse {
    pub storage: Tensor,
    /// The other names the program reads or writes it by: views, and the select results that are this storage.
    pub aliases: BTreeSet<Tensor>,
    /// The first call that touches it only reads it, so something outside the program wrote it.
    pub is_read_first: bool,
    /// Every position in the program's calls that touches it, in recorded order.
    pub calls: Vec<usize>,
    /// The positions that write it; the second and later ones write it in place.
    pub writes: Vec<usize>,
    /// The last position that touches it on each stream (None: the default one).
    pub last_use: BTreeMap<Option<String>, usize>,
}

/// Every storage these calls touch, by first touch. Each call comes with its position. `storage_of`: the name a
/// tensor goes by and its storage, or None for one to leave out.
pub fn storage_uses<'a>(calls: impl IntoIterator<Item = (usize, &'a RecordedCall)>, storage_of: impl Fn(Tensor) -> Option<(Tensor, Tensor)>) -> Vec<StorageUse> {
    let mut uses: Vec<StorageUse> = Vec::new();
    let mut index: HashMap<Tensor, usize> = HashMap::new();
    for (position, call) in calls {
        let stream = async_scope_of(call).map(|(_, stream)| stream.to_string());
        for (tensor, is_write) in call.reads.iter().map(|read| (*read, false)).chain(call.writes.iter().map(|written| (*written, true))) {
            let Some((tensor, storage)) = storage_of(tensor) else { continue };
            let slot = *index.entry(storage).or_insert_with(|| {
                uses.push(StorageUse { storage, aliases: BTreeSet::new(), is_read_first: !is_write, calls: Vec::new(), writes: Vec::new(), last_use: BTreeMap::new() });
                uses.len() - 1
            });
            if tensor != storage {
                uses[slot].aliases.insert(tensor);
            }
            if uses[slot].calls.last() != Some(&position) {
                uses[slot].calls.push(position);
            }
            if is_write && uses[slot].writes.last() != Some(&position) {
                uses[slot].writes.push(position);
            }
            uses[slot].last_use.insert(stream.clone(), position);
        }
    }
    uses
}

fn usage_timeline(recording: &Recording, program: usize, batch: &IterationBatch) -> UsageTimeline {
    let calls: Vec<usize> = (0..recording.calls.len()).filter(|index| recording.calls[*index].program_index == program).collect();
    let mut start: HashMap<Tensor, usize> = HashMap::new();
    let mut end: HashMap<Tensor, usize> = HashMap::new();
    let program_calls = recording.calls.iter().filter(|call| call.program_index == program).enumerate();
    for usage in storage_uses(program_calls, |tensor| Some((tensor, recording.storage_of(tensor)))) {
        if matches!(recording.tensor_info(usage.storage).kind, TensorKind::Activation | TensorKind::InputPort) {
            start.insert(usage.storage, if usage.is_read_first { 0 } else { usage.writes[0] });
            end.insert(usage.storage, *usage.last_use.values().max().unwrap());
        }
    }
    for storage in output_storages(recording, program, None) {
        if start.contains_key(&storage) {
            end.insert(storage, calls.len() - 1);
        }
    }
    let (bytes, unknown) = known_bytes(recording, start.keys(), batch);
    start.retain(|storage, _| bytes.contains_key(storage));
    let mut usage = vec![0u64; calls.len()];
    for (storage, first) in &start {
        for position in *first..=end[storage] {
            usage[position] += bytes[storage];
        }
    }
    UsageTimeline { calls, start, end, bytes, unknown, usage }
}

fn memory_at(recording: &Recording, program: usize, timeline: &UsageTimeline, position: usize) -> ProgramMemory {
    let mut live: Vec<(String, u64, bool)> = timeline.start
        .iter()
        .filter(|(storage, first)| **first <= position && timeline.end[*storage] >= position)
        .map(|(storage, _)| {
            let value = recording.tensor_info(*storage);
            (value.name.clone(), timeline.bytes[storage], value.program_index != Some(program))
        })
        .collect();
    live.sort_by(|first, second| second.1.cmp(&first.1).then(first.0.cmp(&second.0)));
    ProgramMemory { accuracy: memory_accuracy(recording, program).with_unknown_sizes(&timeline.unknown), peak: timeline.usage[position], peak_call: timeline.calls[position], live_at_peak: live }
}

// ───────────────────────── Memory by time ─────────────────────────

/// The memory peak by time.
pub struct ScheduledMemory {
    /// From the schedule: reliable, except for the reasons of `dsl::when` / `dsl::select`.
    pub accuracy: MemoryAccuracy,
    pub peak: u64,
    pub peak_time_ms: f64,
    /// The call running at the peak (the default stream's if there is one), an index into `recording.calls`.
    pub peak_call: usize,
    /// Storage in use at the peak: (name, bytes, whether from another program), largest first, as in [`live_at_call`].
    pub live_at_peak: Vec<(String, u64, bool)>,
}

/// When each storage is allocated and freed. One this program writes is allocated when its first writer starts; one from another program
/// (stash, port) is there from the start. It is freed when the last call that reads or writes it ends, on any stream; one handed to later
/// programs lives to the end. Resident tensors are not counted.
struct ScheduledLifetimes {
    start: HashMap<Tensor, f64>,
    end: HashMap<Tensor, f64>,
    bytes: HashMap<Tensor, u64>,
    /// Tensors with an unknown row count; not in the three tables above.
    unknown: Vec<String>,
}

fn scheduled_lifetimes(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult) -> ScheduledLifetimes {
    let mut start: HashMap<Tensor, f64> = HashMap::new();
    let mut end: HashMap<Tensor, f64> = HashMap::new();
    let tracked = |id: Tensor| {
        let value = recording.tensor_info(id);
        value.view.is_none() && matches!(value.kind, TensorKind::Activation | TensorKind::InputPort)
    };
    for scheduled in &schedule.calls {
        let call = &recording.calls[scheduled.call_index];
        assert_eq!(call.program_index, program, "the schedule is of another program");
        for read in &call.reads {
            let storage = recording.storage_of(*read);
            if tracked(storage) {
                start.entry(storage).or_insert(0.0);
                let value_end = end.entry(storage).or_insert(scheduled.end_ms);
                *value_end = value_end.max(scheduled.end_ms);
            }
        }
        for written in &call.writes {
            let storage = recording.storage_of(*written);
            if tracked(storage) {
                start.entry(storage).or_insert(scheduled.start_ms);
                let value_end = end.entry(storage).or_insert(scheduled.end_ms);
                *value_end = value_end.max(scheduled.end_ms);
            }
        }
    }
    for storage in output_storages(recording, program, None) {
        if start.contains_key(&storage) {
            end.insert(storage, schedule.total_ms);
        }
    }
    let (bytes, unknown) = known_bytes(recording, start.keys(), batch);
    start.retain(|storage, _| bytes.contains_key(storage));
    ScheduledLifetimes { start, end, bytes, unknown }
}

/// The memory peak by time of a whole program.
pub fn scheduled_memory(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult) -> ScheduledMemory {
    scheduled_peak(recording, program, batch, schedule, (f64::NEG_INFINITY, f64::INFINITY))
}

/// [`scheduled_memory`] with the peak only while layer layer_index has calls on the default stream, from the first start to the last end
/// (communication it starts may queue until much later and does not extend this). In a train_step the calls must also be in micro-batch
/// micro_batch_index; None for a program without micro-batches.
pub fn scheduled_layer_memory(recording: &Recording, program: usize, micro_batch_index: Option<usize>, layer_index: usize, batch: &IterationBatch,
    schedule: &ScheduleResult) -> ScheduledMemory {
    let layer_calls: Vec<_> = schedule.calls.iter()
        .filter(|scheduled| {
            let call = &recording.calls[scheduled.call_index];
            scheduled.stream_index == 0 && call.layer_index == Some(layer_index) && call.micro_batch_index == micro_batch_index
        })
        .collect();
    assert!(!layer_calls.is_empty(), "program {} has no calls in layer {layer_index}", recording.programs[program].name);
    let window_start = layer_calls.iter().map(|scheduled| scheduled.start_ms).fold(f64::INFINITY, f64::min);
    let window_end = layer_calls.iter().map(|scheduled| scheduled.end_ms).fold(f64::NEG_INFINITY, f64::max);
    scheduled_peak(recording, program, batch, schedule, (window_start, window_end))
}

/// [`scheduled_memory`] with the peak only in [start_ms, end_ms), such as the stretch of the chunked cross entropy.
pub fn scheduled_memory_in_window(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult, start_ms: f64, end_ms: f64)
    -> ScheduledMemory {
    scheduled_peak(recording, program, batch, schedule, (start_ms, end_ms))
}

/// Goes through the allocations and frees and finds the peak in window. At one moment, first the frees (of [allocated, freed) intervals
/// that end there), then the allocations, then the peak is read, and last the zero-length tensors are freed (produced and last used by
/// zero-length calls, they count only at that moment).
fn scheduled_peak(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult, window: (f64, f64)) -> ScheduledMemory {
    const FREE: u8 = 0;
    const ALLOCATE: u8 = 1;
    const FREE_ZERO_LENGTH: u8 = 2;
    let lifetimes = scheduled_lifetimes(recording, program, batch, schedule);
    let mut events: Vec<(f64, u8, u64)> = Vec::new();
    for (storage, value_start) in &lifetimes.start {
        let value_end = lifetimes.end[storage];
        let bytes = lifetimes.bytes[storage];
        events.push((*value_start, ALLOCATE, bytes));
        events.push((value_end, if value_end > *value_start { FREE } else { FREE_ZERO_LENGTH }, bytes));
    }
    events.sort_by(|first, second| first.0.total_cmp(&second.0).then(first.1.cmp(&second.1)));
    let (mut usage, mut peak, mut peak_time_ms) = (0u64, 0u64, None);
    let mut position = 0;
    while position < events.len() {
        let time = events[position].0;
        while position < events.len() && events[position].0 == time && events[position].1 == FREE {
            usage -= events[position].2;
            position += 1;
        }
        while position < events.len() && events[position].0 == time && events[position].1 == ALLOCATE {
            usage += events[position].2;
            position += 1;
        }
        let in_window = time >= window.0 && (time < window.1 || (time == window.1 && window.0 == window.1));
        if in_window && (peak_time_ms.is_none() || usage > peak) {
            peak = usage;
            peak_time_ms = Some(time);
        }
        while position < events.len() && events[position].0 == time && events[position].1 == FREE_ZERO_LENGTH {
            usage -= events[position].2;
            position += 1;
        }
    }
    // No allocation event in the window: take the usage at its start.
    let peak_time_ms = peak_time_ms.unwrap_or(window.0.max(0.0));
    let mut live_at_peak: Vec<(String, u64, bool)> = lifetimes.start.iter()
        .filter(|(storage, value_start)| {
            let value_end = lifetimes.end[*storage];
            **value_start <= peak_time_ms && (value_end > peak_time_ms || (value_end == **value_start && value_end == peak_time_ms))
        })
        .map(|(storage, _)| {
            let value = recording.tensor_info(*storage);
            (value.name.clone(), lifetimes.bytes[storage], value.program_index != Some(program))
        })
        .collect();
    live_at_peak.sort_by(|first, second| second.1.cmp(&first.1).then(first.0.cmp(&second.0)));
    let peak = live_at_peak.iter().map(|(_, bytes, _)| bytes).sum();
    let running_at = |scheduled: &&crate::unison::compile::ScheduledCall| scheduled.start_ms <= peak_time_ms && peak_time_ms < scheduled.end_ms;
    let peak_call = schedule.calls.iter().filter(running_at).find(|scheduled| scheduled.stream_index == 0)
        .or_else(|| schedule.calls.iter().find(running_at))
        .or_else(|| schedule.calls.iter().rev().find(|scheduled| scheduled.start_ms <= peak_time_ms))
        .map(|scheduled| scheduled.call_index)
        .unwrap_or(schedule.calls[0].call_index);
    ScheduledMemory { accuracy: scheduled_memory_accuracy(recording, program).with_unknown_sizes(&lifetimes.unknown), peak, peak_time_ms, peak_call, live_at_peak }
}

/// Activation memory over time, for the timeline's counter: bytes in use after each moment with an allocation or a free, in time order,
/// without resident tensors. Same rules as [`scheduled_memory`]: frees, then allocations, then a point; freeing zero-length tensors
/// (alive only at that moment) adds another point. Tensors with an unknown row count are missing here; the accuracy of
/// [`scheduled_memory`] lists them.
pub fn scheduled_memory_curve(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult) -> Vec<(f64, u64)> {
    const FREE: u8 = 0;
    const ALLOCATE: u8 = 1;
    const FREE_ZERO_LENGTH: u8 = 2;
    let lifetimes = scheduled_lifetimes(recording, program, batch, schedule);
    let mut events: Vec<(f64, u8, u64)> = Vec::new();
    for (storage, value_start) in &lifetimes.start {
        let value_end = lifetimes.end[storage];
        let bytes = lifetimes.bytes[storage];
        events.push((*value_start, ALLOCATE, bytes));
        events.push((value_end, if value_end > *value_start { FREE } else { FREE_ZERO_LENGTH }, bytes));
    }
    events.sort_by(|first, second| first.0.total_cmp(&second.0).then(first.1.cmp(&second.1)));
    let mut curve = Vec::new();
    let mut usage = 0u64;
    let mut position = 0;
    while position < events.len() {
        let time = events[position].0;
        while position < events.len() && events[position].0 == time && events[position].1 != FREE_ZERO_LENGTH {
            match events[position].1 {
                FREE => usage -= events[position].2,
                _ => usage += events[position].2,
            }
            position += 1;
        }
        curve.push((time, usage));
        let mut freed_zero_length = false;
        while position < events.len() && events[position].0 == time && events[position].1 == FREE_ZERO_LENGTH {
            usage -= events[position].2;
            freed_zero_length = true;
            position += 1;
        }
        if freed_zero_length {
            curve.push((time, usage));
        }
    }
    curve
}

/// Storage bytes of a group of tensors (views count as their storage, each storage once). None if any row count is unknown.
pub fn storage_bytes(recording: &Recording, values: &[Tensor], batch: &IterationBatch) -> Option<u64> {
    let storages: BTreeSet<Tensor> = values.iter().map(|value| recording.storage_of(*value)).collect();
    storages.iter().map(|storage| value_bytes(recording.tensor_info(*storage), batch)).sum()
}

pub fn describe_call(recording: &Recording, call_index: usize) -> String {
    let call = &recording.calls[call_index];
    format!("{} {}", recording.programs[call.program_index].name, describe_call_name(call))
}

fn mib_or_unknown(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "unknown".to_string(), |bytes| format!("{:.2}", mib(bytes)))
}

/// A layer's stash in detail: each storage, its bytes, and the first call of the backward that reads it.
pub fn print_layer_stash(recording: &Recording, values: &[Tensor], backward_program: usize, batch: &IterationBatch) {
    let mut seen = BTreeSet::new();
    for value in values {
        let storage = recording.storage_of(*value);
        if !seen.insert(storage) {
            continue;
        }
        let info = recording.tensor_info(storage);
        let first_reader = (0..recording.calls.len())
            .find(|index| recording.calls[*index].program_index == backward_program
                && recording.calls[*index].reads.iter().any(|read| recording.storage_of(*read) == storage))
            .map(|index| describe_call(recording, index))
            .unwrap_or_else(|| "(none)".to_string());
        let shape: Vec<String> = info.shape.iter().map(Extent::label).collect();
        let via_view = if storage != *value { format!(" (through view {})", strip_layer_prefix(&recording.tensor_info(*value).name)) } else { String::new() };
        println!("    {:<30} [{:>8}] {:<5} {:>7} MiB  first reader {}{}", strip_layer_prefix(&info.name), shape.join(", "),
            format!("{:?}", info.dtype), mib_or_unknown(value_bytes(info, batch)), first_reader, via_view);
    }
    println!("    {:<30} {:>27} MiB", "total", mib_or_unknown(storage_bytes(recording, values, batch)));
}

/// Resident bytes [parameters, gradient buffers, optimizer state] these programs read or write, in actual shapes (only this rank's
/// shard), without the scales of block formats.
pub fn resident_bytes(recording: &Recording, programs: &[usize]) -> [u64; 3] {
    let resident: BTreeSet<Tensor> = recording.calls.iter().filter(|call| programs.contains(&call.program_index))
        .flat_map(|call| call.reads.iter().chain(&call.writes).copied()).collect();
    let mut totals = [0u64; 3];
    for value in resident {
        let info = recording.tensor_info(value);
        let slot = match info.kind {
            TensorKind::Parameter => 0,
            TensorKind::ParameterGradient { .. } => 1,
            TensorKind::OptimizerState => 2,
            _ => continue,
        };
        totals[slot] += data_bytes(info.fixed_element_count(), info.dtype);
    }
    totals
}

/// How many parameters these programs read.
pub fn parameter_count(recording: &Recording, programs: &[usize]) -> u64 {
    let parameters: BTreeSet<Tensor> = recording.calls.iter()
        .filter(|call| programs.contains(&call.program_index))
        .flat_map(|call| call.reads.iter().copied())
        .filter(|read| recording.tensor_info(*read).kind == TensorKind::Parameter)
        .collect();
    parameters.iter().map(|parameter| recording.tensor_info(*parameter).fixed_element_count()).sum()
}

/// Consistency checks on a tiny layer, input → rms_norm → gemm; each test writes the backward, some wrong on purpose.
#[cfg(test)]
mod tests {
    use super::check;
    use crate::timing::bridge::DType;
    use crate::timing::Dim;
    use crate::unison::batch::RowCountSource;
    use crate::unison::dsl::{self, program, Extent, Tensor};
    use crate::unison::op::{self, GemmOutput};

    struct Tiny {
        norm_weight: Tensor,
        weight: Tensor,
        input: Tensor,
        rstd: Tensor,
        normed: Tensor,
        output: Tensor,
    }

    fn rows_by(width: u32) -> Vec<Extent> {
        vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(width))]
    }

    #[program("forward")]
    fn tiny_forward(norm_weight: Tensor, weight: Tensor) -> Tiny {
        let input = dsl::input_port("input", rows_by(4096), DType::Bf16, false);
        let (normed, rstd) = op::rms_norm_with_rstd("norm", input, norm_weight);
        let output = op::gemm("proj", normed, weight.transposed(), GemmOutput::New);
        dsl::output_port("stash", vec![input, rstd, normed]);
        Tiny { norm_weight, weight, input, rstd, normed, output }
    }

    #[program("backward")]
    fn tiny_backward(tiny: &Tiny, body: impl FnOnce(&Tiny, Tensor)) {
        let output_grad = dsl::input_port("output_grad", rows_by(8), DType::Bf16, true);
        body(tiny, output_grad);
    }

    fn errors_of(body: impl FnOnce(&Tiny, Tensor)) -> Vec<String> {
        let recording = dsl::record("NVIDIA H200", || {
            let norm_weight = dsl::parameter("norm.weight", vec![Dim::lit(4096)], DType::Bf16);
            let weight = dsl::parameter("proj.weight", vec![Dim::lit(8), Dim::lit(4096)], DType::Bf16);
            let tiny = tiny_forward(norm_weight, weight);
            tiny_backward(&tiny, body);
        });
        check(&recording).errors
    }

    fn dgrad(tiny: &Tiny, output_grad: Tensor) -> Tensor {
        op::gemm("proj.dgrad", output_grad, tiny.weight, GemmOutput::New)
    }
    fn wgrad(tiny: &Tiny, output_grad: Tensor) {
        op::gemm("proj.wgrad", output_grad.transposed(), tiny.normed, GemmOutput::AccumulateInto(dsl::parameter_gradient_buffer(tiny.weight)));
    }
    fn norm_backward(tiny: &Tiny, normed_grad: Tensor) -> Tensor {
        op::rms_norm_backward("norm.backward", normed_grad, tiny.input, tiny.rstd, tiny.norm_weight, dsl::parameter_gradient_buffer(tiny.norm_weight))
    }

    #[test]
    fn correct_backward_passes() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            wgrad(tiny, output_grad);
            let input_grad = norm_backward(tiny, normed_grad);
            dsl::output_port("input_grad", vec![input_grad]);
        });
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn missing_wgrad_is_reported() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            let input_grad = norm_backward(tiny, normed_grad);
            dsl::output_port("input_grad", vec![input_grad]);
        });
        assert!(errors.iter().any(|error| error.contains("proj.weight has 0 gradient writes")), "{errors:?}");
    }

    #[test]
    fn backward_without_stash_is_reported() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            dsl::output_port("normed_grad", vec![normed_grad]);
        });
        assert!(errors.iter().any(|error| error.contains("reads no forward's stash")), "{errors:?}");
    }

    #[test]
    fn unused_gradient_is_reported() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            wgrad(tiny, output_grad);
            norm_backward(tiny, normed_grad); // computes the input gradient but does not hand it on
        });
        assert!(errors.iter().any(|error| error.contains("is not read by any call")), "{errors:?}");
    }

    #[test]
    fn reading_unstashed_forward_value_is_reported() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            wgrad(tiny, output_grad);
            let input_grad = norm_backward(tiny, normed_grad);
            let misuse = op::elementwise("uses_forward_output", &[tiny.output, tiny.output], vec![Dim::lit(8)], DType::Bf16);
            dsl::output_port("input_grad", vec![input_grad, misuse]);
        });
        assert!(errors.iter().any(|error| error.contains("not in that program's output ports")), "{errors:?}");
    }

    // ───── Async streams: missing waits and memory by time ─────

    use super::{program_memory, scheduled_memory, MemoryAccuracy};
    use crate::timing::kernels::{ElementwiseSpec, SingleGemmSpec};
    use crate::timing::{BackendDefaults, LeafMetrics, PerfApiBridge};
    use crate::unison::batch::IterationBatch;
    use crate::unison::compile::{CompiledProgram, LayerFolding};
    use crate::unison::dsl::{AsyncStream, Recording};

    /// communicated on an async stream, computed on the default stream, then combined. Without wait_before_use the wait is missing.
    #[program("forward")]
    fn async_combine(wait_before_use: bool) {
        let input = dsl::input_port("input", rows_by(128), DType::Bf16, false);
        let weight = dsl::parameter("proj.weight", vec![Dim::lit(1024), Dim::lit(128)], DType::Bf16);
        let (handle, communicated) = dsl::start_async(AsyncStream::new("communication_stream"), || op::gemm("communication", input, weight.transposed(), GemmOutput::New));
        let computed = op::gemm("compute", input, weight.transposed(), GemmOutput::New);
        if wait_before_use {
            dsl::wait(handle);
        }
        let combined = op::elementwise("combine", &[communicated, computed], vec![Dim::lit(1024)], DType::Bf16);
        dsl::output_port("outputs", vec![combined]);
    }

    #[test]
    fn missing_wait_is_reported() {
        let missing = dsl::record("NVIDIA H200", || async_combine(false));
        let result = check(&missing);
        assert!(result.errors.iter().any(|error| error.contains("combine") && error.contains("communication.output") && error.contains("without an earlier wait")),
            "{:?}", result.errors);
        assert!(result.warnings.iter().any(|warning| warning.contains("ends without a wait")), "{:?}", result.warnings);
        let waited = dsl::record("NVIDIA H200", || async_combine(true));
        let result = check(&waited);
        assert!(result.errors.is_empty() && result.warnings.is_empty(), "{:?} {:?}", result.errors, result.warnings);
    }

    /// Two streams of two steps each: first → second on the async one, first → second on the default one, then the wait.
    #[program("forward")]
    fn two_streams() {
        let input = dsl::input_port("input", rows_by(128), DType::Bf16, false);
        let narrow = dsl::parameter("narrow.weight", vec![Dim::lit(1024), Dim::lit(128)], DType::Bf16);
        let wide = dsl::parameter("wide.weight", vec![Dim::lit(1024), Dim::lit(1024)], DType::Bf16);
        let (handle, communicated) = dsl::start_async(AsyncStream::new("communication_stream"), || {
            let first = op::gemm("communication.first", input, narrow.transposed(), GemmOutput::New);
            op::gemm("communication.second", first, wide.transposed(), GemmOutput::New)
        });
        let first = op::gemm("compute.first", input, narrow.transposed(), GemmOutput::New);
        let computed = op::gemm("compute.second", first, wide.transposed(), GemmOutput::New);
        dsl::wait(handle);
        dsl::output_port("outputs", vec![communicated, computed]);
    }

    fn compile_forward(recording: &Recording) -> CompiledProgram {
        let backend_defaults = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]).kind::<ElementwiseSpec>(&["triton"]);
        CompiledProgram::build(recording, "forward", "test", LayerFolding::AdjacentIdentical, &backend_defaults, &PerfApiBridge::structure_only()).unwrap()
    }

    #[test]
    fn scheduled_memory_stacks_concurrent_values() {
        let recording = dsl::record("NVIDIA H200", two_streams);
        let compiled = compile_forward(&recording);
        let mut unit = LeafMetrics::ZERO;
        unit.m.time_ms = 1.0;
        let schedule = compiled.schedule_from_slots(&vec![unit; compiled.n_slots()]);
        let batch = IterationBatch { token_count: 16, padded_token_count: 16, request_count: 1, ..Default::default() };
        let tokens = 16u64;
        // Per token: input 128·2 = 256 bytes, each gemm output 1024·2 = 2048 bytes. In recording order the two async steps come first,
        // communication.first's output is freed before compute.first, and the peak is at compute.second: communication.second +
        // compute.first + compute.second = 3·2048.
        let sequential = program_memory(&recording, 0, &batch);
        assert_eq!(sequential.peak, 3 * 2048 * tokens);
        assert!(matches!(&sequential.accuracy, MemoryAccuracy::Approximate { reasons } if reasons.iter().any(|reason| reason.contains("start_async"))));
        // By time (1 ms a step): at t = 1 both streams' first outputs (each read by its second until t = 2) and both second outputs are
        // alive, one async first more than in recording order: 4·2048.
        let scheduled = scheduled_memory(&recording, 0, &batch, &schedule);
        assert_eq!(scheduled.peak, 4 * 2048 * tokens);
        assert!(scheduled.peak >= sequential.peak);
        assert_eq!(scheduled.peak_time_ms, 1.0);
        assert_eq!(scheduled.accuracy, MemoryAccuracy::Reliable);
        let names: Vec<&str> = scheduled.live_at_peak.iter().map(|(name, _, _)| name.as_str()).collect();
        assert_eq!(names.len(), 4);
        assert!(names.contains(&"communication.first.output") && names.contains(&"compute.first.output"), "{names:?}");
        // Slow communication (10 ms a step): at t = 1 input (read by communication.first until t = 10), communication.first's output,
        // compute.first's output (read by compute.second until t = 2) and compute.second's output are alive: 256 + 3·2048. The default
        // stream finishes computing at t = 2 and waits idle until t = 20.
        let mut slow = vec![unit; compiled.n_slots()];
        for (slot, metrics) in compiled.tree().slots.iter().zip(slow.iter_mut()) {
            if slot.name.contains("communication") {
                metrics.m.time_ms = 10.0;
            }
        }
        let slow_schedule = compiled.schedule_from_slots(&slow);
        assert_eq!(slow_schedule.total_ms, 20.0);
        assert!((slow_schedule.exposed_wait_ms - 18.0).abs() < 1e-9);
        assert_eq!(scheduled_memory(&recording, 0, &batch, &slow_schedule).peak, (256 + 3 * 2048) * tokens);
    }
}
