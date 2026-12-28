//! Exports the times scheduled by stream ([`CompiledProgram::schedule_from_slots`]) as Chrome trace event JSON, for Perfetto
//! (<https://ui.perfetto.dev>) or chrome://tracing: a training step in lanes, as in nsys.
//!
//! The format (JSON object form of the Chrome trace event format, times in microseconds):
//! - one process, pid 1, named after the program and deployment;
//! - a lane per stream (tid = 1 + stream index): the default stream is "compute", the others have their `dsl::start_async` name. tid 0 is
//!   the layer lane: consecutive calls of one layer (and micro-batch) on the default stream form a range, like an NVTX range;
//! - an "X" event per call that launches kernels, named after the call (with micro-batch and layer number); args has kind, backend,
//!   layer, micro-batch, bytes read and written, and duration source. A call not fully measured gets the prefix "~ " (Perfetto colors by
//!   name, so the prefix also separates the colors);
//! - idle time in a wait on the default stream (exposed communication) is its own "X" event, "wait <stream>: <awaited call>"; a wait
//!   without idle time is not drawn;
//! - memory: two "C" (counter) curves, "activation GiB" (activations by time, `report::scheduled_memory_curve`) and "resident GiB"
//!   (parameters, gradient buffers, optimizer state; constant).
//!
//! Duration sources ([`mixed_durations`]): most training kernels have no rows in profile.db yet. Each slot is looked up on its own: its
//! kind and config (`LeafDesc.kernel_config` in the cost tree) build a kernel on the real bridge through the kernel registry that
//! `kernel-query` uses. If it builds (profile.db has all rows of the config) and the point is covered, the time is measured; otherwise it
//! comes from the placeholder table ([`placeholder_kind_time_ms`]). `PerfApiBridge::new()` has JIT profiling off, so with a missing row
//! `get_times` reports MissingEntry and `Kernel::build` returns an error instead of profiling (see `disable_jit_profiling` in
//! `timing/bridge/core.rs`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use serde_json::{json, Value};

use crate::timing::kernels::engine::KernelQueryEntry;
use crate::timing::{BuildError, CacheProbe, CoverageFlags, LeafMetrics, PerfApiBridge};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::{CompiledProgram, ScheduleResult};
use crate::unison::dsl::{async_scope_of, CallKind, Recording};
use crate::unison::report;

/// Placeholder durations (milliseconds, one per L1 kind), not from profile.db. They only check the structure and direction of the
/// schedule and the memory account, and give kernels without profile rows a magnitude. Rough estimates for a 131072 sequence on B200
/// (16384 tokens per rank): a layer computes for over ten milliseconds, an FSDP all-gather takes a few, fp32 reduce-scatter and
/// all-reduce across nodes take longer. `p2p_inter` is one step of the ring (an op across nodes multiplies by the steps).
pub fn placeholder_kind_time_ms(kind: &str) -> f32 {
    match kind {
        "all_gather" => 3.0,
        "reduce_scatter" => 6.0,
        "all_reduce" => 8.0,
        "p2p_inter" => 1.0,
        "moe_alltoall" => 1.5,
        "grouped_gemm" | "grouped_gemm_wgrad" => 4.0,
        "single_gemm" | "gemm_dgrad" | "gemm_wgrad" => 0.8,
        "kda_chunk_prefill" | "dsa_sparse_mla_attention" => 3.0,
        "kda_chunk_train_backward" | "dsa_sparse_mla_train_backward" => 6.0,
        "multi_tensor_adam" => 2.0,
        "multi_tensor_l2norm" => 0.5,
        "elementwise" => 0.2,
        _ => 0.3,
    }
}

/// Where a slot's duration comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DurationSource {
    /// Measured (interpolated from profile.db).
    Measured,
    /// The placeholder table.
    Placeholder,
    /// Does not run in this iteration (its `dsl::when` fails): zero.
    NotExecuted,
}

/// Each slot's duration and source, in slot order.
pub struct MixedDurations {
    pub slots: Vec<LeafMetrics>,
    pub sources: Vec<DurationSource>,
    /// The fastest backend of each launch of a measured slot. Launches of one slot can differ; empty when not measured.
    pub measured_backends: Vec<Vec<String>>,
    /// (kind, reason) → slots with placeholders. The reason is the first line of the build error, or that the point is not covered.
    pub placeholder_reasons: BTreeMap<(String, String), usize>,
}

impl MixedDurations {
    /// Only placeholder durations, without profile.db.
    pub fn placeholder_only(compiled: &CompiledProgram, batch: &IterationBatch, placeholder_time_ms: impl Fn(&str) -> f32) -> Self {
        let (_, executed) = compiled.slot_inputs(batch);
        let mut durations = MixedDurations {
            slots: Vec::with_capacity(compiled.n_slots()),
            sources: Vec::with_capacity(compiled.n_slots()),
            measured_backends: vec![Vec::new(); compiled.n_slots()],
            placeholder_reasons: BTreeMap::new(),
        };
        for (slot, slot_executed) in compiled.tree().slots.iter().zip(executed) {
            let mut metrics = LeafMetrics::ZERO;
            if slot_executed {
                metrics.m.time_ms = placeholder_time_ms(&slot.kind);
                durations.sources.push(DurationSource::Placeholder);
            } else {
                durations.sources.push(DurationSource::NotExecuted);
            }
            durations.slots.push(metrics);
        }
        durations
    }
}

/// Each slot's duration, measured if profile.db has it and a placeholder otherwise (rules in the module comment). compiled may be built
/// with structure_only, since [`CompiledProgram::slot_inputs`] gives the Inputs without timing a kernel; bridge is the real
/// `PerfApiBridge::new()`. A kernel is built once per (kind, config).
pub fn mixed_durations(compiled: &CompiledProgram, batch: &IterationBatch, bridge: &PerfApiBridge, placeholder_time_ms: impl Fn(&str) -> f32)
    -> MixedDurations {
    let launches = compiled.slot_launches(batch);
    let mut kernels: HashMap<String, Result<Box<dyn CacheProbe>, String>> = HashMap::new();
    let mut durations = MixedDurations {
        slots: Vec::with_capacity(compiled.n_slots()),
        sources: Vec::with_capacity(compiled.n_slots()),
        measured_backends: Vec::with_capacity(compiled.n_slots()),
        placeholder_reasons: BTreeMap::new(),
    };
    for (slot, launches) in compiled.tree().slots.iter().zip(launches) {
        let Some(launches) = launches else {
            durations.slots.push(LeafMetrics::ZERO);
            durations.sources.push(DurationSource::NotExecuted);
            durations.measured_backends.push(Vec::new());
            continue;
        };
        let build = |config: &Value| {
            let entry = inventory::iter::<KernelQueryEntry>.into_iter().find(|entry| entry.kind == slot.kind)
                .ok_or_else(|| format!("the kernel registry has no kind {}", slot.kind))?;
            // Only the first line, without the missing spec: specs differ, and keeping them would split one reason into many entries.
            (entry.build)(config.clone(), bridge).map_err(|error| {
                let message = error.to_string();
                let first_line = message.lines().next().unwrap_or("");
                first_line.split(" spec ArgsPayload").next().unwrap_or(first_line).to_string()
            })
        };
        let mut backends = Vec::with_capacity(launches.inputs.len());
        // A slot with several launches sums over them; `repeat` is already in the cost tree's Scale.
        let measured = launches.inputs.iter().enumerate().try_fold(LeafMetrics::ZERO, |mut sum, (launch, input)| {
            let mut config = slot.kernel_config.clone();
            if let Some(backends) = launches.restricted_to(launch) {
                config["backends"] = json!(backends);
            }
            let kernel = kernels.entry(format!("{} {config}", slot.kind)).or_insert_with(|| build(&config)).as_ref().map_err(String::clone)?;
            let input = serde_json::to_value(input).map_err(|error| error.to_string())?;
            let metrics = kernel.eval_json(&input).map_err(|error| error.to_string())?;
            if metrics.coverage.contains(CoverageFlags::NO_COVERAGE) || !metrics.m.time_ms.is_finite() || metrics.m.time_ms <= 0.0 {
                return Err("the point is not covered".to_string());
            }
            let backend = config["backends"].get(usize::from(metrics.backend_index)).and_then(Value::as_str);
            backends.push(backend.ok_or("no backend for a covered launch")?.to_string());
            sum.add_fanin(metrics);
            Ok(sum)
        });
        match measured {
            Ok(metrics) => {
                durations.slots.push(metrics);
                durations.sources.push(DurationSource::Measured);
                durations.measured_backends.push(backends);
            }
            Err(reason) => {
                let mut metrics = LeafMetrics::ZERO;
                metrics.m.time_ms = placeholder_time_ms(&slot.kind);
                durations.slots.push(metrics);
                durations.sources.push(DurationSource::Placeholder);
                durations.measured_backends.push(Vec::new());
                *durations.placeholder_reasons.entry((slot.kind.clone(), reason)).or_insert(0) += 1;
            }
        }
    }
    durations
}

/// A stream's busy time, split by duration source.
#[derive(Clone, Debug)]
pub struct StreamTimeSplit {
    pub name: String,
    pub busy_ms: f64,
    pub measured_ms: f64,
    pub placeholder_ms: f64,
}

#[derive(Clone, Debug)]
pub struct TraceSummary {
    pub total_ms: f64,
    /// Idle time of the default stream in waits (exposed communication).
    pub exposed_wait_ms: f64,
    /// The first is the default (compute) stream.
    pub streams: Vec<StreamTimeSplit>,
}

/// The default stream's name in the timeline (nsys usually calls it the compute stream).
const COMPUTE_STREAM: &str = "compute";
const PROCESS_ID: u32 = 1;
const LAYER_LANE: u32 = 0;

fn microseconds(time_ms: f64) -> f64 {
    time_ms * 1000.0
}

/// Schedules and exports the timeline: (Chrome trace JSON, schedule, summary). program names a program of `recording`; title goes into
/// the process name.
pub fn chrome_trace(recording: &Recording, program: &str, compiled: &CompiledProgram, batch: &IterationBatch, durations: &MixedDurations, title: &str)
    -> Result<(Value, ScheduleResult, TraceSummary), BuildError> {
    let program_index = recording.program_index(program);
    let schedule = compiled.schedule_from_slots(&durations.slots);
    // A second schedule with only the measured slots: a call's duration in it (end − start, which delays of async calls do not change) is
    // its measured part. The calls are in the same order.
    let measured_only: Vec<LeafMetrics> = durations.slots.iter().zip(&durations.sources)
        .map(|(metrics, source)| if *source == DurationSource::Measured { *metrics } else { LeafMetrics::ZERO })
        .collect();
    let measured_schedule = compiled.schedule_from_slots(&measured_only);
    let call_slots = compiled.call_slot_indices();
    let tree = compiled.tree();

    // Each handle's stream name and last call, for the names of wait events.
    let mut handle_last_call: HashMap<usize, (String, usize)> = HashMap::new();
    for scheduled in &schedule.calls {
        if let Some((handle_id, stream)) = async_scope_of(&recording.calls[scheduled.call_index]) {
            handle_last_call.insert(handle_id, (stream.to_string(), scheduled.call_index));
        }
    }

    let mut events = Vec::new();
    events.push(json!({"name": "process_name", "ph": "M", "pid": PROCESS_ID, "args": {"name": title}}));
    events.push(json!({"name": "thread_name", "ph": "M", "pid": PROCESS_ID, "tid": LAYER_LANE, "args": {"name": "layers (NVTX-style ranges)"}}));
    events.push(json!({"name": "thread_sort_index", "ph": "M", "pid": PROCESS_ID, "tid": LAYER_LANE, "args": {"sort_index": 0}}));
    for (stream_index, stream) in schedule.streams.iter().enumerate() {
        let lane_name = if stream_index == 0 { COMPUTE_STREAM } else { stream.name.as_str() };
        let tid = 1 + stream_index as u32;
        events.push(json!({"name": "thread_name", "ph": "M", "pid": PROCESS_ID, "tid": tid, "args": {"name": lane_name}}));
        events.push(json!({"name": "thread_sort_index", "ph": "M", "pid": PROCESS_ID, "tid": tid, "args": {"sort_index": tid}}));
    }

    let mut streams: Vec<StreamTimeSplit> = schedule.streams.iter().enumerate()
        .map(|(stream_index, stream)| StreamTimeSplit {
            name: if stream_index == 0 { COMPUTE_STREAM.to_string() } else { stream.name.clone() },
            busy_ms: stream.busy_ms,
            measured_ms: 0.0,
            placeholder_ms: 0.0,
        })
        .collect();

    for (scheduled, measured) in schedule.calls.iter().zip(&measured_schedule.calls) {
        assert_eq!(scheduled.call_index, measured.call_index, "both schedules have the calls in the same order");
        let call = &recording.calls[scheduled.call_index];
        let duration_ms = scheduled.end_ms - scheduled.start_ms;
        let tid = 1 + scheduled.stream_index as u32;
        match call.kind {
            CallKind::Identity => {}
            CallKind::Wait { handle_id } => {
                if duration_ms > 0.0 {
                    let (stream, last_call) = handle_last_call.get(&handle_id).map(|(stream, last_call)| (stream.as_str(), report::describe_call_name(&recording.calls[*last_call])))
                        .unwrap_or(("?", String::new()));
                    events.push(json!({
                        "name": format!("wait {stream}: {last_call}"), "cat": "wait", "ph": "X", "pid": PROCESS_ID, "tid": tid,
                        "ts": microseconds(scheduled.start_ms), "dur": microseconds(duration_ms), "cname": "terrible",
                        "args": {"waits_for_stream": stream, "waits_for_call": last_call, "exposed_ms": duration_ms,
                            "layer": call.layer_index, "micro_batch": call.micro_batch_index},
                    }));
                }
            }
            CallKind::Op => {
                let measured_ms = measured.end_ms - measured.start_ms;
                let placeholder_ms = (duration_ms - measured_ms).max(0.0);
                streams[scheduled.stream_index].measured_ms += measured_ms;
                streams[scheduled.stream_index].placeholder_ms += placeholder_ms;
                if duration_ms <= 0.0 {
                    continue;
                }
                let slot_indices = &call_slots[&scheduled.call_index];
                let slot_sources: Vec<DurationSource> = slot_indices.iter().map(|slot| durations.sources[*slot]).collect();
                let duration_source = if slot_sources.iter().all(|source| *source != DurationSource::Placeholder) {
                    "measured"
                } else if slot_sources.contains(&DurationSource::Measured) {
                    "mixed"
                } else {
                    "placeholder"
                };
                let call_name = report::describe_call_name(call);
                let name = if duration_source == "measured" { call_name.clone() } else { format!("~ {call_name}") };
                let slots: Vec<Value> = slot_indices.iter().map(|slot| json!({
                    "name": tree.slots[*slot].name,
                    "kind": tree.slots[*slot].kind,
                    "backends": tree.slots[*slot].kernel_config["backends"],
                    "measured_backends": durations.measured_backends[*slot].iter().collect::<BTreeSet<_>>(),
                    "duration_source": format!("{:?}", durations.sources[*slot]).to_lowercase(),
                    "time_ms": durations.slots[*slot].m.time_ms,
                })).collect();
                let kinds: Vec<&str> = slot_indices.iter().map(|slot| tree.slots[*slot].kind.as_str()).collect();
                events.push(json!({
                    "name": name, "cat": duration_source, "ph": "X", "pid": PROCESS_ID, "tid": tid,
                    "ts": microseconds(scheduled.start_ms), "dur": microseconds(duration_ms),
                    "cname": match duration_source { "measured" => "good", "mixed" => "yellow", _ => "grey" },
                    "args": {
                        "call": call_name,
                        "kind": kinds.join(" + "),
                        "layer": call.layer_index,
                        "micro_batch": call.micro_batch_index,
                        "read_bytes": report::storage_bytes(recording, &call.reads, batch),
                        "write_bytes": report::storage_bytes(recording, &call.writes, batch),
                        "duration_source": duration_source,
                        "duration_ms": duration_ms,
                        "measured_ms": measured_ms,
                        "placeholder_ms": placeholder_ms,
                        "slots": slots,
                    },
                }));
            }
        }
    }

    // Layer lane: consecutive calls (waits included) of one (micro-batch, layer) on the default stream form a range. In a train_step a
    // layer appears twice per micro-batch (forward, backward). Outside micro-batches (a separate program, or the optimizer's segments of
    // a train_step) repeats get "#2", "#3".
    let mut layer_ranges: Vec<(Option<usize>, usize, f64, f64)> = Vec::new();
    for scheduled in schedule.calls.iter().filter(|scheduled| scheduled.stream_index == 0) {
        let call = &recording.calls[scheduled.call_index];
        let Some(layer_index) = call.layer_index else { continue };
        match layer_ranges.last_mut() {
            Some((micro_batch, layer, _, end)) if *micro_batch == call.micro_batch_index && *layer == layer_index => *end = end.max(scheduled.end_ms),
            _ => layer_ranges.push((call.micro_batch_index, layer_index, scheduled.start_ms, scheduled.end_ms)),
        }
    }
    let mut occurrences: HashMap<(Option<usize>, usize), usize> = HashMap::new();
    for (micro_batch, layer, start_ms, end_ms) in layer_ranges {
        let occurrence = occurrences.entry((micro_batch, layer)).or_insert(0);
        let phase = match (micro_batch, *occurrence) {
            (Some(_), 0) => "forward".to_string(),
            (Some(_), 1) => "backward".to_string(),
            (_, 0) => String::new(),
            (_, repeated) => format!("#{}", repeated + 1),
        };
        *occurrence += 1;
        let name = match micro_batch {
            Some(micro_batch) => format!("mb{micro_batch} {phase} layers.{layer}"),
            None => format!("layers.{layer} {phase}").trim_end().to_string(),
        };
        events.push(json!({
            "name": name, "cat": "layer", "ph": "X", "pid": PROCESS_ID, "tid": LAYER_LANE, "ts": microseconds(start_ms),
            "dur": microseconds(end_ms - start_ms), "args": {"layer": layer, "micro_batch": micro_batch, "phase": phase},
        }));
    }

    // Memory counters: activations (by time) and resident (constant).
    for (time_ms, bytes) in report::scheduled_memory_curve(recording, program_index, batch, &schedule) {
        events.push(json!({"name": "activation GiB", "ph": "C", "pid": PROCESS_ID, "ts": microseconds(time_ms), "args": {"activation": report::gib(bytes)}}));
    }
    let resident: u64 = report::resident_bytes(recording, &[program_index]).iter().sum();
    for time_ms in [0.0, schedule.total_ms] {
        events.push(json!({"name": "resident GiB", "ph": "C", "pid": PROCESS_ID, "ts": microseconds(time_ms), "args": {"resident": report::gib(resident)}}));
    }

    let summary = TraceSummary { total_ms: schedule.total_ms, exposed_wait_ms: schedule.exposed_wait_ms, streams };
    let trace = json!({
        "traceEvents": events,
        "displayTimeUnit": "ms",
        "otherData": {
            "program": program,
            "title": title,
            "total_ms": summary.total_ms,
            "exposed_wait_ms": summary.exposed_wait_ms,
            "resident_gib": report::gib(resident),
            "streams": summary.streams.iter().map(|stream| json!({"name": stream.name, "busy_ms": stream.busy_ms,
                "measured_ms": stream.measured_ms, "placeholder_ms": stream.placeholder_ms})).collect::<Vec<_>>(),
            "duration_note": "a call whose name starts with \"~ \" has at least one slot with a placeholder duration (unison::trace::placeholder_kind_time_ms); see args.duration_source",
        },
    });
    Ok((trace, schedule, summary))
}

/// Writes the JSON file, creating its directory.
pub fn write_chrome_trace(path: &Path, trace: &Value) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string(trace).expect("the trace serializes"))
}

/// The timeline's format: lanes, call events, wait events, layer ranges and memory counters, on a made-up 3-layer prefetch program with
/// only placeholder durations.
#[cfg(test)]
mod tests {
    use super::{chrome_trace, DurationSource, MixedDurations};
    use crate::timing::bridge::DType;
    use crate::timing::kernels::SingleGemmSpec;
    use crate::timing::{BackendDefaults, Dim, PerfApiBridge};
    use crate::unison::batch::{IterationBatch, RowCountSource};
    use crate::unison::compile::{CompiledProgram, LayerFolding};
    use crate::unison::dsl::{self, program, Extent, Recording, Tensor};
    use crate::unison::op::{self, GemmOutput};

    #[program("forward")]
    fn forward(weight: Tensor) {
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(4096))], DType::Bf16, false);
        let (mut pending, _) = dsl::start_async(dsl::AsyncStream::new("communication_stream"), || op::gemm("communication", input, weight.transposed(), GemmOutput::New));
        let mut outputs = Vec::new();
        for layer in 0..3 {
            outputs.push(dsl::in_layer(layer, || {
                dsl::wait(pending);
                if layer < 2 {
                    pending = dsl::start_async(dsl::AsyncStream::new("communication_stream"), || op::gemm("communication", input, weight.transposed(), GemmOutput::New)).0;
                }
                op::gemm("compute", input, weight.transposed(), GemmOutput::New)
            }));
        }
        dsl::output_port("outputs", outputs);
    }

    fn record() -> Recording {
        dsl::record("NVIDIA H200", || {
            let weight = dsl::parameter("proj.weight", vec![Dim::lit(1024), Dim::lit(4096)], DType::Bf16);
            forward(weight);
        })
    }

    fn batch() -> IterationBatch {
        IterationBatch { token_count: 128, padded_token_count: 128, request_count: 1, ..Default::default() }
    }

    #[test]
    fn trace_has_lanes_calls_waits_layers_and_memory() {
        let recording = record();
        let backend_defaults = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch"]);
        let compiled = CompiledProgram::build(&recording, "forward", "test", LayerFolding::AdjacentIdentical, &backend_defaults,
            &PerfApiBridge::structure_only()).unwrap();
        // Compute 2 ms, communication 5 ms (by call name): communication is longer, so every layer starts with an idle wait.
        let mut durations = MixedDurations::placeholder_only(&compiled, &batch(), |_| 0.0);
        for (slot, metrics) in compiled.tree().slots.iter().zip(&mut durations.slots) {
            metrics.m.time_ms = if slot.name.ends_with(".communication") { 5.0 } else { 2.0 };
        }
        assert!(durations.sources.iter().all(|source| *source == DurationSource::Placeholder));
        let (trace, schedule, summary) = chrome_trace(&recording, "forward", &compiled, &batch(), &durations, "test").unwrap();
        assert_eq!(summary.total_ms, schedule.total_ms);
        assert!((summary.total_ms - 17.0).abs() < 1e-9, "{summary:?}");
        assert!((summary.streams[0].placeholder_ms - 6.0).abs() < 1e-9 && summary.streams[0].measured_ms == 0.0, "{summary:?}");
        let events = trace["traceEvents"].as_array().unwrap();
        let lane_names: Vec<&str> = events.iter().filter(|event| event["name"] == "thread_name").map(|event| event["args"]["name"].as_str().unwrap()).collect();
        assert_eq!(lane_names, vec!["layers (NVTX-style ranges)", "compute", "communication_stream"]);
        let calls: Vec<&serde_json::Value> = events.iter().filter(|event| event["ph"] == "X" && event["cat"] == "placeholder").collect();
        assert_eq!(calls.len(), 3 + 3, "3 computes + 3 communications");
        assert!(calls.iter().all(|event| event["name"].as_str().unwrap().starts_with("~ ")));
        assert_eq!(calls.iter().find(|event| event["args"]["call"] == "layers.1.compute").unwrap()["args"]["layer"], 1);
        // Idle: 5 in the prologue + 5 − 2 in each of two layers = 11, in three wait events.
        let waits: Vec<&serde_json::Value> = events.iter().filter(|event| event["cat"] == "wait").collect();
        assert_eq!(waits.len(), 3);
        let waited: f64 = waits.iter().map(|event| event["dur"].as_f64().unwrap()).sum();
        assert!((waited - 11_000.0).abs() < 1e-6 && (summary.exposed_wait_ms - 11.0).abs() < 1e-9);
        assert!(waits[0]["name"].as_str().unwrap().starts_with("wait communication_stream: communication"));
        let layers: Vec<&str> = events.iter().filter(|event| event["cat"] == "layer").map(|event| event["name"].as_str().unwrap()).collect();
        assert_eq!(layers, vec!["layers.0", "layers.1", "layers.2"]);
        assert!(events.iter().any(|event| event["ph"] == "C" && event["name"] == "activation GiB"));
        assert!(events.iter().any(|event| event["ph"] == "C" && event["name"] == "resident GiB"));
    }
}
