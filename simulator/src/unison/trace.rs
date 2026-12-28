//! 把按 stream 排出的时间（[`CompiledProgram::schedule_from_slots`]）导出成 Chrome trace event JSON：Perfetto
//! （<https://ui.perfetto.dev>）或 chrome://tracing 直接打开，和 nsys 的泳道视图一样看一个训练 step。
//!
//! 格式（Chrome trace event format 的 JSON object 形式，时间单位微秒）：
//! - 进程 pid 1，进程名写程序和部署；
//! - 每条 stream 一条泳道（tid = 1 + stream 下标），默认 stream 叫 "compute"，其余用 `dsl::start_async` 的 stream 名；
//!   tid 0 是"层"泳道：默认 stream 上同一层（同一 micro-batch）的连续调用标成一个区间，像 NVTX range；
//! - 每个发射 kernel 的调用一个 "X" 事件：name = 调用名（带 micro-batch 和层号），args 里有 kind、backend、层号、micro-batch、
//!   读写字节、时长来源；时长来源不是全实测的调用名字前加 "~ "（Perfetto 按名字上色，前缀也让颜色分开）；
//! - 默认 stream 上 wait 的空等（暴露的通信）画成单独的 "X" 事件，名字 "wait <stream>: <等的调用>"；不空等的 wait 不画；
//! - 内存：两条 "C"（counter）曲线，"activation GiB"（按时间的激活占用，`report::scheduled_memory_curve`）和
//!   "resident GiB"（参数、梯度缓冲、optimizer 状态，常数）。
//!
//! 时长来源（[`mixed_durations`]）：大多数训练 kernel 在 profile.db 里还没有行。每个 slot 单独查：用 slot 的 kind 和
//! config（cost tree 的 `LeafDesc.kernel_config`）经 kernel 注册表（`kernel-query` 用的同一个）在真实 bridge 上建 kernel，
//! 能建出来（profile.db 有这个 config 的全部行）且查到的点有覆盖就用实测；否则用占位时长表（[`placeholder_kind_time_ms`]）。
//! bridge 在 `PerfApiBridge::new()` 下关着 JIT profiling：缺行时 `get_times` 报 MissingEntry，`Kernel::build` 返回错误，
//! 不会去测（见 `timing/bridge/core.rs` 的 `disable_jit_profiling`）；这里不改 bridge。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use serde_json::{json, Value};

use crate::timing::kernels::engine::KernelQueryEntry;
use crate::timing::{BuildError, CacheProbe, CoverageFlags, LeafMetrics, PerfApiBridge};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::{CompiledProgram, ScheduleResult};
use crate::unison::dsl::{async_scope_of, CallKind, Recording};
use crate::unison::report;

/// 占位时长（毫秒，每个 L1 kind 一个固定值）：不来自 profile.db，只用来检验排时间、内存账的结构与方向，和在时间线里给没有
/// profile 行的 kernel 一个量级。量级照 B200 上 131072 序列（每 rank 16384 token）的粗估：一层的计算十几毫秒，一次 FSDP
/// all-gather 几毫秒，fp32 reduce-scatter 和跨节点 all-reduce 更长。`p2p_inter` 是 ring 的一步（跨节点的 op 乘步数）。
/// 原来是 GLM 训练测试里的 `fake_kind_time_ms`，挪到这里给模型外用。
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

/// 一个 slot 的时长从哪来。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DurationSource {
    /// profile.db 的实测（插值）。
    Measured,
    /// 占位时长表。
    Placeholder,
    /// 这一迭代不执行（`dsl::when` 不成立）：时长为零。
    NotExecuted,
}

/// 每个 slot 的时长和来源，按 slot 顺序。
pub struct MixedDurations {
    pub slots: Vec<LeafMetrics>,
    pub sources: Vec<DurationSource>,
    /// The fastest backend of each launch of a measured slot. Launches of one slot can differ; empty when not measured.
    pub measured_backends: Vec<Vec<String>>,
    /// 用了占位的 (kind, 原因) → slot 数。原因是 kernel 建不出来时错误信息的第一行，或 "查到的点没有覆盖"。
    pub placeholder_reasons: BTreeMap<(String, String), usize>,
}

impl MixedDurations {
    /// 全部用占位时长（不查 profile.db）。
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

/// 混合时长：每个 slot 能从 profile.db 查到就用实测，否则用占位（规则见模块注释）。compiled 可以是 structure_only 编出的
/// （slot 的 Input 由 [`CompiledProgram::slot_inputs`] 求，不对 kernel 求时）；bridge 是真实的 `PerfApiBridge::new()`。
/// 同一 (kind, config) 的 kernel 只建一次。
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
                .ok_or_else(|| format!("kernel 注册表里没有 kind {}", slot.kind))?;
            // 原因只留第一行、去掉缺的那个 spec 的明细（每个 spec 不同，留着会把同一种原因拆成很多条）。
            (entry.build)(config.clone(), bridge).map_err(|error| {
                let message = error.to_string();
                let first_line = message.lines().next().unwrap_or("");
                first_line.split(" spec ArgsPayload").next().unwrap_or(first_line).to_string()
            })
        };
        let mut backends = Vec::with_capacity(launches.inputs.len());
        // 一个 slot 发射几次时逐次查、求和；`repeat` 已经在 cost tree 的 Scale 里。
        let measured = launches.inputs.iter().enumerate().try_fold(LeafMetrics::ZERO, |mut sum, (launch, input)| {
            let mut config = slot.kernel_config.clone();
            if let Some(backends) = launches.restricted_to(launch) {
                config["backends"] = json!(backends);
            }
            let kernel = kernels.entry(format!("{} {config}", slot.kind)).or_insert_with(|| build(&config)).as_ref().map_err(String::clone)?;
            let input = serde_json::to_value(input).map_err(|error| error.to_string())?;
            let metrics = kernel.eval_json(&input).map_err(|error| error.to_string())?;
            if metrics.coverage.contains(CoverageFlags::NO_COVERAGE) || !metrics.m.time_ms.is_finite() || metrics.m.time_ms <= 0.0 {
                return Err("查到的点没有覆盖".to_string());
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

/// 一条 stream 的忙时间，按时长来源拆开。
#[derive(Clone, Debug)]
pub struct StreamTimeSplit {
    pub name: String,
    pub busy_ms: f64,
    pub measured_ms: f64,
    pub placeholder_ms: f64,
}

/// 时间线的汇总。
#[derive(Clone, Debug)]
pub struct TraceSummary {
    pub total_ms: f64,
    /// 默认 stream 因 wait 空等的时间（暴露的通信）。
    pub exposed_wait_ms: f64,
    /// 第 0 个是默认（计算）stream。
    pub streams: Vec<StreamTimeSplit>,
}

/// 时间线里默认 stream 的名字（nsys 里一般叫 compute stream）。
const COMPUTE_STREAM: &str = "compute";
const PROCESS_ID: u32 = 1;
const LAYER_LANE: u32 = 0;

fn microseconds(time_ms: f64) -> f64 {
    time_ms * 1000.0
}

/// 排时间并导出时间线。返回 (Chrome trace JSON, 排出的时间, 汇总)。program 是 `recording` 里的程序名，title 写进进程名。
pub fn chrome_trace(recording: &Recording, program: &str, compiled: &CompiledProgram, batch: &IterationBatch, durations: &MixedDurations, title: &str)
    -> Result<(Value, ScheduleResult, TraceSummary), BuildError> {
    let program_index = recording.program_index(program);
    let schedule = compiled.schedule_from_slots(&durations.slots);
    // 只留实测 slot 再排一次：每个调用的时长（end − start，async 调用的推迟不改变时长）就是它的实测部分。调用顺序与上面相同。
    let measured_only: Vec<LeafMetrics> = durations.slots.iter().zip(&durations.sources)
        .map(|(metrics, source)| if *source == DurationSource::Measured { *metrics } else { LeafMetrics::ZERO })
        .collect();
    let measured_schedule = compiled.schedule_from_slots(&measured_only);
    let call_slots = compiled.call_slot_indices();
    let tree = compiled.tree();

    // 每个 handle 的 stream 名和最后一个调用：wait 事件的名字用。
    let mut handle_last_call: HashMap<usize, (String, usize)> = HashMap::new();
    for scheduled in &schedule.calls {
        if let Some((handle_id, stream)) = async_scope_of(&recording.calls[scheduled.call_index]) {
            handle_last_call.insert(handle_id, (stream.to_string(), scheduled.call_index));
        }
    }

    let mut events = Vec::new();
    events.push(json!({"name": "process_name", "ph": "M", "pid": PROCESS_ID, "args": {"name": title}}));
    events.push(json!({"name": "thread_name", "ph": "M", "pid": PROCESS_ID, "tid": LAYER_LANE, "args": {"name": "layers (NVTX 式区间)"}}));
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
        assert_eq!(scheduled.call_index, measured.call_index, "两次排时间的调用顺序相同");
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

    // 层泳道：默认 stream 上同一 (micro-batch, 层) 的连续调用（含 wait）是一个区间。train_step 里同一层在一个 micro-batch 里出现
    // 两次（forward、backward）；不在 micro-batch 里的（单独的程序，或 train_step 里 optimizer 的分段）按出现次序加 "#2"、"#3"。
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

    // 内存 counter：激活（按时间）和常驻（常数）。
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
            "duration_note": "名字前有 \"~ \" 的调用至少一个 slot 用占位时长（unison::trace::placeholder_kind_time_ms），args.duration_source 写明",
        },
    });
    Ok((trace, schedule, summary))
}

/// 写成 JSON 文件（建好上级目录）。
pub fn write_chrome_trace(path: &Path, trace: &Value) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string(trace).expect("trace 能序列化"))
}

/// 时间线的格式：泳道、调用事件、wait 事件、层区间和内存 counter。自造 3 层 prefetch 程序，全部占位时长。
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
        // 计算 2 ms、通信 5 ms（按调用名）：通信比计算长，每层开始都空等。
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
        assert_eq!(lane_names, vec!["layers (NVTX 式区间)", "compute", "communication_stream"]);
        let calls: Vec<&serde_json::Value> = events.iter().filter(|event| event["ph"] == "X" && event["cat"] == "placeholder").collect();
        assert_eq!(calls.len(), 3 + 3, "3 次计算 + 3 次通信");
        assert!(calls.iter().all(|event| event["name"].as_str().unwrap().starts_with("~ ")));
        assert_eq!(calls.iter().find(|event| event["args"]["call"] == "layers.1.compute").unwrap()["args"]["layer"], 1);
        // 空等：序言的 5 + 两层各 5 − 2 = 11，三个 wait 事件。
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
