//! The timeline's format: lanes, call events, wait events, layer ranges and memory counters, on a made-up 3-layer prefetch program with
//! made-up durations.

use language::compile::trace::{chrome_trace, DurationSource, SlotDurations};
use kernel::bridge::DType;
use kernel::kernels::SingleGemmSpec;
use kernel::{BackendDefaults, Dim, PerfApiBridge};
use language::batch::{IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, program, Extent, Recording, Tensor};
use op::{self, GemmOutput};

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
    let durations_without_data = SlotDurations::without_data(&compiled, &batch());
    let mut durations = SlotDurations::without_data(&compiled, &batch());
    for (slot, metrics) in compiled.tree().slots.iter().zip(&mut durations.slots) {
        metrics.m.time_ms = if slot.name.ends_with(".communication") { 5.0 } else { 2.0 };
    }
    assert!(durations.sources.iter().all(|source| *source == DurationSource::NoData));
    let without_data = chrome_trace(&recording, "forward", &compiled, &batch(), &durations_without_data, "test").unwrap();
    durations.sources.fill(DurationSource::Measured);
    let (trace, schedule, summary) = chrome_trace(&recording, "forward", &compiled, &batch(), &durations, "test").unwrap();
    assert_eq!(summary.total_ms, schedule.total_ms);
    assert!((summary.total_ms - 17.0).abs() < 1e-9, "{summary:?}");
    assert!((summary.streams[0].busy_ms - 6.0).abs() < 1e-9 && summary.calls_without_data == 0, "{summary:?}");
    let events = trace["traceEvents"].as_array().unwrap();
    let lane_names: Vec<&str> = events.iter().filter(|event| event["name"] == "thread_name").map(|event| event["args"]["name"].as_str().unwrap()).collect();
    assert_eq!(lane_names, vec!["layers (NVTX-style ranges)", "compute", "communication_stream"]);
    let calls: Vec<&serde_json::Value> = events.iter().filter(|event| event["ph"] == "X" && event["cat"] == "measured").collect();
    assert_eq!(calls.len(), 3 + 3, "3 computes + 3 communications");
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

    // Without data a call takes no time and says so.
    let (trace, _, summary) = without_data;
    assert_eq!((summary.total_ms, summary.calls_without_data), (0.0, 6));
    let calls: Vec<&serde_json::Value> = trace["traceEvents"].as_array().unwrap().iter().filter(|event| event["cat"] == "no_data").collect();
    assert_eq!(calls.len(), 6);
    assert!(calls.iter().all(|event| event["ph"] == "i" && event["name"].as_str().unwrap().starts_with("no data: ")));
}
