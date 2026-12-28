//! Consistency checks on a tiny layer, input → rms_norm → gemm; each test writes the backward, some wrong on purpose.

use language::compile::report::check;
use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, program, Extent, Tensor};
use op::{self, GemmOutput};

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

use language::compile::report::{program_memory, scheduled_memory, MemoryAccuracy};
use kernel::kernels::{ElementwiseSpec, SingleGemmSpec};
use kernel::{BackendDefaults, LeafMetrics, PerfApiBridge};
use language::batch::IterationBatch;
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{AsyncStream, Recording};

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
