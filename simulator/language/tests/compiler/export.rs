//! Exports of small hand-written programs.

use serde_json::{json, Value};
use language::batch::{IterationBatch, RowCountSource};
use language::compile::export::export;
use language::compile::trace::MixedDurations;
use kernel::bridge::DType;
use kernel::kernels::SingleGemmSpec;
use kernel::{BackendDefaults, Dim, PerfApiBridge};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, CallKind, Extent, Recording, Tensor};
use op::{self, GemmOutput};
use language::compile::report;

/// Records `body(input [Tokens, 64], weight [64, 64])`; its results are the outputs.
fn program(body: impl FnOnce(Tensor, Tensor) -> Vec<Tensor>) -> Recording {
    dsl::record("NVIDIA H200", || {
        let weight = dsl::parameter("weight", vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
        dsl::begin_program("forward".into());
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
        dsl::provide_row_counts(&[KEPT_ROWS]);
        dsl::output_port("outputs", body(input, weight));
        dsl::end_program();
    })
}

fn proj(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    op::gemm(name, input, weight.transposed(), GemmOutput::New)
}

fn tokens(count: u32) -> IterationBatch {
    IterationBatch { token_count: count, padded_token_count: count, request_count: 1, ..Default::default() }
}

fn exported(recording: &Recording, batch: &IterationBatch) -> Result<Value, String> {
    let defaults = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
    let compiled = CompiledProgram::build(recording, "forward", "test", LayerFolding::AllIdentical, &defaults, &PerfApiBridge::structure_only()).unwrap();
    export(recording, "forward", &compiled, batch, |batch| MixedDurations::placeholder_only(&compiled, batch, |_| 1.0), 0)
}

fn shape(ir: &Value, name: &str) -> Value {
    ir["tensors"].as_array().unwrap().iter().find(|tensor| tensor["name"] == name).unwrap_or_else(|| panic!("no tensor {name}"))["shape"].clone()
}

const KEPT_ROWS: RowCountSource = RowCountSource::Named("kept_rows");

fn call<'a>(ir: &'a Value, name: &str) -> &'a Value {
    ir["calls"].as_array().unwrap().iter().find(|call| call["name"] == name).unwrap()
}

/// A row dimension is counted on the batch it was written on, and an op's output takes it from the input.
#[test]
fn rows_are_counted_on_the_batch_they_were_written_on() {
    let recording = program(|input, weight| {
        let own = dsl::on_batch("late", || {
            let port = dsl::input_port("late_input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
            proj("own", port, weight)
        });
        let kept = dsl::view_rows_after(input, KEPT_ROWS, KEPT_ROWS, "kept");
        let kept = dsl::on_batch("late", || proj("kept_proj", kept, weight));
        let whole = dsl::on_batch("late", || proj("unselected", input, weight));
        vec![proj("whole", input, weight), own, kept, whole]
    });
    let batch = tokens(1000).with_row_count("kept_rows", 100).with_named_batch("late", tokens(128).with_row_count("kept_rows", 100));
    let ir = exported(&recording, &batch).unwrap();
    let rows = ["whole.output", "own.output", "kept_proj.output", "unselected.output"].map(|name| shape(&ir, name)[0].clone());
    assert_eq!(rows, [json!(1000), json!(128), json!(100), json!(1000)]);
    let kept = ir["tensors"].as_array().unwrap().iter().find(|tensor| tensor["name"] == "kept").unwrap();
    assert_eq!(kept["view"]["first_row"], 100);
    // An op that runs on 128 rows but is given 1000 is reported, not resolved.
    let mismatches = call(&ir, "unselected")["row_mismatches"].as_array().unwrap();
    assert!(mismatches.iter().all(|mismatch| (&mismatch["tensor_rows"], &mismatch["op_batch_rows"]) == (&json!(1000), &json!(128))) && mismatches.len() == 2);
    assert!(["whole", "own", "kept_proj"].iter().all(|name| call(&ir, name)["row_mismatches"].is_null()));

    let memory = report::program_memory(&recording, 0, &batch);
    let bytes = |name: &str| memory.live_at_peak.iter().find(|(live, ..)| live == name).unwrap().1;
    assert_eq!((bytes("own.output"), bytes("kept_proj.output")), (128 * 64 * 2, 100 * 64 * 2));
}

/// A row count the deployment does not give is unknown in the export and named by the memory report.
#[test]
fn a_missing_row_count_is_unknown() {
    let recording = program(|input, weight| {
        dsl::view_with_rows(input, KEPT_ROWS, "kept");
        let made = dsl::uninitialized_activation("made", vec![Extent::BatchRows(KEPT_ROWS), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
        let output = proj("proj", input, weight);
        dsl::record_call(CallKind::Identity, "fill", vec![output], vec![made], None);
        vec![output, made]
    });
    let ir = exported(&recording, &tokens(10)).unwrap();
    assert_eq!(shape(&ir, "made"), json!([null, 64]));
    let memory = report::program_memory(&recording, 0, &tokens(10));
    assert!(memory.accuracy.to_string().contains("made"), "{}", memory.accuracy);
    assert!(memory.live_at_peak.iter().all(|(name, ..)| name != "made"));
}

/// One branch may be a value that exists either way: "project if needed, else keep the input".
#[test]
fn a_branch_may_keep_its_input() {
    let predicate = language::batch::BatchPredicate::flag("projects");
    let recording = program(|input, weight| {
        vec![proj("next", dsl::if_else(&predicate, "joined", || proj("proj", input, weight), || input), weight)]
    });
    for (flag, expected) in [(true, "proj.output"), (false, "input")] {
        let ir = exported(&recording, &tokens(100).with_flag("projects", flag)).unwrap();
        let tensors = ir["tensors"].as_array().unwrap();
        let joined = tensors.iter().find(|tensor| tensor["name"] == "joined").unwrap();
        assert_eq!(tensors.iter().find(|tensor| tensor["id"] == joined["view"]["base"]).unwrap()["name"], expected);
    }
}
