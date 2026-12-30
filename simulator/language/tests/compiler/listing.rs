use serde_json::{json, Value};
use std::collections::BTreeSet;

use language::compile::listing::{collect, is_collecting};
use language::workspace::WorkspaceParams;
use kernel::cache::interp::CoverageFlags;
use kernel::dims::Dim;
use kernel::kernels::{ElementwiseSpec, Fp8PerTokenGroupQuantSpec, Nvfp4QuantSpec, SingleGemmSpec};
use kernel::{BackendDefaults, DType, PerfApiBridge};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, Approximation, CallKind, Extent};
use op::{self, GemmOutput};

fn build(program: &str) -> CompiledProgram {
    let recording = dsl::record("NVIDIA B200", || {
        let weight = dsl::parameter("weight", vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
        dsl::begin_program(program.into());
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
        dsl::output_port("outputs", vec![op::gemm("proj", input, weight.transposed(), GemmOutput::New)]);
        dsl::end_program();
    });
    let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
    CompiledProgram::build(&recording, program, "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap()
}

fn eval(program: &CompiledProgram) -> kernel::cache::interp::LeafMetrics {
    program.eval(&IterationBatch { token_count: 8, ..Default::default() }, &mut Vec::new(), &mut Vec::new())
}

#[test]
fn every_evaluation_is_listed_in_order_and_is_a_miss() {
    let (total, runs) = collect(None, WorkspaceParams::default(), || {
        let programs = [build("forward"), build("backward")];
        programs.iter().map(eval).collect::<Vec<_>>()
    });
    assert_eq!(runs.iter().map(|run| run["program"].as_str().unwrap()).collect::<Vec<_>>(), ["forward", "backward"]);
    assert_eq!(runs[0]["calls"][0]["kernels"][0]["launches"][0]["input"], json!({ "m": 8 }));
    assert!(total.iter().all(|total| total.coverage.contains(CoverageFlags::NO_COVERAGE)));
}

/// The mode ends with the scope, also when it is left by a panic; a program built outside lists nothing.
#[test]
fn nothing_is_listed_outside_the_scope() {
    assert!(std::panic::catch_unwind(|| collect(None, WorkspaceParams::default(), || panic!("inside"))).is_err());
    assert!(!is_collecting());
    let outside = build("forward");
    let ((), runs) = collect(None, WorkspaceParams::default(), || { eval(&outside); });
    assert!(runs.is_empty());
}

/// A storage lasts to its last reader under any name, on any stream, and an `if_else` is the side this batch takes.
#[test]
fn storages_last_to_their_last_reader() {
    let few_rows = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 16);
    let recording = dsl::record("NVIDIA B200", || {
        let weight = dsl::parameter("weight", vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
        let proj = |name: &str, input| op::gemm(name, input, weight.transposed(), GemmOutput::New);
        dsl::begin_program("forward".into());
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
        let joined = dsl::if_else(&few_rows, "joined", || proj("when_few", input), || proj("when_many", input));
        let (handle, _) = dsl::start_async(dsl::AsyncStream::new("side"), || proj("side", joined));
        let last = proj("last", input);
        dsl::wait(handle);
        dsl::output_port("outputs", vec![last]);
        dsl::end_program();
    });
    let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
    let ((), runs) = collect(None, WorkspaceParams::default(), || {
        let program = CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap();
        for token_count in [8, 32] {
            program.eval(&IterationBatch { token_count, ..Default::default() }, &mut Vec::new(), &mut Vec::new());
        }
    });
    for (run, taken, other, rows) in [(&runs[0], "when_few", "when_many", 8), (&runs[1], "when_many", "when_few", 32)] {
        let find = |name: &str| run["storages"].as_array().unwrap().iter().find(|storage| storage["storage"] == name);
        let call = |name: &str| run["calls"].as_array().unwrap().iter().position(|call| call["name"] == name).unwrap();
        assert!(find(&format!("{other}.output")).is_none());
        let storage = find(&format!("{taken}.output")).unwrap();
        assert_eq!(storage["bytes"], json!(rows * 64 * 2));
        assert_eq!(storage["aliases"], json!(["joined"]));
        assert_eq!(storage["first_write"], json!(call(taken)));
        assert_eq!(storage["held_by"], json!([]));
        assert!(storage["last_use"].as_array().unwrap().contains(&json!({ "stream": "side", "call": call("side") })), "{storage}");
        assert_eq!(find("input").unwrap()["held_by"], json!(["input port"]));
        assert_eq!(find("last.output").unwrap()["held_by"], json!(["output port outputs"]));
    }
}

/// The scales of a quantized tensor are a storage of their own, until a transposed copy replaces them, and so are those a weight is
/// loaded with; a kernel's workspace is listed with it, and null where neither its op nor its math says.
#[test]
fn scales_and_workspaces_are_listed() {
    let recording = dsl::record("NVIDIA B200", || {
        let weight = dsl::parameter("weight", vec![Dim::lit(256), Dim::lit(256)], DType::Bf16);
        op::attach_packed_weight_scale(weight);
        dsl::begin_program("forward".into());
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(256))], DType::Bf16, false);
        let by_rows = op::fp8_per_token_group_quant("by_rows", input, 128, "ue8m0_row_major");
        op::transpose_block_scale("transpose", by_rows, 128);
        let packed = op::fp8_per_token_group_quant("packed", input, 128, "ue8m0_packed_int32");
        let projected = op::gemm("proj", input, weight.transposed(), GemmOutput::New);
        let sum = op::add("sum", input, projected);
        dsl::output_port("outputs", vec![by_rows, packed, sum]);
        dsl::end_program();
    });
    let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"])
        .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"]).kind::<ElementwiseSpec>(&["triton"]);
    let ((), runs) = collect(None, WorkspaceParams::default(), || {
        let program = CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap();
        program.eval(&IterationBatch { token_count: 6, ..Default::default() }, &mut Vec::new(), &mut Vec::new());
    });
    let attached: Vec<Value> = runs[0]["storages"].as_array().unwrap().iter().filter(|storage| !storage["attached_to"].is_null())
        .map(|storage| json!([storage["storage"], storage["bytes"], storage["first_write"], storage["last_use"][0]["call"]])).collect();
    assert_eq!(attached, [
        json!(["by_rows.output.scale", 6 * 2 * 4, 0, 1]),
        json!(["by_rows.output.transposed_scale", 6 * 2 * 4, 1, 1]),
        json!(["packed.output.scale", 8 * 4, 2, 2]),
        json!(["weight.scale", 256 * 4, null, 3]),
    ]);
    let workspaces: Vec<&Value> = runs[0]["calls"].as_array().unwrap().iter().map(|call| &call["kernels"][0]["workspaces"]).collect();
    assert_eq!(workspaces, [&json!([]), &Value::Null, &json!([]), &Value::Null, &json!([])]);
}

/// A 4-bit value takes half a byte; its scales are listed beside it.
#[test]
fn four_bit_tensors_are_listed_at_half_a_byte() {
    let recording = dsl::record("NVIDIA B200", || {
        let weight = |name: &str, dtype| dsl::parameter(name, vec![Dim::lit(64), Dim::lit(256)], dtype);
        let (nvfp4, mxfp4) = (weight("nvfp4", DType::Nvfp4E2m1), weight("mxfp4", DType::Mxfp4E2m1));
        dsl::begin_program("forward".into());
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(256))], DType::Bf16, false);
        let linear = op::nvfp4_quant("linear", input, 16, "linear_e4m3");
        let swizzled = op::nvfp4_quant("swizzled", input, 16, "swizzled_e4m3");
        dsl::record_call(CallKind::Identity, "read", vec![nvfp4, mxfp4], vec![], None);
        dsl::output_port("outputs", vec![linear, swizzled]);
        dsl::end_program();
    });
    let backends = BackendDefaults::new().kind::<Nvfp4QuantSpec>(&["vllm_cuda"]);
    let ((), runs) = collect(None, WorkspaceParams::default(), || {
        let program = CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap();
        program.eval(&IterationBatch { token_count: 6, ..Default::default() }, &mut Vec::new(), &mut Vec::new());
    });
    let bytes = |name: &str| runs[0]["storages"].as_array().unwrap().iter().find(|storage| storage["storage"] == name).map(|storage| storage["bytes"].clone());
    for (name, expected) in [("linear.output", 6 * 128), ("linear.output.scale", 6 * 16), ("swizzled.output", 6 * 128), ("swizzled.output.scale", 128 * 16),
        ("nvfp4", 64 * 128), ("nvfp4.scale", 64 * 16), ("mxfp4", 64 * 128), ("mxfp4.scale", 64 * 8)] {
        assert_eq!(bytes(name), Some(json!(expected)), "{name}");
    }
}

/// One rank's own program goes on with its own output of a region, and says where the recording names only another's.
#[test]
fn one_rank_is_listed_with_its_own_tensors() {
    let recording = dsl::record("NVIDIA B200", || {
        let weight = dsl::parameter("weight", vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
        let proj = |name: &str, input| op::gemm(name, input, weight.transposed(), GemmOutput::New);
        dsl::begin_program("forward".into());
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
        let on_ranks = |name: &str| dsl::per_rank(3, |rank| proj(&format!("{name}{rank}"), input));
        let own = proj("reads_own", dsl::own_rank("ranks", on_ranks("a")));
        let stands = proj("reads_representative", dsl::one_rank_for_all("busiest", on_ranks("b")[0], Approximation::PriceOnly("one is priced")));
        let unsaid = proj("reads_undeclared", on_ranks("c")[0]);
        dsl::output_port("outputs", vec![own, stands, unsaid]);
        dsl::end_program();
    });
    let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
    let list = |rank: Option<Vec<u32>>| {
        let ((), mut runs) = collect(rank, WorkspaceParams::default(), || {
            eval(&CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap());
        });
        runs.remove(0)
    };
    let read = |run: &Value, name: &str| run["calls"].as_array().unwrap().iter().find(|call| call["name"] == name).unwrap()["reads"][0].clone();
    let all = list(None);
    for (name, meaning) in [("reads_own", "own"), ("reads_representative", "representative"), ("reads_undeclared", "undeclared")] {
        assert_eq!(read(&all, name)["from_rank"]["stands_for"], meaning);
    }
    let run = list(Some(vec![2]));
    assert!(run["calls"].as_array().unwrap().iter().all(|call| call["ranks"] == json!([]) || call["ranks"] == json!([2])));
    let own = read(&run, "reads_own");
    assert_eq!((&own["tensor"], &own["recorded_as"]), (&json!("a2.output"), &json!("a0.output")));
    assert_eq!(run["calls"][own["written_by"].as_u64().unwrap() as usize]["name"], "a2");
    assert_eq!(run["gaps"].as_array().unwrap().iter().map(|gap| gap["tensor"].as_str().unwrap()).collect::<BTreeSet<_>>(), BTreeSet::from(["b0.output", "c0.output"]));
    // Its memory holds its own output, and the first rank's nowhere.
    let storages: Vec<&str> = run["storages"].as_array().unwrap().iter().map(|storage| storage["storage"].as_str().unwrap()).collect();
    assert!(storages.contains(&"a2.output") && !storages.contains(&"a0.output"));
    assert_eq!(list(Some(vec![5]))["gaps"][0]["why"], "its region has 3 ranks at depth 0; rank [5] is none of them");
}

/// Of a launch of the whole group, a rank's memory holds what it reads for itself and what every rank reads.
#[test]
fn a_group_launch_lists_only_the_ranks_own_weights() {
    let recording = dsl::record("NVIDIA B200", || {
        let weight = |name: &str| dsl::parameter(name, vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
        let (experts, shared, router) = ([weight("experts0"), weight("experts1")], weight("shared"), weight("router"));
        dsl::begin_program("forward".into());
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
        let hidden = dsl::per_rank(2, |rank| op::gemm(&format!("router{rank}"), input, router.transposed(), GemmOutput::New));
        dsl::record_call(CallKind::Identity, "group_launch", vec![hidden[0], experts[0], hidden[1], experts[1], shared], vec![], None);
        dsl::set_rank_reads(vec![vec![hidden[0], experts[0]], vec![hidden[1], experts[1]]]);
        // Both ranks read the one tensor that stands for each rank's own.
        dsl::record_call(CallKind::Identity, "same_on_all", vec![shared, shared], vec![], None);
        dsl::set_rank_reads(vec![vec![shared], vec![shared]]);
        dsl::end_program();
    });
    let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
    let parameters = |rank: Option<Vec<u32>>| {
        let ((), runs) = collect(rank, WorkspaceParams::default(), || {
            eval(&CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap());
        });
        let storages = runs[0]["storages"].as_array().unwrap();
        storages.iter().filter(|storage| storage["kind"] == "parameter").map(|storage| storage["storage"].as_str().unwrap().to_string()).collect::<BTreeSet<_>>()
    };
    let named = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<BTreeSet<_>>();
    assert_eq!(parameters(None), named(&["experts0", "experts1", "shared", "router"]));
    assert_eq!(parameters(Some(vec![0])), named(&["experts0", "shared", "router"]));
    assert_eq!(parameters(Some(vec![1])), named(&["experts1", "shared", "router"]));
}
