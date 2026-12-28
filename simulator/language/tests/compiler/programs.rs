//! Regions and layers together, the backend table, and scheduling by stream with made-up slot durations (compiled with structure_only;
//! the tests fill in each slot's time).

use std::borrow::Cow;

use cost_tree::StreamContention;

use language::compile::{CompiledProgram, LayerFolding, ScheduleResult};
use kernel::bridge::DType;
use kernel::kernels::{ElementwiseSpec, RmsNormSpec, SingleGemmSpec};
use kernel::{BackendDefaults, BuildError, CostNode, Dim, LeafMetrics, PerfApiBridge};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::dsl::{self, program, Approximation, AsyncStream, Extent, Recording, Tensor};
use op::{self, GemmOutput};

fn backend_defaults() -> BackendDefaults {
    BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"])
}

#[program("forward")]
fn forward(weight: Tensor, body: impl FnOnce(Tensor, Tensor) -> Vec<Tensor>) {
    let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(4096))], DType::Bf16, false);
    let outputs = body(input, weight);
    dsl::output_port("outputs", outputs);
}

fn record(body: impl FnOnce(Tensor, Tensor) -> Vec<Tensor>) -> Recording {
    dsl::record("NVIDIA H200", || {
        let weight = dsl::parameter("proj.weight", vec![Dim::lit(1024), Dim::lit(4096)], DType::Bf16);
        forward(weight, body);
    })
}

fn projection(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    op::gemm(name, input, weight.transposed(), GemmOutput::New)
}

fn compile(recording: &Recording, backend_defaults: &BackendDefaults) -> Result<CompiledProgram, BuildError> {
    CompiledProgram::build(recording, "forward", "test", LayerFolding::AdjacentIdentical, backend_defaults, &PerfApiBridge::structure_only().answering_misses())
}

fn invalid_program_error(recording: &Recording, backend_defaults: &BackendDefaults) -> String {
    match compile(recording, backend_defaults) {
        Err(error @ BuildError::InvalidProgram { .. }) => error.to_string(),
        Err(other) => panic!("expected InvalidProgram, got {other}"),
        Ok(_) => panic!("the build should fail"),
    }
}

/// While both streams run, the default one takes twice as long and the async one four times.
static CONTENTION: StreamContention = StreamContention { main_slowdown: 2.0, async_slowdowns: Cow::Borrowed(&[(0.0, 4.0)]) };
const CONTENDED: AsyncStream = AsyncStream::contended("aux", &CONTENTION);

/// first on the aux stream, second on the default stream, then wait.
fn overlapped(input: Tensor, weight: Tensor) -> Vec<Tensor> {
    let (handle, first) = dsl::start_async(CONTENDED, || projection("first", input, weight));
    let second = projection("second", input, weight);
    dsl::wait(handle);
    vec![first, second]
}

fn slots_with(times_ms: &[f32]) -> Vec<LeafMetrics> {
    times_ms.iter().map(|time_ms| {
        let mut metrics = LeafMetrics::ZERO;
        metrics.m.time_ms = *time_ms;
        metrics
    }).collect()
}

fn tree_time_ms(compiled: &CompiledProgram, slots: &[LeafMetrics]) -> f64 {
    f64::from(compiled.aggregate(slots, &mut Vec::new()).m.time_ms)
}

fn one_or_two_projections(chosen: &'static str) -> Recording {
    record(|input, weight| {
        vec![dsl::in_layer(0, || dsl::variant("ffn", chosen, [
            ("split", &|| {
                projection("first", input, weight);
                projection("second", input, weight)
            }),
            ("fused", &|| projection("fused", input, weight)),
        ]))]
    })
}

/// Only the chosen implementation is recorded and compiled; the recording keeps the choice and the options.
#[test]
fn variant_records_only_the_chosen_implementation() {
    let names = |recording: &Recording| recording.calls.iter().map(|call| call.name.clone()).collect::<Vec<_>>();
    let (split, fused) = (one_or_two_projections("split"), one_or_two_projections("fused"));
    assert_eq!((names(&split), names(&fused)), (vec!["first".to_string(), "second".to_string()], vec!["fused".to_string()]));
    assert_eq!(fused.segment_variants, [dsl::SegmentVariant {
        segment: "ffn".into(), chosen: "\"fused\"".into(), options: vec!["\"split\"".into(), "\"fused\"".into()], program_index: 0, layer_index: Some(0),
    }]);
    assert_eq!(compile(&fused, &backend_defaults()).unwrap().tree().slots.len(), 1);
}

#[test]
#[should_panic(expected = "ffn: no implementation \"unknown\", options [\"\\\"split\\\"\"")]
fn variant_rejects_an_unknown_choice() {
    one_or_two_projections("unknown");
}

#[test]
fn layers_fold_inside_a_region_spanning_them() {
    // Each rank runs three identical layers and one call outside layers before they meet: Max{Sum{Scale{3}, final}, …}.
    let recording = record(|input, weight| {
        dsl::per_rank(2, |_| {
            (0..3).for_each(|layer| {
                dsl::in_layer(layer, || projection("layer_work", input, weight));
            });
            projection("final_work", input, weight)
        })
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    assert_eq!(compiled.n_slots(), 4);
    // Meeting after every layer would give 3·max(1, 2) + max(10, 1) = 16.
    let slots = slots_with(&[1.0, 10.0, 2.0, 1.0]);
    assert_eq!(tree_time_ms(&compiled, &slots), 13.0);
    assert!(close(compiled.schedule_from_slots(&slots).total_ms, 13.0));
}

#[test]
fn a_region_spanning_layers_splits_the_layer_around_it() {
    // Half of layer 0 is outside the region; inside, rank 0 is in layer 0 and rank 1 outside layers. Still one Max.
    let recording = record(|input, weight| {
        dsl::in_layer(0, || projection("before", input, weight));
        dsl::per_rank(2, |rank| match rank {
            0 => dsl::in_layer(0, || projection("rank_work", input, weight)),
            _ => projection("rank_work", input, weight),
        })
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    assert_eq!(tree_time_ms(&compiled, &slots_with(&[1.0, 2.0, 5.0])), 6.0);
}

fn compile_all_identical(recording: &Recording) -> CompiledProgram {
    CompiledProgram::build(recording, "forward", "test", LayerFolding::AllIdentical, &backend_defaults(), &PerfApiBridge::structure_only().answering_misses()).unwrap()
}

/// Slots of two layer kinds share a name; their origins tell them apart and lose no call.
#[test]
fn slot_origins_name_the_calls_each_slot_prices() {
    let recording = record(|input, weight| {
        projection("before", input, weight);
        (0..5).map(|layer| dsl::in_layer(layer, || {
            if layer % 2 == 1 {
                overlapped(input, weight);
            }
            let shared = dsl::per_rank(2, |_| projection("shared", input, weight));
            dsl::include_cost_if(false, || projection("proxy", input, weight));
            shared[0]
        })).collect()
    });
    let manifest = compile_all_identical(&recording).manifest();
    let rows: Vec<_> = manifest.slots.iter().zip(&manifest.slot_origins)
        .map(|(slot, origin)| {
            assert_eq!(slot.name, format!("test.{}", origin.call));
            (origin.call.as_str(), origin.layers.clone(), origin.calls, origin.ranks.clone(), origin.stream.as_deref(), origin.excluded)
        })
        .collect();
    assert_eq!(rows, [
        ("before", vec![], 1, vec![], None, false),
        ("shared", vec![0, 2, 4], 3, vec![0], None, false),
        ("shared", vec![0, 2, 4], 3, vec![1], None, false),
        ("proxy", vec![0, 2, 4], 3, vec![], None, true),
        ("first", vec![1, 3], 2, vec![], Some("aux"), false),
        ("second", vec![1, 3], 2, vec![], None, false),
        ("shared", vec![1, 3], 2, vec![0], None, false),
        ("shared", vec![1, 3], 2, vec![1], None, false),
        ("proxy", vec![1, 3], 2, vec![], None, true),
    ]);
    let priced: u32 = manifest.slot_origins.iter().map(|origin| origin.calls).sum();
    assert_eq!(priced as usize, recording.calls.iter().filter(|call| call.op_description.is_some()).count());
    // The fold already multiplies by the calls: the origin's count must not.
    assert_eq!(tree_time_ms(&compile_all_identical(&recording), &slots_with(&[0.0, 1.0, 1.0, 9.0, 0.0, 0.0, 1.0, 1.0, 9.0])), 5.0);
}

/// Whatever changes a call's weight in the total keeps its layer apart, so one slot never mixes two weights.
#[test]
fn layers_that_weigh_a_call_differently_do_not_share_its_slot() {
    type Layer<'a> = &'a dyn Fn(Tensor, Tensor);
    let has_prefill = BatchPredicate::has_prefill();
    let plain: Layer = &|input, weight| { projection("work", input, weight); };
    let variants: [(&str, Layer); 5] = [
        ("predicate", &|input, weight| { dsl::when(&has_prefill, || projection("work", input, weight)); }),
        ("excluded", &|input, weight| { dsl::include_cost_if(false, || projection("work", input, weight)); }),
        ("rank", &|input, weight| { dsl::per_rank(2, |_| projection("work", input, weight)); }),
        ("batch", &|input, weight| { dsl::on_batch("other", || projection("work", input, weight)); }),
        ("stream", &|input, weight| {
            let (handle, _) = dsl::start_async(CONTENDED, || projection("work", input, weight));
            dsl::wait(handle);
        }),
    ];
    for (reason, variant) in variants {
        let recording = record(|input, weight| {
            dsl::in_layer(0, || plain(input, weight));
            dsl::in_layer(1, || variant(input, weight));
            dsl::in_layer(2, || plain(input, weight));
            vec![input]
        });
        let compiled = compile_all_identical(&recording);
        assert_eq!(compiled.slot_origins()[0].layers, [0, 2], "{reason}");
        assert!(compiled.slot_origins()[1..].iter().all(|origin| origin.layers == [1]), "{reason}");
    }
    // The same layer in two ranks of a region spanning layers: each rank folds its own.
    let recording = record(|input, weight| {
        dsl::per_rank(2, |_| (0..3).for_each(|layer| dsl::in_layer(layer, || plain(input, weight))));
        vec![input]
    });
    let compiled = compile_all_identical(&recording);
    let rows: Vec<_> = compiled.slot_origins().iter().map(|origin| (origin.ranks.clone(), origin.layers.clone())).collect();
    assert_eq!(rows, [(vec![0], vec![0, 1, 2]), (vec![1], vec![0, 1, 2])]);
}

#[test]
fn async_inside_each_layer_becomes_parallel() {
    let recording = record(|input, weight| (0..2).flat_map(|layer| dsl::in_layer(layer, || overlapped(input, weight))).collect());
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    // The two identical layers fold into one Scale{2}; the layer is a Parallel of two branches.
    assert_eq!(compiled.n_slots(), 2);
    let slots = slots_with(&[1.0, 3.0]);
    // Async takes 4; the default stream does 2 of its 3 meanwhile and the last 1 at its original speed.
    assert_eq!(tree_time_ms(&compiled, &slots), 2.0 * 5.0);
    assert_eq!(call_times(&recording, &compiled, &slots)[..3], [("first", 0.0, 4.0), ("second", 0.0, 5.0), ("wait", 5.0, 5.0)]);
    // The async stream ends last: the default one takes 2, async does 0.5 meanwhile and waits show the rest.
    let schedule = compiled.schedule_from_slots(&slots_with(&[3.0, 1.0]));
    assert!(close(schedule.total_ms, 2.0 * 4.5) && close(schedule.exposed_wait_ms, 2.0 * 2.5), "{schedule:?}");
    // No contention when one stream has no work.
    for times_ms in [[0.0, 3.0], [3.0, 0.0]] {
        let slots = slots_with(&times_ms);
        assert_eq!(tree_time_ms(&compiled, &slots), 6.0);
        assert!(close(compiled.schedule_from_slots(&slots).total_ms, 6.0));
    }
}

#[test]
fn schedule_and_tree_agree_on_nested_ranks_and_streams() {
    // An async window inside per_rank (TP shared expert), per_rank inside an async window (DP shared expert), serial calls around.
    let recording = record(|input, weight| {
        let mut outputs = vec![projection("before", input, weight)];
        outputs.extend(dsl::per_rank(2, |_| overlapped(input, weight)).concat());
        let (handle, shared) = dsl::start_async(CONTENDED, || dsl::per_rank(2, |_| projection("shared", input, weight)));
        outputs.push(projection("dispatch", input, weight));
        outputs.extend(dsl::per_rank(2, |_| projection("routed", input, weight)));
        dsl::wait(handle);
        outputs.extend(shared);
        outputs.push(projection("after", input, weight));
        outputs
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    // Slots: before; rank0 first, second; rank1 first, second; shared ×2; dispatch; routed ×2; after.
    let slots = slots_with(&[1.0, 2.0, 5.0, 7.0, 3.0, 4.0, 6.0, 2.0, 1.0, 3.0, 1.5]);
    // rank0: async 2 takes 8, main 5 = 4 in 8 + 1 → 9; rank1: main 3 takes 6, async 7 = 1.5 in 6 + 5.5 → 11.5.
    // Shared 6 against dispatch 2 + routed 3: main takes 10, async does 2.5 meanwhile + 3.5 → 13.5.
    let expected = 1.0 + 11.5 + 13.5 + 1.5;
    assert!((tree_time_ms(&compiled, &slots) - expected).abs() < 1e-5);
    assert!((compiled.schedule_from_slots(&slots).total_ms - expected).abs() < 1e-6);
}

fn tokens(token_count: u32) -> IterationBatch {
    IterationBatch { token_count, padded_token_count: token_count, request_count: 1, ..Default::default() }
}

/// (row count, whether it runs) of each slot.
fn slot_rows(compiled: &CompiledProgram, batch: &IterationBatch) -> Vec<(u64, bool)> {
    let (inputs, executed) = compiled.slot_inputs(batch);
    inputs.iter().map(|input| serde_json::to_value(input).unwrap()["m"].as_u64().unwrap()).zip(executed).collect()
}

#[test]
fn calls_evaluate_on_the_batch_their_path_names() {
    // Layer 1 computes each request's last rows (bounded replay); layer 2 splits into ranks another way, with ranks in each group.
    let recording = record(|input, weight| {
        let mut outputs = vec![dsl::in_layer(0, || projection("proj", input, weight))];
        outputs.push(dsl::on_batch("late", || dsl::in_layer(1, || projection("proj", input, weight))));
        outputs.extend(dsl::in_layer(2, || dsl::on_batch("groups", || {
            dsl::per_rank_with_local_batch(2, |_| dsl::per_rank_with_local_batch(2, |_| projection("member", input, weight)))
        })).concat());
        outputs
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    let group = |first: u32, second: u32| IterationBatch::from_rank_batches(vec![tokens(first), tokens(second)]);
    let batch = tokens(1000).with_named_batch("late", tokens(128))
        .with_named_batch("groups", IterationBatch::from_rank_batches(vec![group(10, 20), group(30, 40)]));
    // The first two layers differ only in the batch, and must not fold.
    assert_eq!(slot_rows(&compiled, &batch), [1000, 128, 10, 20, 30, 40].map(|rows| (rows, true)));
}

#[test]
fn identical_calls_in_layers_that_do_not_fold_are_evaluated_once() {
    // Only "head" differs (a predicate in the second layer), so the layers do not fold; "proj" is the same op on the same batch.
    let small = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 256);
    let recording = record(|input, weight| {
        vec![
            dsl::in_layer(0, || projection("proj", input, weight)),
            dsl::in_layer(0, || projection("head", input, weight)),
            dsl::in_layer(1, || projection("proj", input, weight)),
            dsl::in_layer(1, || dsl::when(&small, || projection("head", input, weight))),
            dsl::on_batch("late", || dsl::in_layer(2, || projection("proj", input, weight))),
        ]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    assert_eq!(compiled.reused_slots(), [None, None, Some(0..1), None, None]);
    let batch = tokens(1000).with_named_batch("late", tokens(128));
    assert_eq!(slot_rows(&compiled, &batch), [(1000, true), (1000, true), (1000, true), (1000, false), (128, true)]);
}

#[test]
fn predicates_are_judged_on_the_batch_where_when_is_written() {
    let small = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 256);
    let recording = record(|input, weight| {
        let outside = dsl::when(&small, || dsl::on_batch("late", || projection("outside", input, weight)));
        let inside = dsl::on_batch("late", || dsl::when(&small, || projection("inside", input, weight)));
        let replayed = dsl::when(&BatchPredicate::flag("replays"), || projection("replayed", input, weight));
        vec![outside, inside, replayed]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    let batch = |replays| tokens(1000).with_named_batch("late", tokens(128)).with_flag("replays", replays);
    assert_eq!(slot_rows(&compiled, &batch(true)), [(128, false), (128, true), (1000, true)]);
    assert_eq!(slot_rows(&compiled, &batch(false)), [(128, false), (128, true), (1000, false)]);
}

#[test]
fn named_rows_come_from_the_deployment() {
    let recording = record(|input, weight| {
        // A declared row count that no call uses is fine.
        dsl::provide_row_counts(&[RowCountSource::Named("logits"), RowCountSource::Named("unused")]);
        vec![projection("lm_head", dsl::view_with_rows(input, RowCountSource::Named("logits"), "logits_input"), weight)]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    assert_eq!(slot_rows(&compiled, &tokens(1000).with_row_count("logits", 7)), [(7, true)]);
}

fn build_error(region: impl FnOnce(Tensor, Tensor) -> Vec<Tensor>) -> String {
    match compile(&record(region), &backend_defaults()) {
        Ok(_) => panic!("the program must not build"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn undeclared_row_counts_fail_when_the_program_is_built() {
    let logits = RowCountSource::Named("logits");
    // As an operand's rows, and the name and the call are in the message.
    let error = build_error(|input, weight| vec![projection("lm_head", dsl::view_with_rows(input, logits, "logits_input"), weight)]);
    assert!(error.contains("\"logits\"") && error.contains("lm_head"), "{error}");
    // Only in a predicate.
    let error = build_error(|input, weight| vec![dsl::when(&BatchPredicate::row_count_at_most(logits, 4), || projection("guarded", input, weight))]);
    assert!(error.contains("\"logits\"") && error.contains("guarded"), "{error}");
    // Only inside a merged call.
    let error = build_error(|input, weight| vec![op::repeat("twice", 2, || op::elementwise_with_bytes("inner", &[input, weight], logits, 8.into(), 8.into(), 4.into(), DType::Bf16))]);
    assert!(error.contains("\"logits\"") && error.contains("twice"), "{error}");
    // Another name does not help.
    let error = build_error(|input, weight| {
        dsl::provide_row_counts(&[RowCountSource::Named("logit")]);
        vec![projection("lm_head", dsl::view_with_rows(input, logits, "logits_input"), weight)]
    });
    assert!(error.contains("\"logits\"") && error.contains("{\"logit\"}"), "{error}");
}

#[test]
fn element_counts_that_depend_on_the_batch_are_checked_in_every_batch() {
    let grouped = RowCountSource::Named("grouped");
    let recording = record(|input, weight| {
        dsl::provide_row_counts(&[grouped]);
        let groups = dsl::when(&BatchPredicate::has_prefill().negated(), || op::reshape("groups", input,
            vec![Extent::BatchRows(grouped), Extent::Fixed(input.last_dim() / 2_u32)]));
        let _ = groups;
        vec![projection("proj", input, weight)]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    let eval = |batch: &IterationBatch| compiled.eval(batch, &mut Vec::new(), &mut Vec::new());
    eval(&tokens(10).with_row_count("grouped", 20));
    // The reshape does not run in this batch.
    eval(&IterationBatch { prefill_chunk_pairs: vec![(0, 10)], ..tokens(10).with_row_count("grouped", 3) });
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eval(&tokens(10).with_row_count("grouped", 19)))).unwrap_err();
    let message = panicked.downcast_ref::<String>().unwrap();
    assert!(message.contains("groups") && message.contains("Named(\"grouped\")"), "{message}");
}

#[test]
fn own_rank_is_always_recorded_and_marked_unless_the_ranks_match() {
    let marks = |region: fn(Tensor, Tensor) -> Vec<Tensor>| {
        let recording = record(|input, weight| vec![dsl::own_rank("ranks", region(input, weight))]);
        // Marked or not, it builds and runs.
        let batch = IterationBatch::from_rank_batches(vec![tokens(7), tokens(8)]);
        compile(&recording, &backend_defaults()).unwrap().eval(&batch, &mut Vec::new(), &mut Vec::new());
        let choice = recording.calls.iter().find(|call| call.name == "ranks").unwrap();
        assert_eq!(choice.rank_choice, Some(dsl::RankChoice::Own));
        choice.approximations.len()
    };
    assert_eq!(marks(|input, weight| dsl::per_rank(2, |_| projection("proj", input, weight))), 0);
    let own_rows = |input: Tensor, weight: Tensor| dsl::per_rank_with_local_batch(2, |_| {
        projection("proj", dsl::view_with_rows(input, RowCountSource::Tokens, "own_rows"), weight)
    });
    assert_eq!(marks(own_rows), 1);
    assert_eq!(marks(|input, weight| dsl::per_rank(2, |rank| if rank == 0 { projection("proj", input, weight) } else { input })), 1);
}

#[test]
fn approximations_stay_on_their_own_call_and_survive_merging() {
    let borrowed = Approximation::PriceOnly("borrowed");
    let recording = record(|input, weight| {
        let marked = projection("marked", input, weight).approximated(borrowed);
        let plain = projection("plain", input, weight);
        let merged = op::repeat("merged", 2, || projection("inner", input, weight).approximated(borrowed));
        let by_price = op::fastest("by_price", vec![
            op::Candidate::new(|| vec![projection("left", input, weight)]), op::Candidate::new(|| vec![projection("right", input, weight)])])[0];
        let few_rows = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 4);
        let by_rule = op::fastest("by_rule", vec![op::Candidate::new(|| vec![projection("left", input, weight)]).only_if(few_rows.clone()),
            op::Candidate::new(|| vec![projection("right", input, weight)]).only_if(few_rows.negated())])[0];
        let bytes = op::elementwise("bytes", &[input], vec![input.last_dim()], input.dtype());
        vec![marked, plain, merged, by_price, by_rule, bytes]
    });
    let of = |name: &str| recording.calls.iter().find(|call| call.name == name).unwrap().approximations.clone();
    assert_eq!(of("marked"), [("marked".to_string(), borrowed)]);
    assert_eq!(of("merged"), [("inner".to_string(), borrowed)]);
    assert!(of("plain").is_empty() && of("by_rule").is_empty());
    assert!(matches!(of("by_price")[..], [(_, Approximation::Undefined(_))]));
    assert_eq!(of("bytes"), [("bytes".to_string(), dsl::ONLY_BYTES_KNOWN)]);
}

#[test]
#[should_panic(expected = "the deployment did not give batch late")]
fn a_batch_the_deployment_did_not_give_is_rejected() {
    let recording = record(|input, weight| vec![dsl::on_batch("late", || projection("proj", input, weight))]);
    compile(&recording, &backend_defaults()).unwrap().slot_inputs(&tokens(1000).with_named_batch("draft", tokens(8)));
}

#[test]
fn handles_issued_together_on_one_stream_queue_in_one_branch() {
    let recording = record(|input, weight| {
        let (first_handle, first) = dsl::start_async(AsyncStream::new("aux"), || projection("first", input, weight));
        let (second_handle, second) = dsl::start_async(AsyncStream::new("aux"), || projection("second", input, weight));
        dsl::wait(first_handle);
        dsl::wait(second_handle);
        vec![first, second]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    let slots = slots_with(&[1.0, 2.0]);
    assert_eq!(tree_time_ms(&compiled, &slots), 3.0);
    assert_eq!(call_times(&recording, &compiled, &slots), vec![("first", 0.0, 1.0), ("second", 1.0, 3.0), ("wait", 0.0, 1.0), ("wait", 1.0, 3.0)]);
}

/// (name, backends in the config) of each slot.
fn slot_backends(compiled: &CompiledProgram) -> Vec<(String, serde_json::Value)> {
    compiled.tree().slots.iter().map(|slot| (slot.name.clone(), slot.kernel_config["backends"].clone())).collect()
}

#[test]
fn call_entry_wins_over_kind_entries() {
    // Two layers with the same call names (which have no layer number): the call name entry applies to both, and they still fold.
    let recording = record(|input, weight| {
        (0..2).flat_map(|layer| dsl::in_layer(layer, || vec![projection("q_proj", input, weight), projection("o_proj", input, weight)])).collect()
    });
    let backend_defaults = BackendDefaults::new()
        .kind::<SingleGemmSpec>(&["torch"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"])
        .call("o_proj", &["cublas"]);
    let compiled = compile(&recording, &backend_defaults).unwrap();
    assert_eq!(slot_backends(&compiled), vec![
        ("test.q_proj".to_string(), serde_json::json!(["torch_linear"])),
        ("test.o_proj".to_string(), serde_json::json!(["cublas"])),
    ]);
}

#[test]
fn kind_with_dtype_wins_over_kind() {
    let recording = record(|input, weight| vec![projection("proj", input, weight)]);
    let with_dtype = BackendDefaults::new().kind::<SingleGemmSpec>(&["torch"]).kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"]);
    assert_eq!(slot_backends(&compile(&recording, &with_dtype).unwrap())[0].1, serde_json::json!(["torch_linear"]));
    let other_dtype = BackendDefaults::new().kind::<SingleGemmSpec>(&["torch"]).kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"]);
    assert_eq!(slot_backends(&compile(&recording, &other_dtype).unwrap())[0].1, serde_json::json!(["torch"]));
}

/// A prefixed call has its own slot and takes the backend entry written for the plain name; inside a composite only the merged
/// call has the prefix.
#[test]
fn call_prefix_names_slots_and_keeps_backends() {
    let recording = record(|input, weight| {
        let hidden = projection("o_proj", input, weight);
        let run = || op::repeat("steps", 2, || { projection("gemm", input, weight); });
        run();
        dsl::call_prefix("mtp", || {
            projection("o_proj", input, weight);
            run();
        });
        vec![hidden]
    });
    let compiled = compile(&recording, &backend_defaults().call("o_proj", &["cublas"])).unwrap();
    let (o_proj, gemm) = (serde_json::json!(["cublas"]), serde_json::json!(["transformer_engine"]));
    assert_eq!(slot_backends(&compiled), [("test.o_proj", &o_proj), ("test.steps.gemm", &gemm), ("test.mtp.o_proj", &o_proj), ("test.mtp.steps.gemm", &gemm)]
        .map(|(name, backends)| (name.to_string(), backends.clone())));
}

#[test]
fn misspelled_call_name_is_rejected() {
    let recording = record(|input, weight| dsl::in_layer(0, || vec![projection("attn.o_proj", input, weight)]));
    // A call name with a layer number, or a misspelled one, matches no call.
    let misspelled = backend_defaults().call("layers.0.attn.o_proj", &["cublas"]).call("attn.oproj", &["cublas"]);
    let message = invalid_program_error(&recording, &misspelled);
    assert!(message.contains("layers.0.attn.o_proj") && message.contains("attn.oproj"), "{message}");
    assert!(compile(&recording, &backend_defaults().call("attn.o_proj", &["cublas"])).is_ok());
}

#[test]
fn missing_entry_is_rejected() {
    let recording = record(|input, weight| {
        let projected = projection("proj", input, weight);
        let norm_weight = dsl::parameter("norm.weight", vec![Dim::lit(1024)], DType::Bf16);
        vec![op::rms_norm("norm", projected, norm_weight, None)]
    });
    match compile(&recording, &backend_defaults()) {
        Err(BuildError::MissingBackendDefaults { call, kind: "rms_norm", compute_dtype: Some(DType::Bf16) }) => assert_eq!(call, "norm"),
        Err(other) => panic!("expected MissingBackendDefaults, got {other}"),
        Ok(_) => panic!("a missing entry should fail the build"),
    }
    assert!(compile(&recording, &backend_defaults().kind::<RmsNormSpec>(&["flashinfer"])).is_ok());
}

// ───── Scheduling by stream ─────

/// Slots whose name ends in ".communication" take communication_ms, the others compute_ms.
fn schedule_with(compiled: &CompiledProgram, compute_ms: f32, communication_ms: f32) -> ScheduleResult {
    let slots: Vec<LeafMetrics> = compiled.tree().slots.iter().map(|slot| {
        let mut metrics = LeafMetrics::ZERO;
        metrics.m.time_ms = if slot.name.ends_with(".communication") { communication_ms } else { compute_ms };
        metrics
    }).collect();
    compiled.schedule_from_slots(&slots)
}

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-9
}

/// FSDP-like prefetch, 3 layers: the prologue starts and awaits layer 0's; layer i awaits its own, starts layer i+1's, computes.
fn prefetch_recording() -> Recording {
    record(|input, weight| {
        let (mut pending, _) = dsl::start_async(AsyncStream::new("communication_stream"), || projection("communication", input, weight));
        let mut outputs = Vec::new();
        for layer in 0..3 {
            outputs.push(dsl::in_layer(layer, || {
                dsl::wait(pending);
                if layer < 2 {
                    pending = dsl::start_async(AsyncStream::new("communication_stream"), || projection("communication", input, weight)).0;
                }
                projection("compute", input, weight)
            }));
        }
        outputs
    })
}

#[test]
fn communication_shorter_than_compute_is_hidden() {
    let compiled = compile(&prefetch_recording(), &backend_defaults()).unwrap();
    // Communication 1 < compute 4: only the prologue's is exposed, the others hide behind compute. Total = 1 + 3·4.
    let schedule = schedule_with(&compiled, 4.0, 1.0);
    assert!(close(schedule.total_ms, 1.0 + 3.0 * 4.0), "{schedule:?}");
    assert!(close(schedule.exposed_wait_ms, 1.0), "{schedule:?}");
    assert_eq!(schedule.streams.iter().map(|stream| stream.name.as_str()).collect::<Vec<_>>(), vec!["default", "communication_stream"]);
    assert!(close(schedule.streams[0].busy_ms, 12.0) && close(schedule.streams[1].busy_ms, 3.0));
    assert_eq!(compiled.n_slots(), 1 + 2 + 1, "prologue 1 + layers 0 and 1 folded (communication and compute, 1 each) + layer 2 (compute only)");
}

#[test]
fn communication_longer_than_compute_is_exposed() {
    let compiled = compile(&prefetch_recording(), &backend_defaults()).unwrap();
    // Communication 5 > compute 2: total = 3·5 back to back + 2 for the last layer. Idle = 5 (prologue) + 5 − 2 in two layers.
    let schedule = schedule_with(&compiled, 2.0, 5.0);
    assert!(close(schedule.total_ms, 3.0 * 5.0 + 2.0), "{schedule:?}");
    assert!(close(schedule.exposed_wait_ms, 5.0 + 2.0 * (5.0 - 2.0)), "{schedule:?}");
}

#[test]
fn async_spanning_two_layers_is_scheduled() {
    // Starts in layer 0, waits in layer 2: communication overlaps the compute of layers 0 and 1.
    let recording = record(|input, weight| {
        let (handle, communicated) = dsl::in_layer(0, || {
            let started = dsl::start_async(AsyncStream::new("communication_stream"), || projection("communication", input, weight));
            projection("compute", input, weight);
            started
        });
        dsl::in_layer(1, || projection("compute", input, weight));
        let last = dsl::in_layer(2, || {
            dsl::wait(handle);
            op::elementwise("compute", &[communicated], vec![Dim::lit(1024)], DType::Bf16)
        });
        vec![last]
    });
    let with_elementwise = backend_defaults().kind::<ElementwiseSpec>(&["triton"]);
    let compiled = compile(&recording, &with_elementwise).unwrap();
    // Communication 5: layers 0 and 1 compute until 4, layer 2 waits until 5 and then computes 2.
    let schedule = schedule_with(&compiled, 2.0, 5.0);
    assert!(close(schedule.total_ms, 5.0 + 2.0), "{schedule:?}");
    assert!(close(schedule.exposed_wait_ms, 1.0), "{schedule:?}");
    // Communication 3 ends before layer 1 does (4): no idle wait.
    let schedule = schedule_with(&compiled, 2.0, 3.0);
    assert!(close(schedule.total_ms, 6.0) && close(schedule.exposed_wait_ms, 0.0), "{schedule:?}");
}

/// (name, start, end) of each call.
fn call_times<'a>(recording: &'a Recording, compiled: &CompiledProgram, slots: &[LeafMetrics]) -> Vec<(&'a str, f64, f64)> {
    let schedule = compiled.schedule_from_slots(slots);
    schedule.calls.iter().map(|call| (recording.calls[call.call_index].name.as_str(), call.start_ms, call.end_ms)).collect()
}

const BACKLOGGED: AsyncStream = AsyncStream::new("aux");

#[test]
fn empty_window_behind_a_backlog_has_no_contention() {
    // The stream has a backlog of communication when a window with contention opens on it.
    let recording = record(|input, weight| {
        let (_, backlog) = dsl::start_async(BACKLOGGED, || projection("backlog", input, weight));
        let (handle, shared) = dsl::start_async(CONTENDED, || projection("shared", input, weight));
        let routed = projection("routed", input, weight);
        dsl::wait(handle);
        vec![backlog, shared, routed]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    // Empty window (`dsl::when` fails): compute 2, then the backlog until 5, no contention. Slowing it would give more.
    let empty = slots_with(&[5.0, 0.0, 2.0]);
    assert_eq!(call_times(&recording, &compiled, &empty), vec![("backlog", 0.0, 5.0), ("shared", 5.0, 5.0), ("routed", 0.0, 2.0), ("wait", 2.0, 5.0)]);
    assert!(close(compiled.schedule_from_slots(&empty).exposed_wait_ms, 3.0));
    assert_eq!(tree_time_ms(&compiled, &empty), 5.0);
    // Window with work: async 1 takes 4, so does compute 2; 5 + 1 = 6 on the stream.
    assert_eq!(tree_time_ms(&compiled, &slots_with(&[5.0, 1.0, 2.0])), 6.0);
    // Short backlog: the compute side decides.
    assert_eq!(tree_time_ms(&compiled, &slots_with(&[1.0, 1.0, 2.0])), 4.0);
}

#[test]
fn work_issued_in_each_rank_and_awaited_outside_keeps_every_rank() {
    // Each rank starts its own communication and computes; the one started outside queues behind both ranks'.
    let recording = record(|input, weight| {
        let mut handles = Vec::new();
        let mut outputs = dsl::per_rank(2, |_| {
            let (handle, communicated) = dsl::start_async(AsyncStream::new("network"), || projection("communicate", input, weight));
            handles.push(handle);
            dsl::per_rank(2, |_| projection("compute", input, weight));
            communicated
        });
        let (last, communicated) = dsl::start_async(AsyncStream::new("network"), || projection("reduce", input, weight));
        handles.into_iter().for_each(dsl::wait);
        outputs.extend([projection("after", input, weight), communicated]);
        dsl::wait(last);
        outputs
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    // Slots: rank 0 communicates 3, computes max(1, 2); rank 1 communicates 7, computes max(4, 1); reduce 2; after 1.
    let slots = slots_with(&[3.0, 1.0, 2.0, 7.0, 4.0, 1.0, 2.0, 1.0]);
    assert_eq!(call_times(&recording, &compiled, &slots), vec![
        ("communicate", 0.0, 3.0), ("compute", 0.0, 1.0), ("compute", 0.0, 2.0),
        ("communicate", 0.0, 7.0), ("compute", 0.0, 4.0), ("compute", 0.0, 1.0),
        ("reduce", 7.0, 9.0), ("wait", 4.0, 4.0), ("wait", 4.0, 7.0), ("after", 7.0, 8.0), ("wait", 8.0, 9.0),
    ]);
    assert_eq!(tree_time_ms(&compiled, &slots), 9.0);
}

#[test]
fn wait_ends_with_its_own_handle_not_the_stream() {
    let recording = record(|input, weight| {
        let (first, communicated) = dsl::start_async(AsyncStream::new("network"), || projection("first", input, weight));
        let (second, _) = dsl::start_async(AsyncStream::new("network"), || projection("second", input, weight));
        dsl::wait(first);
        let computed = projection("compute", input, weight);
        dsl::wait(second);
        vec![communicated, computed]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    assert_eq!(call_times(&recording, &compiled, &slots_with(&[1.0, 5.0, 2.0])),
        vec![("first", 0.0, 1.0), ("second", 1.0, 6.0), ("wait", 0.0, 1.0), ("compute", 1.0, 3.0), ("wait", 3.0, 6.0)]);
}

#[test]
fn async_streams_issued_together_become_one_parallel() {
    // Stage A of V4.1 attention: main on the default stream, compressor and weights_proj each on an async one.
    let recording = record(|input, weight| {
        let (compressor, compressed) = dsl::start_async(AsyncStream::contended("compressor", &CONTENTION), || projection("compressor", input, weight));
        let (weights, projected) = dsl::start_async(AsyncStream::contended("weights", &CONTENTION), || projection("weights_proj", input, weight));
        let main = projection("main", input, weight);
        dsl::wait(compressor);
        dsl::wait(weights);
        vec![compressed, projected, main]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    let CostNode::Labeled { child, .. } = &compiled.tree().root else { panic!("{:?}", compiled.tree().root) };
    let CostNode::Sum(nodes) = child.as_ref() else { panic!("{child:?}") };
    assert!(matches!(nodes.as_slice(), [CostNode::Parallel { children, .. }] if children.len() == 3), "{nodes:?}");
    // All three branches have work; the longest async one, 6, decides: main 4 takes 8, async does 2 meanwhile + 4.
    // The compressor's 2 end at 8.
    let slots = slots_with(&[2.0, 6.0, 4.0]);
    assert!((tree_time_ms(&compiled, &slots) - 12.0).abs() < 1e-5);
    assert!(close(compiled.schedule_from_slots(&slots).exposed_wait_ms, 4.0));
    assert!((compiled.schedule_from_slots(&slots).total_ms - 12.0).abs() < 1e-6);
    assert_eq!(tree_time_ms(&compiled, &slots_with(&[0.0, 0.0, 4.0])), 4.0, "only one branch has work");
}

#[test]
fn contained_windows_nest() {
    // V4.1's mHC coefficient branch runs beside the whole attention, which has its own window; both end in the same run of waits.
    let recording = record(|input, weight| {
        let (coefficients, coefficient) = dsl::start_async(AsyncStream::contended("mhc", &CONTENTION), || projection("coefficients", input, weight));
        let before = projection("before", input, weight);
        let (side, compressed) = dsl::start_async(AsyncStream::contended("compressor", &CONTENTION), || projection("compressor", input, weight));
        let main = projection("main", input, weight);
        dsl::wait(side);
        dsl::wait(coefficients);
        vec![coefficient, before, compressed, main]
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    let time_ms = |times_ms: &[f32]| {
        let slots = slots_with(times_ms);
        let total_ms = compiled.schedule_from_slots(&slots).total_ms;
        assert!((tree_time_ms(&compiled, &slots) - total_ms).abs() < 1e-5);
        total_ms
    };
    // Inner: async 2 takes 8, main 4 too; plus before 1 = 9. Outer: async 3 takes 12, main does 6 meanwhile + 3.
    assert!((time_ms(&[3.0, 1.0, 2.0, 4.0]) - 15.0).abs() < 1e-6);
    // No work in the coefficient branch: only the inner contention is left.
    assert!((time_ms(&[0.0, 1.0, 2.0, 4.0]) - 9.0).abs() < 1e-6);
}

/// The second window starts before the first is waited for, and the first ends first: they cross.
fn crossing_windows(left: AsyncStream) -> Recording {
    record(|input, weight| {
        let (first, a) = dsl::start_async(left, || projection("first", input, weight));
        let b = projection("compute", input, weight);
        let (second, c) = dsl::start_async(AsyncStream::new("right"), || projection("second", input, weight));
        let d = projection("compute", input, weight);
        dsl::wait(first);
        let e = projection("compute", input, weight);
        dsl::wait(second);
        vec![a, b, c, d, e]
    })
}

#[test]
fn crossing_windows_are_rejected_only_when_contended() {
    let message = invalid_program_error(&crossing_windows(AsyncStream::contended("left", &CONTENTION)), &backend_defaults());
    assert!(message.contains("stream left") && message.contains("first") && message.contains("crosses"), "{message}");
    let recording = crossing_windows(AsyncStream::new("left"));
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    // first 4; compute 1; second from 1 to 7; compute 1 to 2; wait for first until 4; compute 1 to 5; wait for second until 7.
    let slots = slots_with(&[4.0, 1.0, 6.0, 1.0, 1.0]);
    let schedule = compiled.schedule_from_slots(&slots);
    assert!(close(schedule.total_ms, 7.0) && close(schedule.exposed_wait_ms, 2.0 + 2.0), "{schedule:?}");
    // One tree cannot give this; the total comes from the DAG.
    assert_eq!(tree_time_ms(&compiled, &slots), 7.0);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| compiled.manifest())).is_err());
}

#[test]
fn identical_layers_share_block_trees() {
    // Each layer starts its own communication, then awaits the previous one: adjacent windows cross and are cut in every layer.
    let recording = record(|input, weight| {
        let mut pending: Option<dsl::AsyncHandle> = None;
        (0..8).map(|layer| dsl::in_layer(layer, || {
            let computed = projection("compute", input, weight);
            let issued = dsl::start_async(AsyncStream::new("network"), || projection("communication", input, weight)).0;
            if let Some(previous) = pending.replace(issued) {
                dsl::wait(previous);
            }
            computed
        })).collect()
    });
    let compiled = compile(&recording, &backend_defaults()).unwrap();
    let dag = compiled.blocks().dag();
    assert_eq!((dag.blocks().len(), dag.tree_count()), (8 + 8, 2), "one tree for compute, one for communication");
}

#[test]
fn calls_of_one_name_share_a_kernel_only_if_every_field_agrees() {
    // The weight, and so the kernel config, is the same in both layers; the heads per row and the rows come from the input.
    let slots = |second_width: u32, second_rows: RowCountSource| {
        let recording = dsl::record("NVIDIA B200", || {
            dsl::begin_program("forward".to_string());
            for (layer, (width, rows)) in [(1024, RowCountSource::Tokens), (second_width, second_rows)].into_iter().enumerate() {
                let input = dsl::input_port(&format!("input{layer}"), vec![Extent::BatchRows(rows), Extent::Fixed(Dim::lit(width))], DType::Bf16, false);
                let weight = dsl::parameter(&format!("weight{layer}"), vec![Dim::lit(128)], DType::Bf16);
                dsl::in_layer(layer, || op::per_head_rms_norm("norm", input, weight));
            }
            dsl::end_program();
        });
        let defaults = BackendDefaults::new().kind::<RmsNormSpec>(&["vllm_cuda"]);
        CompiledProgram::build(&recording, "forward", "test", LayerFolding::AllIdentical, &defaults, &PerfApiBridge::structure_only()).unwrap().n_slots()
    };
    assert_eq!(slots(1024, RowCountSource::Tokens), 1);
    assert_eq!(slots(2048, RowCountSource::Tokens), 2, "another heads_per_row");
    assert_eq!(slots(1024, RowCountSource::Requests), 2, "other rows");
}
