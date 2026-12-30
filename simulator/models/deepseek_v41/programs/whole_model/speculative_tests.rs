//! TP + DSpark, DP + DSpark (vLLM) and DP + DFlash (DeepInfer): what they refuse, the draft batch, and that launches, schedule and
//! evaluation agree. The numbers are in `tests/golden/arch/deployments/deepseek_v41_*_dspark`.

use std::time::Instant;

use crate::programs::whole_model::{DeepseekV41SpeculativeModel, Deployment, DpSpeculation};
use crate::programs::whole_model::test_support::check_launches;
use crate::programs::whole_model::tests::{corpus_demand, deepinfer_engine, model_cfg, uniform_demand, DSPARK_CAPTURE, GPU};
use crate::rules::vllm;
use crate::rules::batch::{CONTEXT_ROWS, DRAFT, LATE, REJECTION_ROWS, SAMPLED_ROWS, STEP_REQUESTS, TARGET_ROWS};
use crate::rules::data_parallel::{DeepInferEngine, DeepseekV41VllmDpParallel};
use crate::rules::deepinfer_dflash::{DeepInferSampling, DflashDeepInfer};
use crate::rules::dspark::DsparkCfg;
use crate::rules::engram_fetch::EngramFetch;
use crate::rules::vllm::DeepseekV41VllmParallel;
use model_shared::routing::resolve_routing_source;
use contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use model_shared::spec::RoutingKind;
use kernel::expert_demand::ExpertDemand;
use kernel::PerfApiBridge;
use language::batch::{BatchStep, RowCountSource};
use model_testing::test_support::{config_file, exact_totals, missing_profile_rows, tree_from, Evaluated};

const DRAFT_TOKENS: u32 = 5;
/// EPLB places the target's experts: profile.db has no rows for the distribution at verify width 6, so it is not evaluated.
const EPLB_CASE: &str = "dp4_dflash_fetch_eplb";
const VERIFY: u32 = DRAFT_TOKENS + 1;

fn dspark() -> DsparkCfg {
    DsparkCfg::from_json(&config_file("deepseek_v41_flash.json")).unwrap()
}

/// The draft's routing was not recorded; uniform routing stands in for it.
fn draft_demand() -> ExpertDemand {
    let routing = resolve_routing_source(RoutingKind::Uniform, None, dspark().num_experts, 4, 1, dspark().top_k, None).unwrap();
    ExpertDemand::popularity(&routing, 1)
}

#[derive(Clone)]
enum Parallel {
    Tensor(DeepseekV41VllmParallel),
    Data(DeepseekV41VllmDpParallel, EngramFetch, Option<DflashDeepInfer>),
}

#[derive(Clone)]
struct Case {
    name: &'static str,
    parallel: Parallel,
}

impl Case {
    fn max_model_len(&self) -> u32 {
        match &self.parallel {
            Parallel::Tensor(parallel) => parallel.max_model_len,
            Parallel::Data(parallel, ..) => parallel.max_model_len,
        }
    }
}

fn data(replay: bool, fetch: EngramFetch, deepinfer: Option<(DeepInferEngine, DeepInferSampling)>) -> Parallel {
    let is_deepinfer = deepinfer.is_some();
    let dflash = deepinfer.map(|(engine, sampling)| DflashDeepInfer { draft_num_redundant_experts: engine.num_redundant_experts, graph_interval: 32, draft_graph_interval: 8, sampling });
    Parallel::Data(DeepseekV41VllmDpParallel {
        gpu_name: GPU.into(),
        max_model_len: if is_deepinfer { 1_048_576 } else { 131_072 },
        decoder_swa_bounded_replay: replay,
        max_num_batched_tokens: if is_deepinfer { 4096 } else { 2048 },
        max_num_seqs: 64,
        cudagraph_capture_sizes: vllm::vllm_default_cudagraph_capture_sizes(2048),
        deepinfer: deepinfer.map(|(engine, _)| engine),
        dp_size: 4,
    }, fetch, dflash)
}

fn cases() -> Vec<Case> {
    let tensor = |serialize_streams: bool, replay: bool| Parallel::Tensor(DeepseekV41VllmParallel {
        tp_size: 4,
        ep_size: 4,
        gpu_name: GPU.into(),
        serialize_streams,
        decoder_swa_bounded_replay: replay,
        max_model_len: 131_072,
        max_num_batched_tokens: 2048,
        max_num_seqs: 64,
        cudagraph_capture_sizes: vllm::vllm_default_cudagraph_capture_sizes(2048),
    });
    // The public preset's DeepInfer settings: forced balance, no Engram, top_p, and 5 top logprobs.
    let bench = DeepInferSampling { top_p: true, top_k: false, top_logprobs: 5 };
    let plain = DeepInferSampling::default();
    vec![
        Case { name: "tp4_dspark", parallel: tensor(false, true) },
        Case { name: "tp4_dspark_no_replay_serial", parallel: tensor(true, false) },
        Case { name: "dp4_dspark", parallel: data(true, EngramFetch::Uva, None) },
        Case { name: "dp4_dspark_no_replay", parallel: data(false, EngramFetch::Off, None) },
        Case { name: "dp4_dflash", parallel: data(true, EngramFetch::None, Some((deepinfer_engine(Some(140), false, true), bench))) },
        Case { name: "dp4_dflash_fetch_no_yoco", parallel: data(true, EngramFetch::Uva, Some((deepinfer_engine(None, true, true), plain))) },
        Case { name: EPLB_CASE, parallel: data(true, EngramFetch::Uva, Some((deepinfer_engine(None, true, false), plain))) },
    ]
}

fn build_model(case: &Case, demand: &ExpertDemand, bridge: &PerfApiBridge) -> DeepseekV41SpeculativeModel {
    let (model, dspark, draft) = (model_cfg(), dspark(), draft_demand());
    let deployment = match &case.parallel {
        Parallel::Tensor(parallel) => Deployment::tensor_parallel_dspark(&model, parallel, demand, &dspark, &draft, DRAFT_TOKENS),
        Parallel::Data(parallel, fetch, dflash) => Deployment::data_parallel_dspark(
            &model,
            parallel,
            demand,
            *fetch,
            &dspark,
            &draft,
            DRAFT_TOKENS,
            dflash.map_or(DpSpeculation::Dspark, DpSpeculation::Dflash),
        ),
    };
    DeepseekV41SpeculativeModel::build("v41", deployment.unwrap(), bridge).unwrap()
}

// ───────────────────────── Batches ─────────────────────────

fn verifies(count: u32, first: u32) -> Vec<SpeculativeDecodeInput> {
    (0..count).map(|index| SpeculativeDecodeInput { kv_len: first + 397 * index % 40_000, query_len: VERIFY, committed_rows: 1 + index % VERIFY }).collect()
}

/// A request near the model's length limit: its verify rows are shortened, and the last row stops at max_model_len − 1.
fn clipped(case: &Case, query_len: u32) -> SpeculativeDecodeInput {
    SpeculativeDecodeInput { kv_len: case.max_model_len() - 1, query_len, committed_rows: 1 }
}

fn group(prefill: &[(u32, u32)], decode_requests: Vec<SpeculativeDecodeInput>) -> SpeculativeArchGroupInput {
    let prefill_tokens: u32 = prefill.iter().map(|&(_, append)| append).sum();
    let decode_tokens: u32 = decode_requests.iter().map(|request| request.query_len).sum();
    SpeculativeArchGroupInput {
        batch_tokens: prefill_tokens + decode_tokens,
        prefill_tokens,
        decode_tokens,
        prefill_chunk_pairs: prefill.to_vec(),
        total_kv_len: decode_requests.iter().map(|request| request.kv_len).sum(),
        decode_requests,
        ..Default::default()
    }
}

fn step(groups: Vec<SpeculativeArchGroupInput>) -> SpeculativeArchInput {
    SpeculativeArchInput { draft_tokens: DRAFT_TOKENS, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, drafts_unused: false, dsa_cp: Vec::new() }
}

/// Thresholds in rows (6 per request): swap-AB 16, shared experts 256, projections 1024, replay 768, capture 2048; FULL graph 64 requests.
fn batches(case: &Case) -> Vec<(&'static str, SpeculativeArchInput)> {
    let ranks = if matches!(case.parallel, Parallel::Tensor(_)) { 1 } else { 4 };
    let groups = vec![
        ("decode_1", group(&[], verifies(1, 900))),
        ("decode_2_swapab", group(&[], verifies(2, 3000))),
        ("decode_3_above_swapab", group(&[], verifies(3, 3000))),
        ("decode_42_shared_edge", group(&[], verifies(42, 3000))),
        ("decode_43_above_edge", group(&[], verifies(43, 60_000))),
        ("decode_64_largest_graph", group(&[], verifies(64, 1200))),
        ("decode_65_above_graph", group(&[], verifies(65, 1200))),
        ("decode_clipped", group(&[], [verifies(3, 5000), vec![clipped(case, 1), clipped(case, 4)]].concat())),
        ("decode_clipped_alone", group(&[], vec![clipped(case, 2)])),
        ("prefill_1", group(&[(4000, 1)], vec![])),
        ("prefill_256", group(&[(0, 256)], vec![])),
        ("prefill_257", group(&[(1000, 257)], vec![])),
        ("prefill_768", group(&[(5000, 768)], vec![])),
        ("prefill_1024", group(&[(8192, 1024)], vec![])),
        ("prefill_1025", group(&[(8192, 1025)], vec![])),
        ("prefill_2048", group(&[(20_000, 2048)], vec![])),
        ("prefill_many", group(&[(0, 300), (8192, 900), (512, 77), (60_000, 501)], vec![])),
        ("mixed_short_append", group(&[(4000, 1), (9000, 1)], verifies(4, 1500))),
        ("mixed_small", group(&[(0, 200)], verifies(6, 7000))),
        ("mixed_large", group(&[(16_384, 1800)], verifies(24, 7001))),
        ("mixed_clipped", group(&[(3000, 1000), (0, 600)], [verifies(20, 30_000), vec![clipped(case, 3)]].concat())),
        ("eager_above_captures", group(&[(100, 2500)], verifies(3, 5000))),
    ];
    let mut batches: Vec<_> = groups.into_iter().map(|(name, group)| (name, step(vec![group; ranks]))).collect();
    if ranks > 1 {
        let idle = || group(&[], vec![]);
        batches.extend([
            ("uneven_decode", step(vec![group(&[], verifies(3, 2500)), group(&[], verifies(30, 9000)), group(&[], verifies(12, 700)), group(&[], verifies(1, 60_000))])),
            ("decode_beside_idle", step(vec![group(&[], verifies(12, 2500)), idle(), idle(), group(&[], verifies(5, 2500))])),
            ("one_rank_above_graph", step(vec![group(&[], verifies(70, 2500)), group(&[], verifies(8, 2500)), idle(), group(&[], verifies(5, 2500))])),
            ("prefill_beside_decode", step(vec![group(&[(32_000, 1500)], vec![]), group(&[], verifies(16, 5000)), group(&[(0, 90)], verifies(3, 800)), idle()])),
            ("prefill_uneven", step(vec![group(&[(0, 2048)], vec![]), group(&[(700, 100)], vec![]), group(&[(0, 250)], vec![]), group(&[(9000, 1025)], vec![])])),
            ("one_token_beside_idle", step(vec![group(&[(4000, 1)], vec![]), idle(), idle(), idle()])),
            ("clipped_beside_full", step(vec![group(&[], vec![clipped(case, 1)]), group(&[], verifies(4, 900)), group(&[], verifies(9, 900)), idle()])),
        ]);
    }
    batches
}

fn evaluate(model: &dyn SpeculativeUnifiedModel, input: &SpeculativeArchInput) -> Evaluated {
    Evaluated::new(tree_from(model.cost_log_manifest()), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs))
}

// ───────────────────────── Refused steps and batches ─────────────────────────

/// The deployment's verify width, one batch per rank, rows that add up, and contexts below the limit. A verify is shortened only at the
/// limit.
#[test]
fn refuses_bad_speculative_steps() {
    let (bridge, demand) = (PerfApiBridge::structure_only(), uniform_demand());
    for case in cases() {
        let model = build_model(&case, &demand, &bridge);
        for (name, batch) in batches(&case) {
            assert_eq!(model.check_input(&batch), Ok(()), "{} {name}", case.name);
        }
        let ranks = model.num_attn_dp_groups() as usize;
        let full = |kv_len: u32, query_len: u32| step(vec![group(&[], vec![SpeculativeDecodeInput { kv_len, query_len, committed_rows: 1 }]); ranks]);
        let mut wrong_width = full(900, VERIFY);
        wrong_width.draft_tokens = 4;
        let mut missing_group = full(900, VERIFY);
        missing_group.groups.pop();
        let mut wrong_rows = full(900, VERIFY);
        wrong_rows.groups[0].batch_tokens += 1;
        let refused = [wrong_width, missing_group, wrong_rows, full(900, 3), full(900, VERIFY + 1), full(case.max_model_len() + 1, VERIFY)];
        for (index, batch) in refused.iter().enumerate() {
            assert!(model.check_input(batch).is_err(), "{} refused {index}", case.name);
        }
    }
}

/// Build through the YAML selector so the same tests cover the public options.
fn dp_dspark(options: serde_json::Value) -> anyhow::Result<DeepseekV41SpeculativeModel> {
    let mut config = serde_json::json!({
        "model_config": config_file("deepseek_v41_flash.json"), "fp8": true, "routing": "uniform",
        "max_num_batched_tokens": 2048, "max_num_seqs": 64, "decoder_swa_bounded_replay": false,
        "cudagraph_capture_sizes": vllm::vllm_default_cudagraph_capture_sizes(2048)
    });
    config.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
    let arch: crate::archs::DeepseekV41VllmDpAttnEpMoeDspark = serde_json::from_value(config)?;
    arch.build("v41".into(), GPU, &PerfApiBridge::structure_only())
}

#[test]
fn dspark_records_the_selected_exchange_on_target_and_draft() {
    use language::dsl;
    use serde_json::json;

    for (options, expected) in [(json!({}), "GatherScatter"), (json!({"moe_backend": "deep_gemm_mega_moe"}), "MegaMoe")] {
        let deployment = dp_dspark(options).unwrap().deployment;
        let recording = dsl::record(GPU, || {
            dsl::provide_row_counts(crate::rules::batch::PROVIDED_ROW_COUNTS);
            super::DeepseekV41::new(deployment).forward();
        });
        let exchanges: Vec<_> = recording.segment_variants.iter().filter(|entry| entry.segment == "moe").collect();
        assert_eq!(exchanges.len(), 40 + 3);
        for exchange in exchanges {
            assert_eq!(exchange.chosen, expected);
            assert_eq!(exchange.options, ["GatherScatter", "MegaMoe"]);
        }
    }
}

#[test]
fn dspark_mega_moe_defaults_to_contiguous_placement() {
    use crate::layers::ffn::MoeExchange;
    use kernel::expert_placement::SlotPlacement;

    let model = dp_dspark(serde_json::json!({"moe_backend": "deep_gemm_mega_moe"})).unwrap();
    for exchange in [&model.deployment.moe, &model.deployment.speculation.as_ref().unwrap().moe] {
        let MoeExchange::MegaMoe(group) = exchange else { panic!("both models must use MegaMoE") };
        assert_eq!(group.placement, SlotPlacement::Contiguous);
    }
}

#[test]
fn dspark_mega_moe_rejects_unused_options_and_invalid_ep_splits() {
    use serde_json::json;
    let rejects = |options, field: &str| {
        let error = dp_dspark(options).err().expect("invalid option must fail");
        assert!(format!("{error:#}").contains(field), "{error:#}");
    };
    for field in ["num_redundant_experts", "draft_num_redundant_experts", "mega_moe_prefill_chunk_tokens"] {
        rejects(json!({ (field): 4 }), field);
    }
    let backend = "deep_gemm_mega_moe";
    rejects(json!({"engine": "deepinfer", "moe_backend": backend, "decoder_swa_bounded_replay": null, "cudagraph_capture_sizes": []}), "moe_backend");
    rejects(json!({"moe_backend": backend, "mega_moe_prefill_chunk_tokens": 4}), "routing: corpus");
    rejects(json!({"moe_backend": backend, "num_redundant_experts": 1}), "385 target expert slots");
    rejects(json!({"moe_backend": backend, "draft_num_redundant_experts": 1}), "129 draft expert slots");
}

#[test]
fn dspark_mega_moe_fuses_both_exchanges_and_keeps_vllm_mhc() {
    use super::launch_tests::launches;
    use serde_json::json;

    let regular = dp_dspark(json!({})).unwrap();
    let mega = dp_dspark(json!({
        "moe_backend": "deep_gemm_mega_moe",
        "num_redundant_experts": 32,
        "draft_num_redundant_experts": 8
    }))
    .unwrap();
    let idle = || group(&[], vec![]);
    // Expected pairs are (padded rows per rank, total routed rows). Empty ranks
    // participate in the target with no routed rows and draft one dummy block.
    for (input, target, draft) in [
        (step(vec![group(&[], verifies(1, 512)), idle(), idle(), idle()]), (6, 6), (5, 20)),
        (step(vec![group(&[(0, 1000)], vec![]), idle(), idle(), idle()]), (1008, 1000), (5, 20)),
        (step(vec![group(&[(0, 200)], verifies(2, 300)), group(&[], verifies(3, 900)), idle(), idle()]), (216, 230), (15, 40)),
    ] {
        let run = |model: &DeepseekV41SpeculativeModel| launches(&model.compiled, &model.valid_batch(&input));
        let plain = run(&regular);
        let fused = run(&mega);
        // Other launches, including the entry and side-stream mHC, keep their
        // vLLM backend, shape and multiplicity.
        let unchanged = |calls: &[super::launch_tests::Launch]| {
            calls
                .iter()
                .filter(|call| !["ffn.routed.", "ffn.shared.", "ffn.residual_add"].iter().any(|scope| call.name.contains(scope)))
                .map(|call| (call.name.clone(), call.kind.clone(), call.count, call.config.clone(), call.input.clone()))
                .collect::<Vec<_>>()
        };
        assert!(plain.iter().any(|call| call.name.contains("ffn.entry.")));
        assert_eq!(unchanged(&fused), unchanged(&plain));
        assert!(plain.iter().any(|call| call.name.ends_with("ffn.routed.all_gather")));
        assert!(plain.iter().all(|call| call.kind != "mega_moe"));
        assert!(fused.iter().all(|call| !call.name.contains("ffn.shared.")
            && !call.name.ends_with("ffn.residual_add")
            && !call.name.ends_with("ffn.routed.all_gather")
            && !call.name.ends_with("ffn.routed.reduce_scatter")
            && call.kind != "mega_mhc"));
        for (prefix, layers, slots, (entered, routed)) in [("v41.", 40, 416, target), ("v41.draft.", 3, 136, draft)] {
            let exchanges: Vec<_> = fused.iter().filter(|call| call.name == format!("{prefix}ffn.routed.mega_moe")).collect();
            assert_eq!(exchanges.iter().map(|call| call.count).sum::<u64>(), layers);
            for call in exchanges {
                assert_eq!(call.config["num_experts"], slots);
                assert_eq!(call.config["num_shared_experts"], 1);
                assert_eq!(call.config["backends"], json!(["deepgemm_sm100"]));
                assert_eq!(call.input, json!({"num_tokens": entered, "min_tokens": entered, "group_tokens": routed}));
            }
            let gates = fused.iter().filter(|call| call.name == format!("{prefix}ffn.routed.mega_gate"));
            assert_eq!(gates.map(|call| call.count).sum::<u64>(), 4 * layers);
        }
    }
}

#[test]
fn dspark_mega_moe_eager_prefill_preserves_the_rank_spread() {
    let model = dp_dspark(serde_json::json!({"moe_backend": "deep_gemm_mega_moe", "cudagraph_capture_sizes": []})).unwrap();
    let input = step([800, 200, 75, 25].map(|tokens| group(&[(0, tokens)], vec![])).to_vec());
    let calls = super::launch_tests::launches(&model.compiled, &model.valid_batch(&input));
    let exchange = calls.iter().find(|call| call.name == "v41.ffn.routed.mega_moe").unwrap();
    assert_eq!(exchange.input, serde_json::json!({"num_tokens": 800, "min_tokens": 25, "group_tokens": 1100}));
}

/// Every request, prefill included, drafts a full block, padded to the graph; context KV has all rows the target scheduled, replay or not.
#[test]
fn every_request_drafts_a_block_padded_to_the_graph() {
    let case = &cases()[0];
    let rules = build_model(case, &uniform_demand(), &PerfApiBridge::structure_only()).deployment.batch_rules();
    // The first request count that needs padding.
    let live = (3..64).find(|&live| rules.graphs.full_decode_requests(live, VERIFY).unwrap() > live).unwrap();
    let padded = rules.graphs.full_decode_requests(live, VERIFY).unwrap();
    let verified = (live - 2) * VERIFY + 2;
    let batch = rules.speculative_batch(&step(vec![group(&[(3000, 1000)], [verifies(live - 2, 900), vec![clipped(case, 2)]].concat())])).unwrap();
    let draft = batch.step(BatchStep::Named(DRAFT));
    assert_eq!(draft.token_count, live * DRAFT_TOKENS);
    assert_eq!((draft.padded_token_count, draft.resolve_row_count(RowCountSource::Requests)), (padded * DRAFT_TOKENS, padded));
    assert_eq!(draft.decode_requests.len() as u32, live * DRAFT_TOKENS);
    let rows = |source| draft.resolve_row_count(source);
    assert_eq!((rows(CONTEXT_ROWS), rows(TARGET_ROWS)), (1000 + verified, batch.padded_token_count));
    assert_eq!((rows(SAMPLED_ROWS), rows(REJECTION_ROWS), rows(STEP_REQUESTS)), (1 + verified, 1 + verified, live));
    // All 6 verify rows continue past the cut; the prefill keeps only 128 rows.
    assert_eq!(batch.step(BatchStep::Named(LATE)).token_count, 128 + verified);
}

// ───────────────────────── Launches and schedule ─────────────────────────

#[test]
#[ignore = "needs profile.db, Python perf_api and the corpus in the local HF cache"]
fn v41_speculative_launches_and_schedule_agree_with_the_evaluation() {
    let bridge = PerfApiBridge::new().unwrap();
    let demand = corpus_demand(DSPARK_CAPTURE, VERIFY);
    for case in cases().into_iter().filter(|case| case.name != EPLB_CASE) {
        let model = build_model(&case, &demand, &bridge);
        for (name, batch) in batches(&case) {
            let context = format!("{} {name}", case.name);
            let actual = evaluate(&model, &batch);
            let priced = ["decode_64_largest_graph", "decode_65_above_graph", "prefill_2048", "mixed_large"].contains(&name).then_some(&bridge);
            check_launches(&context, &model.compiled, &model.valid_batch(&batch), &actual, priced);
            let exact = exact_totals(&actual.tree.root, &actual.slots)[0];
            let scheduled = model.compiled.schedule_from_slots(&actual.slots).total_ms;
            assert!((scheduled - exact).abs() <= 1e-12 * exact, "{context}: scheduled by stream {scheduled} vs cost tree {exact}");
        }
    }
}

#[test]
#[ignore = "needs profile.db, Python perf_api and the corpus in the local HF cache"]
fn v41_speculative_missing_profile_rows() {
    let demand = corpus_demand(DSPARK_CAPTURE, VERIFY);
    for case in cases() {
        println!("{}: missing rows {:?}", case.name, missing_profile_rows(|bridge| drop(build_model(&case, &demand, bridge))));
    }
}

#[test]
#[ignore = "timing; needs profile.db, Python perf_api and the corpus in the local HF cache, and --release"]
fn v41_speculative_eval_time() {
    fn median_us(mut evaluate: impl FnMut()) -> f64 {
        let mut samples: Vec<f64> = (0..4001).map(|_| {
            let start = Instant::now();
            evaluate();
            start.elapsed().as_secs_f64() * 1e6
        }).collect();
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    }
    let bridge = PerfApiBridge::new().unwrap();
    let demand = corpus_demand(DSPARK_CAPTURE, VERIFY);
    for case in cases().into_iter().filter(|case| ["tp4_dspark", "dp4_dspark", "dp4_dflash"].contains(&case.name)) {
        let model = build_model(&case, &demand, &bridge);
        for (name, batch) in batches(&case).into_iter().filter(|(name, _)| ["decode_43_above_edge", "mixed_large"].contains(name)) {
            let (mut slots, mut scratch) = (Vec::new(), Vec::new());
            let eval_us = median_us(|| { std::hint::black_box(model.eval_speculative_iter(&batch, &mut slots, &mut scratch)); });
            println!("{} {name}: slots {}  median {eval_us:.2} us", case.name, model.compiled.n_slots());
        }
    }
}
