//! The two non-speculative deployments against their goldens. Method and intended differences: [`comparison`](super::comparison).

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use super::batch::{BatchRules, EVERY_ROW, HEAD_POST_ROWS, HEAD_ROWS, LATE, RUNS, SCATTERS, SPLITS_AT_CUT};
use super::comparison::{active_keys, check_launches, open_golden};
use super::model::{DeepseekV41Model, Deployment};
use crate::arch_selector::config::ModelSpec;
use crate::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use crate::unison::model::deepseek_v41::engram_fetch::EngramFetch;
use crate::arch::deepseek_v41_vllm as tp_arch;
use crate::unison::model::deepseek_v41::config::{DeepseekV41ModelCfg, DeepseekV41VllmParallel};
use crate::arch::deepseek_v41_vllm_dp_attn_ep_moe as dp_arch;
use crate::unison::model::deepseek_v41::data_parallel::{DeepInferEngine, DeepseekV41VllmDpParallel};
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::PerfApiBridge;
use crate::unison::batch::{BatchStep, RowCountSource};
use crate::unison::model::arch_comparison::{accepted_or_why, exact_totals, iterwise_answers, slot_keys, tree_from, Evaluated};
use crate::unison::model::deepseek_v41::config as deepseek_v41_config;

pub(super) const GPU: &str = "NVIDIA B200";

pub(super) fn model_cfg() -> DeepseekV41ModelCfg {
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/deepseek_v41_flash.json");
    let spec = ModelSpec { model_config: config.to_str().unwrap().into(), num_layers: None, sim_num_layers: None, fp8: true, unison: false };
    DeepseekV41ModelCfg::from_json(&config, &spec).unwrap()
}

pub(super) fn uniform_demand() -> ExpertDemand {
    ExpertDemand::Popularity { layerwise_global_ppm: vec![vec![1_000_000 / 384; 384]; 40] }
}

/// The routing corpus the public presets use, from the local HF cache.
pub(super) fn corpus_demand(capture: &str, verify_width: u32) -> ExpertDemand {
    let hub_cache = std::env::var("HF_HUB_CACHE")
        .or_else(|_| std::env::var("HF_HOME").map(|home| format!("{home}/hub")))
        .unwrap_or_else(|_| format!("{}/.cache/huggingface/hub", std::env::var("HOME").unwrap()));
    let path = format!("{hub_cache}/datasets--UW-SyFI--servingstudio-workload/snapshots/{capture}/manifest.json");
    ExpertDemand::corpus(&path, verify_width, 0..40).unwrap_or_else(|error| panic!("读不到路由 corpus {path}：{error:#}"))
}

pub(super) const TARGET_CAPTURE: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/deepseek_v41_flash/vllm/diverse_100/capture/20260924";
pub(super) const DSPARK_CAPTURE: &str = "9c64b393b4d5769ffb88d5d74a1f67f6985dea4f/deepseek_v41_flash/vllm_dspark_k5/diverse_100/capture/20261106";

// ───────────────────────── Deployments ─────────────────────────

#[derive(Clone)]
enum Parallel {
    Tensor(DeepseekV41VllmParallel),
    Data(DeepseekV41VllmDpParallel, EngramFetch),
}

#[derive(Clone)]
struct Case {
    name: &'static str,
    parallel: Parallel,
    capture: &'static str,
}

fn tensor(serialize_streams: bool, replay: bool, max_model_len: u32) -> Parallel {
    Parallel::Tensor(DeepseekV41VllmParallel {
        tp_size: 4,
        ep_size: 4,
        gpu_name: GPU.into(),
        serialize_streams,
        decoder_swa_bounded_replay: replay,
        max_model_len,
        max_num_batched_tokens: 2048,
        cudagraph_capture_sizes: deepseek_v41_config::vllm_default_cudagraph_capture_sizes(2048),
    })
}

fn data(replay: bool, deepinfer: Option<DeepInferEngine>, fetch: EngramFetch) -> Parallel {
    let is_deepinfer = deepinfer.is_some();
    Parallel::Data(DeepseekV41VllmDpParallel {
        gpu_name: GPU.into(),
        max_model_len: if is_deepinfer { 1_048_576 } else { 131_072 },
        decoder_swa_bounded_replay: replay,
        max_num_batched_tokens: if is_deepinfer { 16_384 } else { 2048 },
        cudagraph_capture_sizes: deepseek_v41_config::vllm_default_cudagraph_capture_sizes(2048),
        deepinfer,
        dp_size: 4,
    }, fetch)
}

pub(super) fn deepinfer_engine(yoco_keep_tokens: Option<u32>, engram_fetch: bool, force_load_balance: bool) -> DeepInferEngine {
    DeepInferEngine { num_redundant_experts: 32, yoco_keep_tokens, engram_fetch, force_load_balance, prefill_chunk_tokens: None, max_num_seqs: 64 }
}

fn tensor_parallel_cases() -> Vec<Case> {
    let case = |name, parallel| Case { name, parallel, capture: TARGET_CAPTURE };
    vec![
        case("tp4", tensor(false, true, 131_072)),
        case("tp4_serial_streams", tensor(true, true, 131_072)),
        case("tp4_no_replay", tensor(false, false, 131_072)),
        case("tp4_1m_context", tensor(false, true, 1_048_576)),
    ]
}

fn data_parallel_cases() -> Vec<Case> {
    let case = |name, parallel| Case { name, parallel, capture: DSPARK_CAPTURE };
    vec![
        case("dp4_vllm", data(true, None, EngramFetch::Uva)),
        case("dp4_vllm_no_replay", data(false, None, EngramFetch::Off)),
        case("dp4_deepinfer", data(true, Some(deepinfer_engine(Some(140), false, false)), EngramFetch::Off)),
        case("dp4_deepinfer_fetch_no_yoco", data(true, Some(deepinfer_engine(None, true, false)), EngramFetch::Uva)),
        case("dp4_deepinfer_no_engram", data(true, Some(deepinfer_engine(Some(140), false, false)), EngramFetch::None)),
    ]
}

fn build_original(case: &Case, demand: &ExpertDemand, bridge: &PerfApiBridge) -> Box<dyn IterwiseUnifiedModel> {
    let model = model_cfg();
    match &case.parallel {
        Parallel::Tensor(parallel) => {
            let configs = tp_arch::build_configs(&model, parallel, demand).unwrap();
            Box::new(tp_arch::build("v41".into(), tp_arch::resolve_configs(&configs), bridge).unwrap())
        }
        Parallel::Data(parallel, fetch) => {
            let mut configs = dp_arch::build_configs(&model, parallel, demand).unwrap();
            if !fetch.fetches() {
                configs.engram_prefetch = None;
            }
            if *fetch == EngramFetch::None {
                std::iter::once(&mut configs.layer0).chain(configs.bodies.iter_mut()).filter_map(|layer| layer.engram.as_mut()).for_each(|engram| engram.consumer = false);
            }
            Box::new(dp_arch::build("v41".into(), dp_arch::resolve_configs(&configs), bridge).unwrap())
        }
    }
}

fn build_unison(case: &Case, demand: &ExpertDemand, bridge: &PerfApiBridge) -> DeepseekV41Model {
    let model = model_cfg();
    let deployment = match &case.parallel {
        Parallel::Tensor(parallel) => Deployment::tensor_parallel(&model, parallel, demand),
        Parallel::Data(parallel, fetch) => Deployment::data_parallel(&model, parallel, demand, *fetch),
    };
    DeepseekV41Model::build("v41", deployment.unwrap(), bridge).unwrap()
}

// ───────────────────────── Batches ─────────────────────────

pub(super) fn group(prefill: &[(u32, u32)], decode: &[u32]) -> ArchGroupInput {
    let prefill_tokens: u32 = prefill.iter().map(|&(_, append)| append).sum();
    ArchGroupInput {
        prefill_chunk_pairs: prefill.to_vec(),
        decode_kv_lens: decode.to_vec(),
        prefill_tokens,
        decode_tokens: decode.len() as u32,
        batch_tokens: prefill_tokens + decode.len() as u32,
        ..Default::default()
    }
}

pub(super) fn contexts(count: u32, first: u32) -> Vec<u32> {
    (0..count).map(|index| first + 397 * index % 40_000).collect()
}

/// One group's batches. Row thresholds: swap-AB 16, shared experts 256, projections 1024, replay 768 (window 128), largest capture 2048.
pub(super) fn groups() -> Vec<(&'static str, ArchGroupInput)> {
    vec![
        ("decode_1", group(&[], &contexts(1, 900))),
        ("decode_16_swapab_edge", group(&[], &contexts(16, 3000))),
        ("decode_17_above_swapab", group(&[], &contexts(17, 3000))),
        ("decode_33_long", group(&[], &contexts(33, 90_000))),
        ("decode_64", group(&[], &contexts(64, 1200))),
        ("prefill_1", group(&[(4000, 1)], &[])),
        ("prefill_100", group(&[(0, 100)], &[])),
        ("prefill_256_shared_edge", group(&[(0, 256)], &[])),
        ("prefill_257", group(&[(1000, 257)], &[])),
        ("prefill_700_below_replay", group(&[(5000, 700)], &[])),
        ("prefill_768_replay_edge", group(&[(5000, 768)], &[])),
        ("prefill_1024_stream_edge", group(&[(8192, 1024)], &[])),
        ("prefill_1025", group(&[(8192, 1025)], &[])),
        ("prefill_2048", group(&[(20_000, 2048)], &[])),
        ("prefill_many", group(&[(0, 300), (8192, 900), (512, 77), (60_000, 501)], &[])),
        ("append_one_token_mixed", group(&[(4000, 1), (9000, 1)], &contexts(4, 1500))),
        ("mixed_small", group(&[(0, 200)], &contexts(6, 7000))),
        ("mixed_large", group(&[(16_384, 1900)], &contexts(24, 7001))),
        ("mixed_two_prefills", group(&[(3000, 1000), (0, 600)], &contexts(40, 30_000))),
        ("eager_above_captures", group(&[(100, 2500)], &contexts(3, 5000))),
        ("eager_below_window", group(&[(0, 2040)], &contexts(30, 5000))),
    ]
}

/// One group's stash in the back pass: (prefix, rows).
pub(super) type Stash = Vec<(u32, u32)>;

pub(super) fn input(groups: Vec<ArchGroupInput>, back_pass: Option<Vec<Stash>>) -> UnifiedArchInput {
    UnifiedArchInput { groups, back_pass, ..Default::default() }
}

pub(super) fn deferred_groups() -> Vec<(&'static str, ArchGroupInput, Stash)> {
    vec![
        ("deferred_front_only", group(&[(0, 1500)], &[]), vec![]),
        ("deferred_front_and_decode", group(&[(0, 1500)], &contexts(8, 6000)), vec![]),
        ("deferred_flush", group(&[(20_000, 1800)], &contexts(5, 4000)), vec![(20_400, 128), (5000, 128), (900, 60)]),
        ("deferred_flush_only", group(&[], &[]), vec![(20_400, 128), (5000, 128)]),
        ("deferred_flush_above_captures", group(&[(0, 900)], &[]), (0..18).map(|index| (4000 + 700 * index, 128)).collect()),
    ]
}

fn batches(case: &Case) -> Vec<(String, UnifiedArchInput)> {
    let (ranks, replays) = match &case.parallel {
        Parallel::Tensor(parallel) => (1, parallel.decoder_swa_bounded_replay),
        Parallel::Data(parallel, _) => (parallel.dp_size as usize, parallel.deepinfer.map_or(parallel.decoder_swa_bounded_replay, |engine| engine.yoco_keep_tokens.is_some())),
    };
    let mut batches: Vec<(String, UnifiedArchInput)> = groups().into_iter().map(|(name, group)| (name.to_string(), input(vec![group; ranks], None))).collect();
    if replays {
        batches.extend(deferred_groups().into_iter().map(|(name, group, stash)| (name.to_string(), input(vec![group; ranks], Some(vec![stash; ranks])))));
    }
    if ranks > 1 {
        let idle = || group(&[], &[]);
        let uneven = |name: &str, groups: Vec<ArchGroupInput>| (name.to_string(), input(groups, None));
        batches.extend([
            uneven("uneven_decode", vec![group(&[], &contexts(3, 2500)), group(&[], &contexts(30, 9000)), group(&[], &contexts(12, 700)), group(&[], &contexts(1, 60_000))]),
            uneven("decode_beside_idle", vec![group(&[], &contexts(12, 2500)), idle(), idle(), group(&[], &contexts(5, 2500))]),
            uneven("prefill_beside_decode", vec![group(&[(32_000, 1500)], &[]), group(&[], &contexts(16, 5000)), group(&[(0, 90)], &contexts(3, 800)), idle()]),
            uneven("prefill_uneven", vec![group(&[(0, 2048)], &[]), group(&[(700, 100)], &[]), group(&[(0, 250)], &[]), group(&[(9000, 1025)], &[])]),
            uneven("one_token_beside_idle", vec![group(&[(4000, 1)], &[]), idle(), idle(), idle()]),
        ]);
        if replays {
            batches.push(("deferred_uneven".into(), input(
                vec![group(&[(0, 1500)], &[]), group(&[], &contexts(7, 4000)), idle(), group(&[(3000, 40)], &contexts(2, 900))],
                Some(vec![vec![(7000, 128), (100, 20)], vec![], vec![(12_000, 128)], vec![]]),
            )));
            batches.push(("deferred_uneven_front_only".into(), input(vec![group(&[(0, 1500)], &[]), idle(), idle(), group(&[(3000, 40)], &[])], Some(vec![vec![]; 4]))));
        }
    }
    batches
}

pub(super) fn evaluate(model: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) -> Evaluated {
    Evaluated::iterwise(model, tree_from(model.cost_log_manifest()), input)
}

// ───────────────────────── Structure ─────────────────────────

/// Every slot's (kind, config) is in the golden; accepted and rejected inputs, KV layout and rank counts are the same.
#[test]
fn structure_matches_original_arch() {
    let mut golden = open_golden("structure_matches_original_arch");
    let bridge = PerfApiBridge::structure_only();
    let demand = uniform_demand();
    for case in tensor_parallel_cases().into_iter().chain(data_parallel_cases()) {
        let (before, after) = (build_original(&case, &demand, &bridge), build_unison(&case, &demand, &bridge));
        golden.original_kernels(case.name, &tree_from(before.cost_log_manifest()));
        golden.check_no_other_kernels(case.name, after.compiled.tree());
        golden.original_answer(case.name, iterwise_answers(before.as_ref()));
        golden.check_answer(case.name, iterwise_answers(&after));
        let ranks = before.num_attn_dp_groups() as usize;
        let mut missing_group = input(vec![group(&[(0, 10)], &[]); ranks], None);
        missing_group.groups.pop();
        let mut wrong_rows = input(vec![group(&[(0, 10)], &[]); ranks], None);
        wrong_rows.groups[0].batch_tokens = 11;
        let rejected = [
            missing_group, wrong_rows,
            input(vec![group(&[(7, 0)], &[]); ranks], None),
            input(vec![group(&[(1_048_576, 1)], &[]); ranks], None),
            input(vec![group(&[], &[0]); ranks], None),
            input(vec![group(&[], &[]); ranks], None),
        ];
        let inputs: Vec<_> = batches(&case).into_iter().map(|(_, batch)| batch).chain(rejected).collect();
        let context = format!("{} check_input", case.name);
        golden.original_answer(&context, accepted_or_why(&inputs, |input| before.check_input(input)));
        golden.check_answer(&context, accepted_or_why(&inputs, |input| after.check_input(input)));
    }
    golden.finish();
}

// ───────────────────────── bounded replay ─────────────────────────

fn rules(parallel: Parallel) -> BatchRules {
    let case = Case { name: "rules", parallel, capture: "" };
    build_unison(&case, &uniform_demand(), &PerfApiBridge::structure_only()).deployment.batch_rules()
}

/// Past the cut each request keeps its last 128 rows: rows and contexts of two prefills and the decodes, and the head's scatter.
#[test]
fn bounded_replay_keeps_the_last_rows_of_every_request() {
    let rules = rules(tensor(false, true, 131_072));
    // 1000 + 60 prefill rows and 2 decode rows: 1062 rows, padded to the next capture size.
    let step = rules.iteration_batch(&input(vec![group(&[(3000, 1000), (0, 60)], &[500, 700])], None)).unwrap();
    assert_eq!((step.token_count, step.flag(RUNS), step.flag(SCATTERS)), (1062, true, true));
    assert_eq!(step.prefill_chunk_pairs, [(3000, 1000), (0, 60)]);
    let late = step.step(BatchStep::Named(LATE));
    // Keeps 128 + 60 + 1 + 1 rows, moving the prefix forward; padded to a multiple of 128.
    assert_eq!((late.token_count, late.padded_token_count), (190, 256));
    assert_eq!(late.prefill_chunk_pairs, [(3872, 128), (0, 60)]);
    assert_eq!(late.decode_requests.len(), 2);
    assert!(late.flag(SPLITS_AT_CUT));
    // The cut layer first writes KV for all rows before the cut.
    let every_row = late.step(BatchStep::Named(EVERY_ROW));
    assert_eq!((every_row.token_count, every_row.padded_token_count), (step.token_count, step.padded_token_count));
    // The mHC post runs on the replayed rows only, then they are scattered into the whole batch.
    assert_eq!((step.resolve_row_count(HEAD_POST_ROWS), step.resolve_row_count(HEAD_ROWS)), (256, step.padded_token_count));

    // A pure decode in the FULL graph and a PIECEWISE graph under 768 rows do not split: later layers run the same rows.
    for batch in [group(&[], &[500; 8]), group(&[(3000, 600)], &[])] {
        let step = rules.iteration_batch(&input(vec![batch], None)).unwrap();
        let late = step.step(BatchStep::Named(LATE));
        assert!(!late.flag(SPLITS_AT_CUT) && !step.flag(SCATTERS));
        assert_eq!((late.token_count, late.padded_token_count), (step.token_count, step.padded_token_count));
    }
}

/// Deferred back pass: this step's prefill rows stop at the cut layer's KV write; later layers run only the stash and the decodes.
#[test]
fn deferred_back_pass_runs_only_the_stash_past_the_cut() {
    let rules = rules(tensor(false, true, 131_072));
    let flush = rules.iteration_batch(&input(vec![group(&[(0, 1500)], &[900])], Some(vec![vec![(20_000, 128), (4000, 70)]]))).unwrap();
    let late = flush.step(BatchStep::Named(LATE));
    assert_eq!((late.token_count, late.prefill_chunk_pairs.clone()), (199, vec![(20_000, 128), (4000, 70)]));
    assert_eq!(flush.resolve_row_count(super::batch::LOGITS_ROWS), 3);
    assert!(!flush.flag(SCATTERS));
    // No stash and no decode: the later layers have no rows, but the cut layer still writes KV.
    let front_only = rules.iteration_batch(&input(vec![group(&[(0, 1500)], &[])], Some(vec![vec![]]))).unwrap();
    let late = front_only.step(BatchStep::Named(LATE));
    assert!(!late.flag(RUNS) && late.flag(SPLITS_AT_CUT) && late.step(BatchStep::Named(EVERY_ROW)).flag(RUNS));
}

/// DP: each rank picks the rows it keeps, padded to the busiest rank. Gathered rows sum the padded rows; experts get the real rows.
#[test]
fn data_parallel_ranks_replay_their_own_rows() {
    let rules = rules(data(true, None, EngramFetch::Uva));
    let step = rules.iteration_batch(&input(vec![group(&[(0, 1500)], &[]), group(&[(0, 900)], &[700]), group(&[], &[800]), group(&[], &[])], None)).unwrap();
    let late = step.step(BatchStep::Named(LATE));
    let of_ranks = |value: &dyn Fn(&crate::unison::batch::IterationBatch) -> u32| late.rank_batches.iter().map(value).collect::<Vec<_>>();
    assert_eq!(of_ranks(&|rank| rank.token_count), [128, 129, 1, 0]);
    assert_eq!(of_ranks(&|rank| rank.padded_token_count), [256; 4]);
    assert_eq!((late.resolve_row_count(RowCountSource::GatheredTokens), late.resolve_row_count(RowCountSource::Tokens)), (1024, 258));
    assert_eq!(late.rank_batches[0].step(BatchStep::Named(EVERY_ROW)).token_count, 1500);
}

// ───────────────────────── Metrics ─────────────────────────

fn metrics_match(name: &str, cases: Vec<Case>) {
    let mut golden = open_golden(name);
    let bridge = PerfApiBridge::new().unwrap();
    for case in cases {
        let demand = corpus_demand(case.capture, 1);
        let (before, after) = (build_original(&case, &demand, &bridge), build_unison(&case, &demand, &bridge));
        let mut active = BTreeSet::new();
        for (name, batch) in batches(&case) {
            let context = format!("{} {name}", case.name);
            let (expected, actual) = (evaluate(before.as_ref(), &batch), evaluate(&after, &batch));
            golden.original(&context, &expected);
            golden.check(&context, &actual);
            let priced = ["decode_64", "decode_65_above_graph", "prefill_2048", "mixed", "mixed_large"].contains(&name.as_str()).then_some(&bridge);
            check_launches(&context, &after.compiled, &after.rules().iteration_batch(&batch).unwrap(), &actual, priced);
            let exact = exact_totals(&actual.tree.root, &actual.slots)[0];
            let scheduled = after.compiled.schedule_from_slots(&actual.slots).total_ms;
            assert!((scheduled - exact).abs() <= 1e-12 * exact, "{context}: 按 stream 排 {scheduled} vs cost tree {exact}");
            active.extend(active_keys(&actual));
        }
        let never: Vec<_> = slot_keys(after.compiled.tree()).into_iter().filter(|key| !active.contains(key)).collect::<BTreeSet<_>>().into_iter().collect();
        println!("{}: slots {} → {}；批次没走到的 (kind, config) {}：{never:#?}", case.name, before.cost_log_manifest().slots.len(), after.compiled.n_slots(), never.len());
        assert!(never.is_empty(), "{}: 批次没有覆盖 {never:#?}", case.name);
    }
    golden.finish();
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 corpus"]
fn v41_tensor_parallel_metrics_match() {
    metrics_match("v41_tensor_parallel_metrics_match", tensor_parallel_cases());
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 corpus"]
fn v41_data_parallel_metrics_match() {
    metrics_match("v41_data_parallel_metrics_match", data_parallel_cases());
}

/// Which rows profile.db lacks (counted, not measured).
#[test]
#[ignore = "同上"]
fn v41_missing_profile_rows() {
    for case in tensor_parallel_cases().into_iter().chain(data_parallel_cases()) {
        let demand = corpus_demand(case.capture, 1);
        let missing = |build: &dyn Fn(&PerfApiBridge)| {
            let bridge = PerfApiBridge::new().unwrap();
            bridge.enable_dry_run();
            build(&bridge);
            bridge.take_dry_run_report().iter().filter(|entry| entry.missing > 0).map(|entry| format!("{} {}/{}", entry.kind, entry.missing, entry.total)).collect::<BTreeSet<_>>()
        };
        println!("{}: 缺行 原 {:?}  DSL {:?}", case.name, missing(&|bridge| drop(build_original(&case, &demand, bridge))), missing(&|bridge| drop(build_unison(&case, &demand, bridge))));
    }
}

pub(super) fn median_us(mut evaluate: impl FnMut()) -> f64 {
    let mut samples: Vec<f64> = (0..4001).map(|_| {
        let start = Instant::now();
        evaluate();
        start.elapsed().as_secs_f64() * 1e6
    }).collect();
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// Median time per evaluation (release).
#[test]
#[ignore = "计时：同上，加 --release"]
fn v41_eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    for case in [tensor_parallel_cases()[0].clone(), data_parallel_cases()[0].clone(), data_parallel_cases()[2].clone()] {
        let demand = corpus_demand(case.capture, 1);
        let (before, after) = (build_original(&case, &demand, &bridge), build_unison(&case, &demand, &bridge));
        for (name, batch) in batches(&case).into_iter().filter(|(name, _)| ["decode_33_long", "prefill_2048", "mixed_large"].contains(&name.as_str())) {
            let (mut slots, mut scratch) = (Vec::new(), Vec::new());
            let before_us = median_us(|| { std::hint::black_box(before.eval_iter(&batch, &mut slots, &mut scratch)); });
            let after_us = median_us(|| { std::hint::black_box(after.eval_iter(&batch, &mut slots, &mut scratch)); });
            let batch_us = median_us(|| drop(std::hint::black_box(after.rules().iteration_batch(&batch).unwrap())));
            println!("{} {name}: slots {} → {}  median {before_us:.2} → {after_us:.2} us（其中构造批次 {batch_us:.2}）",
                case.name, before.cost_log_manifest().slots.len(), after.compiled.n_slots());
        }
    }
}
