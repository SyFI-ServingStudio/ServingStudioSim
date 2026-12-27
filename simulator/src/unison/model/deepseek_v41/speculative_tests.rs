//! 对照三个投机的原 arch：TP + DSpark、DP + DSpark（vLLM）、DP + DFlash（DeepInfer）。比较方法见 [`comparison`](super::comparison)。

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use super::batch::{CONTEXT_ROWS, DRAFT, LATE, REJECTION_ROWS, SAMPLED_ROWS, STEP_REQUESTS, TARGET_ROWS};
use super::comparison::{active_keys, check_launches, compare, exact_totals, slot_keys, tree_from, Evaluated};
use super::model::{DeepseekV41SpeculativeModel, Deployment};
use super::tests::{corpus_demand, deepinfer_engine, model_cfg, uniform_demand, DSPARK_CAPTURE, GPU};
use crate::arch::build::resolve_routing_source;
use crate::arch::contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::arch::deepseek_v41_deepinfer_dflash::DeepInferSampling;
use crate::arch::deepseek_v41_engram_fetch::EngramFetch;
use crate::arch::deepseek_v41_vllm::{self as tp_arch, DeepseekV41VllmParallel};
use crate::arch::deepseek_v41_vllm_dp_attn_ep_moe::{self as dp_arch, DeepInferEngine, DeepseekV41VllmDpParallel};
use crate::arch::deepseek_v41_vllm_dp_attn_ep_moe_dspark::{self as dp_draft_arch, DflashDeepInfer};
use crate::arch::deepseek_v41_vllm_dspark::{self as draft_arch, DsparkCfg};
use crate::arch::config::RoutingKind;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::PerfApiBridge;
use crate::unison::batch::{BatchStep, RowCountSource};

const DRAFT_TOKENS: u32 = 5;
/// target 的专家按 EPLB 放：验证宽度 6 的分布在 profile.db 里没有行，只比结构。
const EPLB_CASE: &str = "dp4_dflash_fetch_eplb";
const VERIFY: u32 = DRAFT_TOKENS + 1;

fn dspark() -> DsparkCfg {
    DsparkCfg::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/deepseek_v41_flash.json")).unwrap()
}

/// draft 的路由没有录，按均匀的算（和 `arch::build` 相同）。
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
        cudagraph_capture_sizes: tp_arch::vllm_default_cudagraph_capture_sizes(2048),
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
        cudagraph_capture_sizes: tp_arch::vllm_default_cudagraph_capture_sizes(2048),
    });
    // 公开 preset 的 DeepInfer 设定：强制均衡、不算 Engram、top_p 加 5 个 top logprobs。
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

fn build_original(case: &Case, demand: &ExpertDemand, bridge: &PerfApiBridge) -> Box<dyn SpeculativeUnifiedModel> {
    let (model, dspark, draft) = (model_cfg(), dspark(), draft_demand());
    match &case.parallel {
        Parallel::Tensor(parallel) => {
            let target = tp_arch::build_configs(&model, parallel, demand).unwrap();
            let configs = draft_arch::build_configs(&model, &dspark, parallel, target, &draft, DRAFT_TOKENS).unwrap();
            Box::new(draft_arch::build("v41".into(), draft_arch::resolve_configs(configs), bridge).unwrap())
        }
        Parallel::Data(parallel, fetch, dflash) => {
            let mut target = dp_arch::build_configs(&model, parallel, demand).unwrap();
            if !fetch.fetches() {
                target.engram_prefetch = None;
            }
            if *fetch == EngramFetch::None {
                std::iter::once(&mut target.layer0).chain(target.bodies.iter_mut()).filter_map(|layer| layer.engram.as_mut()).for_each(|engram| engram.consumer = false);
            }
            let configs = dp_draft_arch::build_configs(&model, &dspark, parallel, target, &draft, DRAFT_TOKENS, *dflash).unwrap();
            Box::new(dp_draft_arch::build("v41".into(), dp_draft_arch::resolve_configs(configs), bridge).unwrap())
        }
    }
}

fn build_unison(case: &Case, demand: &ExpertDemand, bridge: &PerfApiBridge) -> DeepseekV41SpeculativeModel {
    let (model, dspark, draft) = (model_cfg(), dspark(), draft_demand());
    let deployment = match &case.parallel {
        Parallel::Tensor(parallel) => Deployment::tensor_parallel_dspark(&model, parallel, demand, &dspark, &draft, DRAFT_TOKENS),
        Parallel::Data(parallel, fetch, dflash) => Deployment::data_parallel_dspark(&model, parallel, demand, *fetch, &dspark, &draft, DRAFT_TOKENS, *dflash),
    };
    DeepseekV41SpeculativeModel::build("v41", deployment.unwrap(), bridge).unwrap()
}

// ───────────────────────── 批次 ─────────────────────────

fn verifies(count: u32, first: u32) -> Vec<SpeculativeDecodeInput> {
    (0..count).map(|index| SpeculativeDecodeInput { kv_len: first + 397 * index % 40_000, query_len: VERIFY, committed_rows: 1 + index % VERIFY }).collect()
}

/// 快到模型长度上限的请求：验证行裁短，末行停在 max_model_len − 1。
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
    SpeculativeArchInput { draft_tokens: DRAFT_TOKENS, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, dsa_cp: Vec::new() }
}

/// 行数门槛（每请求 6 行）：swap-AB 的 16 行、共享专家的 256 行、投影的 1024 行、replay 的 768 行、最大捕获 2048 和 64 个请求的 FULL graph。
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
    let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
    let total = model.eval_speculative_iter_with_inputs(input, &mut slots, &mut scratch, &mut inputs);
    Evaluated { tree: tree_from(model.cost_log_manifest()), slots, inputs, total }
}

// ───────────────────────── 结构和批次 ─────────────────────────

#[test]
fn speculative_structure_matches_original_arch() {
    let bridge = PerfApiBridge::structure_only();
    let demand = uniform_demand();
    for case in cases() {
        let (before, after) = (build_original(&case, &demand, &bridge), build_unison(&case, &demand, &bridge));
        let keys = |model: &dyn SpeculativeUnifiedModel| slot_keys(&tree_from(model.cost_log_manifest())).into_iter().filter(|key| !key.starts_with("mega_moe ")).collect::<BTreeSet<_>>();
        let (expected, actual) = (keys(before.as_ref()), keys(&after));
        println!("{}: slots {} → {}；只有原 arch 建了的 (kind, config)：", case.name, before.cost_log_manifest().slots.len(), after.compiled.n_slots());
        expected.difference(&actual).for_each(|key| println!("    {}", key.chars().take(200).collect::<String>()));
        let added: Vec<_> = actual.difference(&expected).collect();
        assert!(added.is_empty(), "{}: DSL 多出 {added:#?}", case.name);

        assert_eq!(serde_json::to_value(before.kv_cache_layout()).unwrap(), serde_json::to_value(after.kv_cache_layout()).unwrap(), "{}", case.name);
        let shape = |model: &dyn SpeculativeUnifiedModel| (model.gpus_per_replica(), model.num_attn_dp_groups(), model.num_attn_shards(), model.max_model_len(), model.drafting_slots_per_request());
        assert_eq!(shape(before.as_ref()), shape(&after), "{}", case.name);
        for (name, batch) in batches(&case) {
            assert_eq!((before.check_input(&batch), after.check_input(&batch)), (Ok(()), Ok(())), "{} {name}", case.name);
        }

        let ranks = before.num_attn_dp_groups() as usize;
        let full = |kv_len: u32, query_len: u32| step(vec![group(&[], vec![SpeculativeDecodeInput { kv_len, query_len, committed_rows: 1 }]); ranks]);
        let mut wrong_width = full(900, VERIFY);
        wrong_width.draft_tokens = 4;
        let mut missing_group = full(900, VERIFY);
        missing_group.groups.pop();
        let mut wrong_rows = full(900, VERIFY);
        wrong_rows.groups[0].batch_tokens += 1;
        // 没到长度上限却裁短、比验证宽度还宽、超过上限。
        for batch in [wrong_width, missing_group, wrong_rows, full(900, 3), full(900, VERIFY + 1), full(case.max_model_len() + 1, VERIFY)] {
            let expected = before.check_input(&batch);
            assert!(expected.is_err());
            assert_eq!(after.check_input(&batch), expected, "{}", case.name);
        }
    }
}

/// draft 批次：每个请求（prefill 的也算）draft 一整块，补齐到 graph；context KV 按 target 排进来的行，replay 不影响它。
#[test]
fn every_request_drafts_a_block_padded_to_the_graph() {
    let case = &cases()[0];
    let rules = build_unison(case, &uniform_demand(), &PerfApiBridge::structure_only()).deployment.batch_rules();
    // 第一个要补齐的请求数。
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
    // 验证的 6 行全部留到 cut 之后，prefill 只留 128 行。
    assert_eq!(batch.step(BatchStep::Named(LATE)).token_count, 128 + verified);
}

// ───────────────────────── 数值 ─────────────────────────

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 corpus"]
fn v41_speculative_metrics_match() {
    let bridge = PerfApiBridge::new().unwrap();
    let demand = corpus_demand(DSPARK_CAPTURE, VERIFY);
    let mut failures = Vec::new();
    for case in cases().into_iter().filter(|case| case.name != EPLB_CASE) {
        let (before, after) = (build_original(&case, &demand, &bridge), build_unison(&case, &demand, &bridge));
        let mut active = BTreeSet::new();
        for (name, batch) in batches(&case) {
            let context = format!("{} {name}", case.name);
            let (expected, actual) = (evaluate(before.as_ref(), &batch), evaluate(&after, &batch));
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| compare(&context, &expected, &actual))) {
                Ok(line) => println!("{line}"),
                Err(_) => failures.push(context.clone()),
            }
            let priced = ["decode_64", "decode_65_above_graph", "prefill_2048", "mixed", "mixed_large"].contains(&name).then_some(&bridge);
            check_launches(&context, &after.compiled, &after.valid_batch(&batch), &actual, priced);
            let exact = exact_totals(&actual.tree.root, &actual.slots)[0];
            let scheduled = after.compiled.schedule_from_slots(&actual.slots).total_ms;
            assert!((scheduled - exact).abs() <= 1e-12 * exact, "{context}: 按 stream 排 {scheduled} vs cost tree {exact}");
            active.extend(active_keys(&actual));
        }
        let never: Vec<_> = slot_keys(after.compiled.tree()).into_iter().filter(|key| !active.contains(key)).collect::<BTreeSet<_>>().into_iter().collect();
        println!("{}: slots {} → {}；批次没走到的 (kind, config) {}：{never:#?}", case.name, before.cost_log_manifest().slots.len(), after.compiled.n_slots(), never.len());
    }
    assert!(failures.is_empty(), "不一致：{failures:#?}");
}

#[test]
#[ignore = "同上"]
fn v41_speculative_missing_profile_rows() {
    let demand = corpus_demand(DSPARK_CAPTURE, VERIFY);
    for case in cases() {
        let missing = |build: &dyn Fn(&PerfApiBridge)| {
            let bridge = PerfApiBridge::new().unwrap();
            bridge.enable_dry_run();
            build(&bridge);
            bridge.take_dry_run_report().iter().filter(|entry| entry.missing > 0).map(|entry| format!("{} {}/{}", entry.kind, entry.missing, entry.total)).collect::<BTreeSet<_>>()
        };
        println!("{}: 缺行 原 {:?}  DSL {:?}", case.name, missing(&|bridge| drop(build_original(&case, &demand, bridge))), missing(&|bridge| drop(build_unison(&case, &demand, bridge))));
    }
}

#[test]
#[ignore = "计时：同上，加 --release"]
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
        let (before, after) = (build_original(&case, &demand, &bridge), build_unison(&case, &demand, &bridge));
        for (name, batch) in batches(&case).into_iter().filter(|(name, _)| ["decode_43_above_edge", "mixed_large"].contains(name)) {
            let (mut slots, mut scratch) = (Vec::new(), Vec::new());
            let before_us = median_us(|| { std::hint::black_box(before.eval_speculative_iter(&batch, &mut slots, &mut scratch)); });
            let after_us = median_us(|| { std::hint::black_box(after.eval_speculative_iter(&batch, &mut slots, &mut scratch)); });
            println!("{} {name}: slots {} → {}  median {before_us:.2} → {after_us:.2} us", case.name, before.cost_log_manifest().slots.len(), after.compiled.n_slots());
        }
    }
}
