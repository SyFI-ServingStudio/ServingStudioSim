//! Tests against the golden, by the rules in [`arch_comparison`](crate::unison::model::arch_comparison). The Input of slots that did not
//! run is not compared for the shared experts and the router: the golden has 0 rows there, the DSL logs the rows a run would use.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use super::*;
use crate::contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark as original;
use crate::unison::model::kimi_k31::config::{KimiDsparkCfg, KimiK31ModelCfg, KimiK31Parallel};
use crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::KimiK31Model;
use crate::common::Fabric;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{CostTree, PerfApiBridge};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{accepted_or_why, exact_totals, speculative_answers, Evaluated};
use crate::unison::model::golden::Golden;

/// The two aligned deployments (`presets/alignment/kimi_k31_pro_nvfp4_*`).
struct Deployment {
    name: &'static str,
    gpu_name: &'static str,
    tp_size: u16,
    dp_size: u16,
    ep_fabric: Fabric,
    capture_sizes: &'static [u32],
    /// Capture date of the routing corpus.
    corpus: &'static str,
}

const DEPLOYMENTS: [Deployment; 2] = [
    Deployment {
        name: "gb200_tp16",
        gpu_name: "NVIDIA GB200",
        tp_size: 16,
        dp_size: 1,
        ep_fabric: Fabric::Nvlink,
        capture_sizes: &[8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 512, 1024, 2048, 4096],
        corpus: "20261120",
    },
    Deployment {
        name: "b200_tp8dp2",
        gpu_name: "NVIDIA B200",
        tp_size: 8,
        dp_size: 2,
        ep_fabric: Fabric::Infiniband,
        capture_sizes: &[8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096],
        corpus: "20261125",
    },
];

const DRAFT_TOKENS: u32 = 7;
const VERIFY: u32 = DRAFT_TOKENS + 1;

fn configs() -> (KimiK31ModelCfg, KimiDsparkCfg) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config");
    (KimiK31ModelCfg::from_json(&root.join("kimi_k31_pro_nvfp4.json")).unwrap(), KimiDsparkCfg::from_json(&root.join("kimi_k31_pro_dspark.json")).unwrap())
}

/// Path of the preset's routing corpus in the local HF cache (the launcher resolves `hf://`; the test reads the cache directly).
fn corpus_path(deployment: &Deployment) -> String {
    let hub_cache = std::env::var("HF_HUB_CACHE")
        .or_else(|_| std::env::var("HF_HOME").map(|home| format!("{home}/hub")))
        .unwrap_or_else(|_| format!("{}/.cache/huggingface/hub", std::env::var("HOME").unwrap()));
    format!("{hub_cache}/datasets--UW-SyFI--servingstudio-workload/snapshots/6ad8e60bf522a04db0fde4efffd8de2b33c87a1a/kimi_k31_pro_nvfp4/vllm_dspark_k7/diverse_100/capture/{}/manifest.json",
        deployment.corpus)
}

/// Metrics need the corpus, since the rows in profile.db were sampled from it; the structure tests use uniform routing.
fn demand(deployment: &Deployment, model: &KimiK31ModelCfg, uses_corpus: bool) -> ExpertDemand {
    if !uses_corpus {
        return ExpertDemand::popularity(&RoutingDistribution::uniform(model.num_experts), 42);
    }
    ExpertDemand::corpus(&corpus_path(deployment), VERIFY, 0..model.num_moe_layers() as usize).unwrap_or_else(|error| panic!("{}: 读不到路由 corpus：{error:#}", deployment.name))
}

fn parallel(deployment: &Deployment) -> KimiK31Parallel {
    KimiK31Parallel {
        tp_size: deployment.tp_size,
        dp_size: deployment.dp_size,
        gpu_name: deployment.gpu_name.into(),
        ep_fabric: deployment.ep_fabric,
        max_model_len: 131072,
        cudagraph_capture_sizes: deployment.capture_sizes.to_vec(),
        draft_tokens: DRAFT_TOKENS,
        shard_q_min_tokens: 1024,
        backends: Default::default(),
    }
}

fn build_both(deployment: &Deployment, uses_corpus: bool, bridge: &PerfApiBridge) -> (KimiK31Model, UnisonKimiK31Model) {
    let (model, draft) = configs();
    build_with_draft(deployment, &model, &draft, uses_corpus, bridge)
}

fn build_with_draft(deployment: &Deployment, model: &KimiK31ModelCfg, draft: &KimiDsparkCfg, uses_corpus: bool, bridge: &PerfApiBridge)
    -> (KimiK31Model, UnisonKimiK31Model) {
    let demand = demand(deployment, model, uses_corpus);
    let before = original::build("kimi".into(), model, draft, parallel(deployment), &demand, bridge).unwrap();
    let after = build("kimi".into(), model, draft, &parallel(deployment), &demand, &ConfigConstants::default(), LayerFolding::AllIdentical, bridge).unwrap();
    (before, after)
}

/// For both deployments the kernels (kind, config, count), the KV layout and the deployment facts match the golden.
#[test]
fn structure_matches_original_arch() {
    let mut golden = Golden::open("kimi_k31/structure_matches_original_arch");
    let bridge = PerfApiBridge::structure_only();
    for deployment in &DEPLOYMENTS {
        let (before, after) = build_both(deployment, false, &bridge);
        golden.original_kernels(deployment.name, &before.cost_tree());
        golden.check_kernels(deployment.name, after.forward_program().tree());
        golden.original_answer(deployment.name, speculative_answers(&before));
        golden.check_answer(deployment.name, speculative_answers(&after));
    }
    golden.finish();
}

// ───────────────────────── Batches ─────────────────────────

fn group(prefill_chunk_pairs: Vec<(u32, u32)>, decode_requests: Vec<SpeculativeDecodeInput>) -> SpeculativeArchGroupInput {
    let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum();
    let decode_tokens: u32 = decode_requests.iter().map(|request| request.query_len).sum();
    let total_kv_len = prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens).sum::<u32>()
        + decode_requests.iter().map(|request| request.kv_len).sum::<u32>();
    SpeculativeArchGroupInput { batch_tokens: prefill_tokens + decode_tokens, prefill_tokens, decode_tokens, prefill_chunk_pairs, decode_requests, total_kv_len }
}

fn verifies(count: u32, first_context: u32) -> Vec<SpeculativeDecodeInput> {
    (0..count).map(|index| SpeculativeDecodeInput { kv_len: first_context + 397 * index % 40_000, query_len: VERIFY, committed_rows: 1 + index % VERIFY }).collect()
}

/// Requests that verify different numbers of rows (1 to full), such as those close to their output limit.
fn clipped_verifies(count: u32, first_context: u32) -> Vec<SpeculativeDecodeInput> {
    (0..count).map(|index| SpeculativeDecodeInput { kv_len: first_context + 1001 * index, query_len: 1 + index % VERIFY, committed_rows: 1 }).collect()
}

/// One iteration: groups repeat until all dp groups are filled.
fn iteration(dp_size: u16, groups: &[SpeculativeArchGroupInput]) -> SpeculativeArchInput {
    let groups: Vec<_> = (0..usize::from(dp_size)).map(|index| groups[index % groups.len()].clone()).collect();
    SpeculativeArchInput { draft_tokens: DRAFT_TOKENS, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, dsa_cp: Vec::new() }
}

/// Covers decode only, prefill only, mixed, an empty DP group, one-token appends, shortened verify, unbalanced groups, and both sides of
/// every row threshold (top-k at 64 verify rows, shared-expert stream at 256 rows, ShardQ at 1024 tokens, the largest capture size, draft
/// window 2048).
fn batches(dp_size: u16) -> Vec<(&'static str, SpeculativeArchInput)> {
    let it = |groups: &[SpeculativeArchGroupInput]| iteration(dp_size, groups);
    // With sequence parallelism a GPU has 1/8 of a group's rows, so a group needs more than 2048 rows to pass the 256 threshold.
    vec![
        ("decode_1", it(&[group(vec![], verifies(1, 900))])),
        ("decode_8_topk_cooperative", it(&[group(vec![], verifies(8, 3000))])),
        ("decode_9_topk_graph", it(&[group(vec![], verifies(9, 3000))])),
        ("decode_32_long_context", it(&[group(vec![], verifies(32, 90_000))])),
        ("decode_33_above_256_rows", it(&[group(vec![], verifies(33, 1200))])),
        ("decode_256_shared_stream_edge", it(&[group(vec![], verifies(256, 700))])),
        ("decode_257_above_edge", it(&[group(vec![], verifies(257, 700))])),
        ("decode_520_above_captures", it(&[group(vec![], verifies(520, 700))])),
        ("decode_clipped", it(&[group(vec![], clipped_verifies(13, 4000))])),
        ("decode_clipped_rows_below_64", it(&[group(vec![], clipped_verifies(10, 4000))])),
        ("decode_empty_group", it(&[group(vec![], verifies(12, 2500)), group(vec![], vec![])])),
        ("decode_unbalanced", it(&[group(vec![], verifies(3, 2500)), group(vec![], verifies(40, 20_000))])),
        ("prefill_short_no_shard", it(&[group(vec![(0, 700)], vec![])])),
        ("prefill_1023_no_shard", it(&[group(vec![(5000, 1023)], vec![])])),
        ("prefill_1024_shard", it(&[group(vec![(5000, 1024)], vec![])])),
        ("prefill_1023_and_short_append_no_shard", it(&[group(vec![(5000, 1023), (6000, VERIFY)], vec![])])),
        ("prefill_9_row_chunks", it(&[group(vec![(5000, 9); 114], vec![])])),
        ("prefill_16_row_chunks_shard", it(&[group(vec![(5000, 16); 64], vec![])])),
        ("prefill_within_topk_no_shard", it(&[group(vec![(0, 1024), (0, 900)], vec![])])),
        ("prefill_4096", it(&[group(vec![(20_000, 4096)], vec![])])),
        ("prefill_many", it(&[group(vec![(0, 300), (8192, 1500), (512, 77), (60_000, 1001)], vec![])])),
        ("prefill_above_captures", it(&[group(vec![(0, 4096), (100, 5)], vec![])])),
        ("append_one_token", it(&[group(vec![(4000, 1)], vec![])])),
        ("append_one_token_mixed", it(&[group(vec![(4000, 1), (9000, 1)], verifies(4, 1500))])),
        ("mixed_topk_persistent", it(&[group(vec![(16_384, 2048)], verifies(24, 7000))])),
        ("mixed_topk_cooperative", it(&[group(vec![(0, 200)], verifies(6, 7000))])),
        ("mixed_clipped", it(&[group(vec![(3000, 1500), (0, 40)], clipped_verifies(20, 30_000))])),
        ("prefill_beside_decode_group", it(&[group(vec![(32_000, 3000)], vec![]), group(vec![], verifies(16, 5000))])),
        ("prefill_beside_empty_group", it(&[group(vec![(0, 2500)], vec![]), group(vec![], vec![])])),
        ("mixed_beside_mixed", it(&[group(vec![(0, 1300)], verifies(9, 800)), group(vec![(40_000, 90)], verifies(30, 50_000))])),
    ]
}

// ───────────────────────── Input checks ─────────────────────────

/// The same inputs are accepted and rejected as in the golden.
#[test]
fn check_input_matches_original_arch() {
    let mut golden = Golden::open("kimi_k31/check_input_matches_original_arch");
    let bridge = PerfApiBridge::structure_only();
    for deployment in &DEPLOYMENTS {
        let (before, after) = build_both(deployment, false, &bridge);
        let decode = |kv_len| SpeculativeDecodeInput { kv_len, query_len: VERIFY, committed_rows: 1 };
        let single = |group: SpeculativeArchGroupInput| iteration(deployment.dp_size, &[group]);
        let mut wrong_rows = single(group(vec![(0, 10)], vec![]));
        wrong_rows.groups[0].batch_tokens = 11;
        let mut wrong_draft = single(group(vec![(0, 10)], vec![]));
        wrong_draft.draft_tokens = 5;
        let mut missing_group = single(group(vec![(0, 10)], vec![]));
        missing_group.groups.pop();
        let rejected = [
            wrong_rows, wrong_draft, missing_group,
            single(group(vec![(7, 0)], vec![])),
            single(group(vec![(131_072, 1)], vec![])),
            single(group(vec![], vec![decode(0)])),
            single(group(vec![], vec![decode(131_073)])),
            single(group(vec![], vec![])),
        ];
        let inputs: Vec<_> = batches(deployment.dp_size).into_iter().map(|(_, batch)| batch).chain(rejected).collect();
        golden.original_answer(deployment.name, accepted_or_why(&inputs, |input| before.check_input(input)));
        golden.check_answer(deployment.name, accepted_or_why(&inputs, |input| after.check_input(input)));
    }
    golden.finish();
}

/// The two rank partitions cover the same tokens: each DP group's own rows, and the rows split evenly over the EP ranks.
#[test]
fn rank_partitions_share_the_same_rows() {
    let (_, after) = build_both(&DEPLOYMENTS[1], false, &PerfApiBridge::structure_only());
    // 32 + 13 requests: 256 and 104 real rows, padded to 256.
    let input = iteration(2, &[group(vec![], verifies(32, 900)), group(vec![], verifies(13, 900))]);
    let step = after.batch_rules().iteration_batch(&input).unwrap();
    let partition = |name| step.step(crate::unison::batch::BatchStep::Named(name)).rank_batches.iter().map(|rank| rank.padded_token_count).collect::<Vec<_>>();
    assert_eq!(partition(super::batch::ATTENTION_GROUPS), [256, 256]);
    assert_eq!(partition(super::batch::TENSOR_PARALLEL_RANKS), [32; 8]);
    assert_eq!(partition(super::batch::EXPERT_RANKS), [32; 16]);
    assert_eq!(partition(super::batch::DRAFT), [32 * 7, 13 * 7]);
}

// ───────────────────────── Metrics ─────────────────────────

/// Neither deployment has a missing row in profile.db (both models are queried; rows are counted, not measured).
#[test]
#[ignore = "同 metrics_match_original_arch 的环境"]
fn no_profile_rows_are_missing() {
    let (model, draft) = configs();
    for deployment in &DEPLOYMENTS {
        let demand = demand(deployment, &model, true);
        let missing = |build: &dyn Fn(&PerfApiBridge)| {
            let bridge = PerfApiBridge::new().unwrap();
            bridge.enable_dry_run();
            build(&bridge);
            bridge.take_dry_run_report().iter().filter(|entry| entry.missing > 0).map(|entry| format!("{} {}/{}", entry.kind, entry.missing, entry.total)).collect::<BTreeSet<_>>()
        };
        let before = missing(&|bridge| drop(original::build("kimi".into(), &model, &draft, parallel(deployment), &demand, bridge)));
        let after = missing(&|bridge| drop(build("kimi".into(), &model, &draft, &parallel(deployment), &demand, &ConfigConstants::default(), LayerFolding::AllIdentical, bridge)));
        assert!(before.is_empty() && after.is_empty(), "{}: 缺行：原 {before:?}，DSL {after:?}", deployment.name);
    }
}

fn evaluate(model: &dyn SpeculativeUnifiedModel, tree: &CostTree, input: &SpeculativeArchInput) -> Evaluated {
    Evaluated::new(tree.clone(), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs))
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 corpus：PYTHONPATH=<worktree> cargo test --lib unison::model::kimi_k31 -- --ignored"]
fn metrics_match_original_arch() {
    let mut golden = Golden::open("kimi_k31/metrics_match_original_arch").ignoring_zero_row_inputs_of(&["gemm_fp32_output", "silu_and_mul", "single_gemm"]);
    let bridge = PerfApiBridge::new().unwrap();
    for deployment in &DEPLOYMENTS {
        let (before, after) = build_both(deployment, true, &bridge);
        let before_tree = before.cost_tree();
        let mut never_run: BTreeSet<usize> = (0..after.forward_program().n_slots()).collect();
        for (batch_name, batch) in batches(deployment.dp_size) {
            let context = format!("{} {batch_name}", deployment.name);
            let actual = evaluate(&after, after.forward_program().tree(), &batch);
            golden.original(&context, &evaluate(&before, &before_tree, &batch));
            golden.check(&context, &actual);
            never_run.retain(|&slot| actual.slots[slot].m.time_ms == 0.0);
            let exact_ms = exact_totals(&actual.tree.root, &actual.slots)[0];
            let scheduled_ms = after.forward_program().schedule_from_slots(&actual.slots).total_ms;
            assert!((scheduled_ms - exact_ms).abs() <= 1e-12 * exact_ms, "{context}: 按 stream 排 {scheduled_ms} vs cost tree {exact_ms}");
        }
        let never_run: Vec<&str> = never_run.into_iter().map(|slot| after.forward_program().tree().slots[slot].name.as_str()).collect();
        assert!(never_run.is_empty(), "{}: 批次没有覆盖到 {never_run:?}", deployment.name);
    }
    golden.finish();
}

/// Median time per evaluation (run in release).
#[test]
#[ignore = "计时：同 metrics_match_original_arch 的环境，加 --release"]
fn eval_time_against_original_arch() {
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
    for deployment in &DEPLOYMENTS {
        {
            let (before, after) = build_both(deployment, true, &bridge);
            for (name, batch) in batches(deployment.dp_size).into_iter().filter(|(name, _)| ["decode_32_long_context", "prefill_4096", "mixed_topk_persistent"].contains(name)) {
                let (mut slots, mut scratch) = (Vec::new(), Vec::new());
                let before_us = median_us(|| { std::hint::black_box(before.eval_speculative_iter(&batch, &mut slots, &mut scratch)); });
                let after_us = median_us(|| { std::hint::black_box(after.eval_speculative_iter(&batch, &mut slots, &mut scratch)); });
                let batch_us = median_us(|| drop(std::hint::black_box(after.batch_rules().iteration_batch(&batch).unwrap())));
                println!("{} {name}: slots {} → {}  median {before_us:.2} → {after_us:.2} us（其中构造批次 {batch_us:.2}）",
                    deployment.name, before.cost_tree().n_slots(), after.forward_program().n_slots());
            }
        }
    }
}
