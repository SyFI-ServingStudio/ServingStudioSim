//! 对照原 arch。两边按同样的顺序铸 slot，所以逐个 slot 比：kind、config 的值、次数、time/flops/bytes（逐位相等）和 Input。
//! 两处已知的差别写在 [`corresponding_slots`] 和 [`check_inputs`]：
//! - draft 的层在 DSL 里是展开的（原 arch 是一份 slot 外面套 `Scale{层数}`），一个原 slot 对应几个 DSL slot；
//! - 没执行的 slot 记的 Input：原 arch 把共享专家和 router 记成 0 行，DSL 的约定是记执行时会用的行数。

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use super::*;
use crate::arch::contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::{self as original, KimiDsparkCfg, KimiK31Model, KimiK31ModelCfg, KimiK31Parallel};
use crate::common::Fabric;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{CostNode, CostTree, LeafMetrics, PerfApiBridge};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::compile::LayerFolding;

/// 两个对齐过的部署（`presets/alignment/kimi_k31_pro_nvfp4_*`）。
struct Deployment {
    name: &'static str,
    gpu_name: &'static str,
    tp_size: u16,
    dp_size: u16,
    ep_fabric: Fabric,
    capture_sizes: &'static [u32],
    /// 路由 corpus 的 capture 日期。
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

/// preset 的路由 corpus 在本地 HF 缓存里的路径（`hf://` 由 launcher 解析，这里直接读缓存）。
fn corpus_path(deployment: &Deployment) -> String {
    let hub_cache = std::env::var("HF_HUB_CACHE")
        .or_else(|_| std::env::var("HF_HOME").map(|home| format!("{home}/hub")))
        .unwrap_or_else(|_| format!("{}/.cache/huggingface/hub", std::env::var("HOME").unwrap()));
    format!("{hub_cache}/datasets--UW-SyFI--servingstudio-workload/snapshots/6ad8e60bf522a04db0fde4efffd8de2b33c87a1a/kimi_k31_pro_nvfp4/vllm_dspark_k7/diverse_100/capture/{}/manifest.json",
        deployment.corpus)
}

/// 数值对照要 corpus（profile.db 的行按它采样）；结构对照没有缓存时用 uniform。
fn demand(deployment: &Deployment, model: &KimiK31ModelCfg, require_corpus: bool) -> ExpertDemand {
    match ExpertDemand::corpus(&corpus_path(deployment), VERIFY, 0..model.num_moe_layers() as usize) {
        Ok(demand) => demand,
        Err(error) if require_corpus => panic!("{}: 读不到路由 corpus：{error:#}", deployment.name),
        Err(_) => ExpertDemand::popularity(&RoutingDistribution::uniform(model.num_experts), 42),
    }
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

fn build_both(deployment: &Deployment, require_corpus: bool, bridge: &PerfApiBridge) -> (KimiK31Model, UnisonKimiK31Model) {
    let (model, draft) = configs();
    build_with_draft(deployment, &model, &draft, require_corpus, bridge)
}

fn build_with_draft(deployment: &Deployment, model: &KimiK31ModelCfg, draft: &KimiDsparkCfg, require_corpus: bool, bridge: &PerfApiBridge)
    -> (KimiK31Model, UnisonKimiK31Model) {
    let demand = demand(deployment, model, require_corpus);
    let before = original::build("kimi".into(), model, draft, parallel(deployment), &demand, bridge).unwrap();
    let after = build("kimi".into(), model, draft, &parallel(deployment), &demand, &ConfigConstants::default(), LayerFolding::AllIdentical, bridge).unwrap();
    (before, after)
}

// ───────────────────────── slot 对应 ─────────────────────────

/// 每个 slot 在一次迭代里算几次：外层所有 Scale 的乘积。
fn slot_multipliers(tree: &CostTree) -> Vec<u32> {
    fn walk(node: &CostNode, factor: u32, multipliers: &mut [u32]) {
        match node {
            CostNode::Leaf(slot) => multipliers[*slot] = factor,
            CostNode::Sum(children) | CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => {
                children.iter().for_each(|child| walk(child, factor, multipliers))
            }
            CostNode::Scale { n, child } => walk(child, factor * n, multipliers),
            CostNode::Labeled { child, .. } => walk(child, factor, multipliers),
        }
    }
    let mut multipliers = vec![0; tree.n_slots()];
    walk(&tree.root, 1, &mut multipliers);
    multipliers
}

/// manifest 里的 Dim 是 {value, expression, bindings}：只留值。
fn values(config: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match config {
        Value::Object(fields) if fields.contains_key("value") && fields.contains_key("bindings") => fields["value"].clone(),
        Value::Object(fields) => Value::Object(fields.iter().map(|(key, field)| (key.clone(), values(field))).collect()),
        Value::Array(items) => Value::Array(items.iter().map(values).collect()),
        other => other.clone(),
    }
}

/// 两个部署的 slot 与原 arch 一一对应：kind、config 和次数都相同。
#[test]
fn slots_match_original_arch() {
    let bridge = PerfApiBridge::structure_only();
    for deployment in &DEPLOYMENTS {
        let (before, after) = build_both(deployment, false, &bridge);
        let (before, after) = (before.cost_tree(), after.forward_program().tree());
        let names = |tree: &CostTree| tree.slots.iter().map(|slot| slot.name.clone()).collect::<Vec<_>>().join("\n");
        assert_eq!(before.n_slots(), after.n_slots(), "{}: slot 数不同\n原：\n{}\nDSL：\n{}", deployment.name, names(&before), names(after));
        for (expected, slot) in before.slots.iter().zip(&after.slots) {
            assert_eq!((&expected.kind, values(&expected.kernel_config)), (&slot.kind, values(&slot.kernel_config)), "{}: {} → {}", deployment.name, expected.name, slot.name);
        }
        assert_eq!(slot_multipliers(&before), slot_multipliers(after), "{}: 次数不同", deployment.name);
    }
}

// ───────────────────────── 批次 ─────────────────────────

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

/// 每个请求实际验证的行数不同（1 到满），例如快到输出上限的请求。
fn clipped_verifies(count: u32, first_context: u32) -> Vec<SpeculativeDecodeInput> {
    (0..count).map(|index| SpeculativeDecodeInput { kv_len: first_context + 1001 * index, query_len: 1 + index % VERIFY, committed_rows: 1 }).collect()
}

/// 一次迭代：groups 循环铺满 dp 个组。
fn iteration(dp_size: u16, groups: &[SpeculativeArchGroupInput]) -> SpeculativeArchInput {
    let groups: Vec<_> = (0..usize::from(dp_size)).map(|index| groups[index % groups.len()].clone()).collect();
    SpeculativeArchInput { draft_tokens: DRAFT_TOKENS, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, dsa_cp: Vec::new() }
}

/// 覆盖：纯 decode、纯 prefill、混合、空的 DP 组、一个 token 的 append、裁短的 verify、不均衡的组，以及每个行数门槛的两侧
/// （64 verify 行的 top-k、256 行的共享专家 stream、1024 token 的 ShardQ、最大捕获尺寸、draft 滑窗 2048）。
fn batches(dp_size: u16) -> Vec<(&'static str, SpeculativeArchInput)> {
    let it = |groups: &[SpeculativeArchGroupInput]| iteration(dp_size, groups);
    // 序列并行时一个 GPU 上的行是一组的 1/8：组的行数要到 2048 以上才过 256 的门槛。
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

// ───────────────────────── 输入检查 ─────────────────────────

/// 两边接受和拒绝同样的输入，理由相同。
#[test]
fn check_input_matches_original_arch() {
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
        for input in &rejected {
            let reason = before.check_input(input).unwrap_err();
            assert_eq!(after.check_input(input).unwrap_err(), reason, "{}", deployment.name);
        }
        for (name, input) in batches(deployment.dp_size) {
            assert_eq!((before.check_input(&input), after.check_input(&input)), (Ok(()), Ok(())), "{} {name}", deployment.name);
        }
        assert_eq!(serde_json::to_value(before.kv_cache_layout()).unwrap(), serde_json::to_value(after.kv_cache_layout()).unwrap());
        let shape = |model: &dyn SpeculativeUnifiedModel| (model.max_model_len(), model.gpus_per_replica(), model.num_attn_dp_groups(), model.num_attn_shards(), model.drafting_slots_per_request());
        assert_eq!(shape(&before), shape(&after));
    }
}

/// 两种 rank 划分覆盖同一批 token：DP 组各自的行，和 EP rank 均分的行。
#[test]
fn rank_partitions_share_the_same_rows() {
    let (_, after) = build_both(&DEPLOYMENTS[1], false, &PerfApiBridge::structure_only());
    // 32 + 13 个请求：真实行 256 和 104，补齐到 256。
    let input = iteration(2, &[group(vec![], verifies(32, 900)), group(vec![], verifies(13, 900))]);
    let step = after.batch_rules().iteration_batch(&input).unwrap();
    let partition = |name| step.step(crate::unison::batch::BatchStep::Named(name)).rank_batches.iter().map(|rank| rank.padded_token_count).collect::<Vec<_>>();
    assert_eq!(partition(super::batch::ATTENTION_GROUPS), [256, 256]);
    assert_eq!(partition(super::batch::TENSOR_PARALLEL_RANKS), [32; 8]);
    assert_eq!(partition(super::batch::EXPERT_RANKS), [32; 16]);
    assert_eq!(partition(super::batch::DRAFT), [32 * 7, 13 * 7]);
}

// ───────────────────────── 数值 ─────────────────────────

fn bits(metrics: &LeafMetrics) -> [u32; 3] {
    [metrics.m.time_ms.to_bits(), metrics.m.flops.to_bits(), metrics.m.bytes.to_bits()]
}

/// 逐 slot 比 Input。返回只因“没执行的 slot 记 0 行”而不同的原 slot 名；其他差别直接失败。
fn check_inputs(context: &str, before: &CostTree, before_slots: &[LeafMetrics], expected: &[serde_json::Value], actual: &[serde_json::Value]) -> BTreeSet<String> {
    let mut inactive = BTreeSet::new();
    for (original_slot, input) in actual.iter().enumerate() {
        if *input == expected[original_slot] {
            continue;
        }
        let name = &before.slots[original_slot].name;
        let logged_as_zero_rows = expected[original_slot].as_object().is_some_and(|fields| fields.values().all(|value| *value == 0));
        let moe_branch = name.contains(".moe.shared_experts.") || name.contains(".moe.router.");
        assert!(moe_branch && logged_as_zero_rows && before_slots[original_slot].m.time_ms == 0.0, "{context}: {name} 的 Input {} → {input}", expected[original_slot]);
        inactive.insert(name.clone());
    }
    inactive
}

/// 两个部署在 profile.db 里都不缺行（原 arch 和 DSL 各查一遍，只数不测）。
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

/// cost tree 用 f64 汇总出的 [time, flops, bytes]。
fn exact_totals(node: &CostNode, slots: &[LeafMetrics]) -> [f64; 3] {
    let sum = |children: &[CostNode]| children.iter().map(|child| exact_totals(child, slots)).fold([0.0; 3], |sum, child| [0, 1, 2].map(|index| sum[index] + child[index]));
    match node {
        CostNode::Leaf(slot) => [slots[*slot].m.time_ms, slots[*slot].m.flops, slots[*slot].m.bytes].map(f64::from),
        CostNode::Sum(children) => sum(children),
        // 两边的 Max / Parallel 都是 overlap 1。
        CostNode::Max { overlap, children } | CostNode::Parallel { overlap, children } => {
            assert_eq!(*overlap, 1.0);
            let [_, flops, bytes] = sum(children);
            [children.iter().map(|child| exact_totals(child, slots)[0]).fold(0.0, f64::max), flops, bytes]
        }
        CostNode::Scale { n, child } => exact_totals(child, slots).map(|total| total * f64::from(*n)),
        CostNode::Labeled { child, .. } => exact_totals(child, slots),
    }
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 corpus：PYTHONPATH=<worktree> cargo test --lib unison::model::kimi_k31 -- --ignored"]
fn metrics_match_original_arch() {
    let bridge = PerfApiBridge::new().unwrap();
    for deployment in &DEPLOYMENTS {
        let (before, after) = build_both(deployment, true, &bridge);
        let before_tree = before.cost_tree();
        let mut never_run: BTreeSet<usize> = (0..before_tree.n_slots()).collect();
        for (batch_name, batch) in batches(deployment.dp_size) {
            let context = format!("{} {batch_name}", deployment.name);
            let (mut before_slots, mut after_slots, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
            let (mut before_inputs, mut after_inputs) = (Vec::new(), Vec::new());
            let expected = before.eval_speculative_iter_with_inputs(&batch, &mut before_slots, &mut scratch, &mut before_inputs);
            let actual = after.eval_speculative_iter_with_inputs(&batch, &mut after_slots, &mut scratch, &mut after_inputs);
            for slot in 0..before_tree.n_slots() {
                assert_eq!(bits(&before_slots[slot]), bits(&after_slots[slot]), "{context}: {} {:?} → {:?}",
                    before_tree.slots[slot].name, before_slots[slot].m, after_slots[slot].m);
            }
            let json = |inputs: &[crate::timing::SlotInput]| inputs.iter().map(|input| serde_json::to_value(input).unwrap()).collect::<Vec<_>>();
            let inactive = check_inputs(&context, &before_tree, &before_slots, &json(&before_inputs), &json(&after_inputs));
            never_run.retain(|&slot| before_slots[slot].m.time_ms == 0.0);
            // 两棵树的 Sum 分组不同，f32 相加的舍入可以差最末几位：总量用 f64 汇总比较，f32 只允许差在舍入范围内。
            let (expected_exact, actual_exact) = (exact_totals(&before_tree.root, &before_slots), exact_totals(&after.forward_program().tree().root, &after_slots));
            for index in 0..3 {
                assert!((expected_exact[index] - actual_exact[index]).abs() <= 1e-13 * expected_exact[index], "{context}: f64 总量 {expected_exact:?} vs {actual_exact:?}");
                let [expected, actual] = [&expected, &actual].map(|total| f32::from_bits(bits(total)[index]));
                assert!((expected - actual).abs() <= 4.0 * f32::EPSILON * expected, "{context}: f32 总量 {expected} vs {actual}");
            }
            let exact_ms = actual_exact[0];
            let scheduled_ms = after.forward_program().schedule_from_slots(&after_slots).total_ms;
            assert!((scheduled_ms - exact_ms).abs() <= 1e-12 * exact_ms, "{context}: 按 stream 排 {scheduled_ms} vs cost tree {exact_ms}");
            println!("{context:44} time {:.6} → {:.6} ms  flops {:.6e} → {:.6e}  bytes {:.6e} → {:.6e}  inactive_inputs={}",
                expected.m.time_ms, actual.m.time_ms, expected.m.flops, actual.m.flops, expected.m.bytes, actual.m.bytes, inactive.len());
        }
        let never_run: Vec<&str> = never_run.into_iter().map(|slot| before_tree.slots[slot].name.as_str()).collect();
        assert!(never_run.is_empty(), "{}: 批次没有覆盖到 {never_run:?}", deployment.name);
    }
}

/// 每次求值的中位数时间（release 下跑）。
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
