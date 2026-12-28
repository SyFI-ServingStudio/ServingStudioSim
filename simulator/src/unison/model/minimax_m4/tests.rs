//! 对照原 arch：两边每个 slot 按 (L1 kind, config 的值, 这一迭代的 Input) 归类，每类里各 slot 的指标（逐位）和它一次迭代算几次
//! （外层 Scale 的乘积）必须完全相同；再用同一套 f64 算法比较两棵 cost tree 的总和。slot 的名字和顺序可以不同。

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use super::*;
use crate::arch::contract::ArchGroupInput;
use crate::arch::minimax_m4_ep_moe_dspark::tests::{load_draft, load_target, parallel};
use crate::arch::minimax_m4_official::{OfficialStack, Plan};
use crate::arch::minimax_m4_ep_moe_dspark::{self as original, expert_placement, MinimaxM4TargetModel};
use crate::timing::expert_placement::SlotPlacement;
use crate::arch::config::RoutingKind;
use crate::timing::{CostNode, CostTree, CoverageFlags, FlatCostNode};
use crate::worklet::minimax_m4_attn_dcp_tp::DcpExchange;

// ───────────────────────── 比较 ─────────────────────────

/// 一个模型在一次迭代里的全部结果。
pub(crate) struct Evaluated {
    pub tree: CostTree,
    pub slots: Vec<LeafMetrics>,
    pub inputs: Vec<SlotInput>,
    pub total: LeafMetrics,
}

/// manifest 里拍平的树还原成 cost tree（有的原 arch 只公开 manifest）。
fn tree_from(manifest: CostManifest) -> CostTree {
    fn node(manifest: &CostManifest, index: usize) -> CostNode {
        let children = |range: &std::ops::Range<usize>| range.clone().map(|child| node(manifest, child)).collect::<Vec<_>>();
        let plain = match &manifest.nodes[index] {
            FlatCostNode::Leaf(slot) => CostNode::Leaf(*slot),
            FlatCostNode::Sum { children: range } => CostNode::Sum(children(range)),
            FlatCostNode::Max { overlap, children: range } => CostNode::Max { overlap: *overlap, children: children(range) },
            FlatCostNode::Parallel { overlap, children: range } => CostNode::Parallel { overlap: *overlap, children: children(range) },
            FlatCostNode::Scale { n, children: range } => CostNode::Scale { n: *n, child: Box::new(CostNode::Sum(children(range))) },
        };
        match &manifest.node_labels[index] {
            Some(label) => CostNode::Labeled { label: label.clone(), child: Box::new(plain) },
            None => plain,
        }
    }
    CostTree { root: node(&manifest, 0), slots: manifest.slots }
}

/// 每个 slot 在一次迭代里算几次：外层所有 Scale 的乘积（Scale{0} 记 0）。
fn slot_multipliers(tree: &CostTree) -> Vec<u32> {
    fn walk(node: &CostNode, factor: u32, multipliers: &mut Vec<u32>) {
        match node {
            CostNode::Leaf(slot) => multipliers[*slot] = factor,
            CostNode::Sum(children) | CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => children.iter().for_each(|child| walk(child, factor, multipliers)),
            CostNode::Scale { n, child } => walk(child, factor * n, multipliers),
            CostNode::Labeled { child, .. } => walk(child, factor, multipliers),
        }
    }
    let mut multipliers = vec![0; tree.n_slots()];
    walk(&tree.root, 1, &mut multipliers);
    multipliers
}

/// manifest 里的 Dim 是 {value, expression, bindings}：只留值。
fn values(config: &Value) -> Value {
    match config {
        Value::Object(fields) if fields.contains_key("value") && fields.contains_key("bindings") => fields["value"].clone(),
        Value::Object(fields) => Value::Object(fields.iter().map(|(key, field)| (key.clone(), values(field))).collect()),
        Value::Array(items) => Value::Array(items.iter().map(values).collect()),
        other => other.clone(),
    }
}

/// slot 的 (kind, config 的值)。
fn slot_keys(tree: &CostTree) -> Vec<String> {
    tree.slots.iter().map(|slot| format!("{} {}", slot.kind, values(&slot.kernel_config))).collect()
}

/// (kind, config, Input) → 指标（Debug 输出：f32 的最短往返表示，等价于逐位）→ 次数。
fn grouped(evaluated: &Evaluated) -> BTreeMap<String, BTreeMap<String, u32>> {
    let mut groups: BTreeMap<String, BTreeMap<String, u32>> = BTreeMap::new();
    let tree = &evaluated.tree;
    for (((key, multiplier), metrics), input) in slot_keys(tree).into_iter().zip(slot_multipliers(tree)).zip(&evaluated.slots).zip(&evaluated.inputs) {
        let key = format!("{key} input={}", serde_json::to_value(input).unwrap());
        *groups.entry(key).or_default().entry(format!("{metrics:?}")).or_insert(0) += multiplier;
    }
    groups
}

/// 用 f64 从 slot 算整棵树的 (time, flops, bytes)：Max 取最慢的孩子的时间，工作量相加。
fn total_in_f64(evaluated: &Evaluated) -> [f64; 3] {
    fn walk(node: &CostNode, slots: &[LeafMetrics]) -> [f64; 3] {
        let sum = |children: &[CostNode]| children.iter().map(|child| walk(child, slots)).fold([0.0; 3], |sum, child| [0, 1, 2].map(|index| sum[index] + child[index]));
        match node {
            CostNode::Leaf(slot) => [slots[*slot].m.time_ms, slots[*slot].m.flops, slots[*slot].m.bytes].map(f64::from),
            CostNode::Sum(children) => sum(children),
            CostNode::Max { children, overlap } => {
                assert_eq!(*overlap, 1.0);
                let [_, flops, bytes] = sum(children);
                [children.iter().map(|child| walk(child, slots)[0]).fold(0.0, f64::max), flops, bytes]
            }
            CostNode::Scale { n, child } => walk(child, slots).map(|value| value * f64::from(*n)),
            CostNode::Labeled { child, .. } => walk(child, slots),
            CostNode::Parallel { .. } => panic!("M4 没有异步窗口"),
        }
    }
    walk(&evaluated.tree.root, &evaluated.slots)
}

/// 没有覆盖的 slot 的 kind 和 backend。
fn missing(evaluated: &Evaluated) -> Vec<String> {
    let mut missing: Vec<String> = evaluated.tree.slots.iter().zip(&evaluated.slots).zip(&evaluated.inputs)
        .filter(|((_, metrics), _)| metrics.coverage.contains(CoverageFlags::NO_COVERAGE))
        .map(|((slot, _), input)| format!("{} {} input={}", slot.kind, values(&slot.kernel_config), serde_json::to_value(input).unwrap()))
        .collect();
    missing.sort();
    missing.dedup();
    missing
}

/// 两边逐类相同，否则列出不同的类。priced 时打印总和。
pub(crate) fn assert_same(context: &str, before: &Evaluated, after: &Evaluated, priced: bool) {
    let (expected, actual) = (grouped(before), grouped(after));
    let keys: std::collections::BTreeSet<&String> = expected.keys().chain(actual.keys()).collect();
    let differences: Vec<String> = keys.into_iter()
        .filter(|key| expected.get(*key) != actual.get(*key))
        .map(|key| format!("  原 {:?}\n  新 {:?}\n    {}", expected.get(key), actual.get(key), key.chars().take(1500).collect::<String>()))
        .collect();
    assert!(differences.is_empty(), "{context}: {} 类 slot 不同：\n{}", differences.len(), differences.iter().take(12).cloned().collect::<Vec<_>>().join("\n"));
    let (expected_total, actual_total) = (total_in_f64(before), total_in_f64(after));
    for (index, metric) in ["time", "flops", "bytes"].iter().enumerate() {
        let (expected, actual) = (expected_total[index], actual_total[index]);
        assert!((expected - actual).abs() <= 1e-12 * expected.abs(), "{context} 总 {metric}: {expected} vs {actual}");
    }
    if priced {
        assert!(expected_total[0] > 0.0, "{context}: 没有计到时间");
    }
    println!("{context:44} slots {:4} → {:4}  classes {:3}  f64 {:.9} ms  f32 {} → {} ms  flops {:.6e}  bytes {:.6e}  missing {}",
        before.tree.n_slots(), after.tree.n_slots(), expected.len(), expected_total[0], before.total.m.time_ms, after.total.m.time_ms, expected_total[1], expected_total[2],
        missing(before).len());
    if priced {
        missing(before).iter().for_each(|row| println!("    MISS {}", row.chars().take(700).collect::<String>()));
    }
}

// ───────────────────────── 部署 ─────────────────────────

/// 报告用的专家热度（和 smoke preset 相同的文件）。
pub(super) fn report_demand(model: &MinimaxM4ModelCfg, ranks: u16) -> ExpertDemand {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/expert_popularity/minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json");
    let routing = crate::arch::build::resolve_routing_source(RoutingKind::Popularity, None, model.n_routed_experts, ranks, model.num_moe_layers(),
        model.num_experts_per_tok, path.to_str()).unwrap();
    ExpertDemand::popularity(&routing, model.num_moe_layers())
}

/// 报告 smoke preset 的公共部分：1M 上下文、每步 8192 行、融合通信一直参加比较。
fn report(tp: u16, dp: u16, draft_tokens: u32) -> MinimaxM4Parallel {
    MinimaxM4Parallel { max_model_len: 1 << 20, draft_tokens, expert_placement: expert_placement(0, false), ..parallel(tp, dp) }
}

fn tensor_parallel(tp: u16, draft_tokens: u32, max_batch_tokens: u32) -> MinimaxM4Parallel {
    MinimaxM4Parallel { fused_ag_min_rows: 0, fused_rs_min_rows: 0, max_batch_tokens, ..report(tp, 1, draft_tokens) }
}

fn owner(tp: u16, dp: u16, draft_tokens: u32) -> MinimaxM4Parallel {
    MinimaxM4Parallel { attention: AttentionPlacement::RequestOwned, ..report(tp, dp, draft_tokens) }
}

fn context_parallel(tp: u16) -> MinimaxM4Parallel {
    MinimaxM4Parallel { attention: AttentionPlacement::ContextParallel, ..report(tp, 8 / tp, 0) }
}

fn decode_context_parallel(exchange: DcpExchange) -> MinimaxM4Parallel {
    MinimaxM4Parallel { attention: AttentionPlacement::DecodeContextParallel { exchange }, attention_prologue: AttentionPrologue::Separate, ..report(8, 1, 7) }
}

fn separate(parallel: MinimaxM4Parallel) -> MinimaxM4Parallel {
    MinimaxM4Parallel { attention_prologue: AttentionPrologue::Separate, ..parallel }
}

/// TP attention：报告的部署（pf_tp8、dec_tp8、dec_ideal64），再加门槛、捕获尺寸、分段 prologue 的变体。
fn tensor_parallel_deployments(draft_tokens: u32) -> Vec<(String, MinimaxM4Parallel)> {
    let rows_split = MinimaxM4Parallel { indexer_split: IndexerSplit::Rows, ..separate(tensor_parallel(8, draft_tokens, 8192)) };
    // 门槛 512，捕获尺寸：补齐到 512 时正好到门槛，不补齐的 505..=511 行按每 rank 64 行补齐后也到。
    let threshold = MinimaxM4Parallel { fused_ag_min_rows: 512, fused_rs_min_rows: 520, cudagraph_capture_sizes: vec![8, 64, 256, 496], ..tensor_parallel(8, draft_tokens, 8192) };
    let unfused = MinimaxM4Parallel { fused_ag_min_rows: u32::MAX, fused_rs_min_rows: u32::MAX, ..tensor_parallel(4, draft_tokens, 8192) };
    vec![
        ("tp8_separate".to_string(), separate(tensor_parallel(8, draft_tokens, 8192))),
        ("tp8_separate_rows".to_string(), rows_split),
        ("tp8_threshold512".to_string(), separate(threshold)),
        ("tp4_unfused".to_string(), separate(unfused)),
        ("tp1_65536".to_string(), tensor_parallel(1, draft_tokens, 65536)),
        ("tp2_dp4".to_string(), separate(MinimaxM4Parallel { dp_size: 4, ..tensor_parallel(2, draft_tokens, 8192) })),
    ]
}

/// DP attention：报告的 DP8、EP64（64 个冗余槽位）。
fn data_parallel_deployments(draft_tokens: u32) -> Vec<(String, MinimaxM4Parallel)> {
    vec![
        ("dp8".to_string(), report(1, 8, draft_tokens)),
        ("dp8_2048".to_string(), MinimaxM4Parallel { max_batch_tokens: 2048, ..report(1, 8, draft_tokens) }),
        ("dp64_r64".to_string(), MinimaxM4Parallel { expert_placement: expert_placement(64, false), ..report(1, 64, draft_tokens) }),
        ("dp8_forced_balance".to_string(), MinimaxM4Parallel { expert_placement: SlotPlacement::ForcedBalance { num_redundant: 0 }, ..report(1, 8, draft_tokens) }),
    ]
}

/// 请求归一个 rank：报告的 G4（两组）和 G8，NCCL 与融合的 draft all-reduce。
fn owner_deployments(draft_tokens: u32) -> Vec<(String, MinimaxM4Parallel)> {
    vec![
        ("owner_g4x2_nccl".to_string(), MinimaxM4Parallel { draft_nccl_all_reduce: true, ..owner(4, 2, draft_tokens) }),
        ("owner_g8".to_string(), owner(8, 1, draft_tokens)),
        ("owner_g8_2048".to_string(), MinimaxM4Parallel { max_batch_tokens: 2048, ..owner(8, 1, draft_tokens) }),
        ("owner_g2x4_separate".to_string(), separate(owner(2, 4, draft_tokens))),
        ("owner_g4x2_capture".to_string(), MinimaxM4Parallel { cudagraph_capture_sizes: vec![8, 32, 64, 256], ..owner(4, 2, draft_tokens) }),
    ]
}

/// Every kernel config a build asks profile.db for, with the rows of its grid, and how many rows (missing, in total) over its backends.
fn profile_requests(build: impl FnOnce(&PerfApiBridge)) -> (std::collections::BTreeSet<String>, (usize, usize)) {
    let bridge = PerfApiBridge::new().unwrap();
    bridge.enable_dry_run();
    bridge.enable_config_records();
    build(&bridge);
    let report = bridge.take_dry_run_report();
    let requests = bridge.take_config_records().iter()
        .map(|record| format!("{} {} {} {} {:?} infeasible={:?}", record.kind, record.profile_kind, record.gpu_name, record.identity, record.grid.cells, record.grid.infeasible))
        .collect();
    (requests, (report.iter().map(|kernel| kernel.missing).sum(), report.iter().map(|kernel| kernel.total).sum()))
}

fn build_both(name: &str, parallel: &MinimaxM4Parallel, folding: LayerFolding, bridge: &PerfApiBridge) -> Option<(original::MinimaxM4Model, UnisonMinimaxM4Model)> {
    let (model, draft) = (load_target(), load_draft());
    let demand = report_demand(&model, parallel.ep_size());
    let before = original::build(name.to_string(), &model, &draft, parallel.clone(), &demand, bridge);
    let after = build(name.to_string(), &model, &draft, parallel.clone(), &demand, None, folding, bridge);
    match (before, after) {
        (Ok(before), Ok(after)) => Some((before, after)),
        // profile_db 缺行：原 arch 也建不出来，没有可对照的数。The two sides build their kernels in different orders, so the row each
        // reports first can differ: compare every row they ask for.
        (Err(BuildError::MissingEntry { kind: expected, backend, spec }), Err(BuildError::MissingEntry { .. })) => {
            let expected_rows = profile_requests(|bridge| original::build(name.to_string(), &model, &draft, parallel.clone(), &demand, bridge).map(drop).unwrap());
            let actual_rows = profile_requests(|bridge| build(name.to_string(), &model, &draft, parallel.clone(), &demand, None, folding, bridge).map(drop).unwrap());
            let differences: Vec<_> = expected_rows.0.symmetric_difference(&actual_rows.0).map(|request| request.chars().take(700).collect::<String>()).collect();
            assert!(differences.is_empty(), "{name}: the two sides ask for different profile rows:\n{}", differences.join("\n"));
            assert_eq!(expected_rows.1, actual_rows.1, "{name}: (missing, total) profile rows");
            println!("{name} k={} 建不出来（原 arch 同）：缺 {expected} / {backend} {spec:?}", parallel.draft_tokens);
            None
        }
        (before, after) => panic!("{name}: 原 {:?} 新 {:?}", before.err(), after.err()),
    }
}

// ───────────────────────── 批次 ─────────────────────────

/// 一个 attention DP 组：prefill chunk，和 (上下文, 验证行数) 的 decode 请求。
#[derive(Clone, Default)]
pub(crate) struct Group {
    pub prefills: Vec<(u32, u32)>,
    pub decodes: Vec<(u32, u32)>,
}

impl Group {
    pub fn speculative(&self) -> SpeculativeArchGroupInput {
        let prefill_tokens = self.prefills.iter().map(|chunk| chunk.1).sum();
        let decode_tokens = self.decodes.iter().map(|decode| decode.1).sum();
        SpeculativeArchGroupInput {
            batch_tokens: prefill_tokens + decode_tokens,
            prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs: self.prefills.clone(),
            decode_requests: self.decodes.iter().map(|&(kv_len, query_len)| SpeculativeDecodeInput { kv_len, query_len, committed_rows: 1 }).collect(),
            total_kv_len: self.decodes.iter().map(|decode| decode.0).sum(),
        }
    }
    pub fn iterwise(&self) -> ArchGroupInput {
        let group = self.speculative();
        ArchGroupInput {
            batch_tokens: group.batch_tokens,
            prefill_tokens: group.prefill_tokens,
            decode_tokens: group.decode_tokens,
            prefill_chunk_pairs: group.prefill_chunk_pairs,
            decode_kv_lens: self.decodes.iter().map(|decode| decode.0).collect(),
            total_kv_len: group.total_kv_len,
        }
    }
}

pub(crate) fn decodes(count: u32, first_context: u32, rows: u32) -> Vec<(u32, u32)> {
    (0..count).map(|index| (first_context + 1009 * index, rows)).collect()
}

/// 覆盖：纯 decode、纯 prefill、混合、空组、短 append、门槛两侧的行数、被裁短的验证。每个批次是若干组，铺满全部组（不够时循环）。
fn batches(draft_tokens: u32, decode_only: bool) -> Vec<(&'static str, Vec<Group>)> {
    let rows = draft_tokens + 1;
    let decode = |count: u32, first: u32| Group { prefills: vec![], decodes: decodes(count, first, rows) };
    // 行数恰好在门槛的两侧：506 / 7 / 8 …… 由一行的请求凑。
    let exact = |total: u32| Group { prefills: vec![], decodes: (0..total / rows).map(|index| (5000 + 37 * index, rows)).chain((0..total % rows).map(|index| (9000 + index, 1))).collect() };
    let mut batches = vec![
        ("decode_64", vec![decode(64, 60_000)]),
        ("decode_1_short", vec![Group { prefills: vec![], decodes: vec![(rows, rows)] }]),
        ("decode_uneven_idle", vec![decode(40, 900), Group::default(), decode(3, 500_000), decode(17, 31)]),
        ("decode_one_group_only", vec![decode(9, 12_345), Group::default(), Group::default(), Group::default(), Group::default(), Group::default(), Group::default(), Group::default()]),
        // 靠近上下文上限的请求只验证剩下的行。
        ("verify_truncated", vec![Group { prefills: vec![], decodes: vec![(1 << 20, 1), (1_048_570, rows.min(3)), (70_000, rows)] }, decode(5, 4000)]),
        ("rows_504", vec![exact(504)]),
        ("rows_505", vec![exact(505)]),
        ("rows_512", vec![exact(512)]),
        ("rows_513", vec![exact(513)]),
        ("rows_520", vec![exact(520)]),
        ("short_append", vec![Group { prefills: vec![(3000, 1), (2, 1)], decodes: decodes(6, 800, rows) }, Group { prefills: vec![(77, 1)], decodes: vec![] }]),
    ];
    if !decode_only {
        batches.extend([
            ("prefill_8192", vec![Group { prefills: vec![(0, 8192)], decodes: vec![] }]),
            ("prefill_three_chunks", vec![Group { prefills: vec![(100_000, 2049), (0, 1), (7, 333)], decodes: vec![] }, Group { prefills: vec![(900_000, 4096)], decodes: vec![] }]),
            ("mixed", vec![Group { prefills: vec![(40_000, 1000), (512, 1), (16, 65)], decodes: decodes(20, 7000, rows) }, decode(30, 100),
                Group { prefills: vec![(0, 700)], decodes: vec![] }, Group::default()]),
        ]);
    }
    batches
}

pub(crate) fn groups_of(pattern: &[Group], count: u16) -> Vec<Group> {
    (0..usize::from(count)).map(|index| pattern[index % pattern.len()].clone()).collect()
}

pub(crate) fn speculative_input(groups: &[Group], draft_tokens: u32) -> SpeculativeArchInput {
    SpeculativeArchInput { draft_tokens, groups: groups.iter().map(Group::speculative).collect(), tokens_per_source_rank: vec![], dsa_cp: Vec::new() }
}

pub(crate) fn iterwise_input(groups: Vec<ArchGroupInput>, broadcasts: Vec<u32>) -> UnifiedArchInput {
    UnifiedArchInput { redistributed_prefix_tokens: broadcasts, back_pass: None, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups }
}

pub(crate) fn evaluate_iterwise(model: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) -> Evaluated {
    let tree = tree_from(model.cost_log_manifest());
    let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
    model.check_input(input).unwrap();
    let total = model.eval_iter_with_inputs(input, &mut slots, &mut scratch, &mut inputs);
    // 不记 Input 的求值给同样的指标。
    let (mut plain_slots, mut plain_scratch) = (Vec::new(), Vec::new());
    assert_eq!(format!("{:?}", model.eval_iter(input, &mut plain_slots, &mut plain_scratch)), format!("{total:?}"));
    Evaluated { tree, slots, inputs, total }
}

pub(crate) fn evaluate_speculative(model: &dyn SpeculativeUnifiedModel, input: &SpeculativeArchInput) -> Evaluated {
    let tree = tree_from(model.cost_log_manifest());
    let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
    model.check_input(input).unwrap();
    let total = model.eval_speculative_iter_with_inputs(input, &mut slots, &mut scratch, &mut inputs);
    let (mut plain_slots, mut plain_scratch) = (Vec::new(), Vec::new());
    assert_eq!(format!("{:?}", model.eval_speculative_iter(input, &mut plain_slots, &mut plain_scratch)), format!("{total:?}"));
    Evaluated { tree, slots, inputs, total }
}

fn compare_deployments(deployments: Vec<(String, MinimaxM4Parallel)>, bridge: &PerfApiBridge, priced: bool) {
    for (name, parallel) in deployments {
        let draft_tokens = parallel.draft_tokens;
        let decode_only = matches!(parallel.attention, AttentionPlacement::DecodeContextParallel { .. });
        let Some((before, after)) = build_both(&name, &parallel, LayerFolding::AllIdentical, bridge) else { continue };
        let json = |value: Value| value.to_string();
        assert_eq!(json(serde_json::to_value(before.kv_cache_layout()).unwrap()), json(serde_json::to_value(SpeculativeUnifiedModel::kv_cache_layout(&after)).unwrap()), "{name} KV");
        assert_eq!(json(serde_json::to_value(before.handoff_receiver_layout()).unwrap()), json(serde_json::to_value(after.handoff_receiver_layout()).unwrap()), "{name} handoff");
        assert_eq!(format!("{:?}", before.weight_layout()), format!("{:?}", SpeculativeUnifiedModel::weight_layout(&after)), "{name} weights");
        assert_eq!((before.gpus_per_replica(), before.num_attn_dp_groups(), before.num_attn_shards(), before.max_model_len()),
            (SpeculativeUnifiedModel::gpus_per_replica(&after), SpeculativeUnifiedModel::num_attn_dp_groups(&after), SpeculativeUnifiedModel::num_attn_shards(&after), after.max_model_len()));
        let before_target = (draft_tokens == 0).then(|| build_both(&name, &parallel, LayerFolding::AllIdentical, bridge).expect("刚建过").0).map(MinimaxM4TargetModel);
        for (batch_name, pattern) in batches(draft_tokens, decode_only) {
            let context = format!("{name} k={draft_tokens} {batch_name}");
            let groups = groups_of(&pattern, parallel.attn_dp_groups());
            let input = speculative_input(&groups, draft_tokens);
            let expected = evaluate_speculative(&before, &input);
            assert_same(&context, &expected, &evaluate_speculative(&after, &input), priced);
            if let Some(before_target) = &before_target {
                let input = iterwise_input(groups.iter().map(Group::iterwise).collect(), vec![]);
                let expected = evaluate_iterwise(before_target, &input);
                assert_same(&format!("{context} iterwise"), &expected, &evaluate_iterwise(&after, &input), priced);
            }
        }
    }
}

// ───────────────────────── 测试 ─────────────────────────

#[test]
fn tensor_parallel_structure_matches_original() {
    let bridge = PerfApiBridge::structure_only();
    compare_deployments(tensor_parallel_deployments(0), &bridge, false);
    compare_deployments(tensor_parallel_deployments(7), &bridge, false);
    compare_deployments(tensor_parallel_deployments(3), &bridge, false);
}

#[test]
#[ignore = "需要 profile_db：PYTHONPATH=<worktree> cargo test --lib unison::model::minimax_m4 -- --ignored"]
fn tensor_parallel_metrics_match_original_without_draft() {
    compare_deployments(tensor_parallel_deployments(0), &PerfApiBridge::new().unwrap(), true);
}

#[test]
#[ignore = "需要 profile_db"]
fn tensor_parallel_metrics_match_original_with_draft() {
    compare_deployments(tensor_parallel_deployments(7), &PerfApiBridge::new().unwrap(), true);
}

#[test]
fn data_parallel_structure_matches_original() {
    let bridge = PerfApiBridge::structure_only();
    compare_deployments(data_parallel_deployments(0), &bridge, false);
    compare_deployments(data_parallel_deployments(7), &bridge, false);
}

#[test]
#[ignore = "需要 profile_db"]
fn data_parallel_metrics_match_original() {
    let bridge = PerfApiBridge::new().unwrap();
    compare_deployments(data_parallel_deployments(0), &bridge, true);
    compare_deployments(data_parallel_deployments(7), &bridge, true);
}

#[test]
fn owner_structure_matches_original() {
    let bridge = PerfApiBridge::structure_only();
    compare_deployments(owner_deployments(0), &bridge, false);
    compare_deployments(owner_deployments(7), &bridge, false);
}

#[test]
#[ignore = "需要 profile_db"]
fn owner_metrics_match_original() {
    let bridge = PerfApiBridge::new().unwrap();
    compare_deployments(owner_deployments(0), &bridge, true);
    compare_deployments(owner_deployments(7), &bridge, true);
}

fn decode_context_parallel_deployments() -> Vec<(String, MinimaxM4Parallel)> {
    let exchanges = [("fused", DcpExchange::Fused { sync_ns: 20_340 }), ("nccl", DcpExchange::Nccl), ("off", DcpExchange::Off)];
    exchanges.into_iter().map(|(name, exchange)| (format!("dcp8_{name}"), decode_context_parallel(exchange))).collect()
}

#[test]
fn decode_context_parallel_structure_matches_original() {
    compare_deployments(decode_context_parallel_deployments(), &PerfApiBridge::structure_only(), false);
}

#[test]
#[ignore = "需要 profile_db"]
fn decode_context_parallel_metrics_match_original() {
    compare_deployments(decode_context_parallel_deployments(), &PerfApiBridge::new().unwrap(), true);
}

/// context-parallel prefill：chunk 数、广播的前缀、比 rank 少的行（有 rank 和投影组是空的）。
fn compare_context_parallel(bridge: &PerfApiBridge, priced: bool) {
    let inputs: Vec<(&str, Vec<(u32, u32)>, Vec<u32>)> = vec![
        ("one_full_chunk", vec![(0, 8192)], vec![]),
        ("long_prefix_broadcast", vec![(500_000, 8000)], vec![500_000]),
        ("three_chunks", vec![(100, 640), (6, 17), (40_000, 3001)], vec![40_000, 6]),
        ("fewer_rows_than_ranks", vec![(5, 3)], vec![]),
        ("one_row", vec![(40, 1)], vec![40]),
        ("uneven_513", vec![(0, 513)], vec![]),
    ];
    for tp in [1, 2, 4, 8] {
        for prologue in [AttentionPrologue::Fused, AttentionPrologue::Separate] {
            let parallel = MinimaxM4Parallel { attention_prologue: prologue, ..context_parallel(tp) };
            let name = format!("cp8_tp{tp}_{prologue:?}");
            let Some((before, after)) = build_both(&name, &parallel, LayerFolding::AllIdentical, bridge) else { continue };
            let before = MinimaxM4TargetModel(before);
            assert_eq!(before.prefix_redistribution(), after.prefix_redistribution());
            for (batch_name, prefills, broadcasts) in &inputs {
                let input = iterwise_input(vec![Group { prefills: prefills.clone(), decodes: vec![] }.iterwise()], broadcasts.clone());
                let expected = evaluate_iterwise(&before, &input);
                assert_same(&format!("{name} {batch_name}"), &expected, &evaluate_iterwise(&after, &input), priced);
            }
        }
    }
}

#[test]
fn context_parallel_structure_matches_original() {
    compare_context_parallel(&PerfApiBridge::structure_only(), false);
}

#[test]
#[ignore = "需要 profile_db"]
fn context_parallel_metrics_match_original() {
    compare_context_parallel(&PerfApiBridge::new().unwrap(), true);
}

/// Prefixes read from the host tiers: every target-only deployment declares the original's redistribution, gathers the same bytes
/// in the same pieces, and rejects the same reads.
fn compare_tier_reads(bridge: &PerfApiBridge, priced: bool) {
    let deployments = tensor_parallel_deployments(0).into_iter().chain(data_parallel_deployments(0)).chain(owner_deployments(0));
    for (name, parallel) in deployments {
        let Some((before, after)) = build_both(&name, &parallel, LayerFolding::AllIdentical, bridge) else { continue };
        let before = MinimaxM4TargetModel(before);
        assert_eq!(before.prefix_redistribution(), after.prefix_redistribution(), "{name}");
        let chunk = Group { prefills: vec![(200_000, 4096)], decodes: vec![] }.iterwise();
        let input = |reads: &[u32]| iterwise_input(vec![chunk.clone(); usize::from(parallel.attn_dp_groups())], reads.to_vec());
        let redistributes = before.prefix_redistribution() != PrefixRedistribution::None;
        // 200_000 tokens are more than one 2^28-byte piece per rank at TP8 and below.
        let accepted: &[&[u32]] = if redistributes { &[&[], &[100_000], &[200_000], &[200_000, 7, 100_000]] } else { &[&[]] };
        for reads in accepted {
            assert_same(&format!("{name} tier reads {reads:?}"), &evaluate_iterwise(&before, &input(reads)), &evaluate_iterwise(&after, &input(reads)), priced);
        }
        let rejected: &[&[u32]] = if redistributes { &[&[200_001], &[7, 200_001]] } else { &[&[0], &[100_000]] };
        for reads in rejected {
            assert!(before.check_input(&input(reads)).is_err() && IterwiseUnifiedModel::check_input(&after, &input(reads)).is_err(), "{name} {reads:?}");
        }
    }
}

#[test]
fn tier_reads_match_original() {
    compare_tier_reads(&PerfApiBridge::structure_only(), false);
}

#[test]
#[ignore = "needs profile_db"]
fn tier_read_metrics_match_original() {
    compare_tier_reads(&PerfApiBridge::new().unwrap(), true);
}

/// 流水线：每个 stage 和整条流水线。报告的部署是 pp1dp8、pp2dp4、pp4dp2、pp8dp1、pp1dp1；pp3 有除不尽的层。
fn compare_pipelines(bridge: &PerfApiBridge, priced: bool) {
    let chunks = |chunks: &[(u32, u32)]| Group { prefills: chunks.to_vec(), decodes: vec![] }.iterwise();
    let microbatches = [
        ("full", vec![chunks(&[(4096, 8192)])]),
        ("uneven_idle", vec![chunks(&[(100_000, 2049), (0, 1), (7, 333)]), ArchGroupInput::default(), chunks(&[(900_000, 4096)]), chunks(&[(0, 17)])]),
        ("short_append", vec![chunks(&[(3000, 1), (2, 1)]), chunks(&[(0, 640)])]),
    ];
    let (model, draft) = (load_target(), load_draft());
    for (stage_count, dp, max_batch_tokens) in [(1, 8, 8192), (2, 4, 8192), (4, 2, 8192), (8, 1, 8192), (1, 1, 65536), (3, 4, 8192)] {
        let name = format!("pp{stage_count}dp{dp}");
        let parallel = MinimaxM4Parallel { max_batch_tokens, ..report(1, dp, 0) };
        let demand = report_demand(&model, dp);
        let target = original::build(name.clone(), &model, &draft, parallel.clone(), &demand, bridge).unwrap();
        let before = original::pp::Pipeline::new(target, &model, stage_count).unwrap();
        let after = pipeline::Pipeline::build(name.clone(), &model, &draft, parallel, &demand, stage_count, LayerFolding::AllIdentical, bridge).unwrap();
        assert_eq!((before.pp_size(), before.activation_bytes_per_token()), (after.pp_size(), after.activation_bytes_per_token()));
        assert_eq!(format!("{:?}", before.pipeline_kv_shares()), format!("{:?}", after.pipeline_kv_shares()));
        assert_eq!(format!("{:?}", before.pipeline_kv_cache_layout()), format!("{:?}", after.pipeline_kv_cache_layout()));
        let mut models: Vec<(String, &original::pp::Model, &pipeline::PipelineModel)> = before.stages().iter().zip(after.stages()).enumerate()
            .map(|(index, (before, after))| (format!("{name} stage{index}"), before.as_ref(), after.as_ref())).collect();
        models.push((format!("{name} whole"), &before.whole, &after.whole));
        for (context, before, after) in models {
            assert_eq!(format!("{:?}", before.weight_layout()), format!("{:?}", after.weight_layout()), "{context}");
            assert_eq!(format!("{:?}", before.kv_cache_layout()), format!("{:?}", after.kv_cache_layout()), "{context}");
            assert_eq!((before.gpus_per_replica(), before.num_attn_dp_groups(), before.num_attn_shards()), (after.gpus_per_replica(), after.num_attn_dp_groups(), after.num_attn_shards()));
            if !context.ends_with("whole") {
                let root = |tree: CostTree| match tree.root { CostNode::Labeled { label, .. } => label, _ => panic!("{context} 的根没有标签") };
                assert_eq!(root(tree_from(before.cost_log_manifest())), root(tree_from(after.cost_log_manifest())));
            }
            for (batch_name, pattern) in &microbatches {
                let input = iterwise_input((0..usize::from(dp)).map(|index| pattern[index % pattern.len()].clone()).collect(), vec![]);
                assert_eq!(before.pipeline_send_bytes(&input), after.pipeline_send_bytes(&input), "{context}");
                assert_same(&format!("{context} {batch_name}"), &evaluate_iterwise(before, &input), &evaluate_iterwise(after, &input), priced);
            }
            let decode = iterwise_input(vec![Group { prefills: vec![], decodes: vec![(100, 1)] }.iterwise(); usize::from(dp)], vec![]);
            let too_many = iterwise_input(vec![chunks(&[(0, max_batch_tokens + 1)]); usize::from(dp)], vec![]);
            let idle = iterwise_input(vec![ArchGroupInput::default(); usize::from(dp)], vec![]);
            let missing_group = iterwise_input(vec![chunks(&[(0, 9)]); usize::from(dp) + 1], vec![]);
            for rejected in [decode, too_many, idle, missing_group] {
                assert!(before.check_input(&rejected).is_err() && after.check_input(&rejected).is_err(), "{context}");
            }
        }
    }
}

#[test]
fn pipeline_structure_matches_original() {
    compare_pipelines(&PerfApiBridge::structure_only(), false);
}

#[test]
#[ignore = "需要 profile_db"]
fn pipeline_metrics_match_original() {
    compare_pipelines(&PerfApiBridge::new().unwrap(), true);
}

/// 官方的两张图：报告的部署（TP7 最多 64 个请求、5125 页），加请求数上限不在区间边界上、页池比请求数小和 1 个请求的图。
fn compare_official(stack: OfficialStack, bridge: &PerfApiBridge, priced: bool) {
    let config = |file: &str| Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
    let is_dcp = stack == OfficialStack::Dcp8;
    // (最多几个请求, 页数, 用报告的专家热度文件, 上下文上限)
    let plans = if is_dcp { vec![(1, None, true, 1 << 20), (1, None, false, 200_000)] }
        else { vec![(64, Some(5125), true, 1 << 20), (20, Some(5125), false, 200_000), (16, Some(5125), false, 1 << 20), (1, Some(64), true, 1 << 20)] };
    for (max_requests, pool_pages, popularity, max_context) in plans {
        let plan = || Plan {
            stack,
            max_context,
            max_requests,
            pool_pages,
            router_bias: (!is_dcp).then_some(0.0),
            request_block_popularity_file: popularity.then(|| config(&format!("model/expert_popularity/minimax_m4_official_{}.request_blocks.json", stack.name()))),
        };
        let name = format!("{}_r{max_requests}", stack.name());
        let (target, draft) = (config("model/config/minimax_m4.json"), config("model/config/minimax_m4_dspark.json"));
        let before = crate::arch::minimax_m4_official::build(&name, "B300-SXM-288GB", &target, &draft, plan(), 7, bridge);
        let after = official::build(&name, "B300-SXM-288GB", &target, &draft, plan(), 7, bridge);
        let (before, after) = match (before, after) {
            (Ok(before), Ok(after)) => (before, after),
            // 都缺行；建 kernel 的顺序不同，先碰到的那一行可以不同。
            (Err(before), Err(after)) if [&before, &after].iter().all(|error| matches!(error.downcast_ref(), Some(BuildError::MissingEntry { .. }))) => {
                println!("{name} 建不出来（原 arch 同）：原 {before}；新 {after}");
                continue;
            }
            (before, after) => panic!("{name}: 原 {:?} 新 {:?}", before.err(), after.err()),
        };
        assert_eq!(format!("{:?}", before.kv_cache_layout()), format!("{:?}", after.kv_cache_layout()));
        assert_eq!(format!("{:?}", before.weight_layout()), format!("{:?}", after.weight_layout()));
        assert_eq!((before.gpus_per_replica(), before.num_attn_shards(), before.num_attn_dp_groups(), before.max_running_requests(), before.max_model_len()),
            (after.gpus_per_replica(), after.num_attn_shards(), after.num_attn_dp_groups(), after.max_running_requests(), after.max_model_len()));
        let step = |appends: &[u32], decodes: &[(u32, u32, u32)]| {
            let mut group = Group { prefills: appends.iter().map(|&prefix| (prefix, 1)).collect(), decodes: decodes.iter().map(|&(history, rows, _)| (history + rows, rows)).collect() }.speculative();
            group.decode_requests.iter_mut().zip(decodes).for_each(|(request, decode)| request.committed_rows = decode.2);
            SpeculativeArchInput { draft_tokens: 7, groups: vec![group], tokens_per_source_rank: vec![], dsa_cp: Vec::new() }
        };
        // 各请求的上下文从短到长，接受的行数 1..=8 都有。
        let requests = |count: u32| (0..count).map(|index| (1 + 2999 * index, 8, 1 + index % 8)).collect::<Vec<_>>();
        let mut inputs = vec![
            ("one".to_string(), step(&[], &[(40_000, 8, 5)])),
            ("shortest_history".to_string(), step(&[], &[(1, 8, 8)])),
            ("draft_window_edge".to_string(), step(&[], &[(2040, 8, 2)])),
            ("append_after_prefix".to_string(), step(&[900], &[])),
            ("longest_truncated".to_string(), step(&[], &[(max_context, 1, 1)])),
        ];
        // 请求数恰好在捕获区间的两侧。
        for count in [2, 4, 5, 8, 9, 16, 17, 20, 32, 33, 64] {
            if count <= max_requests {
                inputs.push((format!("requests_{count}"), step(&[], &requests(count))));
                inputs.push((format!("requests_{count}_with_append"), step(&[700], &requests(count - 1))));
            }
        }
        for (batch_name, input) in &inputs {
            assert_same(&format!("{name}{} {batch_name}", if popularity { "" } else { "_uniform" }), &evaluate_speculative(&before, input), &evaluate_speculative(&after, input), priced);
        }
        let mut prefill = step(&[], &[(5, 8, 1)]);
        prefill.groups[0].prefill_chunk_pairs.push((100, 64));
        let mut wrong_width = step(&[], &[(5, 8, 1)]);
        wrong_width.draft_tokens = 5;
        let mut two_groups = step(&[], &[(5, 8, 1)]);
        two_groups.groups.push(two_groups.groups[0].clone());
        for rejected in [prefill, wrong_width, two_groups, step(&[], &[]), step(&[0], &[]), step(&[], &[(max_context + 1, 8, 1)]), step(&[], &[(5, 9, 1)]), step(&[], &[(5, 4, 5)]),
            step(&[], &requests(max_requests + 1))] {
            assert!(before.check_input(&rejected).is_err() && after.check_input(&rejected).is_err());
        }
    }
}

#[test]
fn official_structure_matches_original() {
    let bridge = PerfApiBridge::structure_only();
    compare_official(OfficialStack::Dcp8, &bridge, false);
    compare_official(OfficialStack::Tp7Batch, &bridge, false);
}

#[test]
#[ignore = "需要 profile_db"]
fn official_dcp8_metrics_match_original() {
    compare_official(OfficialStack::Dcp8, &PerfApiBridge::new().unwrap(), true);
}

#[test]
#[ignore = "需要 profile_db"]
fn official_tp7_metrics_match_original() {
    compare_official(OfficialStack::Tp7Batch, &PerfApiBridge::new().unwrap(), true);
}

/// 两种折叠只差 cost tree 的形状。
#[test]
fn layer_folding_keeps_the_work() {
    let bridge = PerfApiBridge::structure_only();
    let parallel = tensor_parallel(8, 7, 8192);
    let input = speculative_input(&[Group { prefills: vec![(10, 90)], decodes: decodes(4, 300, 8) }], 7);
    let (before, adjacent) = build_both("tp8_adjacent", &parallel, LayerFolding::AdjacentIdentical, &bridge).unwrap();
    assert_same("tp8_adjacent", &evaluate_speculative(&before, &input), &evaluate_speculative(&adjacent, &input), false);
}

/// 两边拒绝同样的输入和部署。
#[test]
fn rejects_what_the_original_rejects() {
    let bridge = PerfApiBridge::structure_only();
    let bad = |group: Group| speculative_input(&[group], 7);
    let good = Group { prefills: vec![], decodes: vec![(100, 8)] };
    let mut wrong_rows = bad(good.clone());
    wrong_rows.groups[0].batch_tokens += 1;
    let inputs = [
        bad(Group::default()),
        bad(Group { prefills: vec![(5, 0)], decodes: vec![] }),
        bad(Group { prefills: vec![(1 << 20, 1)], decodes: vec![] }),
        bad(Group { prefills: vec![], decodes: vec![(0, 8)] }),
        bad(Group { prefills: vec![], decodes: vec![((1 << 20) + 1, 8)] }),
        speculative_input(&[good.clone()], 6),
        speculative_input(&[good.clone(), good.clone()], 7),
        wrong_rows,
    ];
    let (before, after) = build_both("tp8", &tensor_parallel(8, 7, 8192), LayerFolding::AllIdentical, &bridge).unwrap();
    for (index, input) in inputs.iter().enumerate() {
        assert!(before.check_input(input).is_err() && SpeculativeUnifiedModel::check_input(&after, input).is_err(), "输入 {index}");
    }
    let (before, after) = build_both("dcp8", &decode_context_parallel(DcpExchange::Nccl), LayerFolding::AllIdentical, &bridge).unwrap();
    let prefill = bad(Group { prefills: vec![(0, 9)], decodes: vec![] });
    assert!(before.check_input(&prefill).is_err() && SpeculativeUnifiedModel::check_input(&after, &prefill).is_err());

    let deployments = [
        MinimaxM4Parallel { tp_size: 0, ..report(1, 1, 7) },
        report(3, 1, 7),
        report(1, 8, 8),
        report(1, 5, 7),
        owner(1, 8, 7),
        MinimaxM4Parallel { indexer_split: IndexerSplit::Rows, ..owner(8, 1, 7) },
        MinimaxM4Parallel { dp_size: 2, tp_size: 4, ..decode_context_parallel(DcpExchange::Nccl) },
        MinimaxM4Parallel { attention_prologue: AttentionPrologue::Fused, ..decode_context_parallel(DcpExchange::Nccl) },
        MinimaxM4Parallel { draft_tokens: 7, ..context_parallel(8) },
        MinimaxM4Parallel { expert_placement: expert_placement(32, false), ..report(1, 64, 7) },
    ];
    let (model, draft) = (load_target(), load_draft());
    let demand = original::tests::demand(&model);
    for (index, parallel) in deployments.into_iter().enumerate() {
        let before = original::build("m4".into(), &model, &draft, parallel.clone(), &demand, &bridge);
        let after = build("m4".into(), &model, &draft, parallel, &demand, None, LayerFolding::AllIdentical, &bridge);
        assert!(before.is_err() && after.is_err(), "部署 {index}: 原 {} 新 {}", before.is_err(), after.is_err());
    }
}

/// 一次求值的时间：两边交替跑，各取中位数。release 下跑：`cargo test --release --lib unison::model::minimax_m4::tests::evaluation_time -- --ignored --nocapture`。
#[test]
#[ignore = "计时，需要 profile_db 和 release"]
fn evaluation_time() {
    fn median(mut samples: Vec<f64>) -> f64 {
        samples.sort_unstable_by(f64::total_cmp);
        samples[samples.len() / 2]
    }
    fn compare(name: &str, slots: [usize; 2], mut before: impl FnMut(), mut after: impl FnMut()) {
        let time = |region: &mut dyn FnMut()| {
            let start = std::time::Instant::now();
            region();
            start.elapsed().as_secs_f64() * 1e6
        };
        let samples: Vec<(f64, f64)> = (0..2001).map(|_| (time(&mut before), time(&mut after))).collect();
        println!("TIME {name:16} slots {} → {}  median {:.2} → {:.2} us", slots[0], slots[1], median(samples.iter().map(|sample| sample.0).collect()),
            median(samples.iter().map(|sample| sample.1).collect()));
    }
    let bridge = PerfApiBridge::new().unwrap();
    let (model, draft) = (load_target(), load_draft());
    let decode = |requests: u32| Group { prefills: vec![], decodes: decodes(requests, 60_000, 8) };
    let speculative = [
        ("dec_tp8", separate(tensor_parallel(8, 7, 8192)), decode(64)),
        ("dec_dp8", report(1, 8, 7), decode(8)),
        ("dec_ep64_r64", MinimaxM4Parallel { expert_placement: expert_placement(64, false), ..report(1, 64, 7) }, decode(8)),
        ("dec_owner_g8", owner(8, 1, 7), decode(8)),
        ("dec_dcp8", decode_context_parallel(DcpExchange::Fused { sync_ns: 20_340 }), decode(64)),
    ];
    for (name, parallel, group) in speculative {
        let input = speculative_input(&groups_of(&[group], parallel.attn_dp_groups()), 7);
        let (before, after) = build_both(name, &parallel, LayerFolding::AllIdentical, &bridge).unwrap();
        let slots = [before.cost_tree().n_slots(), after.forward_program().n_slots()];
        let mut buffers = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
        let [first, second] = &mut buffers;
        compare(name, slots, || { std::hint::black_box(before.eval_speculative_iter(&input, &mut first.0, &mut first.1)); },
            || { std::hint::black_box(after.eval_speculative_iter(&input, &mut second.0, &mut second.1)); });
    }
    let prefill = |groups: usize| iterwise_input(vec![Group { prefills: vec![(100_000, 4096), (0, 2048)], decodes: vec![] }.iterwise(); groups], vec![]);
    let demand = |ranks: u16| report_demand(&model, ranks);
    for (name, parallel) in [("pf_tp8", MinimaxM4Parallel { indexer_split: IndexerSplit::Rows, ..separate(tensor_parallel(8, 0, 8192)) }), ("pf_cp8", context_parallel(8)), ("pf_cp1", context_parallel(1))] {
        let (before, after) = build_both(name, &parallel, LayerFolding::AllIdentical, &bridge).unwrap();
        let (before, input) = (MinimaxM4TargetModel(before), prefill(1));
        let slots = [before.0.cost_tree().n_slots(), after.forward_program().n_slots()];
        let mut buffers = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
        let [first, second] = &mut buffers;
        compare(name, slots, || { std::hint::black_box(before.eval_iter(&input, &mut first.0, &mut first.1)); }, || { std::hint::black_box(after.eval_iter(&input, &mut second.0, &mut second.1)); });
    }
    let parallel = report(1, 4, 0);
    let target = original::build("pp2dp4".into(), &model, &draft, parallel.clone(), &demand(4), &bridge).unwrap();
    let before = original::pp::Pipeline::new(target, &model, 2).unwrap();
    let after = pipeline::Pipeline::build("pp2dp4".into(), &model, &draft, parallel, &demand(4), 2, LayerFolding::AllIdentical, &bridge).unwrap();
    let input = prefill(4);
    for stage in 0..2 {
        let (before, after) = (&before.stages()[stage], &after.stages()[stage]);
        let mut buffers = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
        let [first, second] = &mut buffers;
        compare(&format!("pf_pp2dp4 s{stage}"), [before.cost_log_manifest().slots.len(), after.cost_log_manifest().slots.len()],
            || { std::hint::black_box(before.eval_iter(&input, &mut first.0, &mut first.1)); }, || { std::hint::black_box(after.eval_iter(&input, &mut second.0, &mut second.1)); });
    }
    for (stack, max_requests, pool_pages, requests) in [(OfficialStack::Dcp8, 1, None, 1), (OfficialStack::Tp7Batch, 64, Some(5125), 1), (OfficialStack::Tp7Batch, 64, Some(5125), 64)] {
        let config = |file: &str| Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
        let plan = || Plan { stack, max_context: 1 << 20, max_requests, pool_pages, router_bias: None, request_block_popularity_file: None };
        let (target, draft) = (config("model/config/minimax_m4.json"), config("model/config/minimax_m4_dspark.json"));
        let before = crate::arch::minimax_m4_official::build("official", "B300-SXM-288GB", &target, &draft, plan(), 7, &bridge).unwrap();
        let after = official::build("official", "B300-SXM-288GB", &target, &draft, plan(), 7, &bridge).unwrap();
        let input = speculative_input(&[decode(requests)], 7);
        let mut buffers = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
        let [first, second] = &mut buffers;
        compare(&format!("{} b{requests}", stack.name()), [before.cost_log_manifest().slots.len(), after.forward_program().n_slots()],
            || { std::hint::black_box(before.eval_speculative_iter(&input, &mut first.0, &mut first.1)); }, || { std::hint::black_box(after.eval_speculative_iter(&input, &mut second.0, &mut second.1)); });
    }
}

mod hisparse;
