//! 对照原 arch，规则见 [`arch_comparison`](crate::unison::model::arch_comparison)，没执行的 slot 记的 Input 也相同。

use std::path::Path;

use serde_json::json;

use super::*;
use crate::contract::ArchGroupInput;
use crate::arch::minimax_m4_ep_moe_dspark::tests::{load_draft, load_target, parallel};
use crate::unison::model::minimax_m4::official::config::{OfficialStack, Plan};
use crate::arch::minimax_m4_ep_moe_dspark as original;
use crate::unison::model::minimax_m4::config::expert_placement;
use crate::arch::minimax_m4_ep_moe_dspark::MinimaxM4TargetModel;
use crate::timing::expert_placement::SlotPlacement;
use crate::arch_selector::config::RoutingKind;
use crate::unison::model::arch_comparison::{iterwise_answers, priced_or_structure, speculative_answers, tree_from, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::model::minimax_m4::attention::DcpExchange;

// ───────────────────────── 部署 ─────────────────────────

/// 报告用的专家热度（和 smoke preset 相同的文件）。
pub(super) fn report_demand(model: &MinimaxM4ModelCfg, ranks: u16) -> ExpertDemand {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/expert_popularity/minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json");
    let routing = crate::arch_selector::routing::resolve_routing_source(RoutingKind::Popularity, None, model.n_routed_experts, ranks, model.num_moe_layers(),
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
    let evaluated = Evaluated::iterwise(model, tree_from(model.cost_log_manifest()), input);
    // 不记 Input 的求值给同样的指标。
    let (mut plain_slots, mut plain_scratch) = (Vec::new(), Vec::new());
    assert_eq!(format!("{:?}", model.eval_iter(input, &mut plain_slots, &mut plain_scratch)), format!("{:?}", evaluated.total));
    evaluated
}

pub(crate) fn evaluate_speculative(model: &dyn SpeculativeUnifiedModel, input: &SpeculativeArchInput) -> Evaluated {
    model.check_input(input).unwrap();
    let evaluated = Evaluated::new(tree_from(model.cost_log_manifest()), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs));
    let (mut plain_slots, mut plain_scratch) = (Vec::new(), Vec::new());
    assert_eq!(format!("{:?}", model.eval_speculative_iter(input, &mut plain_slots, &mut plain_scratch)), format!("{:?}", evaluated.total));
    evaluated
}

fn compare_deployments(golden: &mut Golden, deployments: Vec<(String, MinimaxM4Parallel)>, bridge: &PerfApiBridge) {
    for (name, parallel) in deployments {
        let draft_tokens = parallel.draft_tokens;
        let decode_only = matches!(parallel.attention, AttentionPlacement::DecodeContextParallel { .. });
        let build = |bridge: &PerfApiBridge| build_both(&name, &parallel, LayerFolding::AllIdentical, bridge);
        let (before, after) = priced_or_structure(&name, bridge, build);
        let context = format!("{name} k={draft_tokens}");
        golden.original_answer(&context, speculative_answers(&before));
        golden.check_answer(&context, speculative_answers(&after));
        let before_target = (draft_tokens == 0).then(|| MinimaxM4TargetModel(priced_or_structure(&name, bridge, build).0));
        if let Some(before_target) = &before_target {
            let context = format!("{context} iterwise");
            golden.original_answer(&context, iterwise_answers(before_target));
            golden.check_answer(&context, iterwise_answers(&after));
        }
        for (batch_name, pattern) in batches(draft_tokens, decode_only) {
            let context = format!("{name} k={draft_tokens} {batch_name}");
            let groups = groups_of(&pattern, parallel.attn_dp_groups());
            let input = speculative_input(&groups, draft_tokens);
            let expected = evaluate_speculative(&before, &input);
            golden.original(&context, &expected);
            golden.check(&context, &evaluate_speculative(&after, &input));
            if let Some(before_target) = &before_target {
                let input = iterwise_input(groups.iter().map(Group::iterwise).collect(), vec![]);
                let expected = evaluate_iterwise(before_target, &input);
                let context = format!("{context} iterwise");
                golden.original(&context, &expected);
                golden.check(&context, &evaluate_iterwise(&after, &input));
            }
        }
    }
}

// ───────────────────────── 测试 ─────────────────────────

#[test]
fn tensor_parallel_structure_matches_original() {
    let mut golden = Golden::open("minimax_m4/tensor_parallel_structure_matches_original");
    let bridge = PerfApiBridge::structure_only();
    compare_deployments(&mut golden, tensor_parallel_deployments(0), &bridge);
    compare_deployments(&mut golden, tensor_parallel_deployments(7), &bridge);
    compare_deployments(&mut golden, tensor_parallel_deployments(3), &bridge);
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db：PYTHONPATH=<worktree> cargo test --lib unison::model::minimax_m4 -- --ignored"]
fn tensor_parallel_metrics_match_original_without_draft() {
    let mut golden = Golden::open("minimax_m4/tensor_parallel_metrics_match_original_without_draft");
    compare_deployments(&mut golden, tensor_parallel_deployments(0), &PerfApiBridge::new().unwrap());
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn tensor_parallel_metrics_match_original_with_draft() {
    let mut golden = Golden::open("minimax_m4/tensor_parallel_metrics_match_original_with_draft");
    compare_deployments(&mut golden, tensor_parallel_deployments(7), &PerfApiBridge::new().unwrap());
    golden.finish();
}

#[test]
fn data_parallel_structure_matches_original() {
    let mut golden = Golden::open("minimax_m4/data_parallel_structure_matches_original");
    let bridge = PerfApiBridge::structure_only();
    compare_deployments(&mut golden, data_parallel_deployments(0), &bridge);
    compare_deployments(&mut golden, data_parallel_deployments(7), &bridge);
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn data_parallel_metrics_match_original() {
    let mut golden = Golden::open("minimax_m4/data_parallel_metrics_match_original");
    let bridge = PerfApiBridge::new().unwrap();
    compare_deployments(&mut golden, data_parallel_deployments(0), &bridge);
    compare_deployments(&mut golden, data_parallel_deployments(7), &bridge);
    golden.finish();
}

#[test]
fn owner_structure_matches_original() {
    let mut golden = Golden::open("minimax_m4/owner_structure_matches_original");
    let bridge = PerfApiBridge::structure_only();
    compare_deployments(&mut golden, owner_deployments(0), &bridge);
    compare_deployments(&mut golden, owner_deployments(7), &bridge);
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn owner_metrics_match_original() {
    let mut golden = Golden::open("minimax_m4/owner_metrics_match_original");
    let bridge = PerfApiBridge::new().unwrap();
    compare_deployments(&mut golden, owner_deployments(0), &bridge);
    compare_deployments(&mut golden, owner_deployments(7), &bridge);
    golden.finish();
}

fn decode_context_parallel_deployments() -> Vec<(String, MinimaxM4Parallel)> {
    let exchanges = [("fused", DcpExchange::Fused { sync_ns: 20_340 }), ("nccl", DcpExchange::Nccl), ("off", DcpExchange::Off)];
    exchanges.into_iter().map(|(name, exchange)| (format!("dcp8_{name}"), decode_context_parallel(exchange))).collect()
}

#[test]
fn decode_context_parallel_structure_matches_original() {
    let mut golden = Golden::open("minimax_m4/decode_context_parallel_structure_matches_original");
    compare_deployments(&mut golden, decode_context_parallel_deployments(), &PerfApiBridge::structure_only());
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn decode_context_parallel_metrics_match_original() {
    let mut golden = Golden::open("minimax_m4/decode_context_parallel_metrics_match_original");
    compare_deployments(&mut golden, decode_context_parallel_deployments(), &PerfApiBridge::new().unwrap());
    golden.finish();
}

/// context-parallel prefill：chunk 数、广播的前缀、比 rank 少的行（有 rank 和投影组是空的）。
fn compare_context_parallel(golden: &mut Golden, bridge: &PerfApiBridge) {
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
            let (before, after) = priced_or_structure(&name, bridge, |bridge| build_both(&name, &parallel, LayerFolding::AllIdentical, bridge));
            let before = MinimaxM4TargetModel(before);
            golden.original_answer(&name, iterwise_answers(&before));
            golden.check_answer(&name, iterwise_answers(&after));
            for (batch_name, prefills, broadcasts) in &inputs {
                let input = iterwise_input(vec![Group { prefills: prefills.clone(), decodes: vec![] }.iterwise()], broadcasts.clone());
                let expected = evaluate_iterwise(&before, &input);
                let context = format!("{name} {batch_name}");
                golden.original(&context, &expected);
                golden.check(&context, &evaluate_iterwise(&after, &input));
            }
        }
    }
}

#[test]
fn context_parallel_structure_matches_original() {
    let mut golden = Golden::open("minimax_m4/context_parallel_structure_matches_original");
    compare_context_parallel(&mut golden, &PerfApiBridge::structure_only());
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn context_parallel_metrics_match_original() {
    let mut golden = Golden::open("minimax_m4/context_parallel_metrics_match_original");
    compare_context_parallel(&mut golden, &PerfApiBridge::new().unwrap());
    golden.finish();
}

/// Prefixes read from the host tiers: every target-only deployment declares the original's redistribution, gathers the same bytes
/// in the same pieces, and rejects the same reads.
fn compare_tier_reads(golden: &mut Golden, bridge: &PerfApiBridge) {
    let deployments = tensor_parallel_deployments(0).into_iter().chain(data_parallel_deployments(0)).chain(owner_deployments(0));
    for (name, parallel) in deployments {
        let (before, after) = priced_or_structure(&name, bridge, |bridge| build_both(&name, &parallel, LayerFolding::AllIdentical, bridge));
        let before = MinimaxM4TargetModel(before);
        golden.original_answer(&name, iterwise_answers(&before));
        golden.check_answer(&name, iterwise_answers(&after));
        let chunk = Group { prefills: vec![(200_000, 4096)], decodes: vec![] }.iterwise();
        let input = |reads: &[u32]| iterwise_input(vec![chunk.clone(); usize::from(parallel.attn_dp_groups())], reads.to_vec());
        let redistributes = after.prefix_redistribution() != PrefixRedistribution::None;
        // 200_000 tokens are more than one 2^28-byte piece per rank at TP8 and below.
        let accepted: &[&[u32]] = if redistributes { &[&[], &[100_000], &[200_000], &[200_000, 7, 100_000]] } else { &[&[]] };
        for reads in accepted {
            let context = format!("{name} tier reads {reads:?}");
            golden.original(&context, &evaluate_iterwise(&before, &input(reads)));
            golden.check(&context, &evaluate_iterwise(&after, &input(reads)));
        }
        let rejected: &[&[u32]] = if redistributes { &[&[200_001], &[7, 200_001]] } else { &[&[0], &[100_000]] };
        for reads in rejected {
            assert!(before.check_input(&input(reads)).is_err() && IterwiseUnifiedModel::check_input(&after, &input(reads)).is_err(), "{name} {reads:?}");
        }
    }
}

#[test]
fn tier_reads_match_original() {
    let mut golden = Golden::open("minimax_m4/tier_reads_match_original");
    compare_tier_reads(&mut golden, &PerfApiBridge::structure_only());
    golden.finish();
}

#[test]
#[ignore = "needs profile_db"]
fn tier_read_metrics_match_original() {
    let mut golden = Golden::open("minimax_m4/tier_read_metrics_match_original");
    compare_tier_reads(&mut golden, &PerfApiBridge::new().unwrap());
    golden.finish();
}

/// 流水线：每个 stage 和整条流水线。报告的部署是 pp1dp8、pp2dp4、pp4dp2、pp8dp1、pp1dp1；pp3 有除不尽的层。
fn compare_pipelines(golden: &mut Golden, bridge: &PerfApiBridge) {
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
        golden.original_answer(&name, json!([before.pp_size(), before.activation_bytes_per_token(), before.pipeline_kv_cache_layout(), format!("{:?}", before.pipeline_kv_shares())]));
        golden.check_answer(&name, json!([after.pp_size(), after.activation_bytes_per_token(), after.pipeline_kv_cache_layout(), format!("{:?}", after.pipeline_kv_shares())]));
        let mut models: Vec<(String, &original::pp::Model, &pipeline::PipelineModel)> = before.stages().iter().zip(after.stages()).enumerate()
            .map(|(index, (before, after))| (format!("{name} stage{index}"), before.as_ref(), after.as_ref())).collect();
        models.push((format!("{name} whole"), &before.whole, &after.whole));
        for (context, before, after) in models {
            golden.original_answer(&context, iterwise_answers(before));
            golden.check_answer(&context, iterwise_answers(after));
            if !context.ends_with("whole") {
                let label = format!("{context} label");
                golden.original_answer(&label, &before.cost_log_manifest().node_labels[0]);
                golden.check_answer(&label, &after.cost_log_manifest().node_labels[0]);
            }
            for (batch_name, pattern) in &microbatches {
                let input = iterwise_input((0..usize::from(dp)).map(|index| pattern[index % pattern.len()].clone()).collect(), vec![]);
                let context = format!("{context} {batch_name}");
                golden.original_answer(&context, before.pipeline_send_bytes(&input));
                golden.check_answer(&context, after.pipeline_send_bytes(&input));
                golden.original(&context, &evaluate_iterwise(before, &input));
                golden.check(&context, &evaluate_iterwise(after, &input));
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
    let mut golden = Golden::open("minimax_m4/pipeline_structure_matches_original");
    compare_pipelines(&mut golden, &PerfApiBridge::structure_only());
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn pipeline_metrics_match_original() {
    let mut golden = Golden::open("minimax_m4/pipeline_metrics_match_original");
    compare_pipelines(&mut golden, &PerfApiBridge::new().unwrap());
    golden.finish();
}

/// 官方的两张图：报告的部署（TP7 最多 64 个请求、5125 页），加请求数上限不在区间边界上、页池比请求数小和 1 个请求的图。
fn compare_official(golden: &mut Golden, stack: OfficialStack, bridge: &PerfApiBridge) {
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
        let (before, after) = priced_or_structure(&name, bridge, |bridge| {
            let before = crate::arch::minimax_m4_official::build(&name, "B300-SXM-288GB", &target, &draft, plan(), 7, bridge);
            let after = official::build(&name, "B300-SXM-288GB", &target, &draft, plan(), 7, bridge);
            match (before, after) {
                (Ok(before), Ok(after)) => Some((before, after)),
                // 都缺行；建 kernel 的顺序不同，先碰到的那一行可以不同。
                (Err(before), Err(after)) if [&before, &after].iter().all(|error| matches!(error.downcast_ref(), Some(BuildError::MissingEntry { .. }))) => None,
                (before, after) => panic!("{name}: 原 {:?} 新 {:?}", before.err(), after.err()),
            }
        });
        let name = format!("{name}{}", if popularity { "" } else { "_uniform" });
        golden.original_answer(&name, speculative_answers(&before));
        golden.check_answer(&name, speculative_answers(&after));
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
            let context = format!("{name} {batch_name}");
            golden.original(&context, &evaluate_speculative(&before, input));
            golden.check(&context, &evaluate_speculative(&after, input));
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
    let mut golden = Golden::open("minimax_m4/official_structure_matches_original");
    let bridge = PerfApiBridge::structure_only();
    compare_official(&mut golden, OfficialStack::Dcp8, &bridge);
    compare_official(&mut golden, OfficialStack::Tp7Batch, &bridge);
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn official_dcp8_metrics_match_original() {
    let mut golden = Golden::open("minimax_m4/official_dcp8_metrics_match_original");
    compare_official(&mut golden, OfficialStack::Dcp8, &PerfApiBridge::new().unwrap());
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn official_tp7_metrics_match_original() {
    let mut golden = Golden::open("minimax_m4/official_tp7_metrics_match_original");
    compare_official(&mut golden, OfficialStack::Tp7Batch, &PerfApiBridge::new().unwrap());
    golden.finish();
}

/// 两种折叠只差 cost tree 的形状。
#[test]
fn layer_folding_keeps_the_work() {
    let bridge = PerfApiBridge::structure_only();
    let parallel = tensor_parallel(8, 7, 8192);
    let input = speculative_input(&[Group { prefills: vec![(10, 90)], decodes: decodes(4, 300, 8) }], 7);
    let (before, adjacent) = build_both("tp8_adjacent", &parallel, LayerFolding::AdjacentIdentical, &bridge).unwrap();
    let mut golden = Golden::open("minimax_m4/layer_folding_keeps_the_work");
    golden.original("tp8_adjacent", &evaluate_speculative(&before, &input));
    golden.check("tp8_adjacent", &evaluate_speculative(&adjacent, &input));
    golden.finish();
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
